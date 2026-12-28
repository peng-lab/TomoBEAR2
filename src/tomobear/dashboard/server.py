"""A small web server for the result pages, run on the cluster next to the data.

Standard library only. It serves the page (`static/`), the JSON documents and
pictures of `data.ResultsProject`, and nothing else: no request writes to the
project.

A port opened on a compute node can be reached by every user of the cluster, and
the data are unpublished. So every request needs a token: the link the server
prints carries it once, the server answers with a cookie and a redirect to the
same page without it, and the cookie carries it from then on. The cookie's name
holds the port, since a browser keeps cookies per host, not per port, and two
servers on one laptop's localhost would otherwise overwrite each other's. By
default the server listens on 127.0.0.1 only.

One path needs no token: /healthz, which says only that this is a results server
and whether it has read its project yet. The Mac launcher asks it through the
tunnel before it opens a browser, so that a port that answers is known to be this
server and not another program's.

The chat (chat.py) is the only thing a page sends: POST /api/chat with a question,
answered with its events as JSON lines while they come (application/x-ndjson),
POST /api/chat/<id>/stop, and POST /api/chat/<id>/permission with the person's Allow
or Deny to a client's question. A POST needs the cookie too, JSON as its type, and, when
the browser names the page it comes from (Origin), this server's own page: another
site open in the same browser cannot ask in the person's name. GET
/api/chat/<id>/events?after=n takes a stream up again, after a page was reloaded.

A server with a workspace (workspace.py) answers for every project of its clone:
/api/workspace lists them, /api/project/<name> is one project's page, and every address
above it serves for the server's own lane serves another project's branch under
/p/<project>/<branch>/, as /p/hiv5/bin8/api/series/TS_01. POST /api/open takes a
project by its folder; POST /api/look and /api/tilts read a folder of raw data with
scripts/show_folder.py and scripts/show_tilts.py, which write nothing beside it.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import sys
import threading
import time
import traceback
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from tomobear.dashboard.chat import ChatError, ChatService
from tomobear.dashboard.data import ResultsProject
from tomobear.dashboard.mra import ClassificationRuns
from tomobear.dashboard.programs import Programs
from tomobear.dashboard.records import SERVICE, records_dir
from tomobear.dashboard.status import LaneStatus, Snapshot, script_runner
from tomobear.dashboard.workspace import Place, Workspace

STATIC = Path(__file__).with_name("static")
STATIC_FILES = {
    "shell.js": "text/javascript; charset=utf-8",
    "project.js": "text/javascript; charset=utf-8",
    "steps.js": "text/javascript; charset=utf-8",
    "newproject.js": "text/javascript; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "mra.js": "text/javascript; charset=utf-8",
    "ctf.js": "text/javascript; charset=utf-8",
    "chat.js": "text/javascript; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
}
VIEWER_FILES = {
    "molstar/molstar.js": "text/javascript; charset=utf-8",
    "molstar/molstar.css": "text/css; charset=utf-8",
}
"""The libraries a page may load from the assets folder (configs/viewer_assets.toml)."""

QUIET_PATHS = frozenset({"/healthz", "/api/status"})
"""Asked every few seconds by every open page: logged only when not answered 200."""

TOKEN_IN_QUERY = re.compile(r"token=[^&\s\"]*")
"""The sign-in link's token in a request line, masked before the line is logged:
the log is a file on the cluster (Munich, 15 December 2026: a Slurm job's log in
the clone's root), which others may read."""

READ_WAIT_SECONDS = 600.0
"""How long a request for the project waits for the server's first reading of it."""

MAX_BODY_BYTES = 256 * 1024
TILTS_SECONDS = 3600.0
"""How long reading raw tilts may take: about nine gigabytes a K3 series."""
PREVIEW_FILE = re.compile(r"^(?:tilts\.pdf|zero_\d+\.png)$")

STREAM_SECONDS = 3600.0
"""How long one answer streams before the page takes it up again (events?after=n)."""
HEARTBEAT_SECONDS = 15.0
"""A blank line this often while a turn is quiet, so a tunnel does not drop the stream."""


class ResultsServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], project: ResultsProject | None, token: str,
                 assets: Path | None = None,
                 classification: ClassificationRuns | None = None,
                 status: LaneStatus | None = None, chat: ChatService | None = None,
                 workspace: Workspace | None = None, programs: Programs | None = None) -> None:
        super().__init__(address, ResultsHandler)
        self.project = project
        self.token = token
        self.assets = assets
        self.classification = classification
        self.status = status
        self.chat = chat
        self.workspace = workspace
        self.programs = programs
        self.looks: dict[str, Snapshot] = {}
        """What a person asked to be read of a folder of raw data, by its arguments."""
        self.looks_guard = threading.Lock()
        self.read = threading.Event()
        """Set once the project has been read the first time (serve_results.warm_up);
        a server made without that step counts as read."""
        self.read.set()
        self.read_note = ""

    @property
    def viewer_available(self) -> bool:
        return self.assets is not None and all(
            (self.assets / name).is_file() for name in VIEWER_FILES
        )

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    @property
    def cookie_name(self) -> str:
        return f"tomobear_results_{self.port}"


class ResultsHandler(BaseHTTPRequestHandler):
    server: ResultsServer
    server_version = "tomobear-results"
    place: Place | None = None
    """The branch a /p/<project>/<branch>/ address names; else the server's own."""

    @property
    def _results(self) -> ResultsProject:
        found = self.place.results if self.place is not None else self.server.project
        if found is None:
            raise KeyError("this server was started without a lane: name a project, as "
                           "/p/<project>/<branch>/")
        return found

    @property
    def _runs(self) -> ClassificationRuns | None:
        return (self.place.classification if self.place is not None
                else self.server.classification)

    @property
    def _lane(self) -> LaneStatus | None:
        return self.place.status if self.place is not None else self.server.status

    @property
    def _workspace(self) -> Workspace:
        if self.server.workspace is None:
            raise KeyError("this server serves one project, not a workspace")
        return self.server.workspace

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """One line per answer, when it is sent: the clock, the client, the request, the
        status, and how long the answer took to make. A line is written only once the
        answer is ready, so a page waiting on a request shows nothing here until then.
        The polls every open page makes are left out while they succeed."""

        path = urlsplit(getattr(self, "path", "")).path
        if ((path in QUIET_PATHS or (path.startswith("/p/") and path.endswith("/api/status")))
                and getattr(self, "_status", None) == HTTPStatus.OK):
            return
        began = getattr(self, "_began", None)
        took = f" {time.monotonic() - began:.1f} s" if began is not None else ""
        said = TOKEN_IN_QUERY.sub("token=<hidden>", format % args)
        sys.stderr.write(f"{time.strftime('%H:%M:%S')} {self.address_string()} {said}{took}\n")

    def _cookie_token(self) -> str | None:
        header = self.headers.get("Cookie")
        if not header:
            return None
        cookie = SimpleCookie()
        try:
            cookie.load(header)
        except Exception:
            return None
        morsel = cookie.get(self.server.cookie_name)
        return morsel.value if morsel is not None else None

    def _matches(self, value: str | None) -> bool:
        return value is not None and hmac.compare_digest(value, self.server.token)

    def do_GET(self) -> None:  # noqa: N802
        self._began = time.monotonic()
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        if url.path == "/favicon.ico":  # asked by every browser, with or without the cookie
            self._bytes(HTTPStatus.NO_CONTENT, b"", "image/x-icon", cache="max-age=86400")
            return
        if url.path == "/healthz":
            self._json(HTTPStatus.OK, {
                "service": SERVICE,
                "state": "ready" if self.server.read.is_set() else "reading",
                "port": self.server.port,
            })
            return
        if "token" in query:
            if not self._matches(query["token"][0]):
                self._text(HTTPStatus.FORBIDDEN, "wrong token\n")
                return
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header("Location", url.path or "/")
            self.send_header(
                "Set-Cookie",
                f"{self.server.cookie_name}={self.server.token}; Path=/; HttpOnly; "
                "SameSite=Strict",
            )
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if not self._matches(self._cookie_token()):
            self._text(HTTPStatus.FORBIDDEN,
                       "open the link the server printed, with its token\n")
            return
        self._query = query
        try:
            self._route(url.path)
        except KeyError as exc:
            self._json(HTTPStatus.NOT_FOUND, {"error": str(exc.args[0] if exc.args else exc)})
        except Exception as exc:
            traceback.print_exc()
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})

    def _route(self, path: str) -> None:
        parts = [unquote(part) for part in path.split("/") if part]
        self.place = None
        if parts[:1] == ["p"] and len(parts) > 3:
            self.place = self._workspace.place(parts[1], parts[2])
            parts = parts[3:]
        if self.server.programs is not None and _needs_programs(parts):
            self.server.programs.wait()
        if parts and self._workspace_get(parts):
            return
        if not parts:
            self._file(STATIC / "index.html", "text/html; charset=utf-8")
        elif parts[0] == "static" and len(parts) == 2 and parts[1] in STATIC_FILES:
            self._file(STATIC / parts[1], STATIC_FILES[parts[1]])
        elif parts[0] == "vendor" and "/".join(parts[1:]) in VIEWER_FILES:
            name = "/".join(parts[1:])
            if not self.server.viewer_available or self.server.assets is None:
                raise KeyError("Mol* is not installed here: run scripts/fetch_viewer_assets.py")
            # Pinned by sha256, so a file at a path never changes.
            self._bytes(HTTPStatus.OK, (self.server.assets / name).read_bytes(),
                        VIEWER_FILES[name], cache="private, max-age=31536000, immutable")
        elif parts == ["api", "project"]:
            if self.place is None:
                self.server.read.wait(READ_WAIT_SECONDS)
            classification = self._runs
            self._json(HTTPStatus.OK, {
                **self._results.overview(),
                "viewer3d": self.server.viewer_available,
                "classification": classification.listing() if classification else None,
                "classification_revision": classification.revision() if classification else None,
            })
        elif parts == ["api", "status"]:
            self._json(HTTPStatus.OK, self._status())
        elif parts[0] == "api" and parts[1:2] in (["chat"], ["chats"]):
            self._chat_get(parts)
        elif parts[0] == "api" and len(parts) == 4 and parts[1] == "failure":
            if self._lane is None:
                raise KeyError("this server follows no lane")
            self._json(HTTPStatus.OK, self._lane.failure(parts[2], parts[3]))
        elif parts[0] == "api" and len(parts) == 3 and parts[1] == "mra-status":
            # Where a classification run stands (show_mra.py), asked while a page shows it.
            runs = self._runs
            if runs is None or self._lane is None or not runs.has_run(parts[2]):
                raise KeyError(f"no classification run {parts[2]}")
            self._json(HTTPStatus.OK, self._lane.mra(runs.folder / parts[2]))
        elif parts[0] == "api" and len(parts) == 3 and parts[1] == "ctf":
            self._json(HTTPStatus.OK, self._results.ctf(parts[2]))
        elif parts[0] == "api" and len(parts) == 3 and parts[1] == "series":
            self._json(HTTPStatus.OK, self._results.series(parts[2]))
        elif (parts[0] == "api" and len(parts) == 3 and parts[1] in {"mra", "fsc"}) \
                or parts[0] in {"mra", "fsc"}:
            self._classification(parts)
        elif parts[0] == "map" and len(parts) == 4:
            map_path = self._results.map_file(parts[1], parts[2], parts[3])
            self._bytes(HTTPStatus.OK, map_path.read_bytes(), "application/octet-stream",
                        cache="no-store")
        elif parts[0] == "img" and len(parts) == 4:
            body = self._results.picture(parts[1], parts[2], parts[3])
            # The key is in the path, so a picture at a path never changes.
            self._bytes(HTTPStatus.OK, body, "image/png",
                        cache="private, max-age=31536000, immutable")
        elif parts[0] == "page" and len(parts) == 4:
            body = self._results.page_picture(parts[1], parts[2], parts[3])
            self._bytes(HTTPStatus.OK, body, "image/png",
                        cache="private, max-age=31536000, immutable")
        else:
            raise KeyError(f"nothing at {path}")

    # ---- the workspace (workspace.py) ------------------------------------------------

    def _workspace_get(self, parts: list[str]) -> bool:
        """The addresses that name a project themselves; False for any other."""

        if parts == ["api", "workspace"]:
            self._json(HTTPStatus.OK, {
                **self._workspace.listing(), "viewer3d": self.server.viewer_available,
                "chat": self.server.chat is not None})
        elif parts[:2] == ["api", "project"] and len(parts) == 3:
            self._json(HTTPStatus.OK, self._workspace.document(parts[2]))
        elif parts[:2] == ["api", "journal"] and len(parts) == 3:
            self._json(HTTPStatus.OK, self._workspace.journal(parts[2]))
        elif parts[:2] == ["api", "numbers"] and len(parts) == 4:
            programs = self.server.programs
            self._json(HTTPStatus.OK, {**self._workspace.numbers(parts[2], parts[3]),
                                       "programs": programs is None or programs.ready})
        elif parts[:2] == ["api", "members"] and len(parts) == 5:
            self._json(HTTPStatus.OK, self._workspace.members(parts[2], parts[3], parts[4]))
        elif parts[0] == "pdf" and len(parts) > 2:
            path = self._workspace.pdf(parts[1], "/".join(parts[2:]))
            self._bytes(HTTPStatus.OK, path.read_bytes(), "application/pdf", cache="no-store")
        elif parts[0] == "preview" and len(parts) == 3:
            if not re.fullmatch(r"[0-9a-f]{16}", parts[1]) or not PREVIEW_FILE.match(parts[2]):
                raise KeyError("no such preview")
            path = self._previews() / parts[1] / parts[2]
            if not path.is_file():
                raise KeyError("no such preview")
            self._bytes(HTTPStatus.OK, path.read_bytes(),
                        "application/pdf" if parts[2].endswith(".pdf") else "image/png",
                        cache="no-store")
        else:
            return False
        return True

    def _previews(self) -> Path:
        return records_dir(self._workspace.root) / "previews"

    def _workspace_post(self, parts: list[str], body: dict[str, Any]) -> bool:
        """What a page sends beside the chat's questions; False for any other address."""

        if parts == ["api", "open"]:
            self._json(HTTPStatus.OK, {"name": self._workspace.open(str(body.get("path", "")))})
        elif parts in (["api", "look"], ["api", "tilts"]):
            self._json(HTTPStatus.OK, self._look(parts[1], body))
        else:
            return False
        return True

    def _look(self, what: str, body: dict[str, Any]) -> dict[str, Any]:
        """show_folder.py or show_tilts.py on a folder of raw data, in a thread: the page
        asks again until it is read. The same question again takes the answer it had,
        unless `again` is true."""

        text = str(body.get("folder", "")).strip()
        if not text:
            raise KeyError("give the folder of the data")
        root = self._workspace.root
        folder = Path(text).expanduser()
        folder = folder if folder.is_absolute() else root / folder
        if not folder.is_dir():
            raise KeyError(f"no folder {folder}")
        options = []
        for name in ("pattern", "mdocs"):
            value = str(body.get(name) or "").strip()
            if value:
                options.append(f"--{name}={value}")
        runner = self._workspace.runner
        if what == "look":
            arguments = [str(root / "scripts" / "show_folder.py"), str(folder), *options,
                         "--json"]
            key = ""
        else:
            key = hashlib.sha256(json.dumps([str(folder), *options]).encode()).hexdigest()[:16]
            arguments = [str(root / "scripts" / "show_tilts.py"), str(folder), *options,
                         "--json", str(self._previews() / key)]
            if body.get("all"):
                arguments.append("--all")
        if runner is None:
            runner = script_runner(root) if what == "look" else script_runner(root, TILTS_SECONDS)
        with self.server.looks_guard:
            known = self.server.looks.get("\0".join(arguments))
            if known is None or (body.get("again") and not known.running):
                known = Snapshot(arguments, runner, every=float("inf"))
                self.server.looks["\0".join(arguments)] = known
        return {**known.ask(), "preview": key, "folder": str(folder)}

    # ---- the chat (chat.py) ----------------------------------------------------------

    def _chats(self) -> ChatService:
        if self.server.chat is None:
            raise KeyError("this server was started without the chat (--no-chat)")
        return self.server.chat

    def _chat_get(self, parts: list[str]) -> None:
        """/api/chats, /api/chat/providers, /api/chat/<id>, /api/chat/<id>/events?after=n."""

        chats = self._chats()
        query = getattr(self, "_query", {})
        if parts == ["api", "chats"]:
            self._json(HTTPStatus.OK, {"chats": chats.store.listing()})
        elif parts == ["api", "chat", "providers"]:
            fresh = query.get("fresh", ["0"])[0] == "1"
            self._json(HTTPStatus.OK, {"providers": chats.providers(fresh=fresh)})
        elif len(parts) == 3:
            self._json(HTTPStatus.OK, chats.store.get(parts[2]).document())
        elif len(parts) == 4 and parts[3] == "events":
            try:
                after = max(0, int(query.get("after", ["0"])[0]))
            except ValueError:
                after = 0
            self._stream(chats.store.get(parts[2]), after)
        else:
            raise KeyError(f"nothing at /{'/'.join(parts)}")

    def do_POST(self) -> None:  # noqa: N802
        self._began = time.monotonic()
        url = urlsplit(self.path)
        if not self._matches(self._cookie_token()):
            self._text(HTTPStatus.FORBIDDEN, "open the link the server printed, with its token\n")
            return
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{self.headers.get('Host', '')}":
            self._text(HTTPStatus.FORBIDDEN, "a request from another page\n")
            return
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            self._text(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send JSON\n")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 <= length <= MAX_BODY_BYTES:
            self._text(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "too long\n")
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            body = None
        if not isinstance(body, dict):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "send a JSON object"})
            return
        parts = [unquote(part) for part in url.path.split("/") if part]
        try:
            if self._workspace_post(parts, body):
                return
            chats = self._chats()
            if parts == ["api", "chat"]:
                chat, first = chats.ask(body.get("chat") or None, str(body.get("provider", "")),
                                        str(body.get("text", "")), str(body.get("view", "")))
                self._stream(chat, first)
            elif len(parts) == 4 and parts[:2] == ["api", "chat"] and parts[3] == "stop":
                self._json(HTTPStatus.OK, chats.stop(parts[2]).summary())
            elif len(parts) == 4 and parts[:2] == ["api", "chat"] and parts[3] == "permission":
                # The person's Allow or Deny to a client's question, by its ID.
                question, allow = body.get("question"), body.get("allow")
                if not isinstance(question, str) or not isinstance(allow, bool):
                    self._json(HTTPStatus.BAD_REQUEST,
                               {"error": "send the question's ID and allow, true or false"})
                    return
                self._json(HTTPStatus.OK, chats.answer(parts[2], question, allow).summary())
            else:
                raise KeyError(f"nothing to send to {url.path}")
        except ChatError as exc:
            self._json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except KeyError as exc:
            self._json(HTTPStatus.NOT_FOUND, {"error": str(exc.args[0] if exc.args else exc)})
        except Exception as exc:
            traceback.print_exc()
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})

    def _stream(self, chat: Any, after: int) -> None:
        """A chat's events from number `after` on, one JSON object a line, as they come,
        until its turn ends. A page that goes away leaves the turn running."""

        self._status = HTTPStatus.OK
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("X-Chat-Id", chat.id)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        deadline = time.monotonic() + STREAM_SECONDS
        number = after
        while True:
            events, running = chat.after(number, HEARTBEAT_SECONDS)
            body = b"".join(json.dumps(_finite_only(event)).encode() + b"\n" for event in events)
            try:
                self.wfile.write(body or b"\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            number += len(events)
            if not running or time.monotonic() > deadline:
                return

    def _status(self) -> dict[str, Any]:
        """What a page polls: cheap fingerprints of what it shows, and the lane's last
        snapshot, which never waits for Slurm (status.LaneStatus)."""

        server = self.server
        classification = self._runs
        # No lane, no panel: a server started with --project follows nothing.
        lane = (self._lane.lane_document()
                if self._lane is not None and self._lane.lane is not None else None)
        return {
            "revision": self._results.revision(),
            "classification_revision": classification.revision() if classification else None,
            "read": server.read.is_set(),
            "lane": lane,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }

    def _classification(self, parts: list[str]) -> None:
        """/api/mra/<run>, /mra/<run>/<key>/<file>, /api/fsc/<name>, /fsc/<name>/<key>/<file>."""

        runs = self._runs
        if runs is None:
            raise KeyError("this server was started without a folder of classification runs")
        if parts[0] == "api" and len(parts) == 3:
            document = runs.run(parts[2]) if parts[1] == "mra" else runs.fsc(parts[2])
            self._json(HTTPStatus.OK, document)
        elif parts[0] == "mra" and len(parts) == 4:
            body = runs.run_file(parts[1], parts[2], parts[3])
            kind = "image/png" if parts[3].endswith(".png") else "application/octet-stream"
            self._bytes(HTTPStatus.OK, body, kind, cache="private, max-age=31536000, immutable")
        elif parts[0] == "fsc" and len(parts) == 4:
            self._bytes(HTTPStatus.OK, runs.fsc_file(parts[1], parts[2], parts[3]),
                        "application/octet-stream", cache="no-store")
        else:
            raise KeyError(f"nothing at /{'/'.join(parts)}")

    def _file(self, path: Path, content_type: str) -> None:
        self._bytes(HTTPStatus.OK, path.read_bytes(), content_type, cache="no-store")

    def _json(self, status: HTTPStatus, document: Any) -> None:
        # A browser's JSON has no NaN or Infinity: any that slipped through become null.
        body = json.dumps(_finite_only(document), allow_nan=False).encode()
        self._bytes(status, body, "application/json", cache="no-store")

    def _text(self, status: HTTPStatus, text: str) -> None:
        self._bytes(status, text.encode(), "text/plain; charset=utf-8", cache="no-store")

    def _bytes(self, status: HTTPStatus, body: bytes, content_type: str, *, cache: str) -> None:
        self._status = status
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)


def _needs_programs(parts: list[str]) -> bool:
    """Whether an address reads a series, a run or a table with the report's libraries."""

    return parts[:1] in (["img"], ["map"], ["page"], ["mra"], ["fsc"]) or (
        parts[:1] == ["api"] and parts[1:2] in (["series"], ["ctf"], ["mra"], ["fsc"],
                                                ["members"]) and len(parts) > 2)


def _finite_only(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite_only(one) for key, one in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_only(one) for one in value]
    return value


LOCAL_ONLY = frozenset({"127.0.0.1", "localhost", "::1"})


def tunnel_lines(host: str, port: int, node: str, login: str | None,
                 user: str | None = None) -> list[str]:
    """What to type on a laptop to reach a server on a cluster node, by how it listens.

    `login` is the login node as the laptop reaches it: a Host of the laptop's
    ~/.ssh/config, which may itself go through a gateway, or user@host. Listening
    on 127.0.0.1, only the node itself reaches the port, so the tunnel has to end
    on the node: through the login node with -J, which a site allows when it lets
    a user ssh to a node running their job. The node is named with the cluster's
    user name, since the laptop's own is seldom the same and no Host of its
    ~/.ssh/config names a compute node. Listening on every address, the login
    node can forward to the node's port directly.
    """

    login_name = login or "<login node>"
    if host in LOCAL_ONLY:
        target = f"{user}@{node}" if user else node
        return [f"ssh -N -L {port}:localhost:{port} -J {login_name} {target}"]
    return [f"ssh -N -L {port}:{node}:{port} {login_name}"]
