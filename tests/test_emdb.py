from __future__ import annotations

import gzip
import io
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest

from tomobear.emdb import emdb_map_url, fetch_emdb_map, normalize_emdb_id
from tomobear.empiar import DEFAULT_TIMEOUT_S, DownloadGaveUp


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("2638", "2638"),
        ("EMD-2638", "2638"),
        ("emd_2638", "2638"),
        ("emd2638", "2638"),
        ("  EMD-11538 ", "11538"),
    ],
)
def test_normalize_emdb_id_accepts_common_spellings(raw: str, expected: str) -> None:
    assert normalize_emdb_id(raw) == expected


@pytest.mark.parametrize("raw", ["", "abc", "EMD-", "12", "EMD-123456"])
def test_normalize_emdb_id_rejects_nonsense(raw: str) -> None:
    with pytest.raises(ValueError, match="unrecognized EMDB accession"):
        normalize_emdb_id(raw)


def test_emdb_map_url_matches_the_published_layout() -> None:
    assert emdb_map_url("EMD-2638") == (
        "https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-2638/map/emd_2638.map.gz"
    )


class _FakeResponse(io.BytesIO):
    def __init__(
        self, data: bytes, *, status: int = 200, headers: dict[str, str] | None = None
    ) -> None:
        super().__init__(data)
        self.status = status
        self.headers = headers if headers is not None else {}


class _Server:
    """Answers each request with the next of `answers`, an exception to raise or a
    _FakeResponse; records the URL, Range header and timeout of every request."""

    def __init__(self, *answers: object) -> None:
        self.answers = list(answers)
        self.urls: list[str] = []
        self.ranges: list[str | None] = []
        self.timeouts: list[float] = []

    def __call__(self, request: Request, timeout: float) -> object:
        self.urls.append(request.full_url)
        self.ranges.append(request.get_header("Range"))
        self.timeouts.append(timeout)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


def _whole(data: bytes) -> _FakeResponse:
    return _FakeResponse(data, headers={"Content-Length": str(len(data))})


def _refused() -> URLError:
    return URLError(ConnectionRefusedError(111, "Connection refused"))


PAYLOAD = b"MAP payload bytes " * 50


def test_fetch_emdb_map_downloads_and_decompresses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _Server(_whole(gzip.compress(PAYLOAD)))
    monkeypatch.setattr("tomobear.empiar.urlopen", server)

    result = fetch_emdb_map("EMD-2638", cache_dir=tmp_path / "cache")

    assert result == tmp_path / "cache" / "emd_2638.map"
    assert result.read_bytes() == PAYLOAD
    assert server.urls == [emdb_map_url("2638")]
    assert server.timeouts == [DEFAULT_TIMEOUT_S]
    # Neither the compressed archive nor a .part is kept after decompression.
    assert sorted(path.name for path in (tmp_path / "cache").iterdir()) == ["emd_2638.map"]


def test_fetch_emdb_map_reuses_the_cached_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cached = cache_dir / "emd_2638.map"
    cached.write_bytes(b"already here")
    server = _Server()
    monkeypatch.setattr("tomobear.empiar.urlopen", server)
    messages: list[str] = []

    result = fetch_emdb_map("2638", cache_dir=cache_dir, progress=messages.append)

    assert result.read_bytes() == b"already here"
    assert server.urls == []
    assert any("cached" in message for message in messages)


def test_fetch_emdb_map_overwrite_refetches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "emd_2638.map").write_bytes(b"stale")
    # A compressed copy left by an earlier run is not taken for the new one.
    (cache_dir / "emd_2638.map.gz").write_bytes(gzip.compress(b"stale too"))
    monkeypatch.setattr("tomobear.empiar.urlopen", _Server(_whole(gzip.compress(b"fresh"))))

    result = fetch_emdb_map("2638", cache_dir=cache_dir, overwrite=True)

    assert result.read_bytes() == b"fresh"


def test_a_refused_connection_is_waited_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # max, 28 December 2026: EMD-54612 failed at once on "Connection refused".
    server = _Server(_refused(), _refused(), _whole(gzip.compress(PAYLOAD)))
    monkeypatch.setattr("tomobear.empiar.urlopen", server)
    waits: list[float] = []
    messages: list[str] = []

    result = fetch_emdb_map(
        "EMD-54612", cache_dir=tmp_path, progress=messages.append, sleep=waits.append
    )

    assert result.read_bytes() == PAYLOAD
    assert waits == [30.0, 60.0]
    assert len(server.urls) == 3
    assert any("retry 1 of 5 in 30 s" in message for message in messages)


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_transfer_cut_short_resumes_where_it_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overwrite: bool
) -> None:
    # `overwrite` asks for a fresh copy, not for throwing away the run's own.
    archive = gzip.compress(PAYLOAD)
    cut = len(archive) // 2
    server = _Server(
        _FakeResponse(archive[:cut], headers={"Content-Length": str(len(archive))}),
        _FakeResponse(
            archive[cut:],
            status=206,
            headers={"Content-Range": f"bytes {cut}-{len(archive) - 1}/{len(archive)}"},
        ),
    )
    monkeypatch.setattr("tomobear.empiar.urlopen", server)
    waits: list[float] = []

    result = fetch_emdb_map("2638", cache_dir=tmp_path, overwrite=overwrite, sleep=waits.append)

    assert result.read_bytes() == PAYLOAD
    assert server.ranges == [None, f"bytes={cut}-"]
    assert waits == [30.0]


def test_an_archive_that_does_not_decompress_is_fetched_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = gzip.compress(PAYLOAD)
    # No size announced, so the cut-short archive passes as complete until
    # gzip reaches its end.
    server = _Server(_FakeResponse(archive[: len(archive) // 2]), _whole(archive))
    monkeypatch.setattr("tomobear.empiar.urlopen", server)
    waits: list[float] = []

    result = fetch_emdb_map("2638", cache_dir=tmp_path, sleep=waits.append)

    assert result.read_bytes() == PAYLOAD
    assert server.ranges == [None, None]
    assert waits == [30.0]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["emd_2638.map"]


def test_a_server_that_keeps_refusing_is_given_up_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tomobear.empiar.urlopen", _Server(_refused(), _refused()))
    waits: list[float] = []

    with pytest.raises(DownloadGaveUp, match="Connection refused"):
        fetch_emdb_map("2638", cache_dir=tmp_path, retries=1, sleep=waits.append)

    assert waits == [30.0]
    assert not (tmp_path / "emd_2638.map").exists()


def test_a_missing_entry_is_not_waited_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = HTTPError(emdb_map_url("2638"), 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]
    monkeypatch.setattr("tomobear.empiar.urlopen", _Server(missing))
    waits: list[float] = []

    with pytest.raises(HTTPError):
        fetch_emdb_map("2638", cache_dir=tmp_path, sleep=waits.append)

    assert waits == []
