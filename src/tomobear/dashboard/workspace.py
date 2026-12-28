"""Every project of a clone, and one project as its branches: the design of December 2026.

A server serves a workspace: the projects of its clone's outputs/ (folders holding a
registry or manifests), and any other folder opened by its path. A project's branches
are the lane configs that name it as their [run] project, in configs/lanes/ and in the
project's own configs/, one branch per [lane] variant, and any label its registry
carries without a config. `Workspace.document` is what the project page draws:

- nodes: the pipeline's steps in groups (Motion, Alignment, ...), one node for each
  label a group ran under, so the steps the lanes share are one trunk, and a lane that
  aligns or picks on its own forks where its label starts;
- each step's state for each series, from scripts/show_project.py's own summary;
- the MRA runs under the particles they took, with the series in them, by the run's own
  plan;
- the QC messages, by step.

Only small files are read for it, by the standard library: the registry as JSON, the
QC records, configs, the journal and each run's plan. What needs the report's readers
(residuals, scores, defocus) is numbers.py's, read in a thread after the page is up.

Nothing here writes to a project. A project whose results_cache this user cannot write,
such as a colleague's, keeps its pictures in outputs/.dashboard/cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tomobear.dashboard.data import ResultsProject
from tomobear.dashboard.mra import PLAN, ClassificationRuns
from tomobear.dashboard.numbers import Numbers
from tomobear.dashboard.programs import Programs
from tomobear.dashboard.records import records_dir
from tomobear.dashboard.status import LaneStatus, Runner

GROUPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("motion", "Motion", ("prepare-tilt-series", "import-tilt-stack")),
    ("alignment", "Alignment", ("align-tilt-series", "qc-coarse-alignment",
                                "generate-fiducial-seed", "track-fiducials",
                                "fine-align-tilt-series")),
    ("ctf", "CTF fit", ("build-ctf-stack", "estimate-ctf")),
    ("tomogram", "Tomogram", ("import-tomogram", "build-final-aligned-stack", "correct-ctf",
                              "reconstruct-tomogram")),
    ("membranes", "Membranes", ("segment-tomogram",)),
    ("template", "Template", ("prepare-template",)),
    ("picking", "Picking", ("import-picks", "pick-particles", "filter-picks",
                            "visualize-picks")),
    ("particles", "Particles", ("import-particles", "extract-particles")),
)
"""The graph's nodes, top to bottom, and the steps each holds."""

GROUP_OF = {step: name for name, _, steps in GROUPS for step in steps}
TITLES = {name: title for name, title, _ in GROUPS}
ORDER = [name for name, _, _ in GROUPS]

SECTIONS: dict[str, tuple[str, ...]] = {
    "motion": ("motion",),
    "alignment": ("align", "qc_coarse", "fiducials", "fine_align", "binning"),
    "ctf": ("ctf", "binning"),
    "tomogram": ("reconstruct", "ctf_correction", "binning"),
    "membranes": ("segment",),
    "template": ("template",),
    "picking": ("pick", "membrane_filter"),
    "particles": ("extract",),
}
"""The lane's sections a step group reads, shown on its page as the config has them."""

BAD = ("crashed", "fail", "warning")
NO_LABEL = "-"
"""A branch without a label, in an address."""
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def script(root: Path, name: str) -> Any:
    """One of the clone's scripts as a module (show_project, run_series): the page says
    what the terminal says, by the same code."""

    folder = str(root / "scripts")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return __import__(name)


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _stamp(paths: Iterable[Path]) -> str:
    parts = []
    for path in paths:
        try:
            stat = path.stat()
        except OSError:
            continue
        parts.append(f"{path}:{stat.st_mtime_ns}:{stat.st_size}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def journal_rows(project: Path) -> list[dict[str, Any]]:
    """submit_lanes' journal of a project; a line cut short is left out."""

    try:
        lines = (project / "journal.jsonl").read_text().splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


@dataclass
class Branch:
    """One label of a project, and the lane config that carries it."""

    label: str | None
    lane: Path | None = None
    config: dict[str, Any] = field(default_factory=dict)
    others: list[Path] = field(default_factory=list)
    """Configs of the same project and label that are not `lane`: a copy with an MRA."""

    @property
    def id(self) -> str:
        return self.label or NO_LABEL


@dataclass
class Place:
    """What one branch's pages are served from."""

    results: ResultsProject
    classification: ClassificationRuns
    status: LaneStatus
    branch: str
    project: str


class Workspace:
    def __init__(self, root: Path, *, runner: Runner | None = None,
                 outputs: Path | None = None, programs: Programs | None = None) -> None:
        self.root = root
        self.outputs = outputs or root / "outputs"
        self.runner = runner
        self.programs = programs
        self.home: tuple[str, str] | None = None
        """The project and branch the server was started for, if any."""
        self._opened: dict[str, Path] = {}
        self._places: dict[tuple[str, str], Place] = {}
        self._pinned_lane: Path | None = None
        self._configs: dict[Path, tuple[int, dict[str, Any] | None, str | None]] = {}
        self._documents: dict[str, tuple[str, dict[str, Any]]] = {}
        self._numbers: dict[tuple[str, str], Numbers] = {}
        self._guard = threading.RLock()
        self._reading: dict[str, threading.Lock] = {}

    # ---- projects ------------------------------------------------------------------------

    def adopt(self, folder: Path, label: str | None, results: ResultsProject,
              classification: ClassificationRuns, status: LaneStatus) -> None:
        """The project and branch the server was started for, on the readers it made."""

        name = self._name_for(folder)
        self._opened[name] = folder
        self._pinned_lane = status.lane.resolve() if status.lane is not None else None
        branch = label or NO_LABEL
        self._places[(name, branch)] = Place(results, classification, status, branch, name)
        self.home = (name, branch)

    def _name_for(self, folder: Path) -> str:
        """The folder's own name; with a number behind it where another folder has it."""

        target = folder.resolve()
        name = re.sub(r"[^A-Za-z0-9._-]", "_", folder.name) or "project"
        number = 1
        candidate = name
        while (known := self.projects().get(candidate)) is not None \
                and known.resolve() != target:
            number += 1
            candidate = f"{name}.{number}"
        return candidate

    def projects(self) -> dict[str, Path]:
        """Name to folder: the clone's outputs/ and what was opened by path."""

        found: dict[str, Path] = {}
        if self.outputs.is_dir():
            for path in sorted(self.outputs.iterdir()):
                if NAME.match(path.name) and is_project(path):
                    found[path.name] = path
        found.update(self._opened)
        return found

    def folder(self, name: str) -> Path:
        found = self.projects().get(name)
        if found is None:
            raise KeyError(f"no project {name} in {self.outputs}")
        return found

    def open(self, text: str) -> str:
        """A project by its path: its name in the addresses from now on, while this
        server runs. Refused where its registry names files this clone does not have."""

        path = Path(os.path.expandvars(text.strip())).expanduser()
        path = path if path.is_absolute() else self.root / path
        if not path.is_dir():
            raise KeyError(f"no folder {path}")
        if not is_project(path):
            raise KeyError(f"{path} is not a project: it holds neither artifacts.json nor "
                           "manifests/")
        missing = self._missing_file(path)
        if missing is not None:
            raise KeyError(f"{path}'s registry names {missing}, which is not there from this "
                           f"clone ({self.root}). Its paths are relative to the clone that made "
                           "it: link the project into this clone's outputs/ under the name it "
                           "has there, or start the page from that clone.")
        name = self._name_for(path)
        self._opened[name] = path
        return name

    def _missing_file(self, path: Path) -> str | None:
        payload = _json(path / "artifacts.json")
        artifacts = payload.get("artifacts") if isinstance(payload, dict) else None
        for artifact in (artifacts or [])[-5:]:
            named = Path(str(artifact.get("path") or ""))
            if (self.root / named).exists():
                return None
        return str(artifacts[-1].get("path")) if artifacts else None

    def listing(self) -> dict[str, Any]:
        """The project menu: each project's counts, without reading a registry."""

        by_project = self._configs_by_project()
        rows = []
        for name, folder in self.projects().items():
            lanes = self._lanes(folder, by_project)
            rows.append({
                "name": name,
                "path": str(folder),
                "series": len(_series_of(folder)),
                "branches": sorted({one["label"] or NO_LABEL for one in lanes}),
                "runs": len(_run_folders(folder)),
                "opened": name in self._opened,
            })
        return {"root": str(self.root), "outputs": str(self.outputs), "projects": rows,
                "home": list(self.home) if self.home else None}

    # ---- lanes and branches --------------------------------------------------------------

    def _config(self, path: Path) -> tuple[dict[str, Any] | None, str | None]:
        """A lane config, read again when it changed; None and why where it does not read."""

        try:
            stamp = path.stat().st_mtime_ns
        except OSError as exc:
            return None, str(exc)
        known = self._configs.get(path)
        if known is None or known[0] != stamp:
            try:
                known = (stamp, tomllib.loads(path.read_text()), None)
            except (OSError, ValueError) as exc:
                known = (stamp, None, f"{path.name}: {exc}")
            self._configs[path] = known
        return known[1], known[2]

    def _configs_by_project(self) -> dict[Path, list[Path]]:
        found: dict[Path, list[Path]] = {}
        for path in sorted((self.root / "configs" / "lanes").glob("**/*.toml")):
            config, _ = self._config(path)
            project = _section(config, "run").get("project")
            if isinstance(project, str) and project:
                found.setdefault((self.root / project).resolve(), []).append(path)
        return found

    def _lanes(self, folder: Path, by_project: dict[Path, list[Path]] | None = None
               ) -> list[dict[str, Any]]:
        """The configs of a project: the clone's lanes, then the project's own copies."""

        by_project = by_project if by_project is not None else self._configs_by_project()
        target = folder.resolve()
        paths = list(by_project.get(target, []))
        for path in sorted((folder / "configs").glob("*.toml")):
            config, _ = self._config(path)
            named = _section(config, "run").get("project")
            if isinstance(named, str) and (self.root / named).resolve() == target:
                paths.append(path)
        if self._pinned_lane is not None:
            paths.sort(key=lambda path: path.resolve() != self._pinned_lane)
        rows = []
        for path in paths:
            config, _ = self._config(path)
            label = _section(config, "lane").get("variant")
            rows.append({"path": path, "config": config,
                         "label": label if isinstance(label, str) and label else None})
        return rows

    def branches(self, name: str) -> list[Branch]:
        """One branch a label, the first config that carries it being its lane, then the
        registry's labels no config carries."""

        folder = self.folder(name)
        found: dict[str | None, Branch] = {}
        for row in self._lanes(folder):
            known = found.get(row["label"])
            if known is None:
                found[row["label"]] = Branch(row["label"], row["path"], row["config"])
            else:
                known.others.append(row["path"])
        aligned = {_section(one.config, "lane").get("alignment_variant")
                   for one in found.values()}
        for label in _registry_labels(folder):
            base = label.removesuffix("-membrane")
            if label not in found and base not in found and label not in aligned:
                found[label] = Branch(label)
        if self.home is not None and self.home[0] == name \
                and self.home[1] not in {one.id for one in found.values()}:
            place = self._places[self.home]
            found[place.results.variant] = Branch(place.results.variant, place.status.lane)
        if not found:
            found[None] = Branch(None)
        # A lane that works in another's tomograms comes after it, as it ran.
        return sorted(found.values(), key=lambda one: bool(
            _section(one.config, "lane").get("tomogram_variant")))

    def branch(self, name: str, branch: str) -> Branch:
        for one in self.branches(name):
            if one.id == branch:
                return one
        raise KeyError(f"no branch {branch} in {name}")

    # ---- a branch's readers --------------------------------------------------------------

    def cache_for(self, folder: Path) -> Path:
        cache = folder / "results_cache"
        if os.access(cache if cache.is_dir() else folder, os.W_OK):
            return cache
        key = hashlib.sha256(str(folder.resolve()).encode()).hexdigest()[:10]
        return records_dir(self.root) / "cache" / f"{folder.name}-{key}"

    def place(self, name: str, branch: str) -> Place:
        with self._guard:
            known = self._places.get((name, branch))
            if known is not None:
                return known
        found = self.branch(name, branch)
        folder = self.folder(name)
        cache = self.cache_for(folder)
        with self._guard:
            shared = next((one.classification for key, one in self._places.items()
                           if key[0] == name), None)
            place = Place(
                ResultsProject(folder, cache_dir=cache, variant=found.label),
                shared or ClassificationRuns(folder / "mra", cache_dir=cache),
                LaneStatus(self.root, found.lane, runner=self.runner), branch, name)
            return self._places.setdefault((name, branch), place)

    def numbers(self, name: str, branch: str) -> dict[str, Any]:
        """Each series' numbers that are ready, the others being read (numbers.py)."""

        place = self.place(name, branch)
        with self._guard:
            reader = self._numbers.setdefault((name, branch), Numbers(place.results, self.programs))
        return reader.ask()

    # ---- the project page ----------------------------------------------------------------

    def _revision(self, name: str) -> str:
        folder = self.folder(name)
        paths = [folder / "artifacts.json", folder / "step_timings.jsonl",
                 folder / "journal.jsonl", folder / "mra",
                 *sorted((folder / "manifests").glob("*.json")),
                 *(row["path"] for row in self._lanes(folder))]
        for run in _run_folders(folder):
            paths += [run / PLAN, *sorted(run.glob("*/run.json"))]
        paths += sorted((folder / "mra").glob("*_fsc.json"))
        return _stamp(paths)

    def document(self, name: str) -> dict[str, Any]:
        with self._guard:
            lock = self._reading.setdefault(name, threading.Lock())
        with lock:  # one reading of a project at a time: the next page takes its answer
            revision = self._revision(name)
            known = self._documents.get(name)
            if known is not None and known[0] == revision:
                return known[1]
            document = self._read(name, revision)
            self._documents[name] = (revision, document)
            return document

    def _read(self, name: str, revision: str) -> dict[str, Any]:
        folder = self.folder(name)
        series = _series_of(folder)
        branches = self.branches(name)
        problems: list[str] = []
        chains: dict[str, dict[str, Any]] = {}
        for branch in branches:
            if branch.lane is None:
                continue
            try:
                chains[branch.id] = self._chain(branch, folder, series, problems)
            except (Exception, SystemExit) as exc:  # noqa: BLE001 - one lane, not the page
                problems.append(f"{self._shown(branch.lane)} cannot be followed: {exc}")
        nodes, edges = graph(chains)
        runs = self._runs(folder, branches)
        journal = journal_rows(folder)
        return {
            "project": name,
            "path": str(folder.resolve()),
            "shown": self._shown(folder),
            "revision": revision,
            "series": series,
            "problems": problems,
            "branches": [self._describe(one, chains.get(one.id)) for one in branches],
            "nodes": nodes,
            "edges": edges,
            "runs": runs,
            "fsc": sorted(path.name.removesuffix("_fsc.json")
                          for path in (folder / "mra").glob("*_fsc.json")),
            "pdfs": [str(one) for one in _pdfs(folder)],
            "journal": len(journal),
        }

    def _shown_config(self, text: str | None) -> str | None:
        return self._shown(Path(text)) if text else None

    def _shown(self, path: Path) -> str:
        for base in (self.root, self.root.resolve()):
            try:
                return str(path.absolute().relative_to(base))
            except ValueError:
                continue
        return str(path)

    def _chain(self, branch: Branch, folder: Path, series: list[str],
               problems: list[str]) -> dict[str, Any]:
        """The lane's steps in order, each with its label, and each series' state on them.

        A config with a key only another version of the code reads still ran its steps
        there: it is followed without that key, and the key is said."""

        assert branch.lane is not None
        show_project, run_series = script(self.root, "show_project"), script(self.root,
                                                                            "run_series")
        _, config = run_series.read_config(branch.lane)
        unread = run_series.unknown_keys(config)
        if unread:
            problems.append(f"{self._shown(branch.lane)} is followed without what this clone's "
                            f"code does not read: {'; '.join(unread)}")
            config = known_only(config, run_series.LANE_KEYS)
        summary = show_project.summarize(config, self.root, slurm=False)
        first = series[0] if series else "TS_X"
        labels = show_project.step_labels(run_series.build_steps(config, folder, first))
        rows = {row["id"]: row for row in summary["series"]}
        lane = config.get("lane") or {}
        return {
            "steps": summary["steps"],
            "labels": labels,
            "rows": rows,
            "tomograms_of": lane.get("tomogram_variant"),
            "masked": bool((config.get("pick") or {}).get("use_segmentation_mask",
                                                          "segment" in config)),
            "planned": [one for one in rows if one not in series],
        }

    def _describe(self, branch: Branch, chain: dict[str, Any] | None) -> dict[str, Any]:
        config = branch.config or {}
        lane = _section(config, "lane")
        settings = {}
        for group, sections in SECTIONS.items():
            shown = [[name, config[name]] for name in sections
                     if isinstance(config.get(name), dict)]
            if shown:
                settings[group] = shown
        return {
            "id": branch.id,
            "label": branch.label,
            "lane": self._shown(branch.lane) if branch.lane else None,
            "name": lane.get("name"),
            "input": lane.get("input"),
            "others": [self._shown(one) for one in branch.others],
            "tomograms_of": lane.get("tomogram_variant"),
            "steps": chain["steps"] if chain else [],
            "nodes": chain["nodes"] if chain else [],
            "settings": settings,
            "about": about(config),
            "followed": chain is not None,
        }

    # ---- MRA runs ------------------------------------------------------------------------

    def _runs(self, folder: Path, branches: list[Branch]) -> list[dict[str, Any]]:
        labels = {one.label for one in branches}
        by_job = journal_runs(journal_rows(folder), self._variant_of)
        rows = []
        for run in _run_folders(folder):
            row = run_summary(run)
            submitted = by_job.get(run.name)
            if row["label"] is None and submitted is not None:
                row["label"] = submitted["variant"]
            row["reason"] = submitted["reason"] if submitted else None
            row["config"] = self._shown_config(submitted["config"]) if submitted else None
            row["branch"] = (row["label"] or NO_LABEL) if row["label"] in labels else None
            row["report"] = (folder / "mra" / f"{run.name}_classification_report.pdf").is_file()
            rows.append(row)
        return rows

    def _variant_of(self, config: str) -> str | None:
        read, _ = self._config(self.root / config)
        label = _section(read, "lane").get("variant")
        return label if isinstance(label, str) else None

    def members(self, name: str, branch: str, run: str) -> dict[str, Any]:
        """Which particles a run took, by series, from its own setup table; the series it
        left out with what the branch extracted there; why, from the journal."""

        folder = self.folder(name)
        runs = {one["name"]: one for one in self.document(name)["runs"]}
        if run not in runs:
            raise KeyError(f"no classification run {run} in {folder / 'mra'}")
        entry = runs[run]
        pool = _pool(folder, entry["label"])
        counts: dict[str, int] | None = None
        problem = None
        table = folder / "mra" / run / "setup" / "particles.parquet"
        if table.is_file():
            try:
                counts = _count_series(table)
            except Exception as exc:  # noqa: BLE001 - the page says so and shows the rest
                problem = f"{type(exc).__name__}: {exc}"
        taken = set(counts) if counts else set(entry["series"] or [])
        rows = [{"series": one, "taken": one in taken,
                 "particles": counts.get(one) if counts else None, "pool": pool.get(one)}
                for one in dict.fromkeys([*self.document(name)["series"], *sorted(taken)])]
        journal = [row for row in journal_rows(folder)
                   if row.get("event") == "submit" and _run_name(row) == run]
        last = journal[-1] if journal else {}
        plan = _json(folder / "mra" / run / PLAN) or {}
        return {
            "run": entry, "rows": rows, "problem": problem,
            "reason": last.get("reason"), "submitted": last.get("at"), "by": last.get("user"),
            "config": self._shown_config(last.get("config")),
            "config_diff": last.get("config_diff"),
            "references": plan.get("reference_notes") or [],
            "setup": (plan.get("setup") or {}).get("derived") or {},
            "searches": [{"iteration": one.get("iteration"), **(one.get("search") or {})}
                         for one in plan.get("iterations") or []],
        }

    # ---- the journal and the PDFs --------------------------------------------------------

    def journal(self, name: str) -> dict[str, Any]:
        """The project's dry runs and submissions, the newest first."""

        rows = []
        jobs: dict[str, dict[str, Any]] = {}
        entries = journal_rows(self.folder(name))
        for row in entries:
            if row.get("event") in ("submitted", "submit-failed") and row.get("id"):
                jobs[str(row["id"])] = row
        for row in reversed(entries):
            if row.get("event") not in ("dry-run", "submit"):
                continue
            plan = row.get("plan") if isinstance(row.get("plan"), dict) else {}
            closed = jobs.get(str(row.get("id")), {})
            rows.append({
                "event": row["event"], "at": row.get("at"), "user": row.get("user"),
                "assistant": bool(row.get("assistant")), "config": row.get("config"),
                "reason": row.get("reason"), "problems": row.get("problems") or [],
                "series": plan.get("series") or [], "jobs": closed.get("jobs") or {},
                "outcome": closed.get("event"),
                "stages": [{"name": one.get("name"), "steps": one.get("steps"),
                            "from": one.get("from"), "until": one.get("until"),
                            "time": one.get("time"), "sbatch": one.get("sbatch")}
                           for one in plan.get("stages") or [] if isinstance(one, dict)],
            })
        return {"project": name, "rows": rows}

    def pdf(self, name: str, file: str) -> Path:
        """A PDF of the project by the name its document lists it under, and no other."""

        folder = self.folder(name)
        for one in _pdfs(folder):
            if str(one) == file:
                return folder / one
        raise KeyError(f"no PDF {file} in {name}")

    # ---- what the page shows, for the assistant ------------------------------------------

    def locate(self, view: str) -> tuple[str, str, str]:
        """An address as (project, branch, the rest); a project or branch that does not
        exist is refused, so no address is repeated to the assistant unread."""

        name, _, rest = view.partition("/")
        branch, _, rest = rest.partition("/")
        folder = self.folder(name)
        found = self.branches(name)
        if branch not in {one.id for one in found}:
            return name, found[0].id if folder else NO_LABEL, ""
        return name, branch, rest


def page_note(workspace: Workspace, view: str) -> tuple[str, str]:
    """chat.view_note for an address of the workspace's pages."""

    from tomobear.dashboard.chat import view_note

    root = workspace.root
    try:
        name, branch, rest = workspace.locate(view)
    except KeyError:
        return "no project", (
            f"[Added by the results page, not typed by the person: they are on its start or "
            f"new-project page, in the clone {root}; no project is open. They read you in the "
            "page's chat panel, not in a terminal. What needs their permission, do as you "
            "would in a terminal: the page asks them, with Allow and Deny.]")
    found = workspace.branch(name, branch)
    folder = workspace.folder(name)
    kind, _, target = rest.partition("/")
    section = None
    if kind == "series":
        target, _, section = target.partition("/")
    place = workspace.place(name, branch)
    return view_note(f"{kind}/{target}" if target else kind, root=root, lane=found.lane,
                     project=folder, series=place.results.series_names(),
                     runs=place.classification.run_names(),
                     fsc=place.classification.fsc_names(), runs_folder=folder / "mra",
                     steps=GROUP_OF, branch=found.label, section=section or None)


def known_only(config: dict[str, Any], known: dict[str, Any]) -> dict[str, Any]:
    return {section: {key: value for key, value in values.items() if key in known[section]}
            for section, values in config.items()
            if isinstance(values, dict) and section in known}


def is_project(path: Path) -> bool:
    return (path / "artifacts.json").is_file() or (path / "manifests").is_dir()


def _section(config: dict[str, Any] | None, name: str) -> dict[str, Any]:
    found = (config or {}).get(name)
    return found if isinstance(found, dict) else {}


def _series_of(folder: Path) -> list[str]:
    return sorted(path.stem for path in (folder / "manifests").glob("*.json"))


def _run_folders(folder: Path) -> list[Path]:
    mra = folder / "mra"
    if not mra.is_dir():
        return []
    return sorted(path for path in mra.iterdir() if path.is_dir() and (path / PLAN).is_file())


def _registry_labels(folder: Path) -> list[str]:
    """The labels the registry's tomograms and picks carry."""

    payload = _json(folder / "artifacts.json")
    artifacts = payload.get("artifacts") if isinstance(payload, dict) else None
    return sorted({str(one["variant"]) for one in artifacts or []
                   if one.get("kind") in ("tomogram", "picks") and one.get("variant")})


def _pool(folder: Path, label: str | None) -> dict[str, int]:
    """How many particles the branch extracted, by series, from its registry."""

    payload = _json(folder / "artifacts.json")
    found: dict[str, int] = {}
    for one in (payload or {}).get("artifacts") or []:
        count = (one.get("parameters") or {}).get("particle_count")
        if one.get("kind") == "particle_stack" and one.get("variant") == label \
                and isinstance(count, int):
            for series in one.get("tilt_series_ids") or []:
                found[series] = count
    return found


def _count_series(table: Path) -> dict[str, int]:
    import pyarrow.compute as pc  # type: ignore[import-untyped]
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    names = pq.read_schema(table).names
    column = next((one for one in ("series", "tilt_series_id", "tilt_series") if one in names),
                  None)
    if column is None:
        raise ValueError(f"{table.name} has no column naming the series: {', '.join(names)}")
    counted = pc.value_counts(pq.read_table(table, columns=[column])[column]).to_pylist()
    return {str(one["values"]): int(one["counts"]) for one in counted}


def _pdfs(folder: Path) -> list[Path]:
    found = [*folder.glob("*.pdf"), *(folder / "reports").glob("*.pdf"),
             *(folder / "mra").glob("*.pdf")]
    return sorted(path.relative_to(folder) for path in found if path.is_file())


def _run_name(row: dict[str, Any]) -> str | None:
    plan = row.get("plan")
    mra = plan.get("mra") if isinstance(plan, dict) else None
    named = mra.get("run") if isinstance(mra, dict) else None
    return Path(str(named)).name if named else None


def journal_runs(rows: list[dict[str, Any]], variant_of: Any) -> dict[str, dict[str, Any]]:
    """The last submission of each MRA run: its config, that lane's label, its reason."""

    found = {}
    for row in rows:
        run = _run_name(row) if row.get("event") == "submit" else None
        if run is not None:
            config = str(row.get("config") or "")
            found[run] = {"config": config, "variant": variant_of(config) if config else None,
                          "reason": row.get("reason")}
    return found


def run_summary(run: Path) -> dict[str, Any]:
    """A run by its plan and its iterations' records, no table and no map read."""

    plan = _json(run / PLAN)
    plan = plan if isinstance(plan, dict) else {}
    particles = plan.get("particles")
    particles = particles if isinstance(particles, dict) else {}
    selection = particles.get("selection")
    selection = selection if isinstance(selection, dict) else {}
    finished = 0
    for record in run.glob("ite_*/run.json"):
        finished += (_json(record) or {}).get("status") == "succeeded"
    series = particles.get("series")
    parent = selection.get("run")
    return {
        "name": run.name,
        "label": particles.get("label") if isinstance(particles.get("label"), str) else None,
        "series": [str(one) for one in series] if isinstance(series, list) else None,
        "planned": len(plan.get("iterations") or []),
        "finished": finished,
        "parent": Path(str(parent)).name if parent else None,
        "selection": selection.get("name"),
        "particles": ((plan.get("setup") or {}).get("derived") or {}).get("particles"),
    }


def about(config: dict[str, Any]) -> dict[str, str]:
    """What sets a branch's node apart, in a few words, by group, from its config."""

    said: dict[str, str] = {}
    binning = _section(config, "binning").get("tomogram")
    if binning is not None:
        said["tomogram"] = f"bin{binning}"
    fiducials, fine = _section(config, "fiducials"), _section(config, "fine_align")
    if fine.get("backend") == "aretomo":
        said["alignment"] = "AreTomo"
    elif fiducials.get("seed_backend"):
        said["alignment"] = ("patches (IMOD)" if "patch" in str(fiducials["seed_backend"])
                             else "gold beads (IMOD)")
    template, pick = _section(config, "template"), _section(config, "pick")
    named = template.get("emdb_id") or template.get("source_map")
    if named:
        said["template"] = Path(str(named)).name
    if pick:
        # pick-particles searches inside the membranes a lane segments, unless told not to.
        masked = pick.get("use_segmentation_mask", "segment" in config)
        said["picking"] = "inside the membrane mask" if masked else "the whole tomogram"
    box = _section(config, "extract").get("box_size_px")
    if box is not None:
        said["particles"] = f"box {box} px"
    return said


def _cell(entry: dict[str, Any] | None) -> dict[str, Any]:
    """show_project's state of one step of one series, as small as it can be sent."""

    if not entry:
        return {"s": "none"}
    cell: dict[str, Any] = {"s": entry["state"]}
    if entry.get("finished_at"):
        cell["t"] = entry["finished_at"]
    if entry.get("seconds") is not None:
        cell["sec"] = round(float(entry["seconds"]), 1)
    if entry.get("exit_code"):
        cell["exit"] = entry["exit_code"]
    if entry.get("qc"):
        cell["qc"] = [{"type": one["qc_type"], "status": one["status"],
                       "warnings": one["warnings"], "path": one["path"]} for one in entry["qc"]]
    return cell


def graph(chains: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]],
                                                       list[dict[str, Any]]]:
    """The lanes' chains laid on one another. A node is a group of steps under one label;
    lanes that ran it under the same label, or none, share it. Adds each chain's own
    nodes to it, in order (`nodes`)."""

    nodes: dict[str, dict[str, Any]] = {}
    parents: dict[str, str] = {}
    for branch, chain in chains.items():
        chain["nodes"] = []
        for step in chain["steps"]:
            group = GROUP_OF.get(step)
            if group is None:
                continue
            here = [chain["labels"][one] for one in chain["steps"]
                    if GROUP_OF.get(one) == group and one in chain["labels"]]
            label = here[0] if here else None
            key = f"{group}|{label or ''}"
            node = nodes.setdefault(key, {"id": key, "group": group, "title": TITLES[group],
                                          "label": label, "branches": [], "rows": []})
            if branch not in node["branches"]:
                node["branches"].append(branch)
            if key not in chain["nodes"]:
                chain["nodes"].append(key)
            cells = {series: _cell(row["steps"].get(step))
                     for series, row in chain["rows"].items()}
            known = next((one for one in node["rows"] if one["step"] == step), None)
            if known is None:
                node["rows"].append({"step": step, "cells": cells})
            else:  # shared: the same runs, seen from another lane
                for series, cell in cells.items():
                    if known["cells"].get(series, {"s": "none"})["s"] == "none":
                        known["cells"][series] = cell
    for chain in chains.values():
        for before, after in zip(chain["nodes"], chain["nodes"][1:], strict=False):
            parents.setdefault(after, before)
    for chain in chains.values():
        theirs = chain["tomograms_of"]
        if theirs is None or not chain["nodes"]:
            continue
        wanted = ["membranes", "tomogram"] if chain["masked"] else ["tomogram", "membranes"]
        source = next((f"{group}|{theirs}" for group in wanted if f"{group}|{theirs}" in nodes),
                      None)
        if source is not None:
            parents[chain["nodes"][0]] = source
    for node in nodes.values():
        node["rows"].sort(key=lambda row: _step_order(row["step"]))
    ordered = sorted(nodes.values(), key=lambda node: ORDER.index(node["group"]))
    return ordered, [{"from": before, "to": after} for after, before in parents.items()]


def _step_order(step: str) -> int:
    return next(steps.index(step) for _, _, steps in GROUPS if step in steps)
