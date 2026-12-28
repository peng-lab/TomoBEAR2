"""Each series' numbers for the project and step pages, read after the page is up.

They are the PDF report's own: `reports.collect.load_series` and `summary_row`, so a
number here and in the PDF cannot disagree. Reading a series loads its picks, its
alignment's log and its CTF table, about a second on a warm disk and more on a cold node,
and imports the report's modules; so it runs in one thread, series by series, and a page
asks again until all are in. Each series is kept as JSON beside its pictures, under a key
of the files it was read from, and read again only when one of them is newer.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tomobear.artifacts import ArtifactRegistry
from tomobear.models import ArtifactKind

if TYPE_CHECKING:
    from tomobear.dashboard.data import ResultsProject
    from tomobear.dashboard.programs import Programs

FORMAT = 1
"""Raised whenever the document changes, so that kept ones are read again."""

KEYED = (ArtifactKind.TOMOGRAM, ArtifactKind.PICKS, ArtifactKind.CTF_MODEL,
         ArtifactKind.ALIGNMENT, ArtifactKind.SEGMENTATION, ArtifactKind.TEMPLATE,
         ArtifactKind.QC)


def _listed(values: Any, digits: int) -> list[float | None]:
    return [round(float(one), digits) if math.isfinite(float(one)) else None for one in values]


def series_key(registry: ArtifactRegistry, series: str, variant: str | None) -> str:
    source: list[Any] = [FORMAT, variant]
    for kind in KEYED:
        for artifact in registry.by_kind(kind):
            if artifact.covers(series):
                try:
                    stamp = Path(artifact.path).stat().st_mtime_ns
                except OSError:
                    stamp = 0
                source.append([artifact.id, str(artifact.path), stamp])
    return hashlib.sha1(json.dumps(source).encode()).hexdigest()[:16]


def report_pages(report: Any) -> dict[str, Any]:
    """The PDF's pages of a series by a name an address can hold: "tilt-alignment",
    "aligned-tilts", "membranes", "correlation-map", "gallery", "gallery-2"."""

    from tomobear.reports.pdf import series_pages

    found: dict[str, Any] = {}
    for page in series_pages(report):
        _, cut, label = page.label.partition(" · ")
        if not cut:
            continue
        name = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
        number = 2
        unique = name
        while unique in found:
            unique = f"{name}-{number}"
            number += 1
        found[unique] = page
    return found


def series_numbers(report: Any) -> dict[str, Any]:
    """One loaded SeriesReport as the pages' tables and charts need it."""

    from tomobear.reports.collect import summary_row

    row = summary_row(report)
    document: dict[str, Any] = {
        "series": row.series,
        "problems": list(report.problems),
        "tilts_used": row.views_used,
        "tilts": row.views_total,
        "tilt_range": list(row.tilt_range_deg) if row.tilt_range_deg else None,
        "defocus_um": row.mean_defocus_um,
        "fit_angstrom": row.ctf_fit_near_zero_angstrom,
        "residual_nm": row.residual_nm,
        "residual_is_shift": row.residual_is_projection_matching,
        "membrane_percent": row.membrane_percent,
        "tomogram": None, "picks": None, "alignment": None, "ctf": None,
    }
    voxel = None
    if report.tomogram is not None:
        voxel = report.tomogram.voxel_spacing_angstrom
        document["tomogram"] = {
            "shape_zyx": [int(one) for one in report.tomogram.shape],
            "voxel_angstrom": voxel,
            "depth_nm": report.tomogram.shape[0] * voxel / 10.0,
        }
    picks = report.picks
    if picks is not None:
        ordered = picks.score[picks.ranked()] if picks.has_scores else []

        def nanometres(value: float | None) -> float | None:
            return value * voxel / 10.0 if value is not None and voxel is not None else None

        document["picks"] = {
            "count": picks.count,
            "above": picks.above_floor,
            "scores": _listed(ordered, 5),
            "search_sigma": picks.search_sigma,
            "floor_sigma": picks.floor_sigma,
            "cut_off_sigma": picks.cut_off_sigma,
            "beyond_noise": picks.excess_at_cut_off,
            "z_sd_nm": nanometres(picks.z_sd_px),
            "even_nm": nanometres(picks.uniform_z_sd_px),
        }
    alignment = report.alignment
    if alignment is not None:
        measure = alignment.per_view_measure()
        document["alignment"] = {
            "method": alignment.method,
            "axis_deg": alignment.tilt_axis_angle_deg,
            "tracked": alignment.fiducial_count,
            "tilt_deg": _listed(alignment.tilt_angle_deg, 2),
            "measure_nm": _listed(measure[0], 3) if measure else None,
            "measure": measure[1] if measure else None,
            "points": ([int(one) for one in alignment.points_per_view]
                       if alignment.points_per_view is not None else None),
            "left_out": len(alignment.excluded_z_values),
        }
    ctf = report.ctf
    if ctf is not None:
        limits = ctf.fit_resolution_angstrom
        document["ctf"] = {
            "backend": ctf.backend,
            "tilt_deg": _listed(ctf.tilt_angle_deg, 2),
            "defocus_um": _listed(ctf.mean_defocus_um, 3),
            "fit_angstrom": ([None if no_rings else value for value, no_rings in
                              zip(_listed(limits, 2), ctf.no_rings, strict=True)]
                             if limits is not None else None),
            "without_rings": int(sum(bool(one) for one in ctf.no_rings)),
        }
    return document


class Numbers:
    """One branch's numbers: what is kept or read, and a thread that reads the rest."""

    def __init__(self, results: ResultsProject, programs: Programs | None = None) -> None:
        self.programs = programs
        self.results = results
        self.series: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []
        self.revision: str | None = None
        self.running = False
        self.problem: str | None = None
        self._guard = threading.Lock()

    def ask(self, *, wait: bool = False) -> dict[str, Any]:
        revision = self.results.revision()
        with self._guard:
            start = not self.running and revision is not None and revision != self.revision
            if start:
                self.running = True
        if start:
            thread = threading.Thread(target=self._run, args=(revision,), daemon=True,
                                      name="numbers")
            thread.start()
            if wait:
                thread.join()
        with self._guard:
            return {"series": dict(self.series), "reading": self.running,
                    "total": len(self.order), "problem": self.problem}

    def _run(self, revision: str) -> None:
        problem = None
        if self.programs is not None:
            self.programs.wait()
        try:
            registry = self.results._registry()
            manifests = self.results._manifests()
            with self._guard:
                self.order = list(manifests)
                for gone in set(self.series) - set(manifests):
                    del self.series[gone]
            for name, manifest in manifests.items():
                document = self._one(registry, name, manifest)
                with self._guard:
                    self.series[name] = document
        except Exception as exc:  # noqa: BLE001 - said on the page, asked again when it changes
            problem = f"{type(exc).__name__}: {exc}"
        finally:
            with self._guard:
                self.problem = problem
                self.revision = revision
                self.running = False

    def _one(self, registry: ArtifactRegistry, name: str, manifest: Any) -> dict[str, Any]:
        key = series_key(registry, name, self.results.variant)
        label = self.results.variant or "none"
        path = self.results.cache_dir / name / f"numbers-{label}.json"
        try:
            kept = json.loads(path.read_text())
            if kept.get("key") == key:
                return dict(kept)
        except (OSError, ValueError):
            pass
        from tomobear.reports.collect import load_series

        try:
            report = load_series(registry, self.results._resolve(registry, manifest))
            document = series_numbers(report)
            document["pages"] = list(report_pages(report))
        except Exception as exc:  # noqa: BLE001 - one series must not cost the others
            return {"series": name, "problems": [f"{type(exc).__name__}: {exc}"]}
        document["key"] = key
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".partial")
            partial.write_text(json.dumps(_finite(document), allow_nan=False))
            partial.replace(path)
        except OSError:
            pass  # not kept: read again by the next server
        return document


def _finite(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(one) for key, one in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [_finite(one) for one in value]
    return value


__all__ = ["Numbers", "series_key", "series_numbers"]
