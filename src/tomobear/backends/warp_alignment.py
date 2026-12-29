"""Fine alignments that come back from Warp's tools, and miss-alignment run on one.

A series leaves the registry through tomobear.warp_export: its tomogram's views
as Warp's tilt-series XML and stack, with a sidecar naming the tomogram and the
fine alignment they were taken from. What a Warp tool changes in that folder
comes back here as a fine alignment of its own, under a label, beside the one it
started from: that alignment's matrices and tilt angles, and the shifts the XML's
offsets now give (warp_export.shifts_read_back, which refuses anything else).

Its parent is the alignment it started from, and only that. The tomogram the
export was made from lent its geometry (the volume, the x-axis tilt and the z
shift) and is named in the parameters instead: as an ancestor it would bring its
CTF model and its own tomogram into the lineage of every tomogram made from the
new alignment.

The geometry the new alignment recommends for reconstruction is that tomogram's,
since it is what Warp aligned in: its x-axis tilt and its thickness. A shift that
Warp changed comes back as `-A d / p` (d the change of offset, p the stack's
pixel), whatever the z shift and the thickness, so the new alignment needs no
other z shift than the one it started from.

miss-alignment (warpem, 0.3.0) runs here only in its global modes: `infer` with
the pretrained models of easymode and the first iterations of their schedule,
anchoring at three and two times the stack's pixel, then global. Iterations 5 to
8 are its local 3 x 3 mode, whose deformation grid no IMOD transform holds, so
they are refused rather than run and thrown away. It runs as its own program, by
its executable, as AreTomo does: it needs its own environment (Python 3.12,
torch-projectors), it aligns on every GPU it sees, and its cluster mode is never
used (this step submits nothing).
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tomobear.artifacts import ArtifactRegistry
from tomobear.backends.alignment import CommandRunner, run_command, write_tilt_angles_file
from tomobear.backends.command_log import write_command_log
from tomobear.models import (
    Artifact,
    ArtifactKind,
    QcStatus,
    RetentionPolicy,
    StorageRole,
    TiltAlignment,
    TiltSeriesManifest,
)
from tomobear.relion_export import SeriesSources, series_sources
from tomobear.warp_export import (
    WarpExport,
    export_series,
    read_tilt_series_xml,
    shifts_read_back,
    sidecar_path,
    xml_path,
)

MISS_ALIGNMENT_BACKEND = "miss-alignment"
WARP_XML_BACKEND = "warp-xml"

# The pretrained models' schedule (miss_alignment/pretrained.py,
# PRETRAINED_ITERATION_SETTINGS) up to its last global iteration.
GLOBAL_SCHEDULE: tuple[dict[str, Any], ...] = (
    {"downsample": 3, "alignment": "anchoring"},
    {"downsample": 2, "alignment": "anchoring"},
    {"downsample": 1, "alignment": "global"},
    {"downsample": 1, "alignment": "global"},
)
# The seed of miss-alignment's own template, so that two runs of one series agree.
MISS_ALIGNMENT_SEED = 45132
# Past this, the matrices kept from the starting alignment and the rotation-only
# model Warp refined disagree at the volume's corners by more than a stack pixel.
DROPPED_WARNING_PX = 1.0


@dataclass(frozen=True)
class WarpAlignmentPaths:
    """Where a labelled alignment from Warp's tools goes: the fine alignment's own
    folder and names (as tiltalign's and AreTomo's), so every reader finds it."""

    output_dir: Path
    canonical: Path
    report: Path
    final_transform: Path
    solved_tilt_file: Path
    warp_folder: Path
    config: Path
    log: Path


def alignment_paths(out: Path, tilt_series_id: str, label: str) -> WarpAlignmentPaths:
    output_dir = out / "alignments" / tilt_series_id / "fine"
    prefix = f"{tilt_series_id}_fine_{label}"
    return WarpAlignmentPaths(
        output_dir=output_dir,
        canonical=output_dir / f"{prefix}_alignment.json",
        report=output_dir / f"{prefix}_alignment_qc.json",
        final_transform=output_dir / f"{prefix}.xf",
        solved_tilt_file=output_dir / f"{prefix}.tlt",
        warp_folder=output_dir / f"{prefix}_warp",
        config=output_dir / f"{prefix}_miss_alignment.yaml",
        log=output_dir / f"{prefix}_miss_alignment.log",
    )


def alignment_id(tilt_series_id: str, label: str) -> str:
    return f"{tilt_series_id}:alignment:fine:{label}"


def qc_id(tilt_series_id: str, label: str) -> str:
    return f"{tilt_series_id}:qc:alignment:fine:{label}"


def refuse_taken(registry: ArtifactRegistry, tilt_series_id: str, label: str) -> None:
    """Refuse, before anything is written, a label whose alignment is registered."""

    ids = {alignment_id(tilt_series_id, label), qc_id(tilt_series_id, label)}
    taken = sorted(a.id for a in registry.artifacts if a.id in ids)
    if taken:
        raise FileExistsError(f"{', '.join(taken)} already registered; pass --overwrite")


def fine_alignment_of(registry: ArtifactRegistry, sources: SeriesSources) -> Artifact:
    """The fine alignment artifact the final stack of `sources` was built from."""

    found = []
    for parent_id in sources.final_stack.parent_ids:
        try:
            parent = registry.get(parent_id)
        except KeyError:
            continue
        if parent.kind is ArtifactKind.ALIGNMENT and parent.parameters.get("stage") == "fine":
            found.append(parent)
    if len(found) != 1:
        names = ", ".join(item.id for item in found) or "none"
        raise ValueError(
            f"expected one fine alignment among the parents of {sources.final_stack.id}, "
            f"found {names}"
        )
    return found[0]


def export_tomogram(
    registry_path: Path,
    tomogram: Artifact,
    folder: Path,
    *,
    stack_binning: int | None = None,
    dose_per_tilt: float | None = None,
) -> WarpExport:
    """Export the series of `tomogram`, a tomogram of the registry at
    `registry_path`, into `folder`, its alignment's id in the sidecar."""

    name = _series_of(tomogram)
    sources = series_sources(registry_path.parent, name, tomogram.id)
    source = fine_alignment_of(ArtifactRegistry.load(registry_path), sources)
    folder.mkdir(parents=True, exist_ok=True)
    return export_series(
        sources,
        folder,
        stack_binning=stack_binning,
        dose_per_tilt=dose_per_tilt,
        alignment_id=source.id,
    )


def _series_of(artifact: Artifact) -> str:
    if len(artifact.tilt_series_ids) != 1:
        raise ValueError(f"{artifact.id} is not about one tilt series")
    return artifact.tilt_series_ids[0]


def read_back(
    registry: ArtifactRegistry,
    manifest: TiltSeriesManifest,
    folder: Path,
    paths: WarpAlignmentPaths,
    *,
    label: str,
    backend: str,
    xml: Path | None = None,
    parameters: dict[str, Any] | None = None,
    software_versions: dict[str, str] | None = None,
    qc_extra: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> list[Artifact]:
    """The fine alignment Warp's XML in `folder` now gives, and its QC, as
    artifacts (not yet registered); their files are written to `paths`."""

    name = manifest.tilt_series_id
    if not overwrite:
        refuse_taken(registry, name, label)
    sidecar = sidecar_path(folder, name)
    if not sidecar.is_file():
        raise FileNotFoundError(
            f"{sidecar} not found: {folder} holds no export of {name} (export-warp writes it)"
        )
    exported = WarpExport.from_json(sidecar.read_text())
    if exported.name != name:
        raise ValueError(f"{sidecar} is an export of {exported.name}, not of {name}")
    if exported.alignment_id is None:
        raise ValueError(f"{sidecar} does not name the alignment it was exported from")
    source = registry.get(exported.alignment_id)
    tomogram = registry.get(exported.tomogram_id)
    started = TiltAlignment.model_validate_json(source.path.read_text())
    read_from = xml or xml_path(folder, name)
    transforms = shifts_read_back(exported, started, read_tilt_series_xml(read_from))
    refined = started.model_copy(update={"backend": backend, "transforms": transforms})

    paths.output_dir.mkdir(parents=True, exist_ok=True)
    paths.canonical.write_text(refined.model_dump_json(indent=2) + "\n")
    paths.final_transform.write_text(
        "".join(
            f"{t.a11:.7f} {t.a12:.7f} {t.a21:.7f} {t.a22:.7f} "
            f"{t.shift_x_px:.3f} {t.shift_y_px:.3f}\n"
            for t in transforms
        )
    )
    write_tilt_angles_file(paths.solved_tilt_file, [t.tilt_angle_deg for t in transforms])

    report = shift_report(started, refined, exported)
    warnings = list(report.pop("warnings"))
    z_shift = float(tomogram.parameters.get("z_shift_px", 0.0))
    if z_shift and source.parameters.get("axis_z_shift_applied_in_alignment") is True:
        warnings.append(
            f"the tomogram it was exported from was reconstructed with a z shift of "
            f"{z_shift:g} px, which reconstruction from this alignment does not repeat "
            "unless it is given"
        )
    document = {
        "tilt_series_id": name,
        "backend": backend,
        "status": (QcStatus.WARNING if warnings else QcStatus.PASS).value,
        "warnings": warnings,
        "source_alignment_id": source.id,
        "source_tomogram_id": tomogram.id,
        "warp_folder": str(folder),
        "warp_xml_path": str(read_from),
        "stack_binning": exported.stack_binning,
        "stack_pixel_angstrom": exported.geometry.pixel_angstrom,
        "export_notes": list(exported.notes),
        **report,
        **(qc_extra or {}),
    }
    paths.report.write_text(json.dumps(document, indent=2) + "\n")

    thickness = tomogram.parameters.get("thickness") or (tomogram.shape or (0,))[0]
    tomogram_binning = int(tomogram.binning or 1)
    alignment = Artifact(
        id=alignment_id(name, label),
        variant=label,
        kind=ArtifactKind.ALIGNMENT,
        path=paths.canonical,
        parent_ids=[source.id],
        shape=(len(transforms), 6),
        dtype="float64",
        parameters={
            "backend": backend,
            "stage": "fine",
            "tilt_series_id": name,
            "transform_semantics": "global",
            "included_z_values": source.parameters.get(
                "included_z_values", [t.z_value for t in transforms]
            ),
            "excluded_z_values": source.parameters.get(
                "excluded_z_values", list(started.excluded_z_values)
            ),
            "raw_pixel_spacing_angstrom": exported.raw_pixel_angstrom,
            "imod_xf_path": str(paths.final_transform),
            "solved_tilt_file_path": str(paths.solved_tilt_file),
            "translation_units": "full_resolution_pixels",
            # What Warp aligned in: the exported tomogram's geometry.
            "recommended_x_axis_tilt_deg": exported.geometry.x_axis_tilt_deg,
            "recommended_unbinned_thickness_px": int(thickness) * tomogram_binning,
            "axis_z_shift_applied_in_alignment": source.parameters.get(
                "axis_z_shift_applied_in_alignment", False
            ),
            "positioning_source": backend,
            "source_alignment_id": source.id,
            "source_tomogram_id": tomogram.id,
            "warp_folder": str(folder),
            "warp_xml_path": str(read_from),
            "warp_stack_binning": exported.stack_binning,
            **(parameters or {}),
        },
        software_versions=software_versions or {},
        storage_role=StorageRole.CANONICAL,
        retention_policy=RetentionPolicy.KEEP,
        can_recompute=True,
        size_bytes=sum(
            path.stat().st_size
            for path in (paths.canonical, paths.final_transform, paths.solved_tilt_file)
        ),
    )
    qc = Artifact(
        id=qc_id(name, label),
        variant=label,
        kind=ArtifactKind.QC,
        path=paths.report,
        parent_ids=[alignment.id],
        parameters={
            "qc_type": "fine_alignment",
            "tilt_series_id": name,
            "status": document["status"],
            "backend": backend,
        },
        software_versions=software_versions or {},
        storage_role=StorageRole.QC,
        retention_policy=RetentionPolicy.KEEP,
        can_recompute=True,
        size_bytes=paths.report.stat().st_size,
    )
    return [alignment, qc]


def shift_report(
    started: TiltAlignment, refined: TiltAlignment, exported: WarpExport
) -> dict[str, Any]:
    """How far the read-back moved each view, in the aligned frame (nm).

    Also their mean and each view's move after it. The mean is not the tilt
    axis's move: moving the axis and moving the whole tomogram both shift every
    view, and only the per-view moves tell them apart, as the report does
    (reports/collect.py, MoveSplit).
    """

    nm = exported.raw_pixel_angstrom / 10.0
    before = {t.z_value: t for t in started.transforms}
    rows = []
    for t in refined.transforms:
        if t.z_value not in exported.z_values:
            continue
        dx = (t.shift_x_px - before[t.z_value].shift_x_px) * nm
        dy = (t.shift_y_px - before[t.z_value].shift_y_px) * nm
        rows.append((t.z_value, t.tilt_angle_deg, dx, dy))
    moves = np.array([[dx, dy] for _, _, dx, dy in rows])
    common = moves.mean(axis=0)
    relative = np.linalg.norm(moves - common, axis=1)
    dropped_nm = exported.dropped_px_max * exported.geometry.pixel_angstrom / 10.0
    warnings = []
    if exported.dropped_px_max > DROPPED_WARNING_PX:
        warnings.append(
            f"the export dropped up to {exported.dropped_px_max:.2f} stack pixels "
            f"({dropped_nm:.2f} nm) of the alignment's magnification and skew at the "
            "volume's corners; the shifts Warp refined without them are put back on "
            "the matrices that have them"
        )
    left = sorted(set(before) - set(exported.z_values))
    return {
        "views_refined": len(rows),
        "views_kept_z_values": left,
        "common_move_nm": [float(common[0]), float(common[1])],
        "view_move_mean_nm": float(relative.mean()),
        "view_move_max_nm": float(relative.max()),
        "dropped_px_max": exported.dropped_px_max,
        "per_view": [
            {
                "z_value": z,
                "tilt_angle_deg": angle,
                "move_x_nm": dx,
                "move_y_nm": dy,
                "move_after_common_nm": float(r),
            }
            for (z, angle, dx, dy), r in zip(rows, relative, strict=True)
        ],
        "warnings": warnings,
    }


# miss-alignment -----------------------------------------------------------------


def inference_config(iterations: int) -> dict[str, Any]:
    """miss-alignment's `infer` config for the first `iterations` of the pretrained
    schedule (JSON, which its YAML reader reads)."""

    if not 1 <= iterations <= len(GLOBAL_SCHEDULE):
        raise ValueError(
            f"miss-alignment iterations must be 1 to {len(GLOBAL_SCHEDULE)}: the "
            "pretrained schedule's later iterations are its local 3 x 3 mode, which "
            "an IMOD transform cannot hold"
        )
    return {
        "general": {
            "apply_ctf": False,
            "seed": MISS_ALIGNMENT_SEED,
            "iteration_settings": [dict(step) for step in GLOBAL_SCHEDULE[:iterations]],
        }
    }


def infer_command(executable: Path, folder: Path, config: Path) -> list[str]:
    return [str(executable), "infer", "--config-file", str(config), "--data-directory", str(folder)]


def miss_alignment_version(executable: Path, runner: CommandRunner = run_command) -> str:
    """miss-alignment's version, asked of the Python its executable starts."""

    try:
        first = executable.read_text(errors="replace").splitlines()[0]
    except (OSError, IndexError):
        return "unknown"
    if not first.startswith("#!"):
        return "unknown"
    python = first[2:].strip().split()[0]
    result = runner(
        [python, "-c", "import importlib.metadata as m; print(m.version('miss-alignment'))"],
        cwd=executable.parent,
        env=dict(os.environ),
    )
    text = result.stdout.strip()
    return text if result.returncode == 0 and text else "unknown"


def miss_align(
    registry: ArtifactRegistry,
    registry_path: Path,
    manifest: TiltSeriesManifest,
    tomogram: Artifact,
    out: Path,
    *,
    label: str,
    executable: Path,
    iterations: int = len(GLOBAL_SCHEDULE),
    stack_binning: int | None = None,
    overwrite: bool = False,
    runner: CommandRunner = run_command,
) -> list[Artifact]:
    """Export `tomogram`'s series, run miss-alignment `infer` on it and read the
    result back as the fine alignment `label` and its QC (not yet registered)."""

    config = inference_config(iterations)
    name = manifest.tilt_series_id
    if tomogram.tilt_series_ids != [name]:
        raise ValueError(f"{tomogram.id} is not a tomogram of {name}")
    paths = alignment_paths(out, name, label)
    if not overwrite:
        refuse_taken(registry, name, label)
    if not executable.is_file():
        raise FileNotFoundError(f"miss-alignment executable not found: {executable}")
    # It runs in the alignment's folder, so every path it is given is absolute: the
    # lanes give paths relative to the clone (max, job 4252459: "No such file or
    # directory" for the config).
    executable = executable.absolute()
    if paths.warp_folder.exists():
        # Left by a run that registered nothing under the label, as a failed one
        # does, and so resumable without --overwrite. infer aligns every XML in
        # the folder and resumes from what it finds, so it starts empty.
        shutil.rmtree(paths.warp_folder)
    export_tomogram(registry_path, tomogram, paths.warp_folder, stack_binning=stack_binning)
    paths.config.write_text(json.dumps(config, indent=2) + "\n")
    command = infer_command(executable, paths.warp_folder.absolute(), paths.config.absolute())
    result = runner(command, cwd=paths.output_dir, env=dict(os.environ))
    write_command_log(paths.log, (command, result))
    if result.returncode != 0:
        raise RuntimeError(f"miss-alignment exited with code {result.returncode}; see {paths.log}")
    last = paths.warp_folder / f"iter{iterations}"
    xml = xml_path(last, name)
    if not xml.is_file():
        raise RuntimeError(f"miss-alignment wrote no {xml}; see {paths.log}")
    losses = {}
    for iteration in range(1, iterations + 1):
        loss = paths.warp_folder / f"iter{iteration}" / f"{name}_alignment_loss.json"
        if loss.is_file():
            losses[f"iter{iteration}"] = json.loads(loss.read_text())
    model_source = last / "model_source.txt"
    model = model_source.read_text().strip() if model_source.is_file() else None
    version = miss_alignment_version(executable, runner)
    return read_back(
        registry,
        manifest,
        paths.warp_folder,
        paths,
        label=label,
        backend=MISS_ALIGNMENT_BACKEND,
        xml=xml,
        parameters={
            "miss_alignment_executable": str(executable),
            "miss_alignment_iterations": iterations,
            "miss_alignment_schedule": config["general"]["iteration_settings"],
            "miss_alignment_model": model,
            "miss_alignment_log_path": str(paths.log),
            "miss_alignment_config_path": str(paths.config),
        },
        software_versions={"miss-alignment": version},
        overwrite=overwrite,
        qc_extra={
            "miss_alignment_iterations": iterations,
            "miss_alignment_model": model,
            "miss_alignment_losses": losses,
        },
    )
