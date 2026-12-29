"""Reconstruct a tomogram again from its own stack, with and without a dose filter.

    python scripts/dose_filter_check.py --project outputs/chlamy \\
        --tomogram '<series>:tomogram:fine:bin4' --out outputs/chlamy/dose-check/<series> \\
        [--voltage 300] [--device auto] [--imod-dir DIR]

The goal: to learn whether exposure filtering, which this pipeline skips,
is what gives the authors' EMPIAR-11830 tomogram of P35 its visibly higher
contrast than ours (compare_tomograms, 2026-12-28), before adding the
filter to the pipeline. Their MRC labels name an exposure filter; ours have
none, since motion correction runs without dose weighting.

Two volumes are written in --out, differing in the filter alone:

- `<series>_control.mrc`: the tomogram's own stack, reconstructed by IMOD
  tilt with the geometry and radial filter the tomogram recorded.
- `<series>_dosefiltered.mrc`: the same, after IMOD mtffilter weighted each
  view by the dose the specimen had taken (Grant and Grigorieff 2015, IMOD's
  default constants, applied at every frequency). The filtered stack is
  kept beside it as `<series>_dosefiltered.st`.

The dose of each view comes from the mdoc: SerialEM's PriorRecordDose (the
dose before that exposure, in acquisition order) and ExposureDose (the
exposure's own), written in the stack's order for mtffilter's dose file of
type 2. A view without either is refused, since a dose-symmetric stack is
written in another order than it was acquired and nothing else here says
which views came last.

Both volumes are (z, y, x), turned from tilt's (y, z, x) as the pipeline
turns its tomograms, so they lie in the registered tomogram's frame. The
control is then correlated with the registered tomogram: a correlation near
1 says the reconstruction was rebuilt as the pipeline made it, so the filter
is the one change.

Next, compare_tomograms takes either volume in place of a tomogram id:

    python scripts/compare_tomograms.py \\
        --pair '<out>/<series>_control.mrc=<authors' MRC>' \\
        --pair '<out>/<series>_dosefiltered.mrc=<authors' MRC>' \\
        --label "authors' ctf3d_bin4" --out <out>/compare-dose.pdf

Writes only in --out. Nothing is registered.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

# Below this, the control is not the registered tomogram rebuilt.
REBUILT_CORRELATION = 0.99
VOLTAGES = (200, 300)


@dataclass(frozen=True)
class ViewDose:
    z_value: int
    tilt_angle_deg: float
    prior: float
    """e/A^2 the specimen had taken before this exposure."""
    dose: float
    """e/A^2 of this exposure."""


def view_doses(manifest: Any, z_values: list[int]) -> list[ViewDose]:
    """The dose of each view, in the order of `z_values` (the stack's)."""

    by_z = {image.z_value: image for image in manifest.images}
    missing = [z for z in z_values if z not in by_z]
    if missing:
        raise ValueError(
            f"{manifest.tilt_series_id}: the stack holds z values {missing} "
            "that the manifest does not contain"
        )
    doses: list[ViewDose] = []
    without: list[int] = []
    for z in z_values:
        image = by_z[z]
        raw_prior = image.metadata.get("PriorRecordDose")
        if raw_prior is None or image.exposure_dose is None:
            without.append(z)
            continue
        doses.append(
            ViewDose(
                z_value=z,
                tilt_angle_deg=float(image.tilt_angle_deg),
                prior=float(str(raw_prior)),
                dose=float(image.exposure_dose),
            )
        )
    if without:
        raise ValueError(
            f"{manifest.tilt_series_id}: the mdoc records no PriorRecordDose or no "
            f"ExposureDose for z values {without}; the order the views were taken "
            "in is not known, so the dose filter is not applied"
        )
    if not all(math.isfinite(d.prior) and d.prior >= 0 for d in doses):
        raise ValueError(f"{manifest.tilt_series_id}: a PriorRecordDose is negative or not finite")
    if not all(math.isfinite(d.dose) and d.dose > 0 for d in doses):
        raise ValueError(
            f"{manifest.tilt_series_id}: an ExposureDose is zero, negative or not finite; "
            "SerialEM writes 0 when its dose is not calibrated"
        )
    return doses


def acquisition_gap(manifest: Any) -> float | None:
    """Largest |prior of the next view - (prior + dose) of this one| in acquisition order.

    SerialEM counts Record exposures only, so the two fields describe one
    another; a large gap says one of them does not mean what this script
    takes it to. None when a view lacks either field.
    """

    pairs = []
    for image in manifest.images:
        raw = image.metadata.get("PriorRecordDose")
        if raw is None or image.exposure_dose is None:
            return None
        pairs.append((float(str(raw)), float(image.exposure_dose)))
    pairs.sort()
    gaps = [
        abs(after[0] - (before[0] + before[1]))
        for before, after in zip(pairs, pairs[1:], strict=False)
    ]
    return max(gaps, default=0.0)


def write_dose_file(path: Path, doses: list[ViewDose]) -> Path:
    """mtffilter's dose file of type 2: prior dose and dose, one line per stack section."""

    path.write_text("".join(f"{d.prior:.4f} {d.dose:.4f}\n" for d in doses))
    return path


def mtffilter_command(
    executable: Path,
    stack: Path,
    output: Path,
    dose_file: Path,
    *,
    pixel_angstrom: float,
    voltage: int,
) -> list[str]:
    return [
        str(executable),
        "-input",
        str(stack.resolve()),
        "-output",
        str(output),
        "-dtype",
        "2",
        "-dfile",
        str(dose_file),
        # In nm; the header of a binned stack is not trusted for it.
        "-pixel",
        f"{pixel_angstrom / 10.0:.6f}",
        "-volt",
        str(voltage),
        "-mode",
        "2",
        "-verbose",
        "1",
    ]


def write_zyx(rec_path: Path, output: Path, voxel_angstrom: float, chunk: int = 64) -> None:
    """tilt's (y, z, x) volume as a (z, y, x) MRC, turned as the pipeline turns its tomograms."""

    import mrcfile

    with mrcfile.mmap(rec_path, mode="r", permissive=True) as rec:
        ny, nz, nx = (int(n) for n in rec.data.shape)
        with mrcfile.new_mmap(output, shape=(nz, ny, nx), mrc_mode=2, overwrite=True) as out:
            for start in range(0, ny, chunk):
                stop = min(start + chunk, ny)
                block = np.asarray(rec.data[start:stop], dtype=np.float32)
                if not np.isfinite(block).all():
                    raise ValueError(f"{rec_path} holds values that are not finite")
                out.data[:, start:stop, :] = block.transpose(1, 0, 2)
            out.voxel_size = voxel_angstrom
            out.update_header_stats()


def correlation(first: Any, second: Any, chunk: int = 16) -> float:
    """Pearson correlation of two (z, y, x) volumes of one shape, read in z chunks."""

    if tuple(first.shape) != tuple(second.shape):
        raise ValueError(f"shapes differ: {tuple(first.shape)} and {tuple(second.shape)}")
    count = 0
    sums = np.zeros(5)
    for start in range(0, int(first.shape[0]), chunk):
        a = np.asarray(first[start : start + chunk], dtype=np.float64).ravel()
        b = np.asarray(second[start : start + chunk], dtype=np.float64).ravel()
        count += a.size
        sums += (a.sum(), b.sum(), (a * a).sum(), (b * b).sum(), (a * b).sum())
    mean_a, mean_b = sums[0] / count, sums[1] / count
    covariance = sums[4] / count - mean_a * mean_b
    variance_a = sums[2] / count - mean_a**2
    variance_b = sums[3] / count - mean_b**2
    if variance_a <= 0 or variance_b <= 0:
        return float("nan")
    return float(covariance / math.sqrt(variance_a * variance_b))


def main(argv: list[str] | None = None, runner: Any = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--tomogram", required=True, help="registered tomogram id")
    parser.add_argument("--out", type=Path, required=True, help="folder to write in")
    parser.add_argument("--voltage", type=int, default=300, choices=VOLTAGES, help="kV")
    parser.add_argument("--device", default="auto", help="auto, cuda or cpu, for tilt")
    parser.add_argument("--imod-dir", type=Path)
    args = parser.parse_args(argv)

    import zarr

    from tomobear.artifacts import ArtifactRegistry
    from tomobear.backends.alignment import (
        imod_environment,
        resolve_imod_executable,
        run_command,
        write_tilt_angles_file,
    )
    from tomobear.backends.command_log import write_command_log
    from tomobear.backends.protocols import BackendContext
    from tomobear.backends.reconstruction import (
        ImodTiltReconstructionBackend,
        _artifact_numeric_parameter,
        _included_z_values,
        _ReconstructionGeometry,
        _solved_tilt_angles,
        _tilt_command,
        _validate_final_aligned_stack,
    )
    from tomobear.models import ArtifactKind, TiltSeriesManifest
    from tomobear.runtime import resolve_device

    run = runner or run_command
    registry = ArtifactRegistry.load(args.project / "artifacts.json")
    try:
        tomogram = registry.get(args.tomogram)
    except KeyError:
        print(f"no {args.tomogram} in {args.project / 'artifacts.json'}", file=sys.stderr)
        return 1
    if tomogram.kind is not ArtifactKind.TOMOGRAM:
        print(f"{tomogram.id} is a {tomogram.kind.value}, not a tomogram", file=sys.stderr)
        return 1
    if tomogram.parameters.get("backend") != ImodTiltReconstructionBackend.name:
        print(
            f"{tomogram.id} was not reconstructed by IMOD tilt here (backend "
            f"{tomogram.parameters.get('backend')!r}): its geometry is not recorded",
            file=sys.stderr,
        )
        return 1
    if not tomogram.parent_ids:
        print(f"{tomogram.id} records no stack it was built from", file=sys.stderr)
        return 1
    stack = registry.get(tomogram.parent_ids[0])
    shape = _validate_final_aligned_stack(stack)
    angles = _solved_tilt_angles(stack, shape[0])
    used = [
        float(word)
        for word in Path(str(tomogram.parameters.get("tilt_angles_path"))).read_text().split()
    ]
    if len(used) != len(angles) or not np.allclose(used, angles, atol=1e-3):
        print(f"{stack.id} no longer holds the views {tomogram.id} was built from", file=sys.stderr)
        return 1
    voxel = float(tomogram.pixel_spacing_angstrom or 0.0)
    pixel = float(stack.pixel_spacing_angstrom or 0.0)
    if voxel <= 0 or abs(pixel - voxel) > 0.01 * voxel:
        print(
            f"{stack.id} has {pixel:.3f} A pixels and {tomogram.id} {voxel:.3f} A voxels",
            file=sys.stderr,
        )
        return 1

    series = str(tomogram.parameters.get("tilt_series_id") or tomogram.id.split(":", 1)[0])
    manifest = TiltSeriesManifest.model_validate_json(
        (args.project / "manifests" / f"{series}.json").read_text()
    )
    try:
        doses = view_doses(manifest, _included_z_values(stack, shape[0]))
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    gap = acquisition_gap(manifest)
    priors = [d.prior for d in doses]
    print(
        f"{series}: {len(doses)} views, {min(d.dose for d in doses):.2f}-"
        f"{max(d.dose for d in doses):.2f} e/A^2 each, taken after {min(priors):.1f}-"
        f"{max(priors):.1f} e/A^2; {args.voltage} kV"
    )
    if gap is not None:
        print(
            f"  PriorRecordDose against the running sum of ExposureDose: off by {gap:.2f} at most"
        )

    geometry = _ReconstructionGeometry(
        thickness_px=int(_artifact_numeric_parameter(tomogram, "thickness", positive=True)),
        x_axis_tilt_deg=_artifact_numeric_parameter(tomogram, "x_axis_tilt_deg"),
        z_shift_px=_artifact_numeric_parameter(tomogram, "z_shift_px"),
        source=f"as {tomogram.id}",
    )
    radial = (
        _artifact_numeric_parameter(tomogram, "radial_cutoff"),
        _artifact_numeric_parameter(tomogram, "radial_falloff"),
    )
    parameters: dict[str, object] = {}
    if args.imod_dir is not None:
        parameters["imod_dir"] = args.imod_dir
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    context = BackendContext(
        output_dir=out, device=resolve_device(args.device), parameters=parameters
    )
    tilt = resolve_imod_executable("tilt", context)
    mtffilter = resolve_imod_executable("mtffilter", context)
    environment = imod_environment(tilt, context)

    runs = []
    dose_file = write_dose_file(out / f"{series}_dose.txt", doses)
    tilt_file = out / f"{series}.tlt"
    write_tilt_angles_file(tilt_file, angles)
    volumes = {"control": out / f"{series}_control.mrc"}
    volumes["dosefiltered"] = out / f"{series}_dosefiltered.mrc"
    filtered_stack = out / f"{series}_dosefiltered.st"
    with tempfile.TemporaryDirectory(prefix=f".{series}-dose-", dir=out.resolve()) as scratch:
        root = Path(scratch)
        written = root / filtered_stack.name
        command = mtffilter_command(
            mtffilter,
            stack.path,
            written,
            dose_file.resolve(),
            pixel_angstrom=pixel,
            voltage=args.voltage,
        )
        result = run(command, cwd=root, env=environment)
        runs.append((command, result))
        if result.returncode != 0 or not written.is_file():
            write_command_log(out / "commands.log", *runs)
            print(f"mtffilter failed; see {out / 'commands.log'}", file=sys.stderr)
            return 1
        written.replace(filtered_stack)
        for name, source in (("control", stack.path), ("dosefiltered", filtered_stack)):
            rec = root / f"{name}.rec"
            command = _tilt_command(
                tilt,
                source,
                rec,
                tilt_file.resolve(),
                geometry,
                radial_cutoff=radial[0],
                radial_falloff=radial[1],
                device=context.device,
            )
            result = run(command, cwd=root, env=environment)
            runs.append((command, result))
            if result.returncode != 0 or not rec.is_file():
                write_command_log(out / "commands.log", *runs)
                print(
                    f"tilt failed on the {name} stack; see {out / 'commands.log'}", file=sys.stderr
                )
                return 1
            write_zyx(rec, volumes[name], voxel)
            rec.unlink()
    write_command_log(out / "commands.log", *runs)

    import mrcfile

    registered = cast(Any, zarr.open(tomogram.path, mode="r"))
    with mrcfile.mmap(volumes["control"], mode="r") as control:
        rebuilt = correlation(control.data, registered)
        with mrcfile.mmap(volumes["dosefiltered"], mode="r") as filtered:
            effect = correlation(control.data, filtered.data)
    print(f"control against {tomogram.id}: r = {rebuilt:.5f}")
    if not rebuilt >= REBUILT_CORRELATION:
        print(
            f"  below {REBUILT_CORRELATION}: the control is not the registered tomogram rebuilt; "
            "the two written here still differ in the filter alone"
        )
    print(f"dose-filtered against the control: r = {effect:.4f}")
    for path in volumes.values():
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
