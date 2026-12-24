#!/usr/bin/env python
"""Check that warpylib rebuilds a pipeline tomogram from the Warp export.

The XML and stack tomobear.warp_export writes are what miss-alignment refines
and M would read, so they are checked by warpylib itself, not by the code that
wrote them: warpylib's own reconstruct_full (tiled weighted backprojection, no
CTF) reconstructs the series from the exported files at the tomogram's binning,
and the result is compared with the pipeline's tomogram, as
scripts/relion_geometry_check.py does for RELION.

Prediction: warpylib's volume is the pipeline's tomogram as it is, with no axis
reversed (the export puts Warp's volume in the pipeline's canonical frame). It
passes when no reversal is the best of the eight, by at least three times the
next correlation, and the shift between the two in 128-voxel boxes is at most
0.25 voxel at the centre and 0.5 in the four quarter positions.

On 23 December 2026, EMPIAR-10164 TS_01 (outputs/dev-ts01-registry, bin8,
x-axis tilt -1.62 deg, z shift 0) with warpylib 1.3.0 on a Mac (torch 2.6.0,
35 s): NCC 0.948 with no reversal, 0.023 for the next; shift 0.00 voxel at the
centre, at most 0.07 in the quarters, as far as the magnification Warp's model
drops (0.88 px at the corners) moves them. The z shift was 0, so its sign is
checked here only through IMOD's convention (relion_geometry_check.py).

warpylib needs torch and torch-projectors, which the pipeline's environment
does not carry, so the reconstruction runs in another Python (--warpylib-python):
one with warpylib installed whose torch matches torch-projectors' build (on a
Mac, torch-projectors 0.13.1 loads only with torch 2.6.0).

Usage, from the repository root:

    python scripts/warp_geometry_check.py --project outputs/dev-ts01-registry \\
        --series TS_01 --out /tmp/warp-check \\
        --warpylib-python ~/miniforge3/envs/warpylib/bin/python

Exit status 0 when the check passes, 1 when it fails, 2 on a usage error.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import mrcfile  # type: ignore[import-untyped]
import numpy as np
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from relion_geometry_check import (  # noqa: E402
    BOX,
    CENTRE_LIMIT,
    MARGIN,
    QUARTER_LIMIT,
    _band,
    _ncc,
    _shrunk_band,
    peak_shift,
)

from tomobear.relion_export import series_sources  # noqa: E402
from tomobear.warp_export import export_series, stack_path, xml_path  # noqa: E402

EXPECTED = "z0 y0 x0"

RECONSTRUCT = """
import sys, mrcfile, torch
from warpylib import TiltSeries
xml, stack, out = sys.argv[1:4]
ts = TiltSeries(xml)
with mrcfile.open(stack, permissive=True) as mrc:
    data = torch.tensor(mrc.data.astype("float32"))
    pixel = float(mrc.voxel_size.x)
volume = ts.reconstruct_full(
    tilt_data=data,
    pixel_size=pixel,
    volume_dimensions_physical=tuple(ts.volume_dimensions_physical.tolist()),
    apply_ctf=False,
    ctf_weighted=False,
)
mrcfile.write(out, volume.numpy().astype("float32"), voxel_size=pixel, overwrite=True)
"""


def reconstruct(python: str, xml: Path, stack: Path, out: Path) -> np.ndarray:
    target = out / "warpylib_reconstruction.mrc"
    command = [python, "-I", "-c", RECONSTRUCT, str(xml), str(stack), str(target)]
    result = subprocess.run(command, capture_output=True, text=True)
    (out / "warpylib_reconstruct.log").write_text(result.stdout + result.stderr)
    if result.returncode != 0 or not target.is_file():
        sys.exit(
            f"warpylib did not reconstruct {xml.stem} (exit {result.returncode}); "
            f"see {out / 'warpylib_reconstruct.log'}"
        )
    return mrcfile.read(target).astype(np.float32)


def compare(pipeline: np.ndarray, warp: np.ndarray) -> dict:
    if pipeline.shape != warp.shape:
        sys.exit(f"warpylib's volume is {warp.shape}, the pipeline's {pipeline.shape} (z, y, x)")
    reference = _shrunk_band(pipeline)
    candidate = _shrunk_band(warp)
    reversals = {}
    for flip_z, flip_y, flip_x in itertools.product((False, True), repeat=3):
        view = candidate[:: -1 if flip_z else 1, :: -1 if flip_y else 1, :: -1 if flip_x else 1]
        reversals[f"z{int(flip_z)} y{int(flip_y)} x{int(flip_x)}"] = _ncc(view, reference)
    nz, ny, nx = pipeline.shape
    centres = {
        "centre": (ny // 2, nx // 2),
        "y- x-": (ny // 4, nx // 4),
        "y- x+": (ny // 4, 3 * nx // 4),
        "y+ x-": (3 * ny // 4, nx // 4),
        "y+ x+": (3 * ny // 4, 3 * nx // 4),
    }
    shifts = {}
    for name, (y, x) in centres.items():
        box = (
            slice(max(nz // 2 - BOX // 2, 0), min(nz // 2 + BOX // 2, nz)),
            slice(max(y - BOX // 2, 0), y + BOX // 2),
            slice(max(x - BOX // 2, 0), x + BOX // 2),
        )
        shifts[name] = [
            round(float(v), 3) for v in peak_shift(_band(pipeline[box]), _band(warp[box]))
        ]
    return {"reversals": reversals, "shifts_zyx_voxel": shifts}


def verdict(result: dict) -> tuple[bool, list[str]]:
    ranked = sorted(result["reversals"].items(), key=lambda item: item[1], reverse=True)
    (best, best_ncc), (_, second_ncc) = ranked[0], ranked[1]
    reasons = []
    if best != EXPECTED:
        reasons.append(f"the best match is the reversal {best}, not {EXPECTED} (none)")
    if best_ncc < MARGIN * max(second_ncc, 1e-6):
        reasons.append(
            f"the best NCC {best_ncc:.3f} is not {MARGIN:g} times the next ({second_ncc:.3f})"
        )
    for name, shift in result["shifts_zyx_voxel"].items():
        limit = CENTRE_LIMIT if name == "centre" else QUARTER_LIMIT
        if max(abs(v) for v in shift) > limit:
            reasons.append(f"the {name} box is shifted {shift} voxel, over {limit}")
    return not reasons, reasons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--series", required=True)
    parser.add_argument("--tomogram-id", help="default <series>:tomogram:fine")
    parser.add_argument("--out", type=Path, required=True, help="a new folder")
    parser.add_argument(
        "--warpylib-python", required=True, help="a Python with warpylib and torch-projectors"
    )
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty")
    args.out.mkdir(parents=True, exist_ok=True)

    try:
        sources = series_sources(args.project, args.series, args.tomogram_id)
        exported = export_series(sources, args.out)
    except (KeyError, ValueError) as error:
        sys.exit(f"cannot export {args.series}: {error}")
    started = time.monotonic()
    warp = reconstruct(
        args.warpylib_python,
        xml_path(args.out, args.series),
        stack_path(args.out, args.series),
        args.out,
    )
    seconds = time.monotonic() - started
    pipeline = np.asarray(zarr.open(str(sources.tomogram.path), mode="r"), dtype=np.float32)
    result = compare(pipeline, warp)
    passed, reasons = verdict(result)
    geometry = exported.geometry
    report = {
        "series": args.series,
        "tomogram_id": sources.tomogram.id,
        "views": len(exported.views),
        "stack_binning": exported.stack_binning,
        "pixel_angstrom": geometry.pixel_angstrom,
        "volume_size_xyz": geometry.volume_size_xyz,
        "x_axis_tilt_deg": geometry.x_axis_tilt_deg,
        "z_shift_px": geometry.z_shift_px,
        "dropped_px_max": exported.dropped_px_max,
        "notes": list(exported.notes),
        "reconstruction_seconds": round(seconds, 1),
        **result,
        "passed": passed,
        "reasons": reasons,
    }
    (args.out / "geometry_check.json").write_text(json.dumps(report, indent=2) + "\n")

    print(
        f"{args.series} ({sources.tomogram.id}): {len(exported.views)} views at "
        f"bin{exported.stack_binning} ({geometry.pixel_angstrom:.3f} A), volume "
        f"{geometry.volume_size_xyz}, x-axis tilt {geometry.x_axis_tilt_deg:+.2f} deg, "
        f"z shift {geometry.z_shift_px:+.1f} px; warpylib took {seconds:.0f} s"
    )
    print(
        f"dropped by Warp's model (magnification/stretch/skew): up to "
        f"{exported.dropped_px_max:.2f} px at the corners"
    )
    for note in exported.notes:
        print(f"note: {note}")
    for name, value in sorted(result["reversals"].items(), key=lambda item: -item[1]):
        print(f"  reversal {name}: NCC {value:+.3f}")
    for name, shift in result["shifts_zyx_voxel"].items():
        print(f"  {name:7s} shift (z, y, x) {shift[0]:+.2f} {shift[1]:+.2f} {shift[2]:+.2f} voxel")
    print("PASS" if passed else "FAIL: " + "; ".join(reasons))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
