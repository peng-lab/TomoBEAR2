#!/usr/bin/env python
"""Check with warpylib that what tomobear.m_export writes for M is what RELION has.

Three parts, all read by warpylib (a reimplementation of Warp's tilt series model, not
this code) from the files the export writes.

Numbers. Two synthetic RELION tilt series, one of odd sizes and thinner than the other,
with an x tilt, shifts, astigmatism and, one each, rlnTomoHand -1 and +1. For particles
away from the centre, warpylib's position on every tilt, defocus and rotation are
compared with RELION's formulas (Tomogram::setProjectionMatrix, getCtf, and the pose in
the view's frame): at most 0.01 px, 1 nm and 0.01 deg apart. The defocus of the other
hand and the positions taken from each tomogram's own corner are compared as well, and
have to differ by more.

CTF (--relion-bin). RELION's formula above is this repository's reading of its source,
so RELION is asked itself: tilt images holding a point where a particle projects go
through relion_tomo_subtomo, which cuts the particle out and multiplies it by the CTF
RELION has for it there. The Fourier transform of each cut-out is that CTF, and it is
compared with the one warpylib computes for the particle from M's files, once for each
hand, with astigmatism: correlated at least 0.99 (from 1/20 to 1/4.4 A), and less than
0.9 with AreAnglesInverted turned over or the astigmatism turned by 90 degrees.

Images (--project). IMOD reconstructs a pipeline series with `-SHIFT 0,<--z-shift>`,
which a pipeline series with a z shift of 0 cannot test; the series goes through
tomobear.relion_export and tomobear.m_export, and warpylib reconstructs it from M's
files. Prediction: the volume is IMOD's in the standard orientation, the pipeline's
canonical one reversed in z, and in no other; the shift is at most 0.25 voxel at the
centre and 0.5 in the quarters. The same export told the opposite z shift has to fail.

On 29 December 2026 all three passed on a Mac in about a minute (warpylib 1.3.0, torch
2.6.0, RELION 5.0): numbers equal to rounding; RELION's CTF and M's correlated at 0.9998
or more on every tilt; EMPIAR-10164 TS_01 at a z shift of 20 at NCC 0.949 (next 0.011),
0.00 voxel off at the centre and at most 0.07 in the quarters, and 40 voxels off when told
-20. docs/m_export.md has the details.

Usage, from the repository root (warpylib's Python as in warp_geometry_check.py):

    python scripts/m_geometry_check.py --out /tmp/m-check \\
        --warpylib-python ~/miniforge3/envs/warpylib/bin/python \\
        --relion-bin ~/Developer/relion5/build/bin \\
        --project outputs/dev-ts01-registry --series TS_01

Exit status 0 when the check passes, 1 when it fails, 2 on a usage error.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mrcfile  # type: ignore[import-untyped]
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import warp_geometry_check  # noqa: E402

from tomobear import m_export  # noqa: E402
from tomobear.particles import read_star_blocks  # noqa: E402
from tomobear.relion_export import (  # noqa: E402
    RelionOptics,
    RelionTilt,
    RelionView,
    export_series,
    series_sources,
    star_text,
    write_tomogram_set,
)
from tomobear.rotations import relion_euler_to_matrix  # noqa: E402

EXPECTED = "z1 y0 x0"
"""Against the pipeline's canonical tomogram: Warp's volume is RELION's, reversed in z."""
POSITION_PX, DEFOCUS_UM, ANGLE_DEG = 0.01, 1e-3, 0.01

READ = """
import sys, json, torch
from warpylib import TiltSeries
from warpylib.tilt_series.angles import get_rotation_matrices_in_all_tilts
out = {}
for xml, points in json.load(open(sys.argv[1])).items():
    ts = TiltSeries(xml)
    where = torch.tensor(points, dtype=torch.float32)
    each = where[:, None].expand(-1, ts.n_tilts, -1)
    ctf = ts.get_ctfs_for_particles(each, pixel_size=2.0, weighted=False)
    out[xml] = {
        "image": ts.get_position_in_all_tilts(each)[..., :2].tolist(),
        "defocus": ctf.defocus.tolist(),
        "delta": ctf.defocus_delta.tolist(),
        "azimuth": ctf.defocus_angle.tolist(),
        "phase": ctf.phase_shift.tolist(),
        "rotation": get_rotation_matrices_in_all_tilts(ts, each).tolist(),
    }
json.dump(out, open(sys.argv[2], "w"))
"""


def synthetic(folder: Path) -> tuple[dict[str, m_export.TiltSeriesSet], Path]:
    """Two series and their particles as RELION's files."""

    rng = np.random.default_rng(29)
    rows = []
    for name, size, image, hand in (
        ("thick", (400, 380, 200), (420, 396), -1),
        ("thin_odd", (383, 401, 121), (397, 411), 1),
    ):
        stack = folder / "tilt_series" / f"{name}.mrcs"
        stack.parent.mkdir(parents=True, exist_ok=True)
        angles = np.linspace(-60, 60, 9)
        with mrcfile.new(stack) as out:
            out.set_data(rng.normal(size=(9, image[1], image[0])).astype(np.float32))
            out.voxel_size = 5.0
        views = [
            RelionView(
                image=f"{n}@tilt_series/{name}.mrcs",
                nominal_tilt_deg=float(angle),
                pre_exposure=3.0 * abs(n - 5),
                defocus_u_angstrom=31000.0 + 100 * n,
                defocus_v_angstrom=29500.0 - 50 * n,
                defocus_angle_deg=20.0 + n,
                tilt=RelionTilt(-3.5, float(angle), 84.0 + 0.1 * n, *rng.normal(0, 80, 2), 0.0),
            )
            for n, angle in enumerate(angles, start=1)
        ]
        write_tomogram_set(
            folder / name, {name: (views, size, 5.0)},
            optics=RelionOptics(300.0, 2.7, 0.1, 5.0), hand=hand,
        )  # fmt: skip
        for _ in range(6):
            half = np.array(size) * 5.0 / 2
            rows.append((name, *(rng.uniform(-0.9, 0.9, 3) * half),
                         *rng.uniform(5, 170, 3), *rng.uniform(5, 170, 3),
                         *rng.normal(0, 6, 3), 1 + len(rows) % 2))  # fmt: skip
    found = {}
    for name in ("thick", "thin_odd"):
        one = m_export.read_tomograms(folder / name / "tomograms.star", folder / name)[name]
        # The stacks lie beside both tomogram sets.
        views = tuple(
            dataclasses.replace(v, image=folder / "tilt_series" / v.image.name) for v in one.views
        )
        found[name] = dataclasses.replace(one, views=views)
    labels = (
        "rlnTomoName",
        *(f"rlnCenteredCoordinate{a}Angst" for a in "XYZ"),
        *(f"rlnTomoSubtomogram{a}" for a in ("Rot", "Tilt", "Psi")),
        *(f"rlnAngle{a}" for a in ("Rot", "Tilt", "Psi")),
        *(f"rlnOrigin{a}Angst" for a in "XYZ"),
        "rlnRandomSubset",
    )
    star = folder / "particles.star"
    star.write_text(star_text([("particles", labels, rows)]))
    return found, star


def numbers(python: str, folder: Path) -> tuple[bool, list[str]]:
    folder.mkdir()
    series, star = synthetic(folder)
    m_export.write_project(folder / "m", series, m_export.read_particles(star))
    # From here on: M's files as warpylib reads them, against RELION's rows.
    columns, table = read_star_blocks(folder / "m" / "particles.star")[""]
    particles = [dict(zip(columns, row, strict=True)) for row in table]
    columns, table = read_star_blocks(star)["particles"]
    raw = [dict(zip(columns, row, strict=True)) for row in table]
    query, xmls = {}, {}
    for name in series:
        xml = str(folder / "m" / m_export.PROCESSING / f"{name}.xml")
        xmls[name] = xml
        query[xml] = [
            [float(p[f"rlnCoordinate{a}"]) * 5.0 for a in "XYZ"]
            for p in particles if p["rlnMicrographName"] == f"{name}.tomostar"
        ]  # fmt: skip
    (folder / "query.json").write_text(json.dumps(query))
    command = [python, "-I", "-c", READ, str(folder / "query.json"), str(folder / "read.json")]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        sys.exit(f"warpylib did not read the export:\n{result.stderr}")
    read = json.loads((folder / "read.json").read_text())

    worst = dict.fromkeys(("position", "defocus", "astigmatism", "rotation"), 0.0)
    other_hand, own_corner = [], []
    volume, _ = m_export.source_volume(list(series.values()))
    for name, one in series.items():
        got = read[xmls[name]]
        views = sorted(one.views, key=lambda v: -v.ytilt_deg)
        with mrcfile.open(one.views[0].image, header_only=True) as mrc:
            size = (int(mrc.header.nx), int(mrc.header.ny))
        ours = [p for p in particles if p["rlnMicrographName"] == f"{name}.tomostar"]
        for i, row in enumerate(p for p in raw if p["rlnTomoName"] == name):
            three = lambda pre, names, post="", r=row: np.array(  # noqa: E731
                [float(r[f"{pre}{n}{post}"]) for n in names]
            )
            euler = ("Rot", "Tilt", "Psi")
            outer = relion_euler_to_matrix(*three("rlnTomoSubtomogram", euler))
            pose = outer @ relion_euler_to_matrix(*three("rlnAngle", euler))
            centred = three("rlnCenteredCoordinate", "XYZ", "Angst")
            centred = centred - outer @ three("rlnOrigin", "XYZ", "Angst")
            mine = relion_euler_to_matrix(*(float(ours[i][f"rlnAngle{a}"]) for a in euler))
            for t, view in enumerate(views):
                there = m_export.relion_position_px(view, one, centred, size)
                here = np.array(got["image"][i][t]) / 5.0
                worst["position"] = max(worst["position"], float(np.abs(here - there).max()))
                defocus = m_export.relion_defocus_um(view, one, centred)
                worst["defocus"] = max(worst["defocus"], abs(got["defocus"][i][t] - defocus))
                flipped = dataclasses.replace(one, hand=-one.hand)
                other_hand.append(
                    abs(got["defocus"][i][t] - m_export.relion_defocus_um(view, flipped, centred))
                )
                spread = (view.defocus_u_angstrom - view.defocus_v_angstrom) * 1e-4
                worst["astigmatism"] = max(
                    worst["astigmatism"], abs(got["delta"][t] - spread),
                    abs(got["azimuth"][t] - view.defocus_angle_deg) * 1e-3,
                )  # fmt: skip
                turn = (np.array(got["rotation"][i][t]) @ mine).T @ (view.rotation() @ pose)
                # From the antisymmetric part: arccos of the trace is blind below 0.02 deg.
                sine = np.linalg.norm(turn - turn.T) / np.sqrt(8)
                degrees = np.degrees(np.arctan2(sine, (np.trace(turn) - 1) / 2))
                worst["rotation"] = max(worst["rotation"], float(degrees))
                if tuple(one.size_xyz) != tuple(volume):
                    corner = (np.array(one.size_xyz) - volume) / 2 * one.pixel_angstrom
                    moved = m_export.relion_position_px(view, one, centred + corner, size)
                    own_corner.append(float(np.abs(moved - there).max()))
    ok = (
        worst["position"] <= POSITION_PX
        and worst["defocus"] <= DEFOCUS_UM
        and worst["astigmatism"] <= DEFOCUS_UM
        and worst["rotation"] <= ANGLE_DEG
        and max(other_hand) > 10 * DEFOCUS_UM
        and max(own_corner) > 10 * POSITION_PX
    )
    return ok, [
        f"position: at most {worst['position']:.4f} px from RELION's",
        f"defocus: at most {worst['defocus'] * 1e3:.3f} nm; the other hand's, "
        f"up to {max(other_hand) * 1e3:.0f} nm",
        f"astigmatism: at most {worst['astigmatism'] * 1e3:.3f} nm",
        f"rotation: at most {worst['rotation']:.4f} deg",
        f"from each tomogram's own corner the thinner series would be up to "
        f"{max(own_corner):.1f} px off",
    ]


CTF_READ = """
import sys, json, torch, numpy
from warpylib import TiltSeries
xml, point, box, out, turned = sys.argv[1:6]
found = {}
for label in ("ours", "other hand", "astigmatism turned", "no phase shift"):
    ts = TiltSeries(xml)
    if label == "other hand":
        ts.are_angles_inverted = not ts.are_angles_inverted
    where = torch.tensor([json.loads(point)], dtype=torch.float32)
    ctf = ts.get_ctfs_for_particles(
        where[:, None].expand(-1, ts.n_tilts, -1), pixel_size=float(turned), weighted=False
    )
    if label == "astigmatism turned":
        ctf.defocus_angle = ctf.defocus_angle + 90
    if label == "no phase shift":
        ctf.phase_shift = ctf.phase_shift * 0
    found[label] = ctf.get_2d(int(box), ignore_bfactor=True, ignore_scale=True)[0].numpy()
numpy.savez(out, **found)
"""


def ctf(python: str, relion_bin: Path, folder: Path) -> tuple[bool, list[str]]:
    """RELION's own CTF of a particle on each tilt against warpylib's from M's files."""

    folder.mkdir()
    box, pixel = 128, 2.2
    size, image = (480, 440, 300), (512, 480)
    centred = np.array([330.0, -210.0, 240.0])
    ok, lines = True, []
    for hand in (-1, 1):
        root = folder / f"hand{hand:+d}"
        (root / "tilt_series").mkdir(parents=True)
        views = [
            RelionView(
                image=f"{n}@tilt_series/S.mrcs", nominal_tilt_deg=angle, pre_exposure=0.0,
                defocus_u_angstrom=22000.0, defocus_v_angstrom=20800.0, defocus_angle_deg=25.0,
                tilt=RelionTilt(-3.0, angle, 84.0, 12.3, -7.1, 0.0),
            )
            for n, angle in enumerate((-50.0, -20.0, 5.0, 35.0, 55.0), start=1)
        ]  # fmt: skip
        write_tomogram_set(
            root, {"S": (views, size, pixel)}, optics=RelionOptics(300.0, 2.7, 0.1, pixel),
            hand=hand,
        )  # fmt: skip
        # A phase shift as well, which this repository's export never writes.
        table = root / "tilt_series" / "S.star"
        columns, rows = read_star_blocks(table)["S"]
        table.write_text(
            star_text([("S", (*columns, "rlnPhaseShift"), [(*row, "35.0") for row in rows])])
        )
        ky, kx = np.meshgrid(np.fft.fftfreq(image[1]), np.fft.rfftfreq(image[0]), indexing="ij")
        series = m_export.read_tomograms(root / "tomograms.star", root)
        points = []
        for view in series["S"].views:
            x, y = m_export.relion_position_px(view, series["S"], centred, image)
            wave = np.exp(-2j * np.pi * (kx * x + ky * y))
            points.append(np.fft.irfft2(wave, s=(image[1], image[0])))
        with mrcfile.new(root / "tilt_series" / "S.mrcs") as out:
            out.set_data(np.array(points, dtype=np.float32))
            out.voxel_size = pixel
        labels = (
            "rlnTomoName", "rlnTomoParticleName", "rlnOpticsGroup",
            *(f"rlnCenteredCoordinate{a}Angst" for a in "XYZ"),
            "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnRandomSubset",
        )  # fmt: skip
        optics = ("rlnOpticsGroup", "rlnOpticsGroupName", "rlnVoltage",
                  "rlnSphericalAberration", "rlnTomoTiltSeriesPixelSize")  # fmt: skip
        (root / "particles.star").write_text(
            star_text([
                ("optics", optics, [(1, "opticsGroup1", 300.0, 2.7, pixel)]),
                ("particles", labels, [("S", "S/1", 1, *centred, 0.0, 0.0, 0.0, 1)]),
            ])
        )  # fmt: skip
        command = [
            str(relion_bin / "relion_tomo_subtomo"), "--p", "particles.star", "--t",
            "tomograms.star", "--o", "sub/", "--b", str(box), "--crop", str(box), "--bin", "1",
            "--stack2d", "--no_circle_crop", "--no_ic", "--no_center", "--j", "2",
        ]  # fmt: skip
        result = subprocess.run(command, cwd=root, capture_output=True, text=True)
        stacks = sorted((root / "sub").rglob("*_stack2d.mrcs"))
        if result.returncode or len(stacks) != 1:
            sys.exit(f"relion_tomo_subtomo failed: {(result.stdout + result.stderr)[-1500:]}")
        cut = np.asarray(mrcfile.read(stacks[0]), dtype=np.float64)
        relion = np.fft.rfft2(np.fft.ifftshift(cut, axes=(1, 2)))

        m_export.write_project(root / "m", series, m_export.read_particles(root / "particles.star"))
        volume, _ = m_export.source_volume(list(series.values()))
        point = (m_export.warp_coordinate_px(centred, volume, pixel) * pixel).tolist()
        xml = root / "m" / m_export.PROCESSING / "S.xml"
        read = [python, "-I", "-c", CTF_READ, str(xml), json.dumps(point), str(box),
                str(root / "ctf.npz"), str(pixel)]  # fmt: skip
        result = subprocess.run(read, capture_output=True, text=True)
        if result.returncode:
            sys.exit(f"warpylib did not compute the CTFs:\n{result.stderr}")
        warp = np.load(root / "ctf.npz")
        fy, fx = np.meshgrid(np.fft.fftfreq(box), np.fft.rfftfreq(box), indexing="ij")
        radius = np.hypot(fx, fy) / pixel
        band = (radius > 1 / 20) & (radius < 1 / 4.45)
        # Warp keeps its tilts by angle, -ytilt; RELION's stack is in the table's order.
        order = np.argsort([-view.tilt.ytilt_deg for view in views])
        scores = {
            label: [
                float(np.corrcoef(relion[row].real[band], warp[label][t][band])[0, 1])
                for t, row in enumerate(order)
            ]
            for label in warp.files
        }
        best = {label: (min(abs(v) for v in s), max(abs(v) for v in s))
                for label, s in scores.items()}  # fmt: skip
        ok = ok and best["ours"][0] >= 0.99
        ok = ok and best["other hand"][0] < 0.9 and best["astigmatism turned"][1] < 0.9
        ok = ok and best["no phase shift"][1] < 0.9
        lines.append(
            f"rlnTomoHand {hand:+d}: RELION's own CTF and M's correlate "
            f"{best['ours'][0]:.4f} to {best['ours'][1]:.4f} over the tilts; with the other "
            f"hand {best['other hand'][0]:.2f} to {best['other hand'][1]:.2f}, with the "
            f"astigmatism turned {best['astigmatism turned'][0]:.2f} to "
            f"{best['astigmatism turned'][1]:.2f}, without the phase shift "
            f"{best['no phase shift'][0]:.2f} to {best['no phase shift'][1]:.2f}"
        )
        lines.append(f"  signed, tilt by tilt: {[round(v, 3) for v in scores['ours']]}")
    return ok, lines


def imod_volume(sources: object, z_shift: float, tilt: str, folder: Path) -> np.ndarray:
    """The series reconstructed by IMOD with that z shift, in the canonical orientation."""

    tomogram, stack = sources.tomogram, sources.final_stack  # type: ignore[attr-defined]
    included = set(tomogram.parameters["included_z_values"])
    angles = [t.tilt_angle_deg for t in sources.alignment.transforms  # type: ignore[attr-defined]
              if t.z_value in included]  # fmt: skip
    (folder / "check.tlt").write_text("".join(f"{a:.4f}\n" for a in angles))
    command = [
        tilt, "-input", str(Path(stack.path).resolve()), "-output", str(folder / "imod.rec"),
        "-TILTFILE", str(folder / "check.tlt"), "-THICKNESS", str(tomogram.shape[0]),
        "-XAXISTILT", str(tomogram.parameters["x_axis_tilt_deg"]), "-SHIFT", f"0,{z_shift}",
        "-RADIAL", "0.35,0.05", "-FalloffIsTrueSigma", "-MODE", "2", "-PERPENDICULAR",
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        sys.exit(f"IMOD's tilt failed: {result.stdout[-800:]}")
    return np.asarray(mrcfile.read(folder / "imod.rec"), dtype=np.float32).transpose(1, 0, 2)


def images(args: argparse.Namespace, folder: Path) -> tuple[bool, list[str]]:
    folder.mkdir()
    sources = series_sources(args.project, args.series)

    def through_m(label: str, shift: float) -> np.ndarray:
        parameters = {**sources.tomogram.parameters, "z_shift_px": shift}
        shifted = dataclasses.replace(
            sources, tomogram=sources.tomogram.model_copy(update={"parameters": parameters})
        )
        relion = folder / f"relion-{label.replace(' ', '-')}"
        exported = export_series(shifted, relion)
        write_tomogram_set(
            relion,
            {args.series: (exported.views, exported.placement.size_xyz(),
                           exported.placement.stack_pixel_angstrom)},
            optics=exported.optics, hand=-1,
        )  # fmt: skip
        tomograms = m_export.read_tomograms(relion / "tomograms.star", relion)
        centre = m_export.RelionParticle(args.series, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1)
        target = folder / f"m-{label.replace(' ', '-')}"
        m_export.write_project(target, tomograms, [centre])
        tilts = sorted((target / m_export.TILTS).glob("*.mrc"))
        stack = target / "stack.mrc"
        with mrcfile.new(stack) as out:
            out.set_data(np.stack([mrcfile.read(path) for path in tilts]))
            out.voxel_size = tomograms[args.series].pixel_angstrom
        return warp_geometry_check.reconstruct(
            args.warpylib_python, target / m_export.PROCESSING / f"{args.series}.xml", stack, target
        )

    told = (("as given", args.z_shift), ("opposite", -args.z_shift))
    with ThreadPoolExecutor() as pool:
        imod = pool.submit(imod_volume, sources, args.z_shift, args.tilt, folder)
        volumes = [pool.submit(through_m, *one) for one in told]
        canonical = imod.result()
    lines, outcome = [], {}
    for (label, shift), volume in zip(told, volumes, strict=True):
        warp = volume.result()
        result = warp_geometry_check.compare(canonical[::-1], warp)
        passed, reasons = warp_geometry_check.verdict(result)  # none reversed against standard
        outcome[label] = passed
        ranked = sorted(result["reversals"].items(), key=lambda item: -item[1])[:2]
        lines.append(
            f"z shift {shift:+g} ({label}): {'agrees' if passed else 'disagrees'}; best NCC "
            f"{ranked[0][1]:.3f} at reversal {ranked[0][0]} of the standard orientation, next "
            f"{ranked[1][1]:.3f}; shifts {result['shifts_zyx_voxel']}"
        )
        if reasons and label == "as given":
            lines += reasons
    return outcome["as given"] and not outcome["opposite"], lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="a new folder")
    parser.add_argument("--warpylib-python", required=True, help="a Python with warpylib")
    parser.add_argument("--relion-bin", type=Path, help="RELION 5's bin folder, for the CTF")
    parser.add_argument("--project", type=Path, help="a pipeline project, for the images")
    parser.add_argument("--series", help="its series")
    parser.add_argument("--z-shift", type=float, default=20.0, help="IMOD's, tomogram pixels")
    parser.add_argument("--tilt", default="/Applications/IMOD/bin/tilt", help="IMOD's tilt")
    args = parser.parse_args(argv)
    if (args.project is None) != (args.series is None):
        parser.error("--project and --series go together")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty")
    args.out.mkdir(parents=True, exist_ok=True)
    parts = [("numbers", numbers(args.warpylib_python, args.out / "numbers"))]
    if args.relion_bin:
        parts.append(("ctf", ctf(args.warpylib_python, args.relion_bin, args.out / "ctf")))
    if args.project:
        parts.append(("images", images(args, args.out / "images")))
    for name, (passed, lines) in parts:
        print(f"{name}: {'PASS' if passed else 'FAIL'}")
        for line in lines:
            print(f"  {line}")
    return 0 if all(passed for _, (passed, _) in parts) else 1


if __name__ == "__main__":
    sys.exit(main())
