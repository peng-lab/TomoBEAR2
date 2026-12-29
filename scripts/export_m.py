#!/usr/bin/env python3
"""A refined RELION 5 result as a folder Warp's M runs from, for the last round of
refinement: the tilt images' geometry, defocus and the particle poses against one another.

    python3 scripts/export_m.py outputs/hiv5/relion/gag-class1 --dry-run
    python3 scripts/export_m.py outputs/hiv5/relion/gag-class1

takes the export's last finished Refine3D and writes <export>/m/<jobNNN>/:

    tilts/<series>_<NNN>.mrc       the tilt images, one a file (tilts/average/ links to them)
    tomostar/<series>.tomostar     Warp's list of a series' tilts
    warp_tiltseries/<series>.xml   the geometry and CTF, from RELION's files
    particles.star                 the particles, where RELION's refinement put them
    maps/half1.mrc, half2.mrc      RELION's unfiltered half maps, as they are
    maps/mask.mrc                  the mask at 0.5: M wants it binary and tight
    m_commands.sh                  `check`, then `refine`: the WarpTools, MTools, MCore lines
    m_export.json, README.md       what was read, what is not carried over

Another refinement of the export is named by --refine Refine3D/jobNNN. After CtfRefine,
Polish or a reconstruction of one's own, give the files instead:

    python3 scripts/export_m.py <RELION project> \\
        --optimisation-set Polish/job020/optimisation_set.star \\
        --half1 Reconstruct/job021/half1.mrc --half2 Reconstruct/job021/half2.mrc \\
        --mask mask.mrc --diameter 130 --symmetry C6 --out m/job021

M starts from RELION's frame, hand and z shift; how, and how it was checked, is in
docs/m_export.md. This script runs neither RELION nor Warp and submits nothing.

Exit status 0 when written (or, with --dry-run, when it could be), 2 when it cannot.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mrcfile  # type: ignore[import-untyped]
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_relion  # noqa: E402
import show_relion  # noqa: E402

from tomobear import m_export  # noqa: E402

HALVES = ("run_half1_class001_unfil.mrc", "run_half2_class001_unfil.mrc")
WEAK_HAND = 0.3
"""Below this |correlation| m_commands.sh calls Warp's reading of the hand unclear.
A threshold of ours, not Warp's, which goes by the sign alone."""


class CannotExport(Exception):
    pass


@dataclass(frozen=True)
class Source:
    """What of RELION's goes to M; paths absolute, `root` the RELION project."""

    root: Path
    label: str
    optimisation_set: Path
    halves: tuple[Path, Path]
    mask: Path
    diameter: float
    symmetry: str


@dataclass
class Plan:
    source: Source
    out: Path
    tomograms: dict[str, m_export.TiltSeriesSet]
    particles: list[m_export.RelionParticle]
    volume_xyz: tuple[int, int, int]
    pixel: float
    map_pixel: float
    map_box: int
    resample: float | None
    notes: list[str] = field(default_factory=list)

    @property
    def hand(self) -> int:
        return next(iter(self.tomograms.values())).hand


def last_refine(root: Path) -> Path:
    jobs = sorted(path for path in (root / "Refine3D").glob("job*") if path.is_dir())
    if not jobs:
        raise CannotExport(f"{root} has no Refine3D job: M goes on from a finished one")
    return jobs[-1]


def refine_source(args: argparse.Namespace, root: Path) -> Source:
    job = root / args.refine if args.refine else last_refine(root)
    name = f"{job.parent.name}/{job.name}"
    needed = ("run_data.star", "run_model.star", "run_optimisation_set.star", *HALVES)
    missing = [file for file in needed if not (job / file).is_file()]
    if missing:
        raise CannotExport(f"{name} has not finished, or is no Refine3D: no {', '.join(missing)}")
    optimiser = show_relion.star_values(job / "run_optimiser.star", "optimiser_general") if (
        job / "run_optimiser.star").is_file() else {}  # fmt: skip
    diameter = args.diameter or float(optimiser.get("rlnParticleDiameter", 0))
    if diameter <= 0:
        raise CannotExport(f"{name} states no particle diameter: give --diameter, in A")
    sampling = job / "run_sampling.star"
    symmetry = args.symmetry or (
        show_relion.star_values(sampling, "sampling_general").get("rlnSymmetryGroup")
        if sampling.is_file() else None
    )  # fmt: skip
    if not symmetry:
        raise CannotExport(f"{name} states no symmetry: give --symmetry")
    begun = export_relion.round_of(root, name)
    mask = _under(root, args.mask or Path(begun["mask"] if begun else "reference/mask.mrc"))
    return Source(
        root=root, label=name, optimisation_set=job / "run_optimisation_set.star",
        halves=(_under(root, args.half1 or job / HALVES[0]),
                _under(root, args.half2 or job / HALVES[1])),
        mask=mask, diameter=diameter, symmetry=symmetry,
    )  # fmt: skip


def given_source(args: argparse.Namespace, root: Path) -> Source:
    names = {
        "--half1": args.half1, "--half2": args.half2, "--mask": args.mask,
        "--diameter": args.diameter, "--symmetry": args.symmetry, "--out": args.out,
    }  # fmt: skip
    missing = [name for name, value in names.items() if not value]
    if missing:
        raise CannotExport(f"--optimisation-set needs {', '.join(missing)} as well")
    return Source(
        root=root, label=str(args.optimisation_set),
        optimisation_set=_under(root, args.optimisation_set),
        halves=(_under(root, args.half1), _under(root, args.half2)),
        mask=_under(root, args.mask), diameter=args.diameter, symmetry=args.symmetry,
    )  # fmt: skip


def _under(root: Path, path: Path) -> Path:
    """A path as typed when it is there, else from the RELION project folder."""

    return path if path.is_absolute() or path.exists() else root / path


def _map(path: Path) -> tuple[tuple[int, ...], float]:
    with mrcfile.open(path, permissive=True, header_only=True) as mrc:
        header = mrc.header
        return (int(header.nz), int(header.ny), int(header.nx)), float(mrc.voxel_size.x)


def make_plan(args: argparse.Namespace) -> Plan:
    root = args.export.resolve()
    if not root.is_dir():
        raise CannotExport(f"no folder {args.export}")
    source = given_source(args, root) if args.optimisation_set else refine_source(args, root)
    for path in (source.optimisation_set, *source.halves, source.mask):
        if not path.is_file():
            raise CannotExport(f"no {path}")
    values = show_relion.star_values(source.optimisation_set, "")
    if not {"rlnTomoTomogramsFile", "rlnTomoParticlesFile"} <= set(values):
        raise CannotExport(
            f"{source.optimisation_set} names no tomograms or no particles file: not an "
            "optimisation set of RELION 5"
        )
    particles_star = root / values["rlnTomoParticlesFile"]
    try:
        tomograms = m_export.read_tomograms(root / values["rlnTomoTomogramsFile"], root)
        particles = m_export.read_particles(particles_star)
        used = {particle.tomogram for particle in particles}
        if used - set(tomograms):
            raise ValueError(f"particles of unknown tomograms: {sorted(used - set(tomograms))}")
        tomograms = {name: one for name, one in tomograms.items() if name in used}
        volume, pixel = m_export.source_volume(list(tomograms.values()))
        for one in tomograms.values():
            for image in {view.image for view in one.views}:
                if not image.is_file():
                    raise ValueError(f"no tilt images {image}")
    except (ValueError, OSError) as error:
        raise CannotExport(str(error)) from error
    if len({one.hand for one in tomograms.values()}) != 1:
        raise CannotExport("the series have different rlnTomoHand: M's check reads one for all")

    shapes = {path: _map(path) for path in (*source.halves, source.mask)}
    shape, map_pixel = shapes[source.halves[0]]
    for path, (other, other_pixel) in shapes.items():
        if other != shape or not math.isclose(other_pixel, map_pixel, rel_tol=1e-3):
            raise CannotExport(
                f"{path} is {other} voxels of {other_pixel:.3f} A and {source.halves[0].name} "
                f"{shape} of {map_pixel:.3f} A: M takes maps and mask of one box"
            )
    if len(set(shape)) != 1 or shape[0] % 2:
        raise CannotExport(f"the half maps are {shape} voxels, not an even cube")
    try:
        nyquist = m_export.nyquist_angstrom(args.map_pixel or map_pixel)
    except ValueError as error:
        raise CannotExport(str(error)) from error
    if args.map_pixel and args.map_pixel < pixel * (1 - 1e-3):
        raise CannotExport(
            f"--map-pixel {args.map_pixel:g} is finer than the tilt images' {pixel:.3f} A"
        )

    out = args.out or root / "m" / source.optimisation_set.parent.name
    plan = Plan(
        source=source, out=out if out.is_absolute() or args.out else root / out,
        tomograms=tomograms, particles=particles, volume_xyz=volume, pixel=pixel,
        map_pixel=map_pixel, map_box=shape[0], resample=args.map_pixel,
    )  # fmt: skip
    if plan.out.exists():
        raise CannotExport(f"{plan.out} is there already: move it away, or give another --out")

    notes = plan.notes
    if (args.map_pixel or map_pixel) > pixel * 1.01:
        notes.append(
            f"the maps' pixel is {args.map_pixel or map_pixel:.3f} A and the tilt images' "
            f"{pixel:.3f} A: M's map cannot pass {nyquist:.1f} A; --map-pixel resamples the "
            "maps finer for M"
        )
    halves = [sum(particle.half == half for particle in particles) for half in (1, 2)]
    if min(halves) == 0:
        raise CannotExport("all particles are of one half: M needs RELION's two")
    if source.diameter > shape[0] * map_pixel:
        notes.append(f"the diameter {source.diameter:g} A is wider than the maps' box")
    if values.get("rlnTomoTrajectoriesFile", "").strip("\"'"):  # RELION writes "" for none
        notes.append(
            "RELION's particle trajectories (Polish) are not carried over: M starts from the "
            "particles at rest and refines image and volume warps of its own"
        )
    optics = m_export.dropped_optics(particles_star)
    if optics:
        notes.append(f"RELION's {', '.join(optics)} are not carried over: M starts from none")
    if any(view.scale != 1.0 for one in tomograms.values() for view in one.views):
        notes.append("RELION's per-tilt scale factors (rlnCtfScalefactor) are not carried over")
    if any(max(v.pre_exposure for v in one.views) == 0 for one in tomograms.values()):
        notes.append(
            "a series has no dose (every pre-exposure 0): M's first weights treat its tilts "
            "as equally fresh"
        )
    if any(
        v.defocus_u_angstrom <= 0 or v.defocus_v_angstrom <= 0
        for one in tomograms.values() for v in one.views
    ):  # fmt: skip
        raise CannotExport("a tilt has no defocus: M's CTF, and the check of the hand, need one")
    for one in tomograms.values():
        lost = m_export.dropped_px(one, m_export.level_x_deg(one))
        if lost > m_export.XTILT_NOTE_PX:
            notes.append(
                f"{one.name}: RELION has an x tilt per view, Warp one per series: up to "
                f"{lost * pixel:.1f} A at the tomogram's corners"
            )
    return plan


def exposure_per_tilt(tomograms: dict[str, m_export.TiltSeriesSet]) -> float | None:
    """The dose of one tilt: the median step between a series' pre-exposures."""

    steps: list[float] = []
    for one in tomograms.values():
        doses = sorted(view.pre_exposure for view in one.views)
        steps += [b - a for a, b in zip(doses, doses[1:], strict=False)]
    middle = float(np.median(steps))
    return middle if middle > 0 else None


ENVIRONMENT = """if [ -n "${WARP_MODULE:-}" ]; then
    if ! type module >/dev/null 2>&1 && [ -n "${MODULESHOME:-}" ]; then
        source "$MODULESHOME/init/bash"
    fi
    # shellcheck disable=SC2086
    module load $WARP_MODULE
fi
if [ -n "${WARP_HOME:-}" ]; then
    export PATH="$WARP_HOME/bin:$PATH"
fi
for program in WarpTools MTools MCore; do
    if ! command -v "$program" >/dev/null 2>&1; then
        echo "$program not found: set WARP_MODULE, or WARP_HOME to Warp's environment, or" \\
            "put Warp on PATH" >&2
        exit 2
    fi
done"""


def commands_text(plan: Plan) -> str:
    pixel = f"{plan.pixel:.6g}"
    defoci = [
        (view.defocus_u_angstrom + view.defocus_v_angstrom) / 2e4
        for one in plan.tomograms.values() for view in one.views
    ]  # fmt: skip
    low, high = max(0.3, min(defoci) - 1), max(defoci) + 1
    finest = max(7.0, 2.5 * plan.pixel)
    dose = exposure_per_tilt(plan.tomograms)
    exposure = f" --exposure {dose:.4g}" if dose else ""
    optics = next(iter(plan.tomograms.values()))
    expected = "flip" if plan.hand == -1 else "no flip"
    wrong = "> 0" if plan.hand == -1 else "< 0"
    resample = f" \\\n        --angpix_resample {plan.resample:g}" if plan.resample else ""
    symmetry, diameter = shlex.quote(plan.source.symmetry), f"{plan.source.diameter:g}"
    size = "x".join(str(n) for n in plan.volume_xyz)
    return f"""#!/usr/bin/env bash
# M on {plan.source.label} (scripts/export_m.py). On a node with GPUs, in this folder:
#
#     bash m_commands.sh check     # settings, the defocus hand measured, M set up, no refinement
#     bash m_commands.sh refine    # M's first two refinements
#
# Read what `check` prints before `refine`: MCore --iter 0 reconstructs from RELION's poses,
# and its resolution should be about RELION's. If it is far worse, the export is at fault.
# Warp from WARP_MODULE, WARP_HOME (its environment's folder) or PATH.
# IMAGEWARP (default 1x1) is the grid of M's image warp: finer needs more particles a tilt.
set -euo pipefail
cd "$(dirname "$0")"

{ENVIRONMENT}

STEP=${{1:-}}
IMAGEWARP=${{IMAGEWARP:-1x1}}
POPULATION=m/refined.population

check_hand() {{
    WarpTools create_settings --folder_data tilts --folder_processing tilts \\
        --output tilts.settings --extension "*.mrc" --angpix {pixel}{exposure}
    WarpTools create_settings --folder_data tomostar --folder_processing warp_tiltseries \\
        --output warp_tiltseries.settings --extension "*.tomostar" --angpix {pixel}{exposure} \\
        --tomo_dimensions {size}
    # Each tilt image's defocus on a 2x2 grid, to see on which side of the tilt axis it grows.
    WarpTools fs_ctf --settings tilts.settings --grid 2x2x1 --range_max {finest:.4g} \\
        --defocus_min {low:.2f} --defocus_max {high:.2f} --voltage {optics.voltage_kv:g} \\
        --cs {optics.spherical_aberration_mm:g} --amplitude {optics.amplitude_contrast:g}
    WarpTools ts_defocus_hand --settings warp_tiltseries.settings --check | tee defocus_hand.log
    local correlation
    correlation=$(tr '\\r' '\\n' < defocus_hand.log \\
        | sed -n 's/.*Average correlation: *\\(-\\{{0,1\\}}[0-9.]*\\).*/\\1/p' | tail -1)
    if [ -z "$correlation" ]; then
        echo "no average correlation in defocus_hand.log" >&2
        exit 3
    fi
    # RELION refined with rlnTomoHand {plan.hand:+d}, which is '{expected}' in this export's frame.
    if awk -v c="$correlation" 'BEGIN {{ exit !(c {wrong}) }}'; then
        echo "The tilt images say the opposite defocus hand (correlation $correlation;" \\
            "rlnTomoHand {plan.hand:+d} is '{expected}')." >&2
        problem=opposite
    elif awk -v c="$correlation" 'BEGIN {{ exit !(c < {WEAK_HAND} && c > -{WEAK_HAND}) }}'; then
        echo "The tilt images do not say clearly (correlation $correlation)." >&2
        problem=unclear
    else
        echo "The tilt images agree with rlnTomoHand {plan.hand:+d} ($correlation)."
        return
    fi
    if [ "${{HAND:-}}" = keep ]; then
        echo "HAND=keep: going on with RELION's hand, though $problem." >&2
        return
    fi
    echo "Stopped before M. If it is the opposite, RELION refined with the wrong defocus on" \\
        "every particle off the tilt axis: refine there again with the other rlnTomoHand and" \\
        "export again. HAND=keep goes on with RELION's." >&2
    exit 3
}}

set_up() {{
    MTools create_population --directory m --name refined
    MTools create_source --population "$POPULATION" --name tilts \\
        --processing_settings warp_tiltseries.settings
    # Positions are in pixels of {pixel} A from the corner of the {size} volume.
    MTools create_species --population "$POPULATION" --name particle \\
        --diameter {diameter} --sym {symmetry} --temporal_samples 1 \\
        --half1 maps/half1.mrc --half2 maps/half2.mrc --mask maps/mask.mrc{resample} \\
        --particles_relion particles.star --angpix_coords {pixel} --angpix_shifts 1
    MCore --population "$POPULATION" --iter 0
}}

case "$STEP" in
check)
    if [ -e m ]; then
        echo "m/ is there already: M was set up here; move it away to do it again" >&2
        exit 2
    fi
    check_hand
    set_up
    ;;
refine)
    if [ ! -f "$POPULATION" ]; then
        echo "no $POPULATION: run 'bash m_commands.sh check' first" >&2
        exit 2
    fi
    MCore --population "$POPULATION" --refine_imagewarp "$IMAGEWARP" --refine_particles \\
        --ctf_defocus --ctf_defocusexhaustive
    MCore --population "$POPULATION" --refine_imagewarp "$IMAGEWARP" --refine_particles \\
        --ctf_defocus
    ;;
*)
    echo "usage: bash m_commands.sh check | refine" >&2
    exit 2
    ;;
esac
"""


def summary(plan: Plan) -> list[str]:
    halves = [sum(p.half == half for p in plan.particles) for half in (1, 2)]
    size = " x ".join(str(n) for n in plan.volume_xyz)
    flag = "flip (AreAnglesInverted True)" if plan.hand == -1 else "no flip (False)"
    counts = {name: sum(p.tomogram == name for p in plan.particles) for name in plan.tomograms}
    lines = [
        f"{plan.source.label} of {plan.source.root}",
        f"{len(plan.particles)} particles ({halves[0]} + {halves[1]}) in {len(counts)} series",
        f"tilt images {plan.pixel:.3f} A; volume {size} px, the largest of the series'",
        f"maps {plan.map_box} voxels of {plan.map_pixel:.3f} A"
        + (f", resampled to {plan.resample:g} A by M" if plan.resample else "")
        + f"; mask {plan.source.mask.name}, binary at 0.5",
        f"diameter {plan.source.diameter:g} A, symmetry {plan.source.symmetry}",
        f"rlnTomoHand {plan.hand:+d}: '{flag}' for M, which m_commands.sh check measures",
    ]
    for name, one in plan.tomograms.items():
        mean = [(v.defocus_u_angstrom + v.defocus_v_angstrom) / 2e4 for v in one.views]
        lines.append(
            f"  {name}: {len(one.views)} tilts, {counts[name]} particles, "
            f"{' x '.join(str(n) for n in one.size_xyz)} px, x tilt "
            f"{m_export.level_x_deg(one):+.2f} deg, defocus {min(mean):.2f}-{max(mean):.2f} um"
        )
    return lines + [f"note: {note}" for note in plan.notes]


def readme(plan: Plan) -> str:
    listed = "\n".join(f"    {line}" for line in summary(plan))
    return f"""# {plan.source.label} for M

{listed}

On a node with GPUs and Warp 2:

    bash m_commands.sh check
    bash m_commands.sh refine

`check` has Warp measure the defocus hand on the tilt images and stops when it is not
RELION's; then it sets M up and reconstructs without refining (`MCore --iter 0`). That
map should be RELION's: the same hand, and about the same resolution. `refine` changes
M's files in `warp_tiltseries/` and `m/` only; the RELION export stays as it is.

M's own later steps (stage angles, Cs, Zernike terms, tilt weights) depend on what the
first two reach: https://warpem.github.io/warp/. Frame, signs and checks:
docs/m_export.md of TomoBEAR.
"""


def write(plan: Plan) -> list[m_export.WrittenSeries]:
    """Into a folder beside the final one, renamed when complete."""

    partial = plan.out.with_name(f".{plan.out.name}.partial")
    if partial.exists():
        raise CannotExport(f"{partial} is left from an export that did not finish: remove it")
    partial.mkdir(parents=True)
    written = m_export.write_project(partial, plan.tomograms, plan.particles)
    maps = partial / "maps"
    maps.mkdir()
    for number, path in enumerate(plan.source.halves, start=1):
        shutil.copyfile(path, maps / f"half{number}.mrc")
    with mrcfile.new(maps / "mask.mrc") as mrc:
        mrc.set_data(m_export.binary_mask(mrcfile.read(plan.source.mask)))
        mrc.voxel_size = plan.map_pixel
    (partial / "m_commands.sh").write_text(commands_text(plan))
    (partial / "README.md").write_text(readme(plan))
    record: dict[str, Any] = {
        "relion_project": str(plan.source.root),
        "from": plan.source.label,
        "optimisation_set": str(plan.source.optimisation_set),
        "half_maps": [str(path) for path in plan.source.halves],
        "mask": str(plan.source.mask),
        "diameter_angstrom": plan.source.diameter,
        "symmetry": plan.source.symmetry,
        "particles": len(plan.particles),
        "pixel_angstrom": plan.pixel,
        "volume_xyz": plan.volume_xyz,
        "map_pixel_angstrom": plan.map_pixel,
        "map_pixel_for_m_angstrom": plan.resample or plan.map_pixel,
        "rlnTomoHand": plan.hand,
        "are_angles_inverted": plan.hand == -1,
        "series": [asdict(one) for one in written],
        "notes": plan.notes,
    }
    (partial / "m_export.json").write_text(json.dumps(record, indent=2) + "\n")
    partial.rename(plan.out)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").split("\n\n")[0],
        epilog="docs/m_export.md says what M gets and how it was checked.",
    )
    parser.add_argument("export", type=Path, help="RELION's folder: an export of export_relion.py")
    parser.add_argument("--refine", help="Refine3D/jobNNN; default the last finished")
    parser.add_argument("--optimisation-set", type=Path, help="any other result, such as Polish's")
    parser.add_argument("--half1", type=Path, help="unfiltered half map 1")
    parser.add_argument("--half2", type=Path, help="unfiltered half map 2")
    parser.add_argument("--mask", type=Path, help="default the refinement's")
    parser.add_argument("--diameter", type=float, help="A; default the refinement's")
    parser.add_argument("--symmetry", help="default the refinement's")
    parser.add_argument("--map-pixel", type=float, help="A: M resamples the maps to it")
    parser.add_argument("--out", type=Path, help="a new folder; default <export>/m/<job>")
    parser.add_argument("--dry-run", action="store_true", help="say what it would write")
    args = parser.parse_args(argv)
    if args.refine and args.optimisation_set:
        parser.error("--refine or --optimisation-set, not both")
    try:
        plan = make_plan(args)
        for line in summary(plan):
            print(line)
        if args.dry_run:
            print(f"dry run: would write {plan.out}")
            return 0
        write(plan)
    except (CannotExport, ValueError) as error:
        print(f"cannot export: {error}", file=sys.stderr)
        return 2
    print(f"wrote {plan.out}; next, on a node with GPUs: bash {plan.out / 'm_commands.sh'} check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
