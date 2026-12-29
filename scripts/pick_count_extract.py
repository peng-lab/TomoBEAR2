#!/usr/bin/env python3
"""A masked lane's picks again at a larger count, from another lane's kept scores.

    python scripts/pick_count_extract.py --project outputs/hiv5 \\
        --config configs/lanes/gag5-bin8.toml --scores-variant bin8-nomask \\
        --series TS_01 --number-of-particles 10000 \\
        --executable $PYTOMO_MP_DIR/pytom_extract_candidates.py

The question (Anna, 23 December 2026): why so few picks. gag5-bin8 takes the
2 x 1800 best peaks per tomogram with no floor, and every series stopped at that
cap. The RELION tutorial's VLP spheres hold roughly 4,400-6,700 hexamer sites per
series at full coverage, so the list may be cut short. Before the lane's count
changes, this extracts many more peaks the way the lane would have, and
scripts/lattice_neighbours.py on its first N picks reads where the added picks
stop landing on the lattice.

pytom's extraction is greedy: it takes the highest remaining score, clears a
sphere around it and repeats (pytom_tm 0.14.0, extract.py), so the first N picks
of a longer list are the list it would have given for N. One extraction at the
largest count holds every smaller one.

The masked lane kept no score volume. gag-bin8-nomask searched the same
tomograms with the same template settings and no mask, and kept its volumes.
pytom applies a search mask by zeroing the scores outside it, at the match and
again at the extraction, so the unmasked scores with the masked lane's mask given
at extraction are the masked search's scores, up to the random-phase correction's
seed. Searches before 29 December 2026 drew one each, and then only the strongest
picks agree (P-12 in the picking playbook): the summary records both seeds, and
the check says when they differ. The mask is rebuilt from the masked
picks' segmentation and the lane's dilation, and refused unless it admits the
share of the tomogram the masked search recorded (scripts/mask_vlp_caps.py). As a
check, the first picks, as many as the masked lane took, are compared with the
masked lane's own.

Written to --out: <series>_<label>-from-<scores label>_n<N>_particles.star,
pytom's output as <same>.log, and <series>_summary.json with the check and
pytom's one-false-positive cut-off. Without expected_particles_per_tomogram the
lane takes twice the picks above that cut-off. Nothing is registered. A work
folder in --out holds the tomogram as MRC and the mask while pytom runs, and is
removed afterwards.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import mrcfile
import numpy as np
import run_series
from mask_vlp_caps import one_pick_list, series_inputs
from scipy.spatial import cKDTree  # type: ignore[import-untyped]
from scipy.special import erfcinv  # type: ignore[import-untyped]

from tomobear.artifacts import ArtifactRegistry
from tomobear.backends.picking import _write_zarr_to_mrc
from tomobear.models import Artifact
from tomobear.particles import read_star_loop

MATCH_PX = 1.0
"""Two picks within this many voxels are one: pytom's picks sit on whole voxels,
and two searches whose random-phase corrections differ may move a peak by one."""


def read_star(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Positions (voxels) and scores of a pytom STAR, in file order."""

    columns, rows = read_star_loop(path)
    names = ("rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ", "rlnLCCmax")
    missing = [name for name in names if name not in columns]
    if missing:
        raise SystemExit(f"{path} has no {', '.join(missing)}")
    at = [columns.index(name) for name in names]
    values = np.array([[float(row[i]) for i in at] for row in rows]).reshape(-1, 4)
    return values[:, :3], values[:, 3]


def logged_extraction(picks: Artifact) -> list[str] | None:
    """The pytom_extract_candidates command the picks' own log recorded, split."""

    log = picks.parameters.get("command_log_path")
    if not isinstance(log, str) or not Path(log).is_file():
        return None
    lines = [line for line in Path(log).read_text().splitlines()
             if "pytom_extract_candidates" in line and " -j " in line]
    return lines[-1].lstrip("$ ").split() if lines else None


def option(command: list[str], name: str) -> str | None:
    return command[command.index(name) + 1] if name in command[:-1] else None


def far_cut_off(job_stats: dict[str, Any], false_positives: float = 1.0) -> float | None:
    """pytom's cut-off for `false_positives` expected noise peaks (Rickgauer et al. 2017),
    as its extraction computes it from the job's std and search space."""

    sigma, space = job_stats.get("std"), job_stats.get("search_space")
    if not isinstance(sigma, int | float) or not isinstance(space, int | float):
        return None
    if not sigma > 0 or not space > 2 * false_positives:
        return None
    return float(erfcinv(2.0 * false_positives / float(space)) * math.sqrt(2.0) * float(sigma))


def compare(first_xyz: np.ndarray, first_score: np.ndarray, lane_xyz: np.ndarray,
            lane_score: np.ndarray) -> dict[str, Any]:
    """How many of the lane's picks the new list's first picks hold, within MATCH_PX."""

    if len(first_xyz) == 0 or len(lane_xyz) == 0:
        return {"lane_picks": int(len(lane_xyz)), "compared": int(len(first_xyz)),
                "matched": 0, "matched_share": 0.0, "median_score_difference": None}
    distance, index = cKDTree(first_xyz).query(lane_xyz, distance_upper_bound=MATCH_PX + 1e-9)
    found = np.isfinite(distance)
    difference = first_score[index[found]] - lane_score[found]
    return {
        "lane_picks": int(len(lane_xyz)),
        "compared": int(len(first_xyz)),
        "matched": int(found.sum()),
        "matched_share": float(found.mean()),
        "median_score_difference": float(np.median(difference)) if found.any() else None,
        "largest_score_difference": float(np.max(np.abs(difference))) if found.any() else None,
    }


def search_seed(picks: Artifact) -> int | None:
    """The random-phase seed the picks' pytom job records, when the job file is there
    and the search corrected for random phases; None otherwise."""

    job = picks.parameters.get("pytom_job_json_path")
    if not isinstance(job, str) or not Path(job).is_file():
        return None
    payload = json.loads(Path(job).read_text())
    seed = payload.get("rng_seed")
    if not payload.get("random_phase_correction") or not isinstance(seed, int):
        return None
    return seed


def rebased_job(job: Path, work: Path, tomogram_mrc: Path, whitening: Path | None) -> dict:
    """The kept job, pointed at the work folder.

    The match ran in a temporary folder that is gone, and the job records the
    tomogram's MRC copy, its output folder and the whitening filter there. pytom
    reads the volumes from the output folder under the tomogram's stem.
    """

    payload = json.loads(job.read_text())
    payload["output_dir"] = str(work)
    payload["tomogram"] = str(tomogram_mrc)
    payload["tomogram_mask"] = None
    if whitening is not None:
        payload["whitening_filter"] = str(whitening)
    return payload


def kept_volumes(scores_picks: Artifact) -> tuple[Path, Path, Path, Path | None]:
    """The job JSON, scores, angles and whitening filter the picks' search kept."""

    names = ("pytom_job_json_path", "pytom_scores_volume_path", "pytom_angles_volume_path")
    paths = [scores_picks.parameters.get(name) for name in names]
    missing = [name for name, path in zip(names, paths, strict=True)
               if not isinstance(path, str) or not Path(path).is_file()]
    if missing:
        raise SystemExit(f"{scores_picks.id} kept no {', '.join(missing)}: its search has no "
                         "score volume to extract from (lane key [pick] keep_score_volume)")
    whitening = scores_picks.parameters.get("pytom_whitening_filter_path")
    kept_whitening = Path(whitening) if isinstance(whitening, str) and Path(whitening).is_file() \
        else None
    job, scores, angles = (Path(str(path)) for path in paths)
    return job, scores, angles, kept_whitening


def extract(*, executable: Path, job: Path, scores: Path, angles: Path, whitening: Path | None,
            tomogram: Artifact, mask: np.ndarray, voxel: float, series: str, work: Path,
            number: int, diameter: float, log: Path) -> Path:
    """pytom's extraction in `work`, as the masked lane's: top `number`, no floor."""

    # pytom runs in `work`, so every path it is given is absolute. The sbatch passes
    # a relative --project and the registry records relative paths, which pytom
    # read from `work` and did not find (jobs 45609146_0-3, Munich, 28 December 2026).
    work = work.absolute()
    if whitening is not None:
        whitening = whitening.absolute()
    if executable.parent != Path("."):  # a bare name is looked up on PATH
        executable = executable.absolute()
    work.mkdir(parents=True)
    tomogram_mrc = work / f"{series}.mrc"
    _write_zarr_to_mrc(tomogram.path, tomogram_mrc, voxel_spacing_angstrom=voxel)
    mask_mrc = work / f"{series}_mask.mrc"
    with mrcfile.new(mask_mrc, overwrite=True) as mrc:
        mrc.set_data(mask.astype(np.float32))
        mrc.voxel_size = voxel
    (work / f"{series}_scores.mrc").symlink_to(scores.resolve())
    (work / f"{series}_angles.mrc").symlink_to(angles.resolve())
    job_copy = work / job.name
    job_copy.write_text(json.dumps(rebased_job(job, work, tomogram_mrc, whitening)))
    command = [str(executable), "-j", str(job_copy), "-n", str(number), "-c", "0",
               "--particle-diameter", f"{diameter:.6f}", "--tomogram-mask", str(mask_mrc)]
    with log.open("w") as handle:
        handle.write(" ".join(command) + "\n\n")
        handle.flush()
        result = subprocess.run(command, cwd=work, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise SystemExit(f"pytom_extract_candidates failed (exit {result.returncode}); see {log}")
    stars = sorted(work.glob("*_particles.star"))
    if len(stars) != 1:
        raise SystemExit(f"pytom wrote {len(stars)} particle STAR files in {work}; see {log}")
    return stars[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path,
                        help="the masked lane: its label, [pick] dilation and extraction diameter")
    parser.add_argument("--scores-variant", required=True,
                        help="the label of the picks whose search kept its score volume")
    parser.add_argument("--series", required=True)
    parser.add_argument("--number-of-particles", required=True, type=int)
    parser.add_argument("--executable", required=True, type=Path,
                        help="pytom_extract_candidates.py")
    parser.add_argument("--out", type=Path, default=None,
                        help="default: <project>/pick-count")
    args = parser.parse_args(argv)

    _, cfg = run_series.read_config(args.config)
    label = cfg["lane"]["variant"]
    pick = cfg.get("pick", {})
    if not pick.get("use_segmentation_mask"):
        parser.error(f"{args.config} does not search inside the membranes")
    diameter = pick.get("extract_particle_diameter_angstrom") or pick.get(
        "particle_diameter_angstrom")
    if not isinstance(diameter, int | float):
        parser.error(f"{args.config} gives no [pick] extraction diameter")
    out = args.out or args.project / "pick-count"
    stem = f"{args.series}_{label}-from-{args.scores_variant}_n{args.number_of_particles}"
    star_out, log, summary_path = (out / f"{stem}_particles.star", out / f"{stem}.log",
                                   out / f"{args.series}_summary.json")
    existing = [path for path in (star_out, summary_path) if path.exists()]
    if existing:
        raise SystemExit(f"already written: {', '.join(map(str, existing))}")

    registry = ArtifactRegistry.load(args.project / "artifacts.json")
    scores_picks, mask, _, mask_line = series_inputs(
        registry, args.series, masked_label=label, unmasked_label=args.scores_variant,
        dilation_px=pick.get("segmentation_mask_dilation_px"))
    lane_picks = one_pick_list(registry, args.series, label)
    # The lane's own extraction, as its log recorded it: this one must differ from
    # it in the count alone.
    logged = logged_extraction(lane_picks)
    if logged is None:
        raise SystemExit(f"{lane_picks.id}: no pytom_extract_candidates command in its log, so "
                         "this extraction cannot be shown to repeat it")
    for name, wanted in (("-c", 0.0), ("--particle-diameter", float(diameter))):
        given = option(logged, name)
        if given is None or not math.isclose(float(given), wanted):
            raise SystemExit(f"{lane_picks.id} was extracted with {name} {given}; this "
                             f"extraction would use {wanted:g}")
    if "--tomogram-mask" not in logged or "--tophat-filter" in logged:
        raise SystemExit(f"{lane_picks.id} was extracted as {' '.join(logged[3:])}: not with "
                         "a tomogram mask and no top-hat filter, as this one is")
    job, scores, angles, whitening = kept_volumes(scores_picks)
    tomogram = registry.get(str(scores_picks.parameters["input_tomogram_id"]))
    voxel = scores_picks.pixel_spacing_angstrom
    if voxel is None or not voxel > 0:
        raise SystemExit(f"{scores_picks.id} records no voxel size")
    print(f"{args.series}: scores of {scores_picks.id}; mask {mask_line}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    work = out / f".work-{args.series}"
    if work.exists():
        shutil.rmtree(work)
    try:
        star = extract(executable=args.executable, job=job, scores=scores, angles=angles,
                       whitening=whitening, tomogram=tomogram, mask=mask, voxel=float(voxel),
                       series=args.series, work=work, number=args.number_of_particles,
                       diameter=float(diameter), log=log)
        shutil.copyfile(star, star_out)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    xyz, score = read_star(star_out)
    lane_xyz, lane_score = read_star(lane_picks.path)
    order_kept = bool(np.all(np.diff(score) <= 1e-9))
    check = compare(xyz[: len(lane_xyz)], score[: len(lane_xyz)], lane_xyz, lane_score)
    stats = json.loads(job.read_text()).get("job_stats") or {}
    cut = far_cut_off(stats)
    seeds = {"scores": search_seed(scores_picks), "lane": search_seed(lane_picks)}
    summary = {
        "series": args.series,
        "label": label,
        "scores_from": scores_picks.id,
        "mask": mask_line,
        "asked": args.number_of_particles,
        "extracted": int(len(score)),
        "scores_descending": order_kept,
        "lowest_score": float(score.min()) if len(score) else None,
        "check_against_lane": check,
        "random_phase_seeds": seeds,
        "one_false_positive_cut_off": cut,
        "above_cut_off": int((score >= cut).sum()) if cut is not None else None,
        "lane_above_cut_off": int((lane_score >= cut).sum()) if cut is not None else None,
        "star": str(star_out),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{args.series}: {len(score)} of {args.number_of_particles} picks, scores "
          f"{'descending' if order_kept else 'NOT descending'}, lowest "
          f"{summary['lowest_score']:.4f}" if len(score) else f"{args.series}: no picks")
    print(f"  check: {check['matched']} of the lane's {check['lane_picks']} picks among the "
          f"first {check['compared']} ({check['matched_share']:.1%}), median score difference "
          f"{check['median_score_difference']}")
    if None not in seeds.values() and seeds["scores"] != seeds["lane"]:
        print(f"  the two searches' random-phase seeds differ ({seeds['scores']} and "
              f"{seeds['lane']}): only their strongest picks are expected to agree (P-12 in "
              "the picking playbook)")
    if cut is not None:
        print(f"  pytom's one-false-positive cut-off {cut:.4f}: {summary['above_cut_off']} "
              f"picks above it, the lane's {summary['lane_above_cut_off']}")
    print(f"  wrote {star_out} and {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
