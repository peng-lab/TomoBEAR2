"""scripts/pick_count_extract.py on mask_vlp_caps' synthetic VLP, with pytom faked."""

from __future__ import annotations

import json
import math
import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import zarr

# The synthetic project: a VLP whose membranes the lane's mask is grown from, a
# masked pick list and an unmasked one, in one registry.
from test_mask_vlp_caps import DILATION, SHAPE, _project, _star

from tomobear.artifacts import ArtifactRegistry
from tomobear.backends.picking import tomogram_search_mask

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pick_count_extract  # noqa: E402
import reextract_candidates  # noqa: E402
import submit_lanes  # noqa: E402

FAKE = """#!{python}
# pytom_extract_candidates as the script calls it: records what it was given and
# writes the truth's picks that lie inside the mask, best first, up to -n.
import json, sys
from pathlib import Path
import mrcfile, numpy as np
args = sys.argv[1:]
value = lambda name: args[args.index(name) + 1]
job = json.loads(Path(value("-j")).read_text())
work = Path(job["output_dir"])
stem = Path(job["tomogram"]).stem
seen = {{"argv": args, "job": job, "tomogram_exists": Path(job["tomogram"]).is_file(),
        "whitening_exists": Path(job["whitening_filter"]).is_file(),
        "volumes": [(work / f"{{stem}}_{{kind}}.mrc").is_symlink()
                    for kind in ("scores", "angles")]}}
with mrcfile.open(value("--tomogram-mask")) as mrc:
    mask = np.asarray(mrc.data) > 0
seen["mask_voxels"] = int(mask.sum())
Path({record!r}).write_text(json.dumps(seen))
rows = [line.split() for line in Path({truth!r}).read_text().splitlines()
        if line and line[0].isdigit()]
kept = [row for row in rows if mask[int(float(row[2])), int(float(row[1])), int(float(row[0]))]]
kept = kept[: int(value("-n"))]
lines = "\\n".join(" ".join(row) for row in kept)
(work / f"{{stem}}_particles.star").write_text(
    "data_particles\\n\\nloop_\\n_rlnCoordinateX #1\\n_rlnCoordinateY #2\\n"
    f"_rlnCoordinateZ #3\\n_rlnLCCmax #4\\n{{lines}}\\n")
"""


def _setup(tmp_path: Path, *, lane_log: str | None = None, kept: bool = True
           ) -> tuple[Path, Path, Path, Path, np.ndarray, int]:
    project, lane = _project(tmp_path)
    registry_path = project / "artifacts.json"
    registry = ArtifactRegistry.load(registry_path)
    masked = registry.get("TS_X:picks:full:pytom-match-pick:bin8")
    unmasked = registry.get("TS_X:picks:full:pytom-match-pick:bin8-nomask")
    tomogram = registry.get(str(masked.parameters["input_tomogram_id"]))
    store = zarr.open(tomogram.path, mode="w", shape=SHAPE, dtype=np.float32)
    store[:] = 0.0
    segmentation = registry.get(str(masked.parameters["segmentation_id"]))
    mask = tomogram_search_mask(segmentation, tomogram=tomogram, dilation_px=DILATION) > 0

    # The truth: scores falling with the row; the lane's picks are its first rows
    # inside the mask, as a masked extraction of three would give them.
    rng = np.random.default_rng(7)
    xyz = rng.integers(3, SHAPE[0] - 3, size=(400, 3)).astype(float)
    score = np.linspace(0.9, 0.1, len(xyz))
    truth = tmp_path / "truth.star"
    _star(truth, xyz, score)
    inside = mask[xyz[:, 2].astype(int), xyz[:, 1].astype(int), xyz[:, 0].astype(int)]
    _star(masked.path, xyz[inside][:3], score[inside][:3])

    folder = unmasked.path.parent
    job = folder / "unmasked_job.json"
    job.write_text(json.dumps({"output_dir": "/gone/match_output", "tomogram": "/gone/TS_X.mrc",
                               "tomogram_mask": "/gone/TS_X_mask.mrc",
                               "whitening_filter": "/gone/w.npy",
                               "job_stats": {"std": 0.05, "search_space": 1.0e13}}))
    volumes = {}
    for kind in ("scores", "angles"):
        volumes[kind] = folder / f"unmasked_{kind}.mrc"
        volumes[kind].write_bytes(b"")
    whitening = folder / "unmasked_whitening_filter.npy"
    whitening.write_bytes(b"")
    log = folder / "masked.log"
    log.write_text(lane_log if lane_log is not None else (
        "$ /envs/pytom_tm/bin/pytom_match_template.py -t t.mrc --particle-diameter 130.000000\n"
        "$ /envs/pytom_tm/bin/pytom_extract_candidates.py -j /tmp/x/TS_X_job.json -n 3 "
        "-c 0.000000 --particle-diameter 80.000000 --tomogram-mask /tmp/x/TS_X_mask.mrc\n"))
    registry.add(masked.model_copy(update={"parameters": {
        **masked.parameters, "command_log_path": str(log)}}), replace=True)
    registry.add(unmasked.model_copy(update={"parameters": {
        **unmasked.parameters,
        "pytom_job_json_path": str(job),
        "pytom_scores_volume_path": str(volumes["scores"]) if kept else None,
        "pytom_angles_volume_path": str(volumes["angles"]) if kept else None,
        "pytom_whitening_filter_path": str(whitening)}}), replace=True)
    registry.commit(registry_path)

    record = tmp_path / "fake_record.json"
    fake = tmp_path / "pytom_extract_candidates.py"
    fake.write_text(FAKE.format(python=sys.executable, record=str(record), truth=str(truth)))
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    return project, lane, fake, record, mask, int(inside.sum())


def _run(project: Path, lane: Path, fake: Path, count: int = 50) -> int:
    return pick_count_extract.main([
        "--project", str(project), "--config", str(lane), "--scores-variant", "bin8-nomask",
        "--series", "TS_X", "--number-of-particles", str(count), "--executable", str(fake)])


def test_the_lane_s_extraction_is_repeated_with_its_mask_at_the_larger_count(tmp_path, capsys):
    project, lane, fake, record, mask, inside = _setup(tmp_path)
    assert inside > 50, "the truth must hold more picks in the mask than are asked for"

    assert _run(project, lane, fake) == 0

    seen = json.loads(record.read_text())
    argv = seen["argv"]
    assert argv[argv.index("-n") + 1] == "50"
    assert float(argv[argv.index("-c") + 1]) == 0.0
    assert float(argv[argv.index("--particle-diameter") + 1]) == 80.0
    # The lane's own mask, rebuilt: the same voxels.
    assert seen["mask_voxels"] == int(mask.sum())
    # The job points into the work folder, where the tomogram and the kept volumes are.
    assert seen["tomogram_exists"] and seen["volumes"] == [True, True]
    assert seen["job"]["tomogram_mask"] is None
    assert seen["job"]["whitening_filter"].endswith("unmasked_whitening_filter.npy")
    out = project / "pick-count"
    assert not list(out.glob(".work-*")), "the work folder is removed"
    star = out / "TS_X_bin8-from-bin8-nomask_n50_particles.star"
    xyz, score = pick_count_extract.read_star(star)
    assert len(xyz) == 50
    assert np.all(mask[xyz[:, 2].astype(int), xyz[:, 1].astype(int), xyz[:, 0].astype(int)])
    summary = json.loads((out / "TS_X_summary.json").read_text())
    assert summary["extracted"] == len(xyz) and summary["scores_descending"]
    check = summary["check_against_lane"]
    assert (check["lane_picks"], check["compared"], check["matched"]) == (3, 3, 3)
    assert check["median_score_difference"] == 0.0
    assert "3 of the lane's 3 picks among the first 3 (100.0%)" in capsys.readouterr().out


@pytest.mark.parametrize("lane_seed, warned", [(5, True), (9, False), (None, False)],
                         ids=["another seed", "the same seed", "no job on record"])
def test_the_check_says_when_the_two_searches_drew_different_seeds(
        tmp_path, capsys, lane_seed, warned):
    # Before 29 December 2026 every search drew its own random-phase seed, and then
    # only the strongest picks agree (P-12): the check alone read as a failure.
    project, lane, fake, _, _, _ = _setup(tmp_path)
    registry_path = project / "artifacts.json"
    registry = ArtifactRegistry.load(registry_path)
    unmasked = registry.get("TS_X:picks:full:pytom-match-pick:bin8-nomask")
    job = Path(str(unmasked.parameters["pytom_job_json_path"]))
    job.write_text(json.dumps({**json.loads(job.read_text()), "rng_seed": 9,
                               "random_phase_correction": True}))
    if lane_seed is not None:
        masked = registry.get("TS_X:picks:full:pytom-match-pick:bin8")
        lane_job = masked.path.parent / "masked_job.json"
        lane_job.write_text(json.dumps({"rng_seed": lane_seed, "random_phase_correction": True}))
        registry.add(masked.model_copy(update={"parameters": {
            **masked.parameters, "pytom_job_json_path": str(lane_job)}}), replace=True)
        registry.commit(registry_path)

    assert _run(project, lane, fake) == 0

    summary = json.loads((project / "pick-count" / "TS_X_summary.json").read_text())
    assert summary["random_phase_seeds"] == {"scores": 9, "lane": lane_seed}
    printed = capsys.readouterr().out
    assert ("random-phase seeds differ (9 and 5)" in printed) is warned


def test_a_second_run_does_not_write_over_the_first(tmp_path):
    project, lane, fake, *_ = _setup(tmp_path)
    assert _run(project, lane, fake) == 0
    with pytest.raises(SystemExit, match="already written"):
        _run(project, lane, fake)


def test_scores_that_were_not_kept_are_refused(tmp_path):
    project, lane, fake, *_ = _setup(tmp_path, kept=False)
    with pytest.raises(SystemExit, match="kept no pytom_scores_volume_path"):
        _run(project, lane, fake)


@pytest.mark.parametrize("log, refusal", [
    ("$ pytom_extract_candidates.py -j j.json -n 3 -c 0.000000 --particle-diameter 130.000000 "
     "--tomogram-mask m.mrc\n", "--particle-diameter 130"),
    ("$ pytom_extract_candidates.py -j j.json -n 3 --number-of-false-positives 1.0 "
     "--particle-diameter 80.000000 --tomogram-mask m.mrc\n", "-c None"),
    ("$ pytom_extract_candidates.py -j j.json -n 3 -c 0.000000 --particle-diameter 80.000000\n",
     "not with a tomogram mask"),
    ("$ pytom_extract_candidates.py -j j.json -n 3 -c 0.000000 --particle-diameter 80.000000 "
     "--tomogram-mask m.mrc --tophat-filter\n", "no top-hat filter"),
    ("nothing was run\n", "no pytom_extract_candidates command"),
])
def test_an_extraction_the_lane_did_not_make_is_refused(tmp_path, log, refusal):
    project, lane, fake, *_ = _setup(tmp_path, lane_log=log)
    with pytest.raises(SystemExit, match=refusal.replace("-", r"\-")):
        _run(project, lane, fake)


def test_the_cut_off_is_the_score_one_noise_peak_reaches():
    stats = {"std": 0.0507, "search_space": 1.07e13}
    cut = pick_count_extract.far_cut_off(stats)
    assert cut is not None
    # Independent of erfcinv: the expected count of noise peaks above it is one.
    assert stats["search_space"] * 0.5 * math.erfc(cut / (0.0507 * math.sqrt(2))) == \
        pytest.approx(1.0, rel=1e-6)
    # And the bisection reextract_candidates.py uses agrees.
    assert cut == pytest.approx(
        reextract_candidates._one_false_positive_z(stats["search_space"]) * 0.0507, rel=1e-6)
    assert pick_count_extract.far_cut_off({"std": 0.05}) is None


def test_the_check_counts_lane_picks_within_a_voxel():
    lane = np.array([[10.0, 10, 10], [20, 20, 20], [30, 30, 30], [40, 40, 40]])
    lane_score = np.array([0.9, 0.8, 0.7, 0.6])
    first = np.array([[10.0, 10, 11], [20, 20, 20], [33, 30, 30], [50, 50, 50]])
    first_score = np.array([0.91, 0.8, 0.7, 0.65])

    check = pick_count_extract.compare(first, first_score, lane, lane_score)

    assert (check["matched"], check["lane_picks"], check["compared"]) == (2, 4, 4)
    assert check["matched_share"] == 0.5
    assert check["median_score_difference"] == pytest.approx(0.005)


def test_relative_paths_reach_pytom_as_they_do_from_the_sbatch(tmp_path, monkeypatch):
    """The sbatch gives a relative --project and the registry records relative paths;
    pytom runs in the work folder, where those do not lead. All four tasks of job
    45609146 stopped on "-j got a file path that does not exist" (Munich,
    28 December 2026)."""
    project, lane, fake, record, _, _ = _setup(tmp_path)
    registry_path = project / "artifacts.json"
    registry = ArtifactRegistry.load(registry_path)
    unmasked = registry.get("TS_X:picks:full:pytom-match-pick:bin8-nomask")
    kept = ("pytom_job_json_path", "pytom_scores_volume_path", "pytom_angles_volume_path",
            "pytom_whitening_filter_path")
    registry.add(unmasked.model_copy(update={"parameters": {
        **unmasked.parameters,
        **{name: str(Path(unmasked.parameters[name]).relative_to(tmp_path))
           for name in kept}}}), replace=True)
    registry.commit(registry_path)
    monkeypatch.chdir(tmp_path)

    assert _run(project.relative_to(tmp_path), lane.relative_to(tmp_path), fake) == 0

    seen = json.loads(record.read_text())
    assert seen["tomogram_exists"] and seen["whitening_exists"]
    assert seen["volumes"] == [True, True]
    assert (project / "pick-count" / "TS_X_summary.json").is_file()

def test_a_task_leaves_a_lane_on_the_projects_other_series_free(tmp_path, monkeypatch):
    """submit_lanes refuses a lane while a job of its project runs on its series, and
    reads which series from the job's log. The header once named the series inside
    its project line, and a resume of gag-bin8-nomask's TS_54 was refused while the
    array ran on the other four (Munich, 28 December 2026)."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "pick_count_extract.py").write_text("")
    (root / "scripts" / "activate_env.sh").write_text(f"export CONDA_PREFIX={tmp_path}\n")
    pytom = tmp_path / "pytom"
    pytom.mkdir()
    (pytom / "pytom_extract_candidates.py").write_text("")
    shims = tmp_path / "bin"
    shims.mkdir()
    (shims / "python").symlink_to(sys.executable)
    env = {
        "PATH": f"{shims}:{os.environ['PATH']}", "SLURM_SUBMIT_DIR": str(root),
        "SLURM_JOB_NAME": "hiv5-pickcount", "SLURM_ARRAY_JOB_ID": "77",
        "SLURM_ARRAY_TASK_ID": "1", "PROJECT": "outputs/hiv5", "CONFIG": "lane.toml",
        "SCORES": "bin8-nomask", "COUNT": "10", "SERIES": "TS_01 TS_54",
        "PYTOMO_MP_DIR": str(pytom),
    }
    run = subprocess.run(["bash", str(ROOT / "scripts" / "pick_count.sbatch")], env=env,
                         capture_output=True, text=True, check=True)
    (root / "slurm-hiv5-pickcount-77_1.log").write_text(run.stdout)

    assert submit_lanes.log_header(root, "77_1") == {
        "project": "outputs/hiv5", "series": ["TS_54"]}
    monkeypatch.setattr(submit_lanes, "ROOT", root)  # the project's journal: none
    task = [{"id": "77_1", "name": "hiv5-pickcount", "state": "RUNNING"}]

    def lane(series: str) -> submit_lanes.Plan:
        return submit_lanes.Plan(config=Path("lane.toml"), project="outputs/hiv5",
                                 series=(series,), stages=())

    assert submit_lanes.busy({}, lane("TS_01"), task, root=root) == []
    (refused,) = submit_lanes.busy({}, lane("TS_54"), task, root=root)
    assert "works on TS_54" in refused
