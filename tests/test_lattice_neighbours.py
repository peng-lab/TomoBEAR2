"""scripts/lattice_neighbours.py on synthetic lattices, packings with no lattice in
them, pytom's z doubles, and poses that do and do not turn with the lattice."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from tomobear.artifacts import ArtifactRegistry
from tomobear.models import Artifact, ArtifactKind
from tomobear.rotations import matrix_to_relion_euler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lattice_neighbours as ln  # noqa: E402

A = 10.0  # px: the default 78 A spacing at 7.8 A/px
VOXEL = 7.8


def _turn(axis: np.ndarray, degrees: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    t = math.radians(degrees)
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * (k @ k)


TILTED = _turn(np.array([1.0, 2.0, 0.5]), 50.0)


def _hexagonal(rows: int = 24, cols: int = 24, *, turn_deg: float = 0.0,
               jitter: float = 0.0, seed: int = 0) -> np.ndarray:
    """A flat hexagonal patch A apart in the xy plane at z = 50, (x, y, z)."""

    i, j = np.meshgrid(np.arange(cols), np.arange(rows))
    x = A * (i + 0.5 * (j % 2))
    y = A * math.sqrt(3) / 2 * j
    flat = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    points = flat @ _turn(np.array([0.0, 0.0, 1.0]), turn_deg).T + [200.0, 200.0, 50.0]
    if jitter:
        points += np.random.default_rng(seed).normal(0.0, jitter, points.shape)
    return points


def _packing(count: int = 2000, *, min_distance: float = 5.5, seed: int = 3) -> np.ndarray:
    """Points at random on a plane at the lattice's density, min_distance apart:
    no lattice. Built here, not with the script's own reference."""

    density = 1.0 / (math.sqrt(3) / 2 * A * A)
    side = math.sqrt(count / density)
    rng = np.random.default_rng(seed)
    kept: list[np.ndarray] = []
    while len(kept) < count:
        candidate = rng.uniform(0.0, side, 2)
        if all(float(np.sum((candidate - other) ** 2)) >= min_distance ** 2 for other in kept):
            kept.append(candidate)
    flat = np.array(kept)
    return np.column_stack([flat + 100.0, np.full(count, 50.0)])


def _picks(xyz: np.ndarray, score: np.ndarray | None = None,
           matrices: np.ndarray | None = None) -> ln.Picks:
    return ln.Picks(xyz, np.full(len(xyz), np.nan) if score is None else score, matrices)


def _star(path: Path, xyz: np.ndarray, score: np.ndarray | None = None,
          matrices: np.ndarray | None = None) -> None:
    columns = ["rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ"]
    if matrices is not None:
        columns += ["rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"]
    if score is not None:
        columns.append("rlnLCCmax")
    lines = ["data_particles", "", "loop_"]
    lines += [f"_{name} #{number}" for number, name in enumerate(columns, start=1)]
    for row in range(len(xyz)):
        values = [f"{value:.3f}" for value in xyz[row]]
        if matrices is not None:
            values += [f"{angle:.6f}" for angle in matrix_to_relion_euler(matrices[row])]
        if score is not None:
            values.append(f"{score[row]:.6f}")
        lines.append(" ".join(values))
    path.write_text("\n".join(lines) + "\n")


# --- What a lattice and a packing without one look like ------------------------------


def test_a_lattice_peaks_at_its_spacing_and_its_angles():
    result = ln.measure(_hexagonal(jitter=0.3), spacing_px=A)
    assert abs(result["peak_distance_px"] - A) <= 0.1 * A
    assert result["angles_near_lattice"] > 0.95
    # 22 x 22 of the 24 x 24 picks are inside the patch, with all six neighbours.
    assert result["at_least_k"][6] > 0.75
    assert result["close_pairs"] == 0


def test_a_lattice_stands_out_from_its_reference_and_a_packing_does_not():
    lattice = ln.read_series("lattice", "test", _picks(_hexagonal(jitter=0.3)), voxel=VOXEL,
                             spacing_angstrom=A * VOXEL, min_distance_px=5.5)
    packing = ln.read_series("packing", "test", _picks(_packing()), voxel=VOXEL,
                             spacing_angstrom=A * VOXEL, min_distance_px=5.5)
    assert lattice.data["angles_near_lattice"] - lattice.reference["angles_near_lattice"] > 0.4
    assert (lattice.data["mean_shell_neighbours"]
            > 1.5 * lattice.reference["mean_shell_neighbours"])
    assert abs(packing.data["angles_near_lattice"]
               - packing.reference["angles_near_lattice"]) < 0.06
    assert packing.data["mean_shell_neighbours"] == pytest.approx(
        packing.reference["mean_shell_neighbours"], rel=0.15)


def test_the_reference_is_as_dense_as_the_picks_and_kept_as_far_apart():
    reading = ln.read_series("lattice", "test", _picks(_hexagonal()), voxel=VOXEL,
                             spacing_angstrom=A * VOXEL, min_distance_px=5.5)
    assert reading.reference_full
    assert reading.reference["within_two_spacings_per_pick"] == pytest.approx(
        reading.data["within_two_spacings_per_pick"], rel=0.05)
    assert reading.reference["nearest_pair_px"] >= 5.5


def test_without_a_minimum_distance_the_nearest_pair_stands_in():
    reading = ln.read_series("lattice", "test", _picks(_hexagonal()), voxel=VOXEL,
                             spacing_angstrom=A * VOXEL, min_distance_px=None)
    assert reading.min_distance_px == pytest.approx(A)
    assert "nearest pair" in reading.min_distance_from


def test_a_lattice_turned_in_space_reads_the_same():
    flat = _hexagonal(jitter=0.3)
    turned = (flat - flat.mean(axis=0)) @ TILTED.T + 300.0
    one, other = ln.measure(flat, spacing_px=A), ln.measure(turned, spacing_px=A)
    for key in ("peak_distance_px", "angles_near_lattice", "mean_shell_neighbours"):
        assert one[key] == pytest.approx(other[key])


@pytest.mark.parametrize("turn_deg", [0.0, 90.0])
def test_pairs_on_one_xy_are_counted_with_their_dz_and_lie_nearer_than_the_shell(turn_deg):
    lattice = _hexagonal(12, 12, turn_deg=turn_deg)
    doubled = lattice[::4] + [0.0, 0.0, 5.0]
    reading = ln.read_series("doubles", "test", _picks(np.vstack([lattice, doubled])),
                             voxel=VOXEL, spacing_angstrom=A * VOXEL, min_distance_px=5.0)
    assert reading.stacked["pairs"] == len(doubled)
    assert reading.stacked["dz_px"] == {5: len(doubled)}
    assert reading.data["close_pairs"] == len(doubled)
    assert int(reading.stacked["picks"].sum()) == 2 * len(doubled)


# --- The template frame ---------------------------------------------------------------


def _tilted_lattice() -> np.ndarray:
    flat = _hexagonal(jitter=0.2)
    return (flat - flat.mean(axis=0)) @ TILTED.T + 300.0


def _frame(matrices: np.ndarray) -> dict:
    xyz = _tilted_lattice()
    data = ln.measure(xyz, spacing_px=A)
    frame = ln.template_frame(_picks(xyz, matrices=matrices), data["pairs"], data["vectors"],
                              spacing_px=A)
    assert frame is not None
    return frame


def test_poses_that_turn_with_the_lattice_put_it_in_one_plane_six_fold():
    count = len(_tilted_lattice())
    frame = _frame(np.repeat(TILTED[None], count, axis=0))
    assert frame["normal"] == "z"
    assert frame["in_plane_share"]["z"] > 0.97
    assert frame["in_plane_share"]["x"] < 0.5 and frame["in_plane_share"]["y"] < 0.5
    assert frame["sixfold_order"] > 0.9


def test_the_lattice_normal_is_read_off_whichever_template_axis_carries_it():
    # Template x along the lattice's normal: the plane across x holds the lattice.
    x_to_z = _turn(np.array([0.0, 1.0, 0.0]), -90.0)
    assert np.allclose(x_to_z @ [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    count = len(_tilted_lattice())
    frame = _frame(np.repeat((TILTED @ x_to_z)[None], count, axis=0))
    assert frame["normal"] == "x"
    assert frame["in_plane_share"]["x"] > 0.97
    assert frame["sixfold_order"] > 0.9


def test_poses_turned_at_random_in_the_plane_keep_it_but_lose_the_six_fold():
    count = len(_tilted_lattice())
    rng = np.random.default_rng(5)
    matrices = np.array([TILTED @ _turn(np.array([0.0, 0.0, 1.0]), angle)
                         for angle in rng.uniform(0.0, 360.0, count)])
    frame = _frame(matrices)
    assert frame["normal"] == "z" and frame["in_plane_share"]["z"] > 0.97
    assert frame["sixfold_order"] < 4 * frame["sixfold_by_chance"]


def test_poses_at_random_hold_the_neighbours_in_no_plane():
    count = len(_tilted_lattice())
    rng = np.random.default_rng(6)
    matrices = np.array([_turn(rng.normal(size=3), angle)
                         for angle in rng.uniform(0.0, 180.0, count)])
    frame = _frame(matrices)
    for axis in ln.AXES:
        assert abs(frame["in_plane_share"][axis] - frame["evenly"]) < 0.06


def test_picks_without_poses_have_no_template_frame():
    xyz = _hexagonal()
    data = ln.measure(xyz, spacing_px=A)
    assert ln.template_frame(_picks(xyz), data["pairs"], data["vectors"], spacing_px=A) is None


def test_poses_read_from_a_star_file_are_the_ones_written(tmp_path):
    xyz = _tilted_lattice()[:20]
    rng = np.random.default_rng(7)
    matrices = np.array([_turn(rng.normal(size=3), angle)
                         for angle in rng.uniform(0.0, 180.0, len(xyz))])
    _star(tmp_path / "picks.star", xyz, np.linspace(1.0, 0.1, len(xyz)), matrices)
    picks = ln.read_picks(tmp_path / "picks.star")
    assert picks.matrices is not None
    assert np.allclose(picks.matrices, matrices, atol=1e-5)
    assert np.allclose(picks.xyz, xyz, atol=1e-3)


# --- Scores ---------------------------------------------------------------------------


def test_score_quartiles_come_best_first():
    lattice = _hexagonal(12, 12)
    lonely = np.random.default_rng(8).uniform(0.0, 1.0, (len(lattice), 3)) * 2000.0 + 1000.0
    score = np.concatenate([np.full(len(lattice), 0.5), np.full(len(lonely), 0.1)])
    reading = ln.read_series("scores", "test", _picks(np.vstack([lattice, lonely]), score),
                             voxel=VOXEL, spacing_angstrom=A * VOXEL, min_distance_px=5.0)
    rows = reading.quartiles
    assert [row["lowest_score"] for row in rows] == sorted(
        (row["lowest_score"] for row in rows), reverse=True)
    assert rows[0]["mean_shell_neighbours"] > 3 and rows[-1]["mean_shell_neighbours"] == 0


def test_picks_without_scores_have_no_quartiles():
    assert ln.by_score_quartile(np.full(10, np.nan), np.zeros(10, dtype=int)) == []


# --- The command ----------------------------------------------------------------------


def _main(monkeypatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["lattice_neighbours.py", *arguments])
    return ln.main()


def test_a_star_run_prints_the_readout_and_writes_its_files(tmp_path, monkeypatch, capsys):
    star = tmp_path / "TS_Y.star"
    xyz = _hexagonal(12, 12)
    _star(star, xyz, np.linspace(1.0, 0.1, len(xyz)),
          np.repeat(np.eye(3)[None], len(xyz), axis=0))
    table, document, figure = tmp_path / "n.tsv", tmp_path / "n.json", tmp_path / "n.pdf"
    assert _main(monkeypatch, "--star", str(star), "--voxel-size", "5.4",
                 "--extract-diameter-angstrom", "80", "--lattice-spacing-angstrom", "54",
                 "--table", str(table), "--json", str(document), "--plot", str(figure)) == 0
    out = capsys.readouterr().out
    assert "TS_Y: 144 picks" in out and "six-fold order" in out
    assert "picks kept 8.0 px apart (pytom's extraction radius + 1 voxel)" in out
    rows = table.read_text().splitlines()
    assert rows[0].split("\t") == ["series", "row", "x", "y", "z", "score", "shell_neighbours",
                                   "nearer_than_shell", "same_xy"]
    assert len(rows) == 1 + len(xyz)
    saved = json.loads(document.read_text())
    assert saved["TS_Y"]["min_distance_px"] == 8
    assert saved["TS_Y"]["template_frame"]["normal"] == "z"
    assert figure.read_bytes().startswith(b"%PDF")


def test_two_star_files_are_summed_at_the_end(tmp_path, monkeypatch, capsys):
    for name in ("a", "b"):
        _star(tmp_path / f"{name}.star", _hexagonal(8, 8))
    assert _main(monkeypatch, "--star", str(tmp_path / "a.star"), "--star",
                 str(tmp_path / "b.star"), "--voxel-size", str(VOXEL)) == 0
    assert "all 2 series: 128 picks" in capsys.readouterr().out


@pytest.mark.parametrize("arguments, message", [
    (["--star", "x.star"], "needs --voxel-size"),
    (["--star", "x.star", "--voxel-size", "0"], "needs --voxel-size"),
    (["--star", "x.star", "--voxel-size", "5", "--config", "c.toml"], "no --config"),
    (["--project", "p"], "needs --config"),
    (["--star", "x.star", "--voxel-size", "5", "--lattice-spacing-angstrom", "0"],
     "spacing-angstrom must be above 0"),
    (["--star", "x.star", "--voxel-size", "5", "--extract-diameter-angstrom", "-1"],
     "diameter-angstrom must be above 0"),
])
def test_arguments_that_cannot_be_read_are_refused(monkeypatch, capsys, arguments, message):
    with pytest.raises(SystemExit):
        _main(monkeypatch, *arguments)
    assert message in capsys.readouterr().err


def test_a_single_pick_is_refused(tmp_path, monkeypatch):
    _star(tmp_path / "one.star", np.array([[1.0, 2.0, 3.0]]))
    with pytest.raises(SystemExit, match="no pair to read"):
        _main(monkeypatch, "--star", str(tmp_path / "one.star"), "--voxel-size", "5")


def test_a_project_run_reads_the_lanes_picks_and_extraction_diameter(tmp_path, monkeypatch,
                                                                       capsys):
    project = tmp_path / "project"
    (project / "picks").mkdir(parents=True)
    star = project / "picks" / "TS_X.star"
    _star(star, _hexagonal(12, 12), np.linspace(1.0, 0.1, 144))
    picks = Artifact(
        id="TS_X:picks:full:pytom-match-pick:bin8", variant="bin8", kind=ArtifactKind.PICKS,
        path=star, pixel_spacing_angstrom=5.4,
        parameters={"backend": "pytom-match-pick", "tilt_series_id": "TS_X",
                    "tomogram_branch": "full"})
    registry = ArtifactRegistry.empty()
    registry.extend([picks])
    registry.write(project / "artifacts.json")
    lane = tmp_path / "lane.toml"
    text = (ROOT / "configs" / "lanes" / "gag5-bin8.toml").read_text()
    lane.write_text(text.replace('series = ["TS_01", "TS_03", "TS_43", "TS_45", "TS_54"]',
                                 'series = ["TS_X"]'))
    assert _main(monkeypatch, "--project", str(project), "--config", str(lane)) == 0
    out = capsys.readouterr().out
    assert "TS_X: 144 picks (TS_X:picks:full:pytom-match-pick:bin8), 5.4 A/px" in out
    # gag5-bin8 extracts with 80 A: int(40 / 5.4) + 1 = 8 px.
    assert "picks kept 8.0 px apart" in out
