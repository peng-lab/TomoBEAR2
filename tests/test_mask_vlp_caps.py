"""scripts/mask_vlp_caps.py on a synthetic VLP whose segmentation misses the caps."""

from __future__ import annotations

import json
import math
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
import zarr

from tomobear.artifacts import ArtifactRegistry
from tomobear.backends.picking import _dilate, tomogram_search_mask
from tomobear.models import Artifact, ArtifactKind, AxisOrder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import mask_vlp_caps  # noqa: E402

SHAPE = (100, 100, 100)  # (z, y, x)
CENTRE = np.array([50.0, 50.0, 50.0])  # (x, y, z)
VOXEL = 10.0  # A: a membrane radius of 40 px is 400 A, a VLP's size
MEMBRANE_R = 40.0
LAYER_R = 35.0  # 5 px under the membrane, inside a 7 px dilation at the equator
DILATION = 7
CAP_DEG = 40.0  # the segmentation holds no membrane nearer a pole than this
OPTIONS = {"voxel_size": VOXEL, "layer_window_angstrom": (-150.0, -20.0),
           "shell_half_width_angstrom": 30.0, "lattice_spacing_angstrom": 50.0}


def _membrane(cap_deg: float = CAP_DEG) -> np.ndarray:
    z, y, x = np.indices(SHAPE, dtype=np.float64)
    relative = np.stack([x - CENTRE[0], y - CENTRE[1], z - CENTRE[2]], axis=-1)
    radius = np.linalg.norm(relative, axis=-1)
    return (np.abs(radius - MEMBRANE_R) <= 1.5) & (mask_vlp_caps.polar_deg(relative) >= cap_deg)


def _mask(membrane: np.ndarray) -> np.ndarray:
    return _dilate(membrane.astype(np.float32), DILATION) > 0


def _lattice(radius: float = LAYER_R, spacing: float = 5.0) -> np.ndarray:
    """Points on a sphere about `spacing` apart, (x, y, z)."""

    count = int(round(4 * math.pi * radius ** 2 / (math.sqrt(3) / 2 * spacing ** 2)))
    index = np.arange(count) + 0.5
    z = 1 - 2 * index / count
    rho = np.sqrt(1 - z ** 2)
    phi = index * math.pi * (3 - math.sqrt(5))
    return CENTRE + radius * np.column_stack([rho * np.cos(phi), rho * np.sin(phi), z])


def _noise(count: int = 400, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0, SHAPE[0] - 1, size=(count, 3))


def _picks(with_caps: bool) -> tuple[np.ndarray, np.ndarray]:
    lattice = _lattice()
    if not with_caps:
        lattice = lattice[mask_vlp_caps.polar_deg(lattice - CENTRE) >= CAP_DEG]
    noise = _noise()
    xyz = np.vstack([lattice, noise])
    score = np.concatenate([np.full(len(lattice), 0.3), np.full(len(noise), 0.1)])
    return xyz, score


def test_a_sphere_is_fitted_to_its_shell():
    centre, radius, rms = mask_vlp_caps.fit_sphere(_lattice(radius=30.0) + np.array([1, -2, 3]))
    assert np.allclose(centre, CENTRE + np.array([1, -2, 3]), atol=1e-6)
    assert radius == pytest.approx(30.0, abs=1e-6) and rms < 1e-6


def test_the_lattice_the_mask_drops_at_the_poles_stands_out_from_chance():
    membrane = _membrane()
    xyz, score = _picks(with_caps=True)
    result = mask_vlp_caps.measure(xyz, score, _mask(membrane), membrane, **OPTIONS)

    assert [round(sphere["radius_px"]) for sphere in result["spheres"]] == [40]
    assert result["layer_offset_px"] == pytest.approx(LAYER_R - MEMBRANE_R, abs=1.0)
    rows = result["by_polar_angle"]
    # The cause and its consequence, by angle from the beam: no membrane segmented
    # at the poles, so the grown mask does not reach the layer there.
    assert rows[0]["membrane_segmented"] == 0 and rows[-1]["membrane_segmented"] > 0.3
    assert rows[0]["mask_covers_shell"] < 0.1 and rows[-1]["mask_covers_shell"] > 0.9
    near_pole = mask_vlp_caps.polar_deg(_lattice() - CENTRE) < 20
    assert result["outside_at_pole"] >= near_pole.sum()
    assert result["outside_at_pole_z"] > 10
    assert result["share_at_lattice_spacing"]["outside_on_shell"] > 0.7
    assert result["median_score"]["outside_at_pole"] == pytest.approx(0.3)


def test_without_a_lattice_at_the_poles_the_outside_is_chance():
    membrane = _membrane()
    xyz, score = _picks(with_caps=False)
    result = mask_vlp_caps.measure(xyz, score, _mask(membrane), membrane, **OPTIONS)

    assert abs(result["outside_at_pole_z"]) < 3
    assert result["outside_at_pole"] < 15


def test_a_mask_that_reaches_the_poles_drops_nothing_there():
    # The segmentation holds the whole sphere: the same picks are all inside.
    membrane = _membrane(cap_deg=0.0)
    xyz, score = _picks(with_caps=True)
    result = mask_vlp_caps.measure(xyz, score, _mask(membrane), membrane, **OPTIONS)

    assert result["by_polar_angle"][0]["mask_covers_shell"] > 0.9
    assert result["outside_at_pole"] < 5


def test_picks_spread_evenly_over_the_voxels_meet_the_chance_counts():
    # The null itself: picks on every voxel alike put on the layer, inside and
    # outside the mask, what the chance columns say. A cap of 55 deg leaves the
    # layer uncovered past 30 deg too, so the pole count has neighbours to leak into.
    membrane = _membrane(cap_deg=55.0)
    xyz = np.random.default_rng(2).integers(0, SHAPE[0], size=(60_000, 3)).astype(float)
    result = mask_vlp_caps.measure(xyz, np.zeros(len(xyz)), _mask(membrane), membrane,
                                   **OPTIONS, layer_offset_angstrom=-50.0)
    rows = result["by_polar_angle"]
    assert rows[3]["shell_voxels_out"] > 0
    assert result["outside_at_pole"] == sum(row["picks_out"] for row in rows[:3])
    assert result["outside_at_pole_expected"] > 100
    found_in = sum(row["picks_in"] for row in rows)
    expected_in = sum(row["expected_in"] for row in rows)
    for z in (result["outside_on_shell_z"], result["outside_at_pole_z"],
              (found_in - expected_in) / math.sqrt(expected_in)):
        assert abs(z) < 3.5


def test_too_few_picks_for_the_layer_are_refused_rather_than_guessed():
    with pytest.raises(ValueError, match="too few to find the layer"):
        mask_vlp_caps.layer_offset_px(np.array([-5.0] * 3), (-15.0, -2.0))


def test_a_component_no_sphere_fits_is_named_and_left_out():
    membrane = _membrane()
    membrane[2:6, 2:20, 2:98] = True  # a slab clear of the sphere: no sphere fits it
    spheres, rejected = mask_vlp_caps.membrane_spheres(
        membrane, min_voxels=500, min_radius_px=25, max_radius_px=150, max_rms_fraction=0.1)
    assert [round(sphere.radius_px) for sphere in spheres] == [40]
    assert len(rejected) == 1 and ("rms" in rejected[0].reason or "radius" in rejected[0].reason)


# --- From a project --------------------------------------------------------------------


def _star(path: Path, xyz: np.ndarray, score: np.ndarray) -> None:
    rows = "\n".join(f"{x:.2f} {y:.2f} {z:.2f} {s:.4f}"
                     for (x, y, z), s in zip(xyz, score, strict=True))
    path.write_text("data_particles\n\nloop_\n_rlnCoordinateX #1\n_rlnCoordinateY #2\n"
                    f"_rlnCoordinateZ #3\n_rlnLCCmax #4\n{rows}\n")


def _project(tmp_path: Path, *, coverage_shift: float = 0.0,
             unmasked_segmentation: bool = False) -> tuple[Path, Path]:
    project = tmp_path / "project"
    folder = project / "tomograms" / "TS_X"
    folder.mkdir(parents=True)
    tomogram = Artifact(
        id="TS_X:tomogram:full:bin8", variant="bin8", kind=ArtifactKind.TOMOGRAM,
        path=folder / "tomogram.zarr", shape=SHAPE, dtype="float32",
        axis_order=AxisOrder.ZYX, pixel_spacing_angstrom=VOXEL, binning=8,
        parameters={"tilt_series_id": "TS_X", "tomogram_branch": "full"})
    store = zarr.open(folder / "membranes.zarr", mode="w", shape=SHAPE, dtype=np.float32)
    store[:] = _membrane().astype(np.float32)
    segmentation = Artifact(
        id="TS_X:segmentation:membrain-seg:bin8", variant="bin8",
        kind=ArtifactKind.SEGMENTATION, path=folder / "membranes.zarr",
        parent_ids=[tomogram.id], parameters={"tilt_series_id": "TS_X"})
    coverage = float(tomogram_search_mask(segmentation, tomogram=tomogram,
                                          dilation_px=DILATION).mean())
    picks = project / "picks" / "TS_X"
    picks.mkdir(parents=True)
    xyz, score = _picks(with_caps=True)
    _star(picks / "masked.star", xyz[:5], score[:5])
    _star(picks / "unmasked.star", xyz, score)
    common = {"backend": "pytom-match-pick", "tilt_series_id": "TS_X",
              "tomogram_branch": "full", "input_tomogram_id": tomogram.id}
    masked = Artifact(
        id="TS_X:picks:full:pytom-match-pick:bin8", variant="bin8", kind=ArtifactKind.PICKS,
        path=picks / "masked.star", pixel_spacing_angstrom=VOXEL, parent_ids=[tomogram.id],
        parameters={**common, "segmentation_id": segmentation.id,
                    "tomogram_mask_coverage": coverage + coverage_shift})
    unmasked = Artifact(
        id="TS_X:picks:full:pytom-match-pick:bin8-nomask", variant="bin8-nomask",
        kind=ArtifactKind.PICKS, path=picks / "unmasked.star", pixel_spacing_angstrom=VOXEL,
        parent_ids=[tomogram.id],
        parameters={**common, "segmentation_id": (segmentation.id if unmasked_segmentation
                                                  else None)})
    registry = ArtifactRegistry.empty()
    registry.extend([tomogram, segmentation, masked, unmasked])
    registry.write(project / "artifacts.json")

    config = tomllib.loads((ROOT / "configs" / "lanes" / "gag5-bin8.toml").read_text())
    lane = tmp_path / "lane.toml"
    text = (ROOT / "configs" / "lanes" / "gag5-bin8.toml").read_text()
    text = text.replace('series = ["TS_01", "TS_03", "TS_43", "TS_45", "TS_54"]',
                        'series = ["TS_X"]')
    text = text.replace(f"segmentation_mask_dilation_px = "
                        f"{config['pick']['segmentation_mask_dilation_px']}",
                        f"segmentation_mask_dilation_px = {DILATION}")
    lane.write_text(text)
    return project, lane


def _main(monkeypatch, project: Path, lane: Path, *extra: str) -> int:
    monkeypatch.setattr(sys, "argv", [
        "mask_vlp_caps.py", "--project", str(project), "--config", str(lane),
        "--unmasked", "bin8-nomask", "--layer-window-angstrom", "-150", "-20",
        "--shell-half-width-angstrom", "30", "--lattice-spacing-angstrom", "50", *extra])
    return mask_vlp_caps.main()


def test_the_project_run_prints_the_readout_and_writes_its_tables(tmp_path, monkeypatch, capsys):
    project, lane = _project(tmp_path)
    table, document = tmp_path / "picks.tsv", tmp_path / "caps.json"
    assert _main(monkeypatch, project, lane, "--table", str(table), "--json", str(document)) == 0
    out = capsys.readouterr().out
    assert "TS_X: " in out and "grown by 7 px" in out and "within 30 deg of a pole" in out
    rows = table.read_text().splitlines()
    assert rows[0].split("\t")[:3] == ["series", "row", "x"]
    assert len(rows) == 1 + len(_picks(with_caps=True)[0])
    saved = json.loads(document.read_text())
    assert saved["TS_X"]["outside_at_pole_z"] > 10


def test_a_mask_the_search_did_not_use_is_refused(tmp_path, monkeypatch):
    project, lane = _project(tmp_path, coverage_shift=0.01)
    with pytest.raises(SystemExit, match="not the one the search used"):
        _main(monkeypatch, project, lane)


def test_picks_searched_inside_a_mask_are_refused_as_the_unmasked_search(tmp_path, monkeypatch):
    project, lane = _project(tmp_path, unmasked_segmentation=True)
    with pytest.raises(SystemExit, match="not a search without a mask"):
        _main(monkeypatch, project, lane)
