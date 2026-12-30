"""scripts/rotational_symmetry.py: where a map's n-fold axis runs, and the map moved
onto the box's axis for an MRA's 'map' seed (--centred-out, 30 December 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

import mrcfile
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import rotational_symmetry  # noqa: E402

BOX = 24


def _sixfold(offset: tuple[float, float]) -> np.ndarray:
    """Six blobs about an axis along z through the box centre + (ox, oy), on two rings
    turned 20 deg apart so that the map has no mirror; the centre is N // 2, the
    script's and Dynamo's."""

    z, y, x = np.indices((BOX,) * 3, dtype=float) - BOX // 2
    volume = np.zeros((BOX,) * 3)
    for k in range(6):
        for radius, height, turn in ((5.0, -2.0, 0.0), (3.0, 3.0, 20.0)):
            angle = np.deg2rad(60.0 * k + turn)
            cx = offset[0] + radius * np.cos(angle)
            cy = offset[1] + radius * np.sin(angle)
            volume += np.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - height) ** 2) / 2.0)
    return volume


def _sphere() -> np.ndarray:
    z, y, x = np.indices((BOX,) * 3, dtype=float) - BOX // 2
    return np.sqrt(x * x + y * y + z * z) < 10


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


def test_the_centred_map_is_the_map_built_on_the_box_axis() -> None:
    """Moving by the offset alone, without the fit: the map of an axis off the centre,
    moved by (-ox, -oy), is the one built with its axis through the centre, and moved
    the other way it is not."""

    offset = (0.7, -0.45)
    off_axis = _sixfold(offset)
    on_axis = _sixfold((0.0, 0.0))

    assert _correlation(rotational_symmetry.centred(off_axis, offset), on_axis) > 0.9999
    wrong_way = rotational_symmetry.centred(off_axis, (-offset[0], -offset[1]))
    assert _correlation(wrong_way, on_axis) < 0.99


def test_the_fit_finds_the_axis_and_finds_none_once_the_map_is_centred() -> None:
    offset = (0.7, -0.45)
    inside = _sphere()
    _, peaks, _ = rotational_symmetry.angle_sets(6)

    axis, _ = rotational_symmetry.fit_axis(_sixfold(offset), inside, peaks)
    assert axis[:2] == pytest.approx(offset, abs=0.05)

    moved = rotational_symmetry.centred(_sixfold(offset), (axis[0], axis[1]))
    again, _ = rotational_symmetry.fit_axis(moved, inside, peaks)
    assert again[:2] == pytest.approx((0.0, 0.0), abs=0.05)


def test_centred_out_writes_the_map_with_its_voxel_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "start.mrc"
    with mrcfile.new(source) as handle:
        handle.set_data(_sixfold((0.7, -0.45)).astype(np.float32))
        handle.voxel_size = 5.4
    mask = tmp_path / "mask.mrc"
    with mrcfile.new(mask) as handle:
        handle.set_data(_sphere().astype(np.float32))
    out = tmp_path / "start_centred.mrc"

    monkeypatch.setattr(sys, "argv", ["rotational_symmetry.py", "--map", str(source),
                                      "--mask", str(mask), "--centred-out", str(out)])
    rotational_symmetry.main()

    with mrcfile.open(out) as handle:
        assert float(handle.voxel_size.x) == pytest.approx(5.4)
        written = np.array(handle.data, dtype=float)
    assert _correlation(written, _sixfold((0.0, 0.0))) > 0.999
    assert "measure it again to check" in capsys.readouterr().out


def test_centred_out_takes_one_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["rotational_symmetry.py", "--map", "a.mrc", "--map",
                                      "b.mrc", "--mask", "m.mrc", "--centred-out",
                                      str(tmp_path / "c.mrc")])
    with pytest.raises(SystemExit):
        rotational_symmetry.main()
