"""scripts/show_map.py draws a map the way it says, and writes nowhere else."""

from __future__ import annotations

import sys
from pathlib import Path

import mrcfile
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import show_map  # noqa: E402


@pytest.fixture
def previews(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(show_map, "PREVIEWS", tmp_path / "previews")
    return tmp_path / "previews"


def _write(path: Path, volume: np.ndarray, axes: tuple[int, int, int] = (1, 2, 3)) -> Path:
    """`volume` is (z, y, x); `axes` the header's mapc, mapr, maps."""

    path.parent.mkdir(parents=True, exist_ok=True)
    stored = volume.transpose([3 - axis for axis in reversed(axes)])
    with mrcfile.new(path, overwrite=True) as handle:
        handle.set_data(np.ascontiguousarray(stored, dtype=np.float32))
        handle.voxel_size = 15.2
        handle.header.mapc, handle.header.mapr, handle.header.maps = axes
    return path


def _spot() -> np.ndarray:
    volume = np.zeros((48, 40, 44), np.float32)
    volume[20:29, 30:39, 4:12] = 1.0  # high y, low x, about the middle z
    return volume


@pytest.mark.parametrize("axes", [(1, 2, 3), (3, 2, 1), (2, 1, 3), (2, 3, 1)])
def test_sections_stand_as_said_whatever_the_axis_order(tmp_path: Path, axes) -> None:
    volume, spacing = show_map.read(_write(tmp_path / "a.mrc", _spot(), axes))
    np.testing.assert_array_equal(volume, _spot())
    assert spacing == pytest.approx(15.2)
    picture, chosen = show_map.draw(volume)
    pixels = np.asarray(picture)[:, :, 0]
    side = 48 * 4 + show_map.GAP
    central = pixels[:40 * 4, :44 * 4]
    bright = np.argwhere(central == 255)
    # y runs upwards: rows 39 - 38 to 39 - 30; x rightwards: columns 4 to 11.
    assert (bright.min(0) // 4).tolist() == [1, 4] and (bright.max(0) // 4).tolist() == [9, 11]
    assert chosen == [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 46]
    for index, z in enumerate(chosen, start=4):  # the spot shows in its own sections only
        top, left = index // 4 * side, index % 4 * side
        shown = (pixels[top:top + 40 * 4, left:left + 44 * 4] == 255).any()
        assert shown == (20 <= z < 29)


def test_two_runs_averages_of_one_name_get_two_pictures(
        tmp_path: Path, previews: Path, capsys: pytest.CaptureFixture[str]) -> None:
    maps = [_write(tmp_path / run / "mra" / "x" / "ite_0005" / "average_1.mrc", _spot())
            for run in ("one", "two")]
    assert show_map.main([str(path) for path in maps]) == 0
    written = sorted(previews.iterdir())
    assert len(written) == 2 and all(Image.open(path).size == (784, 980) for path in written)
    out = capsys.readouterr().out
    assert all(str(path) in out for path in written)
    assert "box (x, y, z): 44 x 40 x 48, 15.20 A/voxel" in out


def test_what_is_no_small_map_is_refused_and_the_rest_drawn(
        tmp_path: Path, previews: Path, capsys: pytest.CaptureFixture[str]) -> None:
    large = _write(tmp_path / "large.mrc", np.zeros((2, 2, 401), np.float32))
    text = tmp_path / "text.mrc"
    text.write_text("not a map")
    good = _write(tmp_path / "good.mrc", _spot())
    assert show_map.main([str(large), str(text), str(tmp_path / "none.mrc"), str(good)]) == 1
    assert len(list(previews.iterdir())) == 1
    said = capsys.readouterr().err
    assert "larger than the 400" in said and "text.mrc" in said and "none.mrc" in said
