#!/usr/bin/env python3
"""Draw a small map (a class average, a template, a mask) as a PNG that can be looked at.

    python3 scripts/show_map.py outputs/ryr1/mra/bin8-ssn-i5/ite_0009/average_1.mrc
    python3 scripts/show_map.py <map.mrc> <another.mrc> ...

For the assistant, which can open a picture file but not an MRC: on 29 December 2026 it
wrote its own Python to draw one class average, three times over, asked the person each
time, and after two of them still had not seen it.

One PNG a map: its central XY, XZ and YZ sections in the top row, then up to 16 z
sections evenly over the box, by rows. One grey scale for the whole picture, the 1st to
99th percentile of the map, low values dark, y and z upwards. What is printed says which
section is where. A picture is an impression, not a measurement.

It writes only into this clone's outputs/map-previews, and takes no other place. A map
with a side over 400 voxels, a tomogram say, is refused: the page and the PDF report
show those.
Exit status: 0 when every map was drawn, 1 when one was not.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
from pathlib import Path

import mrcfile  # type: ignore[import-untyped]
import numpy as np
from PIL import Image

from tomobear.reports.imaging import display_range

ROOT = Path(__file__).resolve().parents[1]
PREVIEWS = ROOT / "outputs" / "map-previews"
LARGEST_SIDE = 400
SECTIONS = 16
COLUMNS = 4
GAP = 4
CELL = 200
"""Pixels a section is enlarged to, about: whole multiples, so no value is invented."""


def read(path: Path) -> tuple[np.ndarray, float]:
    """The map as (z, y, x), whatever order its header stores the axes in, and its pixel."""

    with mrcfile.mmap(path, mode="r", permissive=True) as handle:
        if handle.data is None or handle.data.ndim != 3:
            raise ValueError("not a 3D map")
        if max(handle.data.shape) > LARGEST_SIDE:
            raise ValueError(f"{' x '.join(map(str, handle.data.shape[::-1]))} voxels: larger "
                             f"than the {LARGEST_SIDE} this draws")
        stored = [int(handle.header[name]) for name in ("maps", "mapr", "mapc")]
        data = np.array(handle.data, dtype=np.float32)
        spacing = float(handle.voxel_size.x)
    if sorted(stored) != [1, 2, 3]:  # an unset header: the standard order
        stored = [3, 2, 1]
    return data.transpose([stored.index(axis) for axis in (3, 2, 1)]), spacing


def draw(volume: np.ndarray) -> tuple[Image.Image, list[int]]:
    """The picture, and the z of its sections in reading order."""

    depth, height, width = volume.shape
    central = [volume[depth // 2], volume[:, height // 2], volume[:, :, width // 2]]
    count = min(SECTIONS, depth)
    # The middles of `count` equal parts of the box.
    chosen = [int((2 * part + 1) * depth / (2 * count)) for part in range(count)]
    low, high = display_range([volume.reshape(depth, -1)])
    zoom = max(1, CELL // max(volume.shape))
    side = max(volume.shape) * zoom
    cells = [*central, None, *(volume[z] for z in chosen)]
    rows = math.ceil(len(cells) / COLUMNS)
    canvas = np.full((rows * (side + GAP), COLUMNS * (side + GAP)), 255, np.uint8)
    for index, section in enumerate(cells):
        if section is None:
            continue
        grey = np.clip((np.nan_to_num(section, nan=low) - low) / (high - low), 0, 1)
        tile = np.round(grey * 255).astype(np.uint8)[::-1].repeat(zoom, 0).repeat(zoom, 1)
        top, left = index // COLUMNS * (side + GAP), index % COLUMNS * (side + GAP)
        canvas[top:top + tile.shape[0], left:left + tile.shape[1]] = tile
    return Image.fromarray(canvas).convert("RGB"), chosen


def preview_path(path: Path) -> Path:
    """Its last folders and name, with a mark of the whole path: two runs both have an
    ite_0005/average_1.mrc."""

    whole = path.resolve()
    words = "_".join(re.sub(r"[^A-Za-z0-9.-]+", "-", part) for part in whole.parts[-3:])
    return PREVIEWS / f"{words}_{hashlib.sha1(str(whole).encode()).hexdigest()[:8]}.png"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("maps", nargs="+", type=Path, help="MRC maps")
    args = parser.parse_args(argv)
    failed = 0
    for path in args.maps:
        try:
            volume, spacing = read(path)
            if not np.isfinite(volume).any():
                raise ValueError("no finite value in it")
        except (OSError, ValueError) as error:
            print(f"{path}: {error}", file=sys.stderr)
            failed += 1
            continue
        picture, chosen = draw(volume)
        out = preview_path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        picture.save(out)
        depth, height, width = volume.shape
        pixel = f"{spacing:.2f} A/voxel" if spacing > 0 else "no voxel size in its header"
        print(f"{path}\n  picture: {out}")
        print(f"  box (x, y, z): {width} x {height} x {depth}, {pixel}")
        print(f"  top row: central XY (z {depth // 2}), XZ (y {height // 2}), "
              f"YZ (x {width // 2})")
        print(f"  below, by rows, XY at z: {' '.join(map(str, chosen))}")
        print("  low values dark; protein is dark in the pipeline's averages, bright in "
              "EMDB's maps")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
