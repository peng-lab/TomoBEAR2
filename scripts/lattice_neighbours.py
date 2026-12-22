#!/usr/bin/env python3
"""How a lane's picks sit among their neighbours: whether they lie on a lattice,
and what a filter on the number of neighbours would keep.

    python scripts/lattice_neighbours.py --project outputs/hiv5 \\
        --config configs/lanes/gag5-bin8.toml --plot neighbours.pdf
    python scripts/lattice_neighbours.py --star picks.star --voxel-size 5.4

The question (Misha, 22 December 2026): for a lattice such as Gag's, keep only
the picks with at least three neighbours. Before such a filter is built, this
reads whether neighbours say anything about these picks. Nothing is written
but the report, and, when asked, a table, a JSON file and a figure.

A pick's neighbours are the other picks between 0.75 and 1.25 lattice spacings
from it (--lattice-spacing-angstrom, 78 A for Gag hexamers by default, not
checked against these data). pytom's extraction keeps its picks at least about
one extraction radius apart, int((d / 2) / voxel) + 1 voxels: 8 px = 43 A for
gag5-bin8's 80 A at 5.4 A/px. So the shell lies beyond that limit, and picks
packed only by it pile up nearer than the shell, not in it.

Each series is read against a reference with no lattice in it: points on a
plane, as many within two spacings of each other as the picks are, placed at
random and kept the same minimum distance apart. The picks lie on VLP surfaces,
so a plane is the shape to compare with; what the reference cannot hold is the
curvature, the edges of the patches, or picks off any surface. For each series:

1. Neighbours per pick at each distance, picks against reference. A lattice
   puts a peak at the spacing and more at sqrt(3) and 2 spacings. With no
   lattice the neighbours grow with the distance, as the circle grows, from
   the minimum distance on; only a dense packing rises a little just beyond it.
   The report gives where in the shell they peak: the lattice's own spacing
   when the given one is near it, the shell's far edge when there is none.
2. The angles between two neighbours of one pick. A hexagonal lattice gives
   60, 120 and 180 degrees, a packing with no lattice a broad spread; the
   report gives the share within 10 degrees of those three.
3. How many picks have at least k neighbours, k = 0..6, picks against
   reference, and by score quartile: what "at least 3" keeps, and of what.
4. Pairs nearer than the shell, and of them the ones on one x and y (within
   a voxel): pytom picking one particle twice at the two ends of a peak the
   missing wedge stretches along z shows as such pairs at one fixed dz.
5. When the picks carry poses, each neighbour as the pick's template frame
   sees it (pick_geometry's convention: the matrix's columns are the template's
   axes in the tomogram). For each template axis, the share of neighbours
   within 20 degrees of the plane across it (34% for directions spread evenly).
   Which axis of the map is the lattice's normal is not assumed: the axis whose
   plane holds the most neighbours is taken for it, and only in that plane is
   it asked how six-fold their directions are, |mean exp(6i phi)| (about
   0.89 / sqrt(n) for n picks posed at random in the plane: one pose turns
   all of a pick's neighbours together). In a plane that holds few
   neighbours, those few lie along the lattice's own line through it, and
   their directions are six-fold by that alone. A ring at the spacing in the
   lattice's plane means the poses place that plane; six spots mean they turn
   the lattice in it right as well. At a VLP's equator the lattice's plane holds
   the beam, so a pair on one x and y lies in it too: 4 tells those pairs.

Pair distances and angles need no pose; 5 rests on pytom's poses.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from tomobear.particles import read_star_loop
from tomobear.rotations import relion_euler_to_matrix

SHELL = (0.75, 1.25)
"""Where a neighbour lies, in lattice spacings."""
DENSITY_REACH = 2.0
"""The reference holds as many points within this many spacings as the picks do."""
DISTANCE_REACH = 3.0
DISTANCE_BIN = 0.05
ANGLE_BIN_DEG = 5.0
LATTICE_ANGLES_DEG = (60.0, 120.0, 180.0)
ANGLE_WINDOW_DEG = 10.0
MAX_K = 6
PLANE_DEG = 20.0
PLOT_REACH = 2.3
"""The neighbour plots reach this many spacings, and their slab is this thick:"""
PLOT_SLAB = 0.35
REFERENCE_POINTS = 4000
SAME_XY_PX = 1.0
AXES = ("x", "y", "z")
# The plane across each template axis, as the two axes that span it.
IN_PLANE = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}


@dataclass(frozen=True)
class Picks:
    xyz: np.ndarray
    """(n, 3), in voxels."""
    score: np.ndarray
    """(n,), NaN where the list has no rlnLCCmax."""
    matrices: np.ndarray | None
    """(n, 3, 3) from rlnAngleRot, rlnAngleTilt and rlnAnglePsi, or None."""


def read_picks(path: Path) -> Picks:
    columns, rows = read_star_loop(path)
    names = ("rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ")
    missing = [name for name in names if name not in columns]
    if missing:
        raise SystemExit(f"{path} has no {', '.join(missing)}")
    xyz = np.array([[float(row[columns.index(name)]) for name in names] for row in rows],
                   dtype=np.float64).reshape(-1, 3)
    score = (np.array([float(row[columns.index("rlnLCCmax")]) for row in rows])
             if "rlnLCCmax" in columns else np.full(len(rows), np.nan))
    angles = ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi")
    matrices = None
    if all(name in columns for name in angles):
        matrices = np.array([relion_euler_to_matrix(*(float(row[columns.index(name)])
                                                      for name in angles)) for row in rows],
                            dtype=np.float64).reshape(-1, 3, 3)
    return Picks(xyz, score, matrices)


# --- Geometry ------------------------------------------------------------------------


def _pairs(points: np.ndarray, reach: float, box: float | None
           ) -> tuple[np.ndarray, np.ndarray]:
    """Every pair (i < j) within reach, and the vector from i to j, the nearest
    image of j when the points lie in a periodic box."""

    if len(points) < 2:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0, points.shape[1]))
    tree = cKDTree(points, boxsize=box)
    pairs = tree.query_pairs(r=reach, output_type="ndarray").astype(np.int64)
    if len(pairs) == 0:
        return pairs.reshape(0, 2), np.zeros((0, points.shape[1]))
    vectors = points[pairs[:, 1]] - points[pairs[:, 0]]
    if box is not None:
        vectors -= box * np.round(vectors / box)
    return pairs, vectors


def _angles_between_neighbours(count: int, pairs: np.ndarray, vectors: np.ndarray
                               ) -> np.ndarray:
    """The angle between every two neighbours of one pick, over all picks, degrees."""

    # Each pair is a neighbour of both its picks, seen from either end.
    owners = np.concatenate([pairs[:, 0], pairs[:, 1]])
    outward = np.concatenate([vectors, -vectors])
    outward = outward / np.linalg.norm(outward, axis=1, keepdims=True)
    order = np.argsort(owners, kind="stable")
    owners, outward = owners[order], outward[order]
    starts = np.searchsorted(owners, np.arange(count + 1))
    found = []
    for pick in range(count):
        mine = outward[starts[pick]:starts[pick + 1]]
        if len(mine) < 2:
            continue
        cosines = np.clip(mine @ mine.T, -1.0, 1.0)
        upper = np.triu_indices(len(mine), k=1)
        found.append(np.degrees(np.arccos(cosines[upper])))
    return np.concatenate(found) if found else np.zeros(0)


def measure(points: np.ndarray, *, spacing_px: float, box: float | None = None
            ) -> dict[str, Any]:
    """The pose-free numbers, for picks (3D, no box) or the reference (2D, periodic)."""

    count = len(points)
    low, high = SHELL[0] * spacing_px, SHELL[1] * spacing_px
    pairs, vectors = _pairs(points, DISTANCE_REACH * spacing_px, box)
    distance = np.linalg.norm(vectors, axis=1) if len(vectors) else np.zeros(0)

    edges = np.arange(0.0, DISTANCE_REACH + DISTANCE_BIN / 2, DISTANCE_BIN) * spacing_px
    histogram, _ = np.histogram(distance, bins=edges)
    per_pick = 2.0 * histogram / max(count, 1)

    in_shell = (distance >= low) & (distance <= high)
    neighbours = np.bincount(pairs[in_shell].ravel(), minlength=count)
    closer = distance < low
    close = np.bincount(pairs[closer].ravel(), minlength=count)
    within_reach = 2.0 * np.count_nonzero(distance <= DENSITY_REACH * spacing_px) / max(count, 1)

    angles = _angles_between_neighbours(count, pairs[in_shell], vectors[in_shell])
    near_lattice = np.zeros(len(angles), dtype=bool)
    for peak in LATTICE_ANGLES_DEG:
        near_lattice |= np.abs(angles - peak) <= ANGLE_WINDOW_DEG
    angle_edges = np.arange(0.0, 180.0 + ANGLE_BIN_DEG / 2, ANGLE_BIN_DEG)
    angle_histogram, _ = np.histogram(angles, bins=angle_edges)

    # Where in the shell the neighbours peak: the lattice's own spacing, if the
    # given one is near it. A perfect lattice has as many at sqrt(3) spacings,
    # so the peak is not looked for beyond the shell.
    centres = (edges[:-1] + edges[1:]) / 2
    window = (centres >= low) & (centres <= high)
    peak_px = (float(centres[window][int(np.argmax(per_pick[window]))])
               if count > 1 and per_pick[window].any() else math.nan)

    return {
        "picks": count,
        "distance_edges_px": edges.tolist(),
        "neighbours_per_pick_by_distance": per_pick.tolist(),
        "peak_distance_px": peak_px,
        "nearest_pair_px": float(distance.min()) if len(distance) else math.nan,
        "within_two_spacings_per_pick": within_reach,
        "shell_px": [low, high],
        "shell_neighbours": neighbours,
        "mean_shell_neighbours": float(neighbours.mean()) if count else math.nan,
        "at_least_k": [float(np.mean(neighbours >= k)) if count else math.nan
                       for k in range(MAX_K + 1)],
        "closer_than_shell": close,
        "close_pairs": int(np.count_nonzero(closer)),
        "angles": len(angles),
        "angle_histogram": angle_histogram.tolist(),
        "angles_near_lattice": float(near_lattice.mean()) if len(angles) else math.nan,
        "pairs": pairs,
        "vectors": vectors,
        "distance": distance,
    }


def same_xy_pairs(points: np.ndarray, pairs: np.ndarray, vectors: np.ndarray,
                  reach_px: float) -> dict[str, Any]:
    """Pairs within reach standing on one x and y: their count and their dz."""

    if len(pairs) == 0:
        return {"pairs": 0, "dz_px": {}, "picks": np.zeros(len(points), dtype=np.int64)}
    distance = np.linalg.norm(vectors, axis=1)
    stacked = ((np.abs(vectors[:, 0]) <= SAME_XY_PX) & (np.abs(vectors[:, 1]) <= SAME_XY_PX)
               & (distance <= reach_px))
    dz = np.rint(np.abs(vectors[stacked, 2])).astype(int)
    values, counts = np.unique(dz, return_counts=True)
    return {"pairs": int(stacked.sum()),
            "dz_px": {int(value): int(n) for value, n in zip(values, counts, strict=True)},
            "picks": np.bincount(pairs[stacked].ravel(), minlength=len(points))}


def reference_plane(per_pick_within: float, *, spacing_px: float, min_distance_px: float,
                    count: int = REFERENCE_POINTS, seed: int = 0
                    ) -> tuple[np.ndarray, float, bool]:
    """Points on a periodic plane, at random and at least min_distance_px apart, as
    dense as `per_pick_within` others within DENSITY_REACH spacings of each point
    makes them. Returns the points, the box's side, and whether the density was
    reached before the plane filled up."""

    reach = DENSITY_REACH * spacing_px
    density = per_pick_within / (math.pi * reach * reach)
    if not density > 0:
        raise ValueError("the picks have no other pick within two spacings: no density "
                         "to give the reference")
    side = math.sqrt(count / density)
    cells = max(1, int(side // min_distance_px))
    cell = side / cells
    grid: dict[tuple[int, int], list[int]] = {}
    points: list[np.ndarray] = []
    rng = np.random.default_rng(seed)
    limit_sq = min_distance_px * min_distance_px
    tries, max_tries = 0, 200 * count
    while len(points) < count and tries < max_tries:
        for candidate in rng.uniform(0.0, side, size=(4096, 2)):
            tries += 1
            cx, cy = int(candidate[0] // cell) % cells, int(candidate[1] // cell) % cells
            free = True
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for other in grid.get(((cx + dx) % cells, (cy + dy) % cells), ()):
                        step = candidate - points[other]
                        step -= side * np.round(step / side)
                        if float(step @ step) < limit_sq:
                            free = False
                            break
                    if not free:
                        break
                if not free:
                    break
            if free:
                grid.setdefault((cx, cy), []).append(len(points))
                points.append(candidate)
                if len(points) >= count:
                    break
    return np.array(points), side, len(points) >= count


def template_frame(picks: Picks, pairs: np.ndarray, vectors: np.ndarray, *,
                   spacing_px: float) -> dict[str, Any] | None:
    """Each neighbour as its pick's template frame sees it, from both ends of each
    pair: which plane across a template axis holds them, and how six-fold they are."""

    if picks.matrices is None or len(pairs) == 0:
        return None
    owners = np.concatenate([pairs[:, 0], pairs[:, 1]])
    outward = np.concatenate([vectors, -vectors])
    # x_ref = A.T @ x_lab for each owner's A.
    local = np.einsum("nji,nj->ni", picks.matrices[owners], outward)
    length = np.linalg.norm(local, axis=1)
    low, high = SHELL[0] * spacing_px, SHELL[1] * spacing_px
    shell = (length >= low) & (length <= high)
    limit = math.sin(math.radians(PLANE_DEG))
    flat = {axis: shell & (np.abs(local[:, index]) <= limit * length)
            for index, axis in enumerate(AXES)}
    shares = {axis: float(flat[axis].sum() / shell.sum()) if shell.any() else math.nan
              for axis in AXES}
    normal = max(AXES, key=lambda axis: int(flat[axis].sum()))
    u, v = IN_PLANE[normal]
    phi = np.arctan2(local[flat[normal], v], local[flat[normal], u])
    # The neighbours of one pick turn with its one pose, so a pose at random moves
    # all of them by one angle: the chance level counts picks, not neighbours.
    seen_by = len(np.unique(owners[flat[normal]]))
    return {
        "shell_vectors": int(shell.sum()), "evenly": limit, "in_plane_share": shares,
        "normal": normal, "in_lattice_plane": len(phi), "picks_in_lattice_plane": seen_by,
        "sixfold_order": float(abs(np.mean(np.exp(6j * phi)))) if len(phi) else math.nan,
        "sixfold_by_chance": 0.886 / math.sqrt(seen_by) if seen_by else math.nan,
        "local": local,
    }


def by_score_quartile(score: np.ndarray, neighbours: np.ndarray) -> list[dict[str, float]]:
    """Best quartile first. Empty when the picks carry no score."""

    if len(score) < 4 or not np.isfinite(score).all():
        return []
    order = np.argsort(-score, kind="stable")
    rows = []
    for part in np.array_split(order, 4):
        rows.append({"picks": len(part), "lowest_score": float(score[part].min()),
                     "mean_shell_neighbours": float(neighbours[part].mean()),
                     "at_least_3": float(np.mean(neighbours[part] >= 3))})
    return rows


@dataclass(frozen=True)
class Reading:
    series: str
    source: str
    voxel: float
    spacing_px: float
    min_distance_px: float
    min_distance_from: str
    picks: Picks
    data: dict[str, Any]
    reference: dict[str, Any]
    reference_side_px: float
    reference_full: bool
    stacked: dict[str, Any]
    frame: dict[str, Any] | None
    quartiles: list[dict[str, float]]


def read_series(series: str, source: str, picks: Picks, *, voxel: float,
                spacing_angstrom: float, min_distance_px: float | None) -> Reading:
    if len(picks.xyz) < 2:
        raise SystemExit(f"{series}: {len(picks.xyz)} pick(s), no pair to read")
    spacing_px = spacing_angstrom / voxel
    data = measure(picks.xyz, spacing_px=spacing_px)
    if min_distance_px is None:
        min_distance_px, origin = data["nearest_pair_px"], "the nearest pair of picks"
    else:
        origin = "pytom's extraction radius + 1 voxel"
    try:
        points, side, full = reference_plane(data["within_two_spacings_per_pick"],
                                             spacing_px=spacing_px,
                                             min_distance_px=min_distance_px)
    except ValueError as error:
        raise SystemExit(f"{series}: {error}") from None
    reference = measure(points, spacing_px=spacing_px, box=side)
    stacked = same_xy_pairs(picks.xyz, data["pairs"], data["vectors"],
                            SHELL[1] * spacing_px)
    frame = template_frame(picks, data["pairs"], data["vectors"], spacing_px=spacing_px)
    return Reading(series, source, voxel, spacing_px, float(min_distance_px), origin, picks,
                   data, reference, side, full, stacked, frame,
                   by_score_quartile(picks.score, data["shell_neighbours"]))


# --- Report --------------------------------------------------------------------------


def _pct(value: float) -> str:
    return "-" if not math.isfinite(value) else f"{100 * value:.0f}%"


def _shares(values: list[float]) -> str:
    return " ".join("-" if not math.isfinite(v) else f"{100 * v:.0f}" for v in values)


def report_lines(reading: Reading) -> list[str]:
    data, reference = reading.data, reading.reference
    low, high = data["shell_px"]
    lines = [
        f"{reading.series}: {data['picks']} picks ({reading.source}), {reading.voxel:.3g} A/px; "
        f"spacing {reading.spacing_px * reading.voxel:.0f} A = {reading.spacing_px:.1f} px, "
        f"neighbours {low:.1f}-{high:.1f} px away; picks kept {reading.min_distance_px:.1f} px "
        f"apart ({reading.min_distance_from}), nearest pair {data['nearest_pair_px']:.1f} px",
        f"  reference: {len(reference['shell_neighbours'])} points on a plane "
        f"{reading.reference_side_px:.0f} px across, {reading.min_distance_px:.1f} px apart, "
        f"{reference['within_two_spacings_per_pick']:.1f} within two spacings of a point "
        f"(picks {data['within_two_spacings_per_pick']:.1f})"
        + ("" if reading.reference_full else "; THE PLANE FILLED UP before that density, so "
           "the reference is less dense than the picks"),
        f"  neighbours per pick peak in the shell at {data['peak_distance_px']:.1f} px "
        f"= {data['peak_distance_px'] * reading.voxel:.0f} A; in the shell "
        f"{data['mean_shell_neighbours']:.2f} a pick, reference "
        f"{reference['mean_shell_neighbours']:.2f}",
        f"  angles between two neighbours of one pick within {ANGLE_WINDOW_DEG:g} deg of "
        f"60/120/180: {_pct(data['angles_near_lattice'])} of {data['angles']} "
        f"(reference {_pct(reference['angles_near_lattice'])})",
        f"  at least k neighbours, k = 0..{MAX_K}, %: picks {_shares(data['at_least_k'])}; "
        f"reference {_shares(reference['at_least_k'])}",
    ]
    stacked = reading.stacked
    dz = ", ".join(f"{value} px x{n}" for value, n in
                   sorted(stacked["dz_px"].items(), key=lambda item: -item[1])[:4])
    lines.append(f"  pairs nearer than the shell: {data['close_pairs']}; pairs on one x and y "
                 f"within the shell's reach: {stacked['pairs']}" + (f" (dz {dz})" if dz else ""))
    if reading.quartiles:
        lines.append("  by score quartile, best first: shell neighbours "
                     + " ".join(f"{row['mean_shell_neighbours']:.2f}"
                                for row in reading.quartiles)
                     + "; at least 3: "
                     + " ".join(_pct(row["at_least_3"]) for row in reading.quartiles))
    frame = reading.frame
    if frame is None:
        lines.append("  no poses: no template frame")
    else:
        lines.append(
            f"  template frame, {frame['shell_vectors']} neighbours: within {PLANE_DEG:g} deg "
            f"of the plane across x / y / z "
            + " / ".join(_pct(frame["in_plane_share"][axis]) for axis in AXES)
            + f" (evenly {_pct(frame['evenly'])}); across {frame['normal']}, six-fold order "
            f"{frame['sixfold_order']:.2f} over {frame['in_lattice_plane']} neighbours of "
            f"{frame['picks_in_lattice_plane']} picks (poses at random "
            f"{frame['sixfold_by_chance']:.2f})")
    return lines


def summary(reading: Reading) -> dict[str, Any]:
    def plain(result: dict[str, Any]) -> dict[str, Any]:
        skip = {"pairs", "vectors", "distance", "shell_neighbours", "closer_than_shell"}
        return {key: value for key, value in result.items() if key not in skip}

    frame = None
    if reading.frame is not None:
        frame = {key: value for key, value in reading.frame.items() if key != "local"}
    return {
        "source": reading.source, "voxel_angstrom": reading.voxel,
        "spacing_px": reading.spacing_px, "min_distance_px": reading.min_distance_px,
        "min_distance_from": reading.min_distance_from,
        "picks": plain(reading.data), "reference": plain(reading.reference),
        "reference_side_px": reading.reference_side_px,
        "reference_reached_density": reading.reference_full,
        "same_xy_pairs": {"pairs": reading.stacked["pairs"],
                          "dz_px": reading.stacked["dz_px"]},
        "template_frame": frame, "by_score_quartile": reading.quartiles,
    }


def write_table(path: Path, readings: list[Reading]) -> None:
    header = ["series", "row", "x", "y", "z", "score", "shell_neighbours",
              "nearer_than_shell", "same_xy"]
    lines = ["\t".join(header)]
    for reading in readings:
        xyz, score = reading.picks.xyz, reading.picks.score
        for row in range(len(xyz)):
            lines.append("\t".join([
                reading.series, str(row), *(f"{value:.1f}" for value in xyz[row]),
                "-" if not math.isfinite(score[row]) else f"{score[row]:.4f}",
                str(int(reading.data["shell_neighbours"][row])),
                str(int(reading.data["closer_than_shell"][row])),
                str(int(reading.stacked["picks"][row]))]))
    path.write_text("\n".join(lines) + "\n")


def write_plot(path: Path, readings: list[Reading]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Circle

    with PdfPages(path) as pdf:
        for reading in readings:
            figure, panels = plt.subplots(2, 3, figsize=(13, 8.5))
            data, reference, a = reading.data, reading.reference, reading.spacing_px
            edges = np.array(data["distance_edges_px"]) / a
            centres = (edges[:-1] + edges[1:]) / 2
            panel = panels[0][0]
            panel.plot(centres, data["neighbours_per_pick_by_distance"], label="picks")
            panel.plot(centres, reference["neighbours_per_pick_by_distance"],
                       label="reference, no lattice", linestyle="--")
            for mark in (1.0, math.sqrt(3), 2.0):
                panel.axvline(mark, color="0.7", linewidth=0.8)
            panel.axvline(reading.min_distance_px / a, color="tab:red", linewidth=0.8)
            panel.axvspan(*SHELL, color="0.9")
            panel.set_xlabel("distance, lattice spacings")
            panel.set_ylabel("neighbours per pick in the bin")
            panel.legend(fontsize=8)

            panel = panels[0][1]
            angle_edges = np.arange(0.0, 180.0 + ANGLE_BIN_DEG / 2, ANGLE_BIN_DEG)
            angle_centres = (angle_edges[:-1] + angle_edges[1:]) / 2
            for result, label, style in ((data, "picks", "-"),
                                         (reference, "reference", "--")):
                counts = np.array(result["angle_histogram"], dtype=float)
                total = counts.sum()
                panel.plot(angle_centres, counts / total if total else counts, style,
                           label=label)
            for mark in LATTICE_ANGLES_DEG:
                panel.axvline(mark, color="0.7", linewidth=0.8)
            panel.set_xlabel("angle between two neighbours of one pick, deg")
            panel.set_ylabel("share")
            panel.legend(fontsize=8)

            panel = panels[0][2]
            ks = np.arange(MAX_K + 1)
            panel.bar(ks - 0.2, data["at_least_k"], width=0.4, label="picks")
            panel.bar(ks + 0.2, reference["at_least_k"], width=0.4, label="reference")
            panel.set_xlabel("at least k neighbours")
            panel.set_ylabel("share of picks")
            panel.legend(fontsize=8)

            frame = reading.frame
            for index, axis in enumerate(AXES):
                panel = panels[1][index]
                if frame is None:
                    panel.set_axis_off()
                    continue
                local = frame["local"] / a
                u, v = IN_PLANE[axis]
                slab = np.abs(local[:, index]) <= PLOT_SLAB
                bins = np.linspace(-PLOT_REACH, PLOT_REACH, 93)
                panel.hist2d(local[slab, u], local[slab, v], bins=[bins, bins], cmap="Greys")
                for radius in (1.0, math.sqrt(3), 2.0):
                    panel.add_patch(Circle((0, 0), radius, fill=False, color="tab:blue",
                                           linewidth=0.5))
                panel.set_aspect("equal")
                panel.set_xlabel(f"template {AXES[u]}, spacings")
                panel.set_ylabel(f"template {AXES[v]}, spacings")
                title = (f"across template {axis}: {_pct(frame['in_plane_share'][axis])} "
                         "of neighbours in plane")
                if axis == frame["normal"]:
                    title += f", six-fold {frame['sixfold_order']:.2f}"
                panel.set_title(title, fontsize=9)
            figure.suptitle(f"{reading.series}: {data['picks']} picks ({reading.source})")
            figure.tight_layout()
            pdf.savefig(figure)
            plt.close(figure)


# --- Inputs --------------------------------------------------------------------------


def project_inputs(project: Path, config: Path, series_list: list[str] | None
                   ) -> tuple[list[tuple[str, str, Picks, float]], float | None]:
    import run_series
    from mask_vlp_caps import one_pick_list

    from tomobear.artifacts import ArtifactRegistry

    _, cfg = run_series.read_config(config)
    label = cfg["lane"]["variant"]
    pick = cfg.get("pick", {})
    diameter = pick.get("extract_particle_diameter_angstrom",
                        pick.get("particle_diameter_angstrom"))
    names = series_list or list(cfg.get("run", {}).get("series", []))
    if not names:
        raise SystemExit("no series: name them with --series")
    registry = ArtifactRegistry.load(project / "artifacts.json")
    found = []
    for series in names:
        artifact = one_pick_list(registry, series, label)
        voxel = artifact.pixel_spacing_angstrom
        if voxel is None or not voxel > 0:
            raise SystemExit(f"{artifact.id} records no voxel size")
        found.append((series, f"{artifact.id}", read_picks(artifact.path), float(voxel)))
    return found, float(diameter) if diameter else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    given = parser.add_mutually_exclusive_group(required=True)
    given.add_argument("--project", type=Path, help="with --config: the lane's pick lists")
    given.add_argument("--star", type=Path, action="append",
                        help="a pick list of its own, in voxels (repeat for several)")
    parser.add_argument("--config", type=Path,
                        help="the lane: its label, series and [pick] extraction diameter")
    parser.add_argument("--series", action="append", default=None,
                        help="default: the config's [run] series")
    parser.add_argument("--voxel-size", type=float, help="with --star: angstrom per voxel")
    parser.add_argument("--extract-diameter-angstrom", type=float, default=None,
                        help="pytom's extraction diameter, which keeps picks apart; default "
                             "the config's, and with --star the nearest pair of picks")
    parser.add_argument("--lattice-spacing-angstrom", type=float, default=78.0,
                        help="Gag hexamers 75-80 A apart (default 78)")
    parser.add_argument("--table", type=Path, help="a TSV row per pick")
    parser.add_argument("--json", type=Path, help="the numbers, as JSON")
    parser.add_argument("--plot", type=Path, help="a PDF page per series")
    args = parser.parse_args()
    if not args.lattice_spacing_angstrom > 0:
        parser.error("--lattice-spacing-angstrom must be above 0")
    if args.extract_diameter_angstrom is not None and not args.extract_diameter_angstrom > 0:
        parser.error("--extract-diameter-angstrom must be above 0")

    if args.project is not None:
        if args.config is None:
            parser.error("--project needs --config")
        inputs, diameter = project_inputs(args.project, args.config, args.series)
    else:
        if args.config is not None or args.series:
            parser.error("--star takes no --config or --series")
        if args.voxel_size is None or not args.voxel_size > 0:
            parser.error("--star needs --voxel-size above 0")
        inputs = [(path.stem, str(path), read_picks(path), args.voxel_size)
                  for path in args.star]
        diameter = None
    if args.extract_diameter_angstrom is not None:
        diameter = args.extract_diameter_angstrom

    readings = []
    for series, source, picks, voxel in inputs:
        min_distance = int((diameter / 2) / voxel) + 1 if diameter else None
        reading = read_series(series, source, picks, voxel=voxel,
                              spacing_angstrom=args.lattice_spacing_angstrom,
                              min_distance_px=min_distance)
        print("\n".join(report_lines(reading)))
        print()
        readings.append(reading)

    if len(readings) > 1:
        picks = sum(reading.data["picks"] for reading in readings)
        at_least_3 = sum(int(np.count_nonzero(reading.data["shell_neighbours"] >= 3))
                         for reading in readings)
        print(f"all {len(readings)} series: {picks} picks, {at_least_3} "
              f"({_pct(at_least_3 / picks)}) with at least 3 neighbours")
    if args.table:
        write_table(args.table, readings)
    if args.json:
        args.json.write_text(json.dumps({reading.series: summary(reading)
                                         for reading in readings},
                                        indent=2, default=float) + "\n")
    if args.plot:
        write_plot(args.plot, readings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
