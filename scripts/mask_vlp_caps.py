#!/usr/bin/env python3
"""What the membrane mask drops at the poles of spherical VLPs: picks of a search
without the mask, on the lattice layer, outside the mask the masked search used.

    python scripts/mask_vlp_caps.py --project outputs/hiv5 \\
        --config configs/lanes/gag5-bin8.toml --unmasked bin8-nomask

The question (2026-12-21): pick-particles searches inside the MemBrain-seg
membranes grown by `[pick] segmentation_mask_dilation_px`. Where a VLP's
membrane lies across the beam, at its poles, the missing wedge takes the
membrane, the segmentation may miss it, and the grown mask may not reach the
lattice under it: the top views are dropped. gag-bin8-nomask.toml searches the
same tomograms without the mask; this reads that search.

Only the unmasked search's picks are read: one score map and one cut-off. The
masked search's cut-off came from noise statistics over another region, so its
picks are not comparable one for one. For each series:

1. The mask the masked search used is built again from the segmentation its
   picks record, grown by the config's dilation, and must admit the fraction of
   the volume those picks record, as scripts/null_decoys.py checks it. Each
   unmasked pick is inside or outside it.
2. Each connected component of the segmentation gets a sphere fitted to its
   voxels; a component a sphere does not fit (two VLPs touching, a flat sheet,
   a small blob) is named and left out. A pick belongs to the sphere whose
   surface it is nearest.
3. The lattice layer lies a fixed depth under the membrane: the mode of the
   radial offsets of the picks inside the mask, within --layer-window-angstrom
   (Gag's CA layer is 15-20 nm inside), unless --layer-offset-angstrom names it.
   The shell is that radius +- --shell-half-width-angstrom.
4. By angle from the beam (0 at a pole, 90 at the equator), counted over the
   shell's voxels inside the volume: how much of the membrane the segmentation
   holds, how much of the shell the mask covers, and the picks on the shell
   inside and outside the mask against what the same number of picks spread
   evenly over their region (inside or outside the mask) would put there.

What counts as a dropped top view is position: on the shell, near a pole, at
the lattice spacing from its neighbours. The pose is no evidence there: at a
pole the radial direction is the beam, and pytom's poses of weak matches lean
to the beam anyway (RyR1 noise class, 2026-12-07). So no pose is read.

The beam is the tomogram's z axis; a specimen tilt left in the tomogram moves
the poles off it by that angle.

Building the mask and labelling the components holds a few copies of the volume
in memory (several GB at bin8): run it on a compute node, not the login node.
Disposable, like the rest of scripts/.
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
import run_series
from scipy import ndimage  # type: ignore[import-untyped]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from tomobear.artifacts import ArtifactRegistry
from tomobear.backends.picking import tomogram_search_mask
from tomobear.models import Artifact, ArtifactKind
from tomobear.particles import read_star_loop
from tomobear.pick_geometry import load_membrane_mask

POLAR_BIN_DEG = 10.0
POLAR_BINS = int(90 / POLAR_BIN_DEG)
# A pole: the picks the question is about.
POLE_DEG = 30.0


@dataclass(frozen=True)
class Sphere:
    component: int
    centre_xyz: tuple[float, float, float]
    radius_px: float
    rms_px: float
    voxels: int


@dataclass(frozen=True)
class Rejected:
    component: int
    voxels: int
    reason: str


def fit_sphere(points_xyz: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares sphere through points: centre, radius, rms of the radial residual."""

    if len(points_xyz) < 4:
        raise ValueError("a sphere needs at least four points")
    design = np.column_stack([2.0 * points_xyz, np.ones(len(points_xyz))])
    target = (points_xyz ** 2).sum(axis=1)
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    centre = solution[:3]
    squared = float(solution[3] + centre @ centre)
    if not squared > 0:
        raise ValueError("the points fit no sphere")
    radius = math.sqrt(squared)
    residual = np.linalg.norm(points_xyz - centre, axis=1) - radius
    return centre, radius, float(np.sqrt(np.mean(residual ** 2)))


def membrane_spheres(
    membrane: np.ndarray, *, min_voxels: int, min_radius_px: float, max_radius_px: float,
    max_rms_fraction: float, max_points: int = 50_000, seed: int = 0,
) -> tuple[list[Sphere], list[Rejected]]:
    """A sphere per connected component of a (z, y, x) membrane mask that one fits."""

    labels, count = ndimage.label(membrane, structure=np.ones((3, 3, 3), dtype=bool))
    rng = np.random.default_rng(seed)
    spheres: list[Sphere] = []
    rejected: list[Rejected] = []
    for component, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        local = np.argwhere(labels[box] == component)
        voxels = len(local)
        if voxels < min_voxels:
            continue
        offset = np.array([piece.start for piece in box], dtype=np.float64)
        points = (local + offset)[:, ::-1]  # (z, y, x) indices -> (x, y, z)
        if len(points) > max_points:
            points = points[rng.choice(len(points), max_points, replace=False)]
        try:
            centre, radius, rms = fit_sphere(points)
        except ValueError as error:
            rejected.append(Rejected(component, voxels, str(error)))
            continue
        if not min_radius_px <= radius <= max_radius_px:
            rejected.append(Rejected(component, voxels, f"radius {radius:.1f} px"))
        elif rms > max_rms_fraction * radius:
            rejected.append(Rejected(component, voxels,
                                     f"rms {rms:.1f} px of radius {radius:.1f} px"))
        else:
            spheres.append(Sphere(component, (float(centre[0]), float(centre[1]),
                                              float(centre[2])), radius, rms, voxels))
    return spheres, rejected


def polar_deg(relative_xyz: np.ndarray) -> np.ndarray:
    """Angle from the beam (z), folded: 0 at either pole, 90 at the equator."""

    norm = np.linalg.norm(relative_xyz, axis=-1)
    cosine = np.abs(relative_xyz[..., 2]) / np.where(norm > 0, norm, 1.0)
    return np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0)))


def polar_bin(angle_deg: np.ndarray) -> np.ndarray:
    return np.minimum((angle_deg // POLAR_BIN_DEG).astype(int), POLAR_BINS - 1)


def assign(picks_xyz: np.ndarray, spheres: list[Sphere]) -> tuple[np.ndarray, np.ndarray,
                                                                  np.ndarray]:
    """Each pick's nearest sphere surface: its index (-1 without spheres), the radial
    offset from the membrane (negative inside), and the angle from the beam."""

    count = len(picks_xyz)
    if not spheres or count == 0:
        return (np.full(count, -1), np.full(count, np.nan), np.full(count, np.nan))
    centres = np.array([sphere.centre_xyz for sphere in spheres])
    radii = np.array([sphere.radius_px for sphere in spheres])
    relative = picks_xyz[:, None, :] - centres[None, :, :]
    offsets = np.linalg.norm(relative, axis=2) - radii[None, :]
    nearest = np.argmin(np.abs(offsets), axis=1)
    rows = np.arange(count)
    return nearest, offsets[rows, nearest], polar_deg(relative[rows, nearest])


def layer_offset_px(offsets: np.ndarray, window_px: tuple[float, float],
                    minimum: int = 20) -> float:
    """Where the lattice lies under the membrane: the peak of the radial offsets
    within the window, from a 1 px histogram smoothed over three bins, then the
    median of the offsets within 2 px of it, so a flat top does not shift it."""

    low, high = window_px
    within = offsets[(offsets >= low) & (offsets <= high)]
    if len(within) < minimum:
        raise ValueError(
            f"{len(within)} picks inside the mask lie {low:.0f} to {high:.0f} px from a "
            "membrane: too few to find the layer; name it with --layer-offset-angstrom")
    edges = np.arange(math.floor(low), math.ceil(high) + 1.0)
    counts, _ = np.histogram(within, bins=edges)
    smoothed = np.convolve(counts, np.ones(3), mode="same")
    centre = float(edges[np.flatnonzero(smoothed == smoothed.max())].mean() + 0.5)
    return float(np.median(within[np.abs(within - centre) <= 2.0]))


def shell_voxels(
    spheres: list[Sphere], mask: np.ndarray, membrane: np.ndarray, *, layer_offset: float,
    half_width: float, membrane_half_width: float,
) -> dict[str, np.ndarray]:
    """Per polar bin, over every sphere's shells inside the volume: the lattice
    shell's voxels inside and outside the mask, and the membrane shell's voxels
    and how many of them the segmentation holds."""

    shape = mask.shape
    totals = {name: np.zeros(POLAR_BINS, dtype=np.int64)
              for name in ("shell_in", "shell_out", "membrane_shell", "membrane_segmented")}
    for sphere in spheres:
        cx, cy, cz = sphere.centre_xyz
        layer = sphere.radius_px + layer_offset
        reach = max(layer + half_width, sphere.radius_px + membrane_half_width)
        z0, z1 = max(0, math.floor(cz - reach)), min(shape[0], math.ceil(cz + reach) + 1)
        y0, y1 = max(0, math.floor(cy - reach)), min(shape[1], math.ceil(cy + reach) + 1)
        x0, x1 = max(0, math.floor(cx - reach)), min(shape[2], math.ceil(cx + reach) + 1)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            continue
        dy, dx = np.meshgrid(np.arange(y0, y1) - cy, np.arange(x0, x1) - cx, indexing="ij")
        for z in range(z0, z1):
            dz = z - cz
            distance = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
            cosine = abs(dz) / np.where(distance > 0, distance, 1.0)
            bins = polar_bin(np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0))))
            inside = mask[z, y0:y1, x0:x1]
            on_layer = np.abs(distance - layer) <= half_width
            on_membrane = np.abs(distance - sphere.radius_px) <= membrane_half_width
            segmented = membrane[z, y0:y1, x0:x1]
            for name, chosen in (("shell_in", on_layer & inside),
                                 ("shell_out", on_layer & ~inside),
                                 ("membrane_shell", on_membrane),
                                 ("membrane_segmented", on_membrane & segmented)):
                totals[name] += np.bincount(bins[chosen], minlength=POLAR_BINS)
    return totals


def _poisson_z(found: float, expected: float) -> float:
    return (found - expected) / math.sqrt(expected) if expected > 0 else math.nan


def _median(values: np.ndarray) -> float:
    return float(np.median(values)) if len(values) else math.nan


def measure(
    picks_xyz: np.ndarray, scores: np.ndarray, mask: np.ndarray, membrane: np.ndarray, *,
    voxel_size: float, layer_window_angstrom: tuple[float, float] = (-250.0, -50.0),
    layer_offset_angstrom: float | None = None, shell_half_width_angstrom: float = 50.0,
    membrane_half_width_angstrom: float = 30.0, lattice_spacing_angstrom: float = 78.0,
    min_voxels: int = 10_000, min_radius_angstrom: float = 250.0,
    max_radius_angstrom: float = 1500.0, max_rms_fraction: float = 0.1,
) -> dict[str, Any]:
    """The readout of one series: `picks_xyz` in tomogram voxels (x, y, z), `mask`
    and `membrane` boolean (z, y, x) on the same grid."""

    if mask.shape != membrane.shape or mask.ndim != 3:
        raise ValueError(f"mask {mask.shape} and membrane {membrane.shape} differ")
    index = np.rint(picks_xyz[:, ::-1]).astype(int)
    index = np.clip(index, 0, np.array(mask.shape) - 1)
    inside = mask[index[:, 0], index[:, 1], index[:, 2]]

    spheres, rejected = membrane_spheres(
        membrane, min_voxels=min_voxels, min_radius_px=min_radius_angstrom / voxel_size,
        max_radius_px=max_radius_angstrom / voxel_size, max_rms_fraction=max_rms_fraction)
    nearest, offsets, polar = assign(picks_xyz, spheres)
    assigned = nearest >= 0
    if layer_offset_angstrom is None:
        window = (layer_window_angstrom[0] / voxel_size, layer_window_angstrom[1] / voxel_size)
        layer = layer_offset_px(offsets[assigned & inside], window)
        layer_source = "mode of the picks inside the mask"
    else:
        layer = layer_offset_angstrom / voxel_size
        layer_source = "given"
    half_width = shell_half_width_angstrom / voxel_size
    on_shell = assigned & (np.abs(offsets - layer) <= half_width)
    shells = shell_voxels(spheres, mask, membrane, layer_offset=layer, half_width=half_width,
                          membrane_half_width=membrane_half_width_angstrom / voxel_size)

    volume_in = int(mask.sum())
    volume_out = int(mask.size - volume_in)
    density_in = int(inside.sum()) / volume_in if volume_in else math.nan
    density_out = int((~inside).sum()) / volume_out if volume_out else math.nan
    bins = polar_bin(np.nan_to_num(polar, nan=0.0))
    rows = []
    for one in range(POLAR_BINS):
        here = on_shell & (bins == one)
        found_in, found_out = int((here & inside).sum()), int((here & ~inside).sum())
        expected_in = density_in * shells["shell_in"][one]
        expected_out = density_out * shells["shell_out"][one]
        membrane_total = int(shells["membrane_shell"][one])
        shell_total = int(shells["shell_in"][one] + shells["shell_out"][one])
        rows.append({
            "polar_deg": [one * POLAR_BIN_DEG, (one + 1) * POLAR_BIN_DEG],
            "membrane_segmented": (int(shells["membrane_segmented"][one]) / membrane_total
                                   if membrane_total else math.nan),
            "mask_covers_shell": (int(shells["shell_in"][one]) / shell_total
                                  if shell_total else math.nan),
            "shell_voxels_in": int(shells["shell_in"][one]),
            "shell_voxels_out": int(shells["shell_out"][one]),
            "picks_in": found_in, "expected_in": expected_in,
            "picks_out": found_out, "expected_out": expected_out,
        })

    outside_shell = on_shell & ~inside
    pole = outside_shell & (bins < round(POLE_DEG / POLAR_BIN_DEG))
    found_pole = int(pole.sum())
    expected_pole = sum(row["expected_out"] for row in rows
                        if row["polar_deg"][1] <= POLE_DEG)
    found_out = int(outside_shell.sum())
    expected_out = sum(row["expected_out"] for row in rows)

    # Spacing: the nearest other pick of the shell, for the shell's picks; and the
    # nearest other pick of any kind for the picks outside off the shell.
    shell_points = picks_xyz[on_shell]
    nearest_shell = np.full(len(picks_xyz), np.nan)
    if len(shell_points) > 1:
        distance, _ = cKDTree(shell_points).query(shell_points, k=2)
        nearest_shell[on_shell] = distance[:, 1]
    nearest_any = np.full(len(picks_xyz), np.nan)
    if len(picks_xyz) > 1:
        distance, _ = cKDTree(picks_xyz).query(picks_xyz, k=2)
        nearest_any = distance[:, 1]
    spacing = lattice_spacing_angstrom / voxel_size
    off_shell_out = ~on_shell & ~inside

    def at_spacing(values: np.ndarray) -> float:
        values = values[np.isfinite(values)]
        return (float(np.mean((values >= 0.75 * spacing) & (values <= 1.25 * spacing)))
                if len(values) else math.nan)

    return {
        "picks": len(picks_xyz),
        "inside_mask": int(inside.sum()),
        "outside_mask": int((~inside).sum()),
        "mask_fraction": volume_in / mask.size,
        "voxel_size_angstrom": voxel_size,
        "spheres": [sphere.__dict__ for sphere in spheres],
        "rejected_components": [one.__dict__ for one in rejected],
        "unassigned_picks": int((~assigned).sum()),
        "layer_offset_px": layer,
        "layer_offset_angstrom": layer * voxel_size,
        "layer_source": layer_source,
        "shell_half_width_px": half_width,
        "by_polar_angle": rows,
        "outside_on_shell": found_out,
        "outside_on_shell_expected": expected_out,
        "outside_on_shell_z": _poisson_z(found_out, expected_out),
        "outside_at_pole": found_pole,
        "outside_at_pole_expected": expected_pole,
        "outside_at_pole_z": _poisson_z(found_pole, expected_pole),
        "lattice_spacing_px": spacing,
        "nearest_shell_pick_px": {
            "outside_on_shell": _median(nearest_shell[outside_shell]),
            "inside_on_shell": _median(nearest_shell[on_shell & inside]),
        },
        "share_at_lattice_spacing": {
            "outside_on_shell": at_spacing(nearest_shell[outside_shell]),
            "inside_on_shell": at_spacing(nearest_shell[on_shell & inside]),
            "outside_off_shell": at_spacing(nearest_any[off_shell_out]),
        },
        "median_score": {
            "inside_on_shell": _median(scores[on_shell & inside]),
            "outside_on_shell": _median(scores[outside_shell]),
            "outside_at_pole": _median(scores[pole]),
            "outside_off_shell": _median(scores[off_shell_out]),
        },
        "per_pick": {
            "inside_mask": inside.tolist(),
            "sphere": [int(spheres[one].component) if one >= 0 else -1 for one in nearest],
            "radial_offset_px": offsets.tolist(),
            "polar_deg": polar.tolist(),
            "on_shell": on_shell.tolist(),
        },
    }


# --- The project: which picks, which mask -------------------------------------------


def one_pick_list(registry: ArtifactRegistry, series: str, label: str) -> Artifact:
    found = [artifact for artifact in registry.by_kind(ArtifactKind.PICKS)
             if artifact.covers(series) and artifact.variant == label
             and artifact.parameters.get("backend") != "decoy"]
    if len(found) != 1:
        raise SystemExit(f"{series}: expected one pick list labelled {label!r}, found "
                         f"{[artifact.id for artifact in found] or 'none'}")
    return found[0]


def read_picks(picks: Artifact) -> tuple[np.ndarray, np.ndarray]:
    columns, rows = read_star_loop(picks.path)
    names = ("rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ")
    missing = [name for name in names if name not in columns]
    if missing:
        raise SystemExit(f"{picks.path} has no {', '.join(missing)}")
    xyz = np.array([[float(row[columns.index(name)]) for name in names] for row in rows])
    score = (np.array([float(row[columns.index("rlnLCCmax")]) for row in rows])
             if "rlnLCCmax" in columns else np.full(len(rows), np.nan))
    return xyz.reshape(-1, 3), score


def series_inputs(registry: ArtifactRegistry, series: str, *, masked_label: str,
                  unmasked_label: str, dilation_px: int | None
                  ) -> tuple[Artifact, np.ndarray, np.ndarray, str]:
    """The unmasked picks, the masked search's mask (checked), the membranes, and a
    line saying where the mask came from."""

    unmasked = one_pick_list(registry, series, unmasked_label)
    masked = one_pick_list(registry, series, masked_label)
    if unmasked.parameters.get("segmentation_id") is not None:
        raise SystemExit(f"{unmasked.id} was searched inside "
                         f"{unmasked.parameters['segmentation_id']}: not a search without a mask")
    segmentation_id = masked.parameters.get("segmentation_id")
    if segmentation_id is None:
        raise SystemExit(f"{masked.id} was searched without a mask: nothing to compare with")
    tomogram_id = unmasked.parameters.get("input_tomogram_id")
    if tomogram_id != masked.parameters.get("input_tomogram_id"):
        raise SystemExit(f"{unmasked.id} was searched in {tomogram_id}, {masked.id} in "
                         f"{masked.parameters.get('input_tomogram_id')}: not the same tomogram")
    tomogram = registry.get(str(tomogram_id))
    segmentation = registry.get(str(segmentation_id))
    mask = tomogram_search_mask(segmentation, tomogram=tomogram, dilation_px=dilation_px) > 0
    recorded = masked.parameters.get("tomogram_mask_coverage")
    if not isinstance(recorded, int | float):
        raise SystemExit(f"{masked.id} does not record how much of the tomogram its mask "
                         "admitted, so the mask cannot be shown to be the one it was searched in")
    coverage = float(mask.mean())
    grown = f"grown by {dilation_px} px" if dilation_px else "not grown"
    if not math.isclose(coverage, float(recorded), rel_tol=1e-6):
        raise SystemExit(f"{masked.id} was searched inside a mask admitting "
                         f"{float(recorded):.4%} of the tomogram, and {segmentation_id} "
                         f"{grown} admits {coverage:.4%}: the config's dilation is not the "
                         "one the search used")
    line = f"{segmentation_id} {grown}, {coverage:.2%} of the volume, as {masked.id} records"
    return unmasked, mask, load_membrane_mask(segmentation), line


def _number(value: float, digits: int = 1, sign: str = "") -> str:
    return "-" if value is None or (isinstance(value, float) and math.isnan(value)) \
        else f"{value:{sign}.{digits}f}"


def report_lines(series: str, unmasked: str, mask_line: str, result: dict[str, Any]) -> list[str]:
    size = result["voxel_size_angstrom"]
    lines = [
        f"{series}: {result['picks']} picks of {unmasked}, {result['inside_mask']} inside the "
        f"masked search's mask, {result['outside_mask']} outside",
        f"  mask: {mask_line}",
        f"  spheres: {len(result['spheres'])} fitted to the membrane's components, "
        f"{len(result['rejected_components'])} components not spheres; "
        f"{result['unassigned_picks']} picks with no sphere",
    ]
    # Each sphere, to spot two concentric ones (a lattice segmented as membrane too)
    # or a radius no VLP has.
    lines += [f"    sphere {one['component']}: centre "
              f"({', '.join(f'{value:.0f}' for value in one['centre_xyz'])}), radius "
              f"{one['radius_px']:.1f} px ({one['radius_px'] * size:.0f} A), rms "
              f"{one['rms_px']:.1f} px, {one['voxels']} voxels" for one in result["spheres"]]
    lines += [f"    component {one['component']} ({one['voxels']} voxels): {one['reason']}"
              for one in result["rejected_components"]]
    layer_px, layer_a = result["layer_offset_px"], result["layer_offset_angstrom"]
    lines.append(
        f"  layer {_number(layer_px)} px ({_number(layer_a, 0)} A) from the membrane, "
        f"{result['layer_source']}; shell +-{_number(result['shell_half_width_px'])} px")
    lines.append("  from the beam  membrane   mask over   on the layer, inside   "
                 "on the layer, outside")
    lines.append("  (deg)          segmented  the layer   found  by chance       "
                 "found  by chance")
    for row in result["by_polar_angle"]:
        low, high = row["polar_deg"]
        segmented = row["membrane_segmented"]
        covers = row["mask_covers_shell"]
        lines.append(
            f"  {low:3.0f}-{high:<3.0f}        "
            f"{'-' if math.isnan(segmented) else f'{segmented:6.0%}':>6}     "
            f"{'-' if math.isnan(covers) else f'{covers:6.0%}':>6}     "
            f"{row['picks_in']:5d}  {row['expected_in']:8.1f}       "
            f"{row['picks_out']:5d}  {row['expected_out']:8.1f}")
    shell_z = _number(result["outside_on_shell_z"], sign="+")
    pole_z = _number(result["outside_at_pole_z"], sign="+")
    lines.append(
        f"  outside the mask on the layer: {result['outside_on_shell']} picks, by chance "
        f"{result['outside_on_shell_expected']:.1f} ({shell_z} SE); within {POLE_DEG:.0f} deg "
        f"of a pole {result['outside_at_pole']}, by chance "
        f"{result['outside_at_pole_expected']:.1f} ({pole_z} SE)")
    share = {key: _number(100 * value, 0)
             for key, value in result["share_at_lattice_spacing"].items()}
    nearest = {key: _number(value) for key, value in result["nearest_shell_pick_px"].items()}
    lines.append(
        f"  lattice spacing {result['lattice_spacing_px']:.1f} px "
        f"({result['lattice_spacing_px'] * size:.0f} A): nearest pick on the layer at "
        f"0.75-1.25x for {share['outside_on_shell']}% of those outside (median "
        f"{nearest['outside_on_shell']} px), {share['inside_on_shell']}% inside (median "
        f"{nearest['inside_on_shell']} px); nearest pick of any kind for the picks outside "
        f"off the layer {share['outside_off_shell']}%")
    score = {key: _number(value, 3) for key, value in result["median_score"].items()}
    lines.append(
        f"  median score: on the layer inside {score['inside_on_shell']}, outside "
        f"{score['outside_on_shell']} (at a pole {score['outside_at_pole']}), off the layer "
        f"outside {score['outside_off_shell']}")
    return lines


def write_table(path: Path, rows: list[tuple[str, np.ndarray, np.ndarray, dict[str, Any]]]
                ) -> None:
    header = ["series", "row", "x", "y", "z", "score", "inside_mask", "sphere",
              "radial_offset_px", "polar_deg", "on_layer"]
    lines = ["\t".join(header)]
    for series, xyz, score, result in rows:
        per = result["per_pick"]
        for row in range(len(xyz)):
            lines.append("\t".join([
                series, str(row), *(f"{value:.1f}" for value in xyz[row]),
                _number(float(score[row]), 4), str(int(per["inside_mask"][row])),
                str(per["sphere"][row]), _number(per["radial_offset_px"][row], 2),
                _number(per["polar_deg"][row], 1), str(int(per["on_shell"][row]))]))
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path,
                        help="the masked lane: its label and its [pick] dilation")
    parser.add_argument("--unmasked", required=True,
                        help="the label of the picks searched without the mask")
    parser.add_argument("--series", action="append", default=None,
                        help="default: the config's [run] series")
    parser.add_argument("--layer-window-angstrom", nargs=2, type=float, default=(-250.0, -50.0),
                        metavar=("FROM", "TO"),
                        help="where under the membrane to look for the layer (default -250 -50)")
    parser.add_argument("--layer-offset-angstrom", type=float, default=None,
                        help="the layer's depth from the membrane, negative inside, instead")
    parser.add_argument("--shell-half-width-angstrom", type=float, default=50.0)
    parser.add_argument("--lattice-spacing-angstrom", type=float, default=78.0,
                        help="Gag hexamers 75-80 A apart (default 78)")
    parser.add_argument("--table", type=Path, help="a TSV row per pick")
    parser.add_argument("--json", type=Path, help="everything printed, as JSON")
    args = parser.parse_args()

    _, cfg = run_series.read_config(args.config)
    masked_label = cfg["lane"]["variant"]
    pick = cfg.get("pick", {})
    if not pick.get("use_segmentation_mask"):
        parser.error(f"{args.config} does not search inside the membranes")
    dilation = pick.get("segmentation_mask_dilation_px")
    series_list = args.series or list(cfg.get("run", {}).get("series", []))
    if not series_list:
        parser.error("no series: name them with --series")
    registry = ArtifactRegistry.load(args.project / "artifacts.json")

    results: dict[str, Any] = {}
    table_rows = []
    for series in series_list:
        unmasked, mask, membrane, mask_line = series_inputs(
            registry, series, masked_label=masked_label, unmasked_label=args.unmasked,
            dilation_px=dilation)
        xyz, score = read_picks(unmasked)
        voxel = unmasked.pixel_spacing_angstrom
        if voxel is None or not voxel > 0:
            raise SystemExit(f"{unmasked.id} records no voxel size")
        try:
            result = measure(
                xyz, score, mask, membrane, voxel_size=float(voxel),
                layer_window_angstrom=tuple(args.layer_window_angstrom),
                layer_offset_angstrom=args.layer_offset_angstrom,
                shell_half_width_angstrom=args.shell_half_width_angstrom,
                lattice_spacing_angstrom=args.lattice_spacing_angstrom)
        except ValueError as error:
            raise SystemExit(f"{series}: {error}") from None
        print("\n".join(report_lines(series, unmasked.id, mask_line, result)))
        print()
        results[series] = {key: value for key, value in result.items() if key != "per_pick"}
        table_rows.append((series, xyz, score, result))

    found = sum(one["outside_on_shell"] for one in results.values())
    expected = sum(one["outside_on_shell_expected"] for one in results.values())
    at_pole = sum(one["outside_at_pole"] for one in results.values())
    expected_pole = sum(one["outside_at_pole_expected"] for one in results.values())
    print(f"all {len(results)} series: outside the mask on the layer {found} picks, by chance "
          f"{expected:.1f} ({_number(_poisson_z(found, expected), sign='+')} SE); within "
          f"{POLE_DEG:.0f} deg of a pole {at_pole}, by chance {expected_pole:.1f} "
          f"({_number(_poisson_z(at_pole, expected_pole), sign='+')} SE)")
    if args.table:
        write_table(args.table, table_rows)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
