"""Draw a pipeline tomogram beside another reconstruction of the same tilt series.

    python scripts/compare_tomograms.py --registry outputs/chlamy/artifacts.json \\
        --pair '<series>:tomogram:fine:bin4=data/empiar-11830/ctf3d_bin4/1680.rec' \\
        [--pair ...] --label "authors' ctf3d_bin4" \\
        --out outputs/chlamy/reports/compare-authors.pdf

The goal: to judge by eye whether this pipeline's tomogram of a series is
worse than one made elsewhere from the same tilt series, the depositors' for
example, before blaming the data or tuning a step. One page per pair: the
pipeline's tomogram at three depths, the other at the depths that match them,
and a side view of each.

The other volume is matched to this pipeline's, not resampled:

- Its thin axis has to be its z, as in this pipeline's tomograms; otherwise
  the script refuses rather than guess which axis is the thickness.
- In plane, it is turned by a multiple of 90 degrees and mirrored or not,
  whichever of the eight correlates best with the pipeline's tomogram, and
  shifted by whole voxels. The correlation is that of the two volumes'
  projections through their middle half, block-averaged to about 256 pixels
  and freed of slow gradients. The page gives the best score and the next
  best transform's: when the two are close, the match is uncertain and the
  page says so.
- A negative best score means the other volume's contrast is inverted. It is
  then negated for the page, which says so.
- In depth, every slab of the pipeline's tomogram is correlated with every
  slab of the other, as it is and turned over, and one offset is kept: the
  one at which the slabs agree best on average. One slab alone does not
  place itself: against the authors' P8 and P6 (2026-12-28), three slabs
  matched on their own scored 0.05 to 0.12, and their offsets spread over
  85 and 209 voxels. When turned over or not score alike, the page says the
  depths are uncertain.
- Turning in plane keeps a volume's hand; mirroring in x and turning over in
  z each reverse it. When exactly one of the two was needed, the two volumes
  are mirror images of each other, and the page says so.

Both are drawn as the report draws a tomogram (tomobear.reports.imaging): a
10 nm slab, smoothed by one voxel, each volume on its own grey scale. The
scale is not the report's 1-99 percentiles but the volume's median plus and
minus 2.33 standard deviations, the deviation read from the interquartile
range. For a volume that is mostly noise the two agree. A denoised volume
has a narrow background and dense objects far below it, which take the 1st
percentile and leave the background light grey: four of six n2n volumes
(2026-12-29) had their median at 179 to 206 of 255.

Either side of a pair may be an MRC or a volume the registry holds, a
tomogram or a restored tomogram, given by its id. An MRC on the left has to be
(z, y, x) like this pipeline's tomograms: one that scripts/dose_filter_check.py
rebuilt from a tomogram's own stack, for example. A restored tomogram on the
right of the tomogram it was made from shows what restoration changed, and the
match is then a check of its own: restore-tomogram turns IsoNet2's input over
in z and back, so it should find the two volumes not turned, not shifted and
not turned over. `--ours-label` names the left volumes on the page, `--label`
the right ones.

Writes only the PDF. Nothing is registered.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

TRANSFORMS = tuple((turns, mirror) for turns in range(4) for mirror in (False, True))
"""In-plane transforms: quarter turns counter-clockwise, then a mirror in x."""
TARGET_PX = 256
"""Registration works on images block-averaged to about this many pixels."""
DEPTH_FRACTIONS = (0.375, 0.5, 0.625)
"""Depths of the three slabs, as fractions of the pipeline tomogram's thickness."""
UNCERTAIN_RATIO = 1.5
"""The best transform must score this many times the next best to count as certain."""
MIN_DEPTH_OVERLAP = 0.5
"""Depth offsets are tried while the volumes share this fraction of the thinner one's depth."""
# Characters per caption line: 6 pt monospace in the page's last column.
CAPTION_WIDTH = 58
GREY_SPREAD = 2.326
"""Half the grey scale in standard deviations: a normal distribution's 99th percentile."""
IQR_PER_SD = 1.349
"""A normal distribution's interquartile range in standard deviations."""


@dataclass(frozen=True)
class PlaneMatch:
    """How the other volume maps onto the pipeline's, in plane.

    After `transform_plane(other, turns, mirror)`, the pipeline's voxel (y, x)
    shows what the other's shows at (y - dy, x - dx).
    """

    turns: int
    mirror: bool
    dy: int
    dx: int
    score: float
    runner_up: float

    @property
    def inverted(self) -> bool:
        return self.score < 0

    @property
    def certain(self) -> bool:
        return abs(self.score) > UNCERTAIN_RATIO * abs(self.runner_up)

    def describe(self) -> str:
        turn = f"turned {90 * self.turns} degrees" if self.turns else "not turned"
        mirror = ", mirrored in x" if self.mirror else ""
        return (
            f"{turn}{mirror}, shifted by ({self.dy}, {self.dx}) voxels in (y, x); "
            f"correlation {self.score:+.3f}, next best transform {self.runner_up:+.3f}"
        )


def transform_plane(volume: Any, turns: int, mirror: bool) -> Any:
    """Quarter turns in the (y, x) plane, then a mirror in x; a view where it can be."""

    turned = np.rot90(volume, turns, axes=(-2, -1))
    return turned[..., ::-1] if mirror else turned


def reduce_volume(volume: Any, factor: int, chunk: int = 16) -> np.ndarray:
    """Every z slice block-averaged by `factor` in plane, read a few slices at a time."""

    depth, height, width = (int(size) for size in volume.shape)
    rows, columns = height // factor, width // factor
    reduced = np.empty((depth, rows, columns), dtype=np.float32)
    for first in range(0, depth, chunk):
        block = np.asarray(volume[first : first + chunk], dtype=np.float32)
        block = block[:, : rows * factor, : columns * factor]
        reduced[first : first + chunk] = block.reshape(
            block.shape[0], rows, factor, columns, factor
        ).mean(axis=(2, 4))
    return reduced


def flatten(image: np.ndarray) -> np.ndarray:
    """Zero mean, slow gradients removed, edges tapered: ready to correlate."""

    from tomobear.reports.imaging import smooth

    image = np.asarray(image, dtype=np.float64)
    image = image - smooth(image.astype(np.float32), sigma_px=min(image.shape) / 16.0)
    taper = np.outer(np.hanning(image.shape[0]), np.hanning(image.shape[1]))
    image = (image - image.mean()) * taper
    return cast(np.ndarray, image - image.mean())


def best_shift(fixed: np.ndarray, moving: np.ndarray) -> tuple[float, int, int]:
    """The normalised correlation's extreme, and the shift (dy, dx) where it lies.

    `fixed` (y, x) matches `moving` (y - dy, x - dx). Both are flattened and
    zero-padded, so the correlation is linear, not circular. The extreme is
    the value farthest from zero: a negative one is an inverted contrast.
    """

    a, b = flatten(fixed), flatten(moving)
    shape = (a.shape[0] + b.shape[0], a.shape[1] + b.shape[1])
    spectrum = np.fft.rfft2(a, s=shape) * np.conj(np.fft.rfft2(b, s=shape))
    correlation = np.fft.irfft2(spectrum, s=shape)
    norm = np.sqrt((a**2).sum() * (b**2).sum())
    if norm == 0:
        return 0.0, 0, 0
    correlation /= norm
    index = np.unravel_index(int(np.argmax(np.abs(correlation))), correlation.shape)
    dy, dx = (
        int(i) if i <= size // 2 else int(i) - size for i, size in zip(index, shape, strict=True)
    )
    return float(correlation[index]), dy, dx


def middle_projection(reduced: np.ndarray) -> np.ndarray:
    depth = reduced.shape[0]
    return np.asarray(reduced[depth // 4 : max(depth // 4 + 1, 3 * depth // 4)].mean(axis=0))


def match_plane(ours: np.ndarray, other: np.ndarray, factor: int) -> PlaneMatch:
    """The in-plane transform and shift, from volumes already reduced by `factor`."""

    fixed = middle_projection(ours)
    projection = middle_projection(other)
    scored = []
    for turns, mirror in TRANSFORMS:
        score, dy, dx = best_shift(fixed, transform_plane(projection, turns, mirror))
        scored.append((abs(score), score, turns, mirror, dy, dx))
    scored.sort(key=lambda item: item[0], reverse=True)
    _, score, turns, mirror, dy, dx = scored[0]
    return PlaneMatch(
        turns=turns,
        mirror=mirror,
        dy=dy * factor,
        dx=dx * factor,
        score=score,
        runner_up=scored[1][1],
    )


def overlap(size_ours: int, size_other: int, shift: int) -> tuple[int, int]:
    """The pipeline-side range [start, stop) that both volumes cover along one axis."""

    return max(0, shift), min(size_ours, size_other + shift)


def slab_images(volume: np.ndarray, half_width: int) -> np.ndarray:
    """Every full slab of `volume` along z, flattened, scaled to unit norm and raveled.

    Rows of slabs that do not fit, or that are blank, are NaN.
    """

    depth = volume.shape[0]
    sums = np.concatenate([np.zeros((1, *volume.shape[1:])), np.cumsum(volume, axis=0)])
    images = np.full((depth, volume.shape[1] * volume.shape[2]), np.nan, dtype=np.float32)
    for center in range(half_width, depth - half_width):
        image = flatten(
            (sums[center + half_width + 1] - sums[center - half_width]) / (2 * half_width + 1)
        )
        norm = np.sqrt((image**2).sum())
        if norm:
            images[center] = (image / norm).ravel()
    return images


def diagonal_means(scores: np.ndarray, min_count: int) -> dict[int, float]:
    """For each offset d, the mean of scores[i, i + d] over the i where both slabs exist.

    Offsets with fewer than `min_count` such pairs are left out.
    """

    means = {}
    for offset in range(-(scores.shape[0] - 1), scores.shape[1]):
        diagonal = np.diagonal(scores, offset=offset)
        valid = diagonal[np.isfinite(diagonal)]
        if valid.size >= min_count:
            means[offset] = float(valid.mean())
    return means


@dataclass(frozen=True)
class DepthMatch:
    """Where the other volume's slabs lie: one offset for all depths, turned over or not."""

    ours: tuple[int, ...]
    other: tuple[int, ...]
    scores: tuple[float, ...]
    upside_down: bool
    offset: int
    score: float
    runner_up: float
    """The best mean correlation with the other volume turned the other way."""

    @property
    def certain(self) -> bool:
        return self.score > UNCERTAIN_RATIO * max(self.runner_up, 0.0)


def match_depths(
    ours: np.ndarray,
    other: np.ndarray,
    plane: PlaneMatch,
    factor: int,
    half_width: int,
) -> DepthMatch:
    """The depth offset at which the slabs agree best on average; reduced volumes, other in plane.

    Every slab of one volume is correlated with every slab of the other, so the
    offset and whether the other is upside down are chosen by all depths
    together: one slab alone correlates too weakly in a real tomogram to place
    it.
    """

    y0, y1 = overlap(ours.shape[1] * factor, other.shape[1] * factor, plane.dy)
    x0, x1 = overlap(ours.shape[2] * factor, other.shape[2] * factor, plane.dx)
    ys, xs = slice(y0 // factor, y1 // factor), slice(x0 // factor, x1 // factor)
    yo = slice((y0 - plane.dy) // factor, (y0 - plane.dy) // factor + (ys.stop - ys.start))
    xo = slice((x0 - plane.dx) // factor, (x0 - plane.dx) // factor + (xs.stop - xs.start))
    sign = -1.0 if plane.inverted else 1.0
    mine = slab_images(np.asarray(ours[:, ys, xs]), half_width)
    theirs = slab_images(sign * np.asarray(other[:, yo, xo]), half_width)
    thinner = min(ours.shape[0], other.shape[0])
    min_count = max(1, int(MIN_DEPTH_OVERLAP * thinner) - 2 * half_width)
    best: dict[bool, tuple[float, int]] = {}
    for turned_over in (False, True):
        stack = theirs[::-1] if turned_over else theirs
        means = diagonal_means(mine @ stack.T, min_count)
        offset = max(means, key=means.__getitem__)
        best[turned_over] = (means[offset], offset)
    upside_down = best[True][0] > best[False][0]
    score, offset = best[upside_down]
    stack = theirs[::-1] if upside_down else theirs
    depths = tuple(int(round(f * (ours.shape[0] - 1))) for f in DEPTH_FRACTIONS)
    found = tuple(min(max(z + offset, half_width), other.shape[0] - 1 - half_width) for z in depths)
    scores = tuple(
        float(mine[z] @ stack[z_other]) for z, z_other in zip(depths, found, strict=True)
    )
    return DepthMatch(
        ours=depths,
        other=found,
        scores=scores,
        upside_down=upside_down,
        offset=offset,
        score=score,
        runner_up=best[not upside_down][0],
    )


@dataclass(frozen=True)
class Comparison:
    label: str
    ours_id: str
    other_name: str
    voxel_angstrom: float
    plane: PlaneMatch
    depths: DepthMatch
    header_labels: tuple[str, ...]
    ours_label: str = "this pipeline"


def mirror_image(plane: PlaneMatch, depths: DepthMatch) -> bool:
    """Whether the other volume has the opposite hand to this pipeline's."""

    return plane.mirror != depths.upside_down


def compare(ours: Any, other: Any, voxel_angstrom: float) -> tuple[PlaneMatch, DepthMatch]:
    """Match `other` onto `ours`, both (z, y, x) with z the thinnest axis."""

    from tomobear.reports.imaging import slab_half_width_px

    for name, volume in (("pipeline tomogram", ours), ("other volume", other)):
        shape = tuple(int(size) for size in volume.shape)
        if len(shape) != 3 or shape[0] >= min(shape[1:]):
            raise ValueError(
                f"the {name} is {shape} (z, y, x): its z is not its thinnest axis, so which "
                "axis is the thickness is not known"
            )
    factor = max(1, round(max(int(ours.shape[1]), int(ours.shape[2])) / TARGET_PX))
    reduced_ours = reduce_volume(ours, factor)
    reduced_other = reduce_volume(other, factor)
    plane = match_plane(reduced_ours, reduced_other, factor)
    turned = np.ascontiguousarray(transform_plane(reduced_other, plane.turns, plane.mirror))
    depths = match_depths(reduced_ours, turned, plane, factor, slab_half_width_px(voxel_angstrom))
    return plane, depths


def other_in_place(other: Any, plane: PlaneMatch, depths: DepthMatch) -> Any:
    """The other volume turned, mirrored, turned over and negated as the match says."""

    volume = transform_plane(other, plane.turns, plane.mirror)
    if depths.upside_down:
        volume = volume[::-1]
    return volume


@dataclass(frozen=True)
class Pictures:
    """One page's images: the three depths and the side view of each volume, on its scale."""

    ours: list[np.ndarray]
    other: list[np.ndarray]
    ours_side: np.ndarray
    other_side: np.ndarray


def pictures(comparison: Comparison, ours: Any, other: Any) -> Pictures:
    """Slabs as the report draws them, over the region both volumes cover."""

    from tomobear.reports.imaging import slab_half_width_px, slab_mean, smooth

    plane, depths = comparison.plane, comparison.depths
    half = slab_half_width_px(comparison.voxel_angstrom)
    placed = other_in_place(other, plane, depths)
    sign = -1.0 if plane.inverted else 1.0
    y0, y1 = overlap(int(ours.shape[1]), int(placed.shape[1]), plane.dy)
    x0, x1 = overlap(int(ours.shape[2]), int(placed.shape[2]), plane.dx)
    ys, xs = slice(y0, y1), slice(x0, x1)
    yo, xo = slice(y0 - plane.dy, y1 - plane.dy), slice(x0 - plane.dx, x1 - plane.dx)
    y_mid = (y0 + y1) // 2
    return Pictures(
        ours=[smooth(slab_mean(ours, 0, z, half)[ys, xs]) for z in depths.ours],
        other=[smooth(sign * slab_mean(placed, 0, z, half)[yo, xo]) for z in depths.other],
        ours_side=smooth(slab_mean(ours, 1, y_mid, half)[:, xs]),
        other_side=smooth(sign * slab_mean(placed, 1, y_mid - plane.dy, half)[:, xo]),
    )


def grey_scale(images: list[np.ndarray]) -> tuple[float, float]:
    """One grey scale for a volume's pictures: its median, GREY_SPREAD deviations each way.

    The deviation is read from the interquartile range, so the bulk of the
    volume sets it and the densest objects do not (see the module docstring).
    """

    values = np.concatenate([image[np.isfinite(image)].ravel() for image in images])
    if values.size == 0:
        return 0.0, 1.0
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    half = GREY_SPREAD * (q3 - q1) / IQR_PER_SD
    if half <= 0:
        half = 0.5
    return float(median - half), float(median + half)


def _pages(comparisons: list[tuple[Comparison, Any, Any]], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot
    from matplotlib.backends.backend_pdf import PdfPages

    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        for comparison, ours, other in comparisons:
            images = pictures(comparison, ours, other)
            ours_range = grey_scale([*images.ours, images.ours_side])
            other_range = grey_scale([*images.other, images.other_side])
            depths = comparison.depths
            nm = comparison.voxel_angstrom / 10.0
            figure = pyplot.figure(figsize=(11.69, 8.27))
            figure.suptitle(comparison.ours_id, x=0.02, ha="left", fontsize=12, weight="bold")
            grid = figure.add_gridspec(3, 3, height_ratios=(1, 1, 0.75), hspace=0.35)
            for column, (image, z) in enumerate(zip(images.ours, depths.ours, strict=True)):
                title = f"{comparison.ours_label} · z = {z * nm:.0f} nm"
                _draw(figure.add_subplot(grid[0, column]), image, ours_range, title)
            rows = zip(images.other, depths.other, depths.scores, strict=True)
            for column, (image, z, score) in enumerate(rows):
                title = f"{comparison.label} · z = {z * nm:.0f} nm (r {score:.2f})"
                _draw(figure.add_subplot(grid[1, column]), image, other_range, title)
            title = f"{comparison.ours_label} · XZ through the middle"
            _draw(figure.add_subplot(grid[2, 0]), images.ours_side, ours_range, title)
            title = f"{comparison.label} · XZ at the same y"
            _draw(figure.add_subplot(grid[2, 1]), images.other_side, other_range, title)
            notes = figure.add_subplot(grid[2, 2])
            notes.axis("off")
            caption = "\n".join(
                textwrap.fill(line, CAPTION_WIDTH, subsequent_indent="    ")
                for line in _caption(comparison).splitlines()
            )
            notes.text(0, 1, caption, va="top", fontsize=6, family="monospace")
            pdf.savefig(figure)
            pyplot.close(figure)


def _draw(axes: Any, image: np.ndarray, limits: tuple[float, float], title: str) -> None:
    from tomobear.reports.imaging import block_mean, reduction_factor

    factor = reduction_factor(image.shape)
    axes.imshow(
        block_mean(image, factor),
        cmap="gray",
        vmin=limits[0],
        vmax=limits[1],
        origin="lower",
        interpolation="nearest",
    )
    axes.set_title(title, fontsize=8)
    axes.set_xticks([])
    axes.set_yticks([])


def _caption(comparison: Comparison) -> str:
    plane, depths = comparison.plane, comparison.depths
    lines = [
        f"other: {comparison.other_name}",
        f"in plane: {plane.describe()}",
    ]
    if not plane.certain:
        lines.append("UNCERTAIN: the next best transform scores almost as high")
    if plane.inverted:
        lines.append("the other's contrast is inverted: negated here")
    if not depths.certain:
        drawn = "turned over" if depths.upside_down else "as it is"
        lines.append(f"UNCERTAIN in depth: turned over or not score almost alike; drawn {drawn}")
    elif depths.upside_down:
        lines.append("the other is upside down in z: turned over here")
    if plane.certain and depths.certain:
        if mirror_image(plane, depths):
            lines.append("the two are mirror images of each other: opposite hands")
        else:
            lines.append("the two have the same hand")
    lines.append(
        f"depth offset (other - this): {depths.offset:+d} voxels; mean correlation "
        f"{depths.score:+.3f} over the slabs, {depths.runner_up:+.3f} turned the other way"
    )
    lines.append(
        "10 nm slabs, smoothed by 1 voxel; each volume on its own grey scale, "
        "its median +- 2.33 SD read from the quartiles"
    )
    if comparison.header_labels:
        lines.append("the other's MRC labels:")
        # IMOD pads its labels with spaces before the date.
        lines.extend("  " + " ".join(label.split()) for label in comparison.header_labels)
    return "\n".join(lines)


class _Refused(Exception):
    """A side of a pair that cannot be drawn; the message says why."""


def _open_volume(
    text: str, registry: Any, registry_path: Path | None
) -> tuple[Any, float, tuple[str, ...], str]:
    """A pair's side: the volume, its voxel in angstrom, its MRC labels and its name.

    An existing file is read as an MRC; anything else is a registry id. The
    caller has made sure a registry is there for an id.
    """

    import mrcfile
    import zarr

    from tomobear.models import ArtifactKind

    if Path(text).is_file():
        handle = mrcfile.mmap(Path(text), mode="r", permissive=True)
        voxel = float(handle.voxel_size.x)
        if voxel <= 0:
            raise _Refused(f"{text} records no voxel size")
        labels = tuple(
            label.decode("ascii", "replace").strip()
            for label in handle.header.label[: int(handle.header.nlabl)]
        )
        return handle.data, voxel, labels, Path(text).name
    try:
        artifact = registry.get(text)
    except KeyError:
        series = text.split(":", 1)[0]
        known = sorted(
            volume.id
            for kind in (ArtifactKind.TOMOGRAM, ArtifactKind.DENOISED_TOMOGRAM)
            for volume in registry.by_kind(kind)
            if volume.id.startswith(f"{series}:")
        )
        raise _Refused(
            f"no {text} in {registry_path}; tomograms of {series}: " + (", ".join(known) or "none")
        ) from None
    if artifact.pixel_spacing_angstrom is None:
        raise _Refused(f"{text} records no voxel size")
    return zarr.open(artifact.path, mode="r"), float(artifact.pixel_spacing_angstrom), (), text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--registry", type=Path, help="needed for registry ids")
    parser.add_argument(
        "--pair",
        action="append",
        required=True,
        help="'<id or MRC>=<id or MRC>': a pipeline tomogram and another volume of the series",
    )
    parser.add_argument("--label", default="other", help="what the right-hand volumes are")
    parser.add_argument(
        "--ours-label", default="this pipeline", help="what the left-hand volumes are"
    )
    parser.add_argument("--out", type=Path, required=True, help="PDF to write")
    args = parser.parse_args(argv)

    from tomobear.artifacts import ArtifactRegistry

    registry = ArtifactRegistry.load(args.registry) if args.registry else None
    pages = []
    for pair in args.pair:
        if "=" not in pair:
            parser.error(f"--pair {pair!r} is not '<id or MRC>=<id or MRC>'")
        tomogram_id, other_text = pair.split("=", 1)
        for side in (tomogram_id, other_text):
            if registry is None and not Path(side).is_file():
                parser.error(f"{side!r} is not a file, and a registry id needs --registry")
        try:
            ours, voxel, _, _ = _open_volume(tomogram_id, registry, args.registry)
            other, other_voxel, labels, other_name = _open_volume(
                other_text, registry, args.registry
            )
        except _Refused as refusal:
            print(refusal, file=sys.stderr)
            return 1
        if abs(other_voxel - voxel) > 0.01 * voxel:
            print(
                f"{other_text} has {other_voxel:.3f} A voxels and {tomogram_id} {voxel:.3f} A: "
                "the script does not resample",
                file=sys.stderr,
            )
            return 1
        print(f"matching {other_text} to {tomogram_id}")
        plane, depths = compare(ours, other, voxel)
        comparison = Comparison(
            label=args.label,
            ours_id=tomogram_id,
            other_name=other_name,
            voxel_angstrom=voxel,
            plane=plane,
            depths=depths,
            header_labels=labels,
            ours_label=args.ours_label,
        )
        for line in _caption(comparison).splitlines()[:5]:
            print(f"  {line}")
        pages.append((comparison, ours, other))
    _pages(pages, args.out)
    print(f"wrote {args.out} ({len(pages)} pages)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
