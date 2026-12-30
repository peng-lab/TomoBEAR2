"""Draw two membrane segmentations of one tomogram side by side, and where they agree.

    S=<series>:segmentation:full:membrain-seg
    python scripts/compare_segmentations.py --registry outputs/chlamy/artifacts.json \\
        --pair "$S:bin4=$S:bin4-n2n" [--pair ...] --left-label tomogram --right-label n2n \\
        --out outputs/chlamy/reports/segmentation-bin4-vs-n2n.pdf

The goal: to judge whether MemBrain-seg finds membranes better in a restored
(denoised) tomogram than in the tomogram it was restored from, before giving
restored tomograms a place in segmentation. There is no ground truth: the page
shows where the two agree and where each alone finds membrane, over the
volumes, for the eye to judge which is right.

Both segmentations must lie in one frame: two of one tomogram, or one of a
tomogram and one of a volume restored from it, which restore-tomogram keeps in
the tomogram's frame (segment-tomogram --tomogram-id). Otherwise the script
refuses.

One page per pair:

- three depths (compare_tomograms' fractions of the thickness) and a side
  view (XZ) through the middle;
- the left volume with its segmentation, the right volume with its own, and
  the right volume with both: yellow where both segment, magenta where only
  the left does, cyan where only the right does;
- the share of each depth that each segments, and the share of each
  segmentation that lies within TOLERANCE_VOXELS of the other.

Volumes are drawn as the report draws them: 10 nm slabs, smoothed by one voxel,
each on its own grey scale (compare_tomograms.grey_scale). A segmentation is
drawn where any voxel of the slab is segmented.

Writes only the PDF. Nothing is registered.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_tomograms import DEPTH_FRACTIONS, grey_scale  # noqa: E402

TOLERANCE_VOXELS = 2
"""A segmented voxel counts as found by the other within this many voxels on each axis."""
CHUNK_DEPTH = 64
"""Depths read at once when counting over a whole volume."""
COLOURS = {
    "both": (1.0, 0.85, 0.0),
    "left": (0.85, 0.0, 0.85),
    "right": (0.0, 0.8, 0.9),
}
"""Overlay colours: both segment, only the left, only the right."""
OVERLAY_ALPHA = 0.55
CAPTION_WIDTH = 60


class Refused(Exception):
    """A pair this script will not compare, with the reason."""


@dataclass(frozen=True)
class Side:
    """One segmentation, the volume it was made from, and that volume's frame."""

    segmentation_id: str
    volume_id: str
    frame_id: str
    segmentation: Any
    volume: Any


@dataclass(frozen=True)
class Agreement:
    """Segmented voxels of each side, and how many of them the other finds nearby."""

    left: int
    left_near_right: int
    right: int
    right_near_left: int

    @staticmethod
    def share(part: int, whole: int) -> float:
        return part / whole if whole else float("nan")


def _side(registry: Any, segmentation_id: str) -> Side:
    import zarr

    from tomobear.models import ArtifactKind

    try:
        segmentation = registry.get(segmentation_id)
    except KeyError:
        raise Refused(f"no {segmentation_id} in the registry") from None
    if segmentation.kind is not ArtifactKind.SEGMENTATION:
        raise Refused(f"{segmentation_id} is a {segmentation.kind.value}, not a segmentation")
    volume_id = segmentation.parameters.get("input_tomogram_id")
    if not isinstance(volume_id, str):
        volume_id = segmentation.parent_ids[0] if segmentation.parent_ids else None
    if volume_id is None:
        raise Refused(f"{segmentation_id} records no volume it was made from")
    volume = registry.get(volume_id)
    frame_id = volume.id
    if volume.kind is ArtifactKind.DENOISED_TOMOGRAM:
        source = volume.parameters.get("input_tomogram_id")
        if not isinstance(source, str):
            raise Refused(f"{volume.id} records no tomogram it was restored from")
        frame_id = source
    return Side(
        segmentation_id=segmentation_id,
        volume_id=volume.id,
        frame_id=frame_id,
        segmentation=zarr.open(segmentation.path, mode="r"),
        volume=zarr.open(volume.path, mode="r"),
    )


def check_pair(left: Side, right: Side) -> None:
    """Refuse two segmentations that do not lie in one frame, or differ in shape."""

    if left.frame_id != right.frame_id:
        raise Refused(
            f"{left.segmentation_id} lies in {left.frame_id}'s frame and "
            f"{right.segmentation_id} in {right.frame_id}'s: they are not one tomogram's"
        )
    shapes = {
        tuple(int(n) for n in array.shape)
        for array in (left.segmentation, right.segmentation, left.volume, right.volume)
    }
    if len(shapes) != 1:
        raise Refused(
            f"{left.segmentation_id}, {right.segmentation_id} and their volumes differ in "
            f"shape: {sorted(shapes)}"
        )


def _dilated(mask: np.ndarray, tolerance: int) -> np.ndarray:
    from scipy import ndimage

    if tolerance <= 0:
        return mask
    cube = np.ones((3, 3, 3), dtype=bool)
    return np.asarray(ndimage.binary_dilation(mask, structure=cube, iterations=tolerance))


def _near(of: Any, to: Any, tolerance: int, chunk: int) -> tuple[int, int]:
    """Voxels segmented in `of`, and how many lie within `tolerance` of one in `to`."""

    depth = int(of.shape[0])
    total = near = 0
    for start in range(0, depth, chunk):
        stop = min(depth, start + chunk)
        mask = np.asarray(of[start:stop]) > 0
        low, high = max(0, start - tolerance), min(depth, stop + tolerance)
        other = _dilated(np.asarray(to[low:high]) > 0, tolerance)[start - low : stop - low]
        total += int(mask.sum())
        near += int((mask & other).sum())
    return total, near


def agreement(
    left: Any, right: Any, tolerance: int = TOLERANCE_VOXELS, chunk: int = CHUNK_DEPTH
) -> Agreement:
    """How much of each segmentation the other finds within `tolerance` voxels."""

    left_total, left_near = _near(left, right, tolerance, chunk)
    right_total, right_near = _near(right, left, tolerance, chunk)
    return Agreement(left_total, left_near, right_total, right_near)


def depth_profile(segmentation: Any, chunk: int = CHUNK_DEPTH) -> np.ndarray:
    """The share of each depth that is segmented."""

    depth = int(segmentation.shape[0])
    area = int(segmentation.shape[1]) * int(segmentation.shape[2])
    counts = [
        (np.asarray(segmentation[start : min(depth, start + chunk)]) > 0).sum(axis=(1, 2))
        for start in range(0, depth, chunk)
    ]
    return np.concatenate(counts) / area


def overlay_codes(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """0 neither, 1 both, 2 only the left, 3 only the right."""

    codes = np.zeros(left.shape, dtype=np.uint8)
    codes[left & right] = 1
    codes[left & ~right] = 2
    codes[~left & right] = 3
    return codes


def slab_any(segmentation: Any, axis: int, center: int, half_width: int) -> np.ndarray:
    """Where any voxel of the slab `center - h .. center + h` is segmented."""

    size = int(segmentation.shape[axis])
    start, stop = max(0, center - half_width), min(size, center + half_width + 1)
    index: list[slice] = [slice(None)] * 3
    index[axis] = slice(start, stop)
    slab = np.asarray(segmentation[tuple(index)]) > 0
    return np.asarray(slab.any(axis=axis))


@dataclass(frozen=True)
class Views:
    """One page's pictures: per view, both volumes' slabs and both segmentations."""

    titles: list[str]
    left_images: list[np.ndarray]
    right_images: list[np.ndarray]
    left_masks: list[np.ndarray]
    right_masks: list[np.ndarray]
    depths: list[int]


def views(left: Side, right: Side, voxel_angstrom: float) -> Views:
    from tomobear.reports.imaging import slab_half_width_px, slab_mean, smooth

    half = slab_half_width_px(voxel_angstrom)
    depth, height = int(left.volume.shape[0]), int(left.volume.shape[1])
    depths = [int(round(fraction * (depth - 1))) for fraction in DEPTH_FRACTIONS]
    nm = voxel_angstrom / 10.0
    places = [(0, z) for z in depths] + [(1, height // 2)]
    titles = [f"z = {z * nm:.0f} nm" for z in depths] + ["XZ through the middle"]
    return Views(
        titles=titles,
        left_images=[smooth(slab_mean(left.volume, a, c, half)) for a, c in places],
        right_images=[smooth(slab_mean(right.volume, a, c, half)) for a, c in places],
        left_masks=[slab_any(left.segmentation, a, c, half) for a, c in places],
        right_masks=[slab_any(right.segmentation, a, c, half) for a, c in places],
        depths=depths,
    )


def _draw(
    axes: Any,
    image: np.ndarray,
    limits: tuple[float, float],
    masks: list[tuple[np.ndarray, tuple[float, float, float]]],
    title: str,
) -> None:
    from tomobear.reports.imaging import block_max, block_mean, reduction_factor

    factor = reduction_factor(image.shape)
    axes.imshow(
        block_mean(image, factor),
        cmap="gray",
        vmin=limits[0],
        vmax=limits[1],
        origin="lower",
        interpolation="nearest",
    )
    for mask, colour in masks:
        shown = block_max(mask.astype(np.uint8), factor) > 0
        rgba = np.zeros((*shown.shape, 4))
        rgba[shown] = (*colour, OVERLAY_ALPHA)
        axes.imshow(rgba, origin="lower", interpolation="nearest")
    axes.set_title(title, fontsize=7)
    axes.set_xticks([])
    axes.set_yticks([])


@dataclass(frozen=True)
class Page:
    left: Side
    right: Side
    voxel_angstrom: float
    agreement: Agreement
    left_profile: np.ndarray
    right_profile: np.ndarray


def _caption(page: Page, left_label: str, right_label: str) -> str:
    """The page's caption, wrapped to fit beside the pictures."""

    return "\n".join(
        textwrap.fill(line, CAPTION_WIDTH, subsequent_indent="    ")
        for line in _caption_lines(page, left_label, right_label)
    )


def _caption_lines(page: Page, left_label: str, right_label: str) -> list[str]:
    found = page.agreement
    tolerance = f"within {TOLERANCE_VOXELS} voxels"
    voxels = int(np.prod(page.left.segmentation.shape))
    lines = [
        f"left ({left_label}): {page.left.segmentation_id}, made from {page.left.volume_id}",
        f"right ({right_label}): {page.right.segmentation_id}, made from {page.right.volume_id}",
        f"segmented: left {found.left / voxels:.2%} of the volume, "
        f"right {found.right / voxels:.2%}",
        f"of the left's voxels, the right segments "
        f"{Agreement.share(found.left_near_right, found.left):.0%} {tolerance}",
        f"of the right's voxels, the left segments "
        f"{Agreement.share(found.right_near_left, found.right):.0%} {tolerance}",
        "third column, over the right volume: yellow both, magenta only the left, "
        "cyan only the right",
        "10 nm slabs, a segmentation drawn where any voxel of the slab is segmented; "
        "each volume on its own grey scale",
    ]
    return lines


def _pages(pages: list[Page], left_label: str, right_label: str, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot
    from matplotlib.backends.backend_pdf import PdfPages

    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        for page in pages:
            pictures = views(page.left, page.right, page.voxel_angstrom)
            left_range = grey_scale(pictures.left_images)
            right_range = grey_scale(pictures.right_images)
            figure = pyplot.figure(figsize=(11.69, 8.27))
            figure.suptitle(page.left.frame_id, x=0.02, ha="left", fontsize=11, weight="bold")
            grid = figure.add_gridspec(
                4, 4, width_ratios=(1, 1, 1, 0.95), height_ratios=(1, 1, 1, 0.7), hspace=0.3
            )
            rows = zip(
                pictures.titles,
                pictures.left_images,
                pictures.right_images,
                pictures.left_masks,
                pictures.right_masks,
                strict=True,
            )
            for row, (title, left_image, right_image, left_mask, right_mask) in enumerate(rows):
                codes = overlay_codes(left_mask, right_mask)
                _draw(
                    figure.add_subplot(grid[row, 0]),
                    left_image,
                    left_range,
                    [(left_mask, COLOURS["left"])],
                    f"{left_label} · {title}",
                )
                _draw(
                    figure.add_subplot(grid[row, 1]),
                    right_image,
                    right_range,
                    [(right_mask, COLOURS["right"])],
                    f"{right_label} · {title}",
                )
                both = [
                    (codes == 1, COLOURS["both"]),
                    (codes == 2, COLOURS["left"]),
                    (codes == 3, COLOURS["right"]),
                ]
                _draw(
                    figure.add_subplot(grid[row, 2]),
                    right_image,
                    right_range,
                    both,
                    f"both, over {right_label} · {title}",
                )
            profile = figure.add_subplot(grid[0:2, 3])
            nm = page.voxel_angstrom / 10.0
            z_nm = np.arange(page.left_profile.size) * nm
            profile.plot(z_nm, 100 * page.left_profile, color=COLOURS["left"], label=left_label)
            profile.plot(z_nm, 100 * page.right_profile, color=COLOURS["right"], label=right_label)
            for z in pictures.depths:
                profile.axvline(z * nm, color="0.6", linewidth=0.6)
            profile.set_xlabel("z (nm)", fontsize=7)
            profile.set_ylabel("segmented (% of the depth)", fontsize=7)
            profile.tick_params(labelsize=6)
            profile.legend(fontsize=6)
            notes = figure.add_subplot(grid[2:4, 3])
            notes.axis("off")
            notes.text(
                0,
                1,
                _caption(page, left_label, right_label),
                va="top",
                fontsize=5.5,
                family="monospace",
            )
            pdf.savefig(figure)
            pyplot.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument(
        "--pair",
        action="append",
        required=True,
        help="'<segmentation id>=<segmentation id>' of one tomogram",
    )
    parser.add_argument("--left-label", default="left", help="what the left volumes are")
    parser.add_argument("--right-label", default="right", help="what the right volumes are")
    parser.add_argument("--out", type=Path, required=True, help="PDF to write")
    args = parser.parse_args(argv)

    from tomobear.artifacts import ArtifactRegistry

    registry = ArtifactRegistry.load(args.registry)
    pages = []
    for pair in args.pair:
        if "=" not in pair:
            parser.error(f"--pair {pair!r} is not '<segmentation id>=<segmentation id>'")
        left_id, right_id = pair.split("=", 1)
        try:
            left, right = _side(registry, left_id), _side(registry, right_id)
            check_pair(left, right)
        except Refused as refusal:
            print(refusal, file=sys.stderr)
            return 1
        voxel = registry.get(left.volume_id).pixel_spacing_angstrom
        if voxel is None:
            print(f"{left.volume_id} records no voxel size", file=sys.stderr)
            return 1
        found = agreement(left.segmentation, right.segmentation)
        page = Page(
            left=left,
            right=right,
            voxel_angstrom=float(voxel),
            agreement=found,
            left_profile=depth_profile(left.segmentation),
            right_profile=depth_profile(right.segmentation),
        )
        print(f"{left.frame_id}:")
        for line in _caption_lines(page, args.left_label, args.right_label)[2:5]:
            print(f"  {line}")
        pages.append(page)
    _pages(pages, args.left_label, args.right_label, args.out)
    print(f"wrote {args.out} ({len(pages)} page{'s' if len(pages) != 1 else ''})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
