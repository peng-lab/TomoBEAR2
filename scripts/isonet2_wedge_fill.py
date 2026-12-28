"""What did IsoNet2 keep and what did it change, by side of the missing wedge?

Usage:
    python scripts/isonet2_wedge_fill.py --registry outputs/chlamy/artifacts.json \\
        --model isonet2_model:<name>       # every tomogram that model restored
    python scripts/isonet2_wedge_fill.py --registry outputs/chlamy/artifacts.json \\
        --restored '<series>:tomogram:full:isonet2:<name>:<variant>'
    python scripts/isonet2_wedge_fill.py --registry outputs/chlamy/artifacts.json \\
        --model isonet2_model:<name> --against isonet2_model:<control>

The goal: after a trial run, to see that IsoNet2 takes for missing the side of
the wedge the tilt series did not record, not its mirror. The orientation it is
given was measured with IMOD on random images (docs/isonet2_backend.md). This
repeats the question on real data, against the IsoNet2 that actually ran.

Both volumes, the tomogram and its restored version, are taken in the
orientation IsoNet2 was given (the canonical one reversed in z). Their power
spectra are averaged over ky. In the (kz, kx) plane, a tilt theta of
[tilt_min, tilt_max] samples the line kz = tan(theta) kx. The plane is then
split by that range and by its mirror [-tilt_max, -tilt_min]:

    both       sampled, and so is the mirror: a reference
    recorded   sampled; the mirror says missing    <- where the data are
    missing    not sampled; the mirror says sampled  <- the true wedge side
    neither    missing either way

The table gives each region's mean log power before and after, at 0.05 to 0.2
cycles per voxel, relative to `both`. That cancels IsoNet2's own
normalisation. When the tilt range is nearly symmetric, the two side regions
are thin and the check cannot tell the sides apart: the script says so.

The readings of one restored tomogram, each with its noise:

    data       'recorded' minus 'missing' before restoration. Positive when the
               tomogram's data lie where the range says, in the volume as IsoNet2
               is given it; negative if the range or the orientation is the wrong
               way round. It needs no IsoNet2.
    recorded   the change on 'recorded', and what IsoNet2 was told that side is.
    missing    the change on 'missing', likewise.

The noise: the crop is cut into SLABS slabs along y (the tilt axis), each read
on its own, and a reading counts when its mean over the slabs is more than
SPREAD standard errors from zero. The slabs share the specimen, so the error
is if anything too small; and it says nothing about how much two trainings of
the same network differ.

One restored tomogram does not show which side IsoNet2 took for missing.
--against compares two models slab by slab on every tomogram both restored:
the size of the change on 'recorded' in one minus that in the other. A model
trained with `train-restoration --mirror-wedge` against one given the true
range: in exactly one of the two, IsoNet2 took the side with the data for
missing. A run that takes a side for recorded is trained to reproduce it
there, so the run that changed 'recorded' more is the one that took it for
missing. If that is the mirrored run, IsoNet2 reads the range as it is
written. Two models given the same range: their difference is what training
alone changes, the yardstick for the first comparison.

The size, not the signed change, because a network that takes the data side for
missing replaces it with its own prediction, and nothing says that prediction
has less power than the data. On P6 it had far less (2026-12-28): the mirrored
run took 'recorded' from -0.16 to -3.12. An earlier version of this script read
'missing' minus 'recorded' and called that run the correct one.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import zarr

REGIONS = ("both", "recorded", "missing", "neither")
LOW, HIGH = 0.05, 0.2
"""The frequency band, in cycles per voxel."""
MIN_PIXELS = 200
"""Fewest (kz, kx) samples a side region needs before its mean is read."""
SLABS = 8
"""Slabs along y the crop is cut into for the noise estimate."""
MIN_SLAB = 8
"""Thinnest slab, in voxels along y, whose spectrum is read."""
SPREAD = 3.0
"""A reading counts when its mean is more than this many standard errors from zero."""


def region_masks(shape_zx: tuple[int, int], tilt_min: float, tilt_max: float) -> dict[str, Any]:
    """Boolean masks over the fftshifted (kz, kx) plane, restricted to the band."""

    kz = np.fft.fftshift(np.fft.fftfreq(shape_zx[0]))[:, None]
    kx = np.fft.fftshift(np.fft.fftfreq(shape_zx[1]))[None, :]
    radius = np.hypot(kz, kx)
    band = (radius >= LOW) & (radius <= HIGH)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.degrees(np.arctan(kz / kx))
    phi = np.where(kx == 0, 90.0, phi)
    # Strict, as IsoNet2's mw2D is: a line exactly at a range end counts as missing.
    sampled = (phi > tilt_min) & (phi < tilt_max)
    mirror = (phi > -tilt_max) & (phi < -tilt_min)
    return {
        "both": band & sampled & mirror,
        "recorded": band & sampled & ~mirror,
        "missing": band & ~sampled & mirror,
        "neither": band & ~sampled & ~mirror,
    }


def log_power_zx(volume_zyx: np.ndarray) -> np.ndarray:
    data = np.asarray(volume_zyx, dtype=np.float64)
    spectrum = np.fft.fftshift(np.fft.fftn(data - data.mean()))
    return cast(np.ndarray, np.log((np.abs(spectrum) ** 2).mean(axis=1) + 1e-30))


def region_means(volume_zyx: np.ndarray, masks: dict[str, Any]) -> dict[str, float]:
    power = log_power_zx(volume_zyx)
    return {
        name: float(power[mask].mean()) if mask.any() else float("nan")
        for name, mask in masks.items()
    }


def compare(
    before_zyx: np.ndarray, after_zyx: np.ndarray, tilt_min: float, tilt_max: float
) -> dict[str, dict[str, float]]:
    """Per region: log power before and after, each relative to `both`, and the change."""

    masks = region_masks((before_zyx.shape[0], before_zyx.shape[2]), tilt_min, tilt_max)
    before = region_means(before_zyx, masks)
    after = region_means(after_zyx, masks)
    table = {}
    for name in REGIONS:
        b = before[name] - before["both"]
        a = after[name] - after["both"]
        table[name] = {
            "pixels": float(masks[name].sum()),
            "before": b,
            "after": a,
            "change": a - b,
        }
    return table


def data_side(table: dict[str, dict[str, float]]) -> float:
    """'recorded' minus 'missing' before restoration: positive where the range is right."""

    return table["recorded"]["before"] - table["missing"]["before"]


def side_change(table: dict[str, dict[str, float]], side: str) -> float:
    """The change on one side region, 'recorded' or 'missing'."""

    return table[side]["change"]


def paired_change(first: dict[str, dict[str, float]], second: dict[str, dict[str, float]]) -> float:
    """The size of the change on 'recorded' in `second` minus that in `first`.

    With `first` given the true range and `second` its mirror, positive when
    the mirrored run changed the data side more: it took that side for
    missing, as a mirror would if IsoNet2 reads the range as it is written.
    """

    return abs(second["recorded"]["change"]) - abs(first["recorded"]["change"])


def slab_tables(
    before_zyx: np.ndarray,
    after_zyx: np.ndarray,
    tilt_min: float,
    tilt_max: float,
    slabs: int = SLABS,
) -> list[dict[str, dict[str, float]]]:
    """`compare` on each of `slabs` slabs along y, each read on its own."""

    if before_zyx.shape != after_zyx.shape:
        raise ValueError(f"shapes differ: {before_zyx.shape} and {after_zyx.shape}")
    edges = np.linspace(0, before_zyx.shape[1], slabs + 1).round().astype(int)
    return [
        compare(before_zyx[:, a:b], after_zyx[:, a:b], tilt_min, tilt_max)
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    ]


@dataclass(frozen=True)
class Estimate:
    """A reading's mean over slabs, its standard error, and how many slabs were above 0."""

    mean: float
    error: float
    above: int
    count: int

    @property
    def sign(self) -> int:
        """1 or -1 when the mean is more than SPREAD errors from zero, else 0."""

        if self.mean > SPREAD * self.error:
            return 1
        if self.mean < -SPREAD * self.error:
            return -1
        return 0

    def __str__(self) -> str:
        return f"{self.mean:+.3f} +- {self.error:.3f} ({self.above} of {self.count} slabs above 0)"

    @property
    def power(self) -> str:
        """The mean, a change of log power, as a percentage of power."""

        return f"{100 * (np.exp(self.mean) - 1):+.0f}% power"


def estimate(values: Sequence[float]) -> Estimate:
    array = np.asarray(values, dtype=float)
    if array.size < 2:
        raise ValueError("a standard error needs at least two slabs")
    return Estimate(
        mean=float(array.mean()),
        error=float(array.std(ddof=1) / np.sqrt(array.size)),
        above=int((array > 0).sum()),
        count=int(array.size),
    )


def _crop_yx(volume: Any, size: int) -> np.ndarray:
    _, ny, nx = volume.shape
    y0 = max((ny - size) // 2, 0)
    x0 = max((nx - size) // 2, 0)
    return np.asarray(volume[:, y0 : y0 + size, x0 : x0 + size], dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--registry", type=Path, required=True)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--restored", help="id of one denoised_tomogram")
    which.add_argument("--model", help="id of a restoration_model: every tomogram it restored")
    parser.add_argument(
        "--against",
        help="id of a second restoration_model: compares the two, slab by slab, on every "
        "tomogram both restored (with --model)",
    )
    parser.add_argument(
        "--crop", type=int, default=256, help="central y, x extent to read (default 256)"
    )
    args = parser.parse_args(argv)
    if args.against is not None and args.model is None:
        parser.error("--against needs --model")

    from tomobear.artifacts import ArtifactRegistry

    registry = ArtifactRegistry.load(args.registry)
    if args.against is not None:
        return _compare_models(registry, args.model, args.against, args.crop, args.registry)
    if args.restored is not None:
        restored = [registry.get(args.restored)]
    else:
        restored = _restored_by(registry, args.model)
        if not restored:
            print(f"no tomogram restored by {args.model} in {args.registry}", file=sys.stderr)
            return 1
    for index, artifact in enumerate(restored):
        if index:
            print()
        _report(registry, artifact, args.crop)
    return 0


def _restored_by(registry: Any, model_id: str) -> list[Any]:
    from tomobear.models import ArtifactKind

    return [
        artifact
        for artifact in registry.by_kind(ArtifactKind.DENOISED_TOMOGRAM)
        if artifact.parameters.get("restoration_model_id") == model_id
    ]


def _tilt_range(restored: Any) -> tuple[float, float]:
    """The tomogram's own range: a mirrored control keeps it here too."""

    return float(restored.parameters["tilt_min_deg"]), float(restored.parameters["tilt_max_deg"])


def _volumes(registry: Any, restored: Any, crop: int) -> tuple[Any, np.ndarray, np.ndarray]:
    from tomobear.backends.isonet2 import to_isonet2_orientation

    source = registry.get(str(restored.parameters["input_tomogram_id"]))
    before = to_isonet2_orientation(_crop_yx(cast(Any, zarr.open(source.path, mode="r")), crop))
    after = to_isonet2_orientation(_crop_yx(cast(Any, zarr.open(restored.path, mode="r")), crop))
    return source, before, after


def _print_table(table: dict[str, dict[str, float]]) -> None:
    print(f"{'region':10s} {'pixels':>7s} {'before':>8s} {'after':>8s} {'change':>8s}")
    for name in REGIONS:
        row = table[name]
        print(
            f"{name:10s} {int(row['pixels']):7d} {row['before']:+8.2f} {row['after']:+8.2f} "
            f"{row['change']:+8.2f}"
        )


def _unreadable(table: dict[str, dict[str, float]], ny: int) -> str | None:
    """Why this tomogram cannot be read for sides, or None."""

    thin = [name for name in ("recorded", "missing") if table[name]["pixels"] < MIN_PIXELS]
    if thin:
        return (
            f"The range is nearly symmetric: {', '.join(thin)} has under {MIN_PIXELS} "
            "samples, so this tomogram cannot tell the two sides apart."
        )
    if ny < SLABS * MIN_SLAB:
        return (
            f"The crop is {ny} voxels along y, under {SLABS} slabs of {MIN_SLAB}: too small "
            "for the noise estimate, so no side is read."
        )
    return None


def _report(registry: Any, restored: Any, crop: int) -> None:
    source, before, after = _volumes(registry, restored, crop)
    tilt_min, tilt_max = _tilt_range(restored)
    mirrored = bool(restored.parameters.get("wedge_mirrored", False))
    table = compare(before, after, tilt_min, tilt_max)

    print(f"restored:   {restored.id}")
    print(f"tomogram:   {source.id}")
    print(
        f"tilt range: {tilt_min:+.1f} .. {tilt_max:+.1f} "
        f"(mirror {-tilt_max:+.1f} .. {-tilt_min:+.1f})"
    )
    if mirrored:
        print(
            "given:      the mirror, a control: IsoNet2 was told 'recorded' is missing and "
            "'missing' recorded (compare it with --against)"
        )
    print(f"band:       {LOW}-{HIGH} cycles/voxel; log power relative to 'both'")
    _print_table(table)
    reason = _unreadable(table, before.shape[1])
    if reason is not None:
        print(reason)
        return
    slabs = slab_tables(before, after, tilt_min, tilt_max)
    data = estimate([data_side(slab) for slab in slabs])
    print(
        f"noise:      {len(slabs)} slabs along y; a reading counts beyond {SPREAD:g} "
        "standard errors"
    )
    print(f"data:       'recorded' minus 'missing' before restoration: {data}")
    print(
        {
            1: "            The tomogram's data lie where the tilt range says, in the volume "
            "as IsoNet2 is given it.",
            -1: "            MISMATCH: the data lie on the mirror side. The tilt range or the "
            "orientation given to IsoNet2 is the wrong way round.",
            0: "            Within noise: this tomogram cannot tell where its data lie.",
        }[data.sign]
    )
    told = _told(mirrored)
    for side in ("recorded", "missing"):
        change = estimate([side_change(slab, side) for slab in slabs])
        noise = ", within noise" if change.sign == 0 else ""
        print(
            f"{side + ':':12s}change {change}, {change.power}{noise}; "
            f"IsoNet2 was told: {told[side]}"
        )
    print(
        "            Which side IsoNet2 took for missing is read only against a mirrored "
        "control (--against)."
    )


def _told(mirrored: bool) -> dict[str, str]:
    """What IsoNet2 was told each side region is."""

    if mirrored:
        return {"recorded": "missing", "missing": "recorded"}
    return {"recorded": "recorded", "missing": "missing"}


def _compare_models(
    registry: Any, first_id: str, second_id: str, crop: int, registry_path: Path
) -> int:
    first, second = registry.get(first_id), registry.get(second_id)
    mirrored = {
        model.id: bool(model.parameters.get("wedge_mirrored", False)) for model in (first, second)
    }
    if mirrored[first.id] and not mirrored[second.id]:
        first, second = second, first
    control = mirrored[first.id] != mirrored[second.id]
    by_input = [
        {str(a.parameters["input_tomogram_id"]): a for a in _restored_by(registry, model.id)}
        for model in (first, second)
    ]
    common = sorted(set(by_input[0]) & set(by_input[1]))
    if not common:
        print(
            f"no tomogram restored by both {first.id} and {second.id} in {registry_path}",
            file=sys.stderr,
        )
        return 1
    for index, tomogram_id in enumerate(common):
        if index:
            print()
        _report_pair(
            registry, by_input[0][tomogram_id], by_input[1][tomogram_id], crop, control=control
        )
    return 0


def _report_pair(registry: Any, first: Any, second: Any, crop: int, *, control: bool) -> None:
    """`paired_change` of `first` and `second`, slab by slab on the same tomogram.

    With `control`, `first` was given the true range and `second` its mirror.
    """

    tilt_min, tilt_max = _tilt_range(first)
    if _tilt_range(second) != (tilt_min, tilt_max):
        raise ValueError(f"{first.id} and {second.id} record different tilt ranges")
    source, before, after_first = _volumes(registry, first, crop)
    _, _, after_second = _volumes(registry, second, crop)

    print(f"tomogram:   {source.id}")
    print(
        f"tilt range: {tilt_min:+.1f} .. {tilt_max:+.1f} "
        f"(mirror {-tilt_max:+.1f} .. {-tilt_min:+.1f})"
    )
    for label, restored, after in (("first", first, after_first), ("second", second, after_second)):
        given = "the mirror" if restored.parameters.get("wedge_mirrored") else "the true range"
        print(f"{label + ':':12s}{restored.id}, given {given}")
        _print_table(compare(before, after, tilt_min, tilt_max))
    reason = _unreadable(compare(before, after_first, tilt_min, tilt_max), before.shape[1])
    if reason is not None:
        print(reason)
        return
    pairs = zip(
        slab_tables(before, after_first, tilt_min, tilt_max),
        slab_tables(before, after_second, tilt_min, tilt_max),
        strict=True,
    )
    paired = estimate([paired_change(a, b) for a, b in pairs])
    print(f"paired:     size of the change on 'recorded', second minus first: {paired}")
    if not control:
        print(
            "            Both were given the same range, so this is what training alone "
            "changes: a true-range run and its mirror must differ by well beyond it."
        )
        return
    print(
        "            A run that takes a side for recorded is trained to reproduce it, so "
        "the run that changed 'recorded' more took it for missing."
    )
    print(
        {
            1: "            The mirrored run changed the recorded side more: IsoNet2 took it "
            "for missing when told so, and reads the range as this pipeline writes it.",
            -1: "            The true-range run changed the recorded side more: IsoNet2 took "
            "it for missing when given the true range. It reads the range mirrored, and the "
            "orientation it is given is wrong.",
            0: "            The two changed the recorded side alike within noise: this "
            "tomogram cannot show which side IsoNet2 takes for missing.",
        }[paired.sign]
    )


if __name__ == "__main__":
    sys.exit(main())
