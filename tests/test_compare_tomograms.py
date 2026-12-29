from __future__ import annotations

import sys
from pathlib import Path

import mrcfile
import numpy as np
import pytest
import zarr

from tomobear.artifacts import ArtifactRegistry
from tomobear.models import Artifact, ArtifactKind, AxisOrder
from tomobear.reports.imaging import slab_half_width_px, slab_mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_tomograms  # noqa: E402

pytest.importorskip("matplotlib")

VOXEL = 7.84
SHAPE = (64, 128, 160)
"""z, y, x of the pipeline tomogram: z the thinnest axis, as the script needs."""
Z_OFFSET = 5
"""Where the pipeline's slice 0 lies in the other volume."""


def _specimen(seed: int) -> np.ndarray:
    """Smooth random density, larger than either volume, so both can be cut from it."""

    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((SHAPE[0] + 2 * Z_OFFSET, SHAPE[1] + 40, SHAPE[2] + 40))
    kz = np.fft.fftfreq(noise.shape[0])[:, None, None]
    ky = np.fft.fftfreq(noise.shape[1])[None, :, None]
    kx = np.fft.rfftfreq(noise.shape[2])[None, None, :]
    response = np.exp(-2.0 * (np.pi * 2.0) ** 2 * (kz**2 + ky**2 + kx**2))
    return np.fft.irfftn(np.fft.rfftn(noise) * response, s=noise.shape, axes=(0, 1, 2))


def _pair(seed: int, turns: int, mirror: bool, dy: int, dx: int, upside_down: bool, invert: bool):
    """The pipeline's volume and another cut of the same specimen, transformed as given.

    The other volume is built so that `transform_plane(other, turns, mirror)`,
    turned over when `upside_down`, shows at (y - dy, x - dx) what the
    pipeline's shows at (y, x), Z_OFFSET slices deeper.
    """

    specimen = _specimen(seed)
    ours = specimen[Z_OFFSET : Z_OFFSET + SHAPE[0], 20 : 20 + SHAPE[1], 20 : 20 + SHAPE[2]]
    placed = specimen[:, 20 + dy : 20 + dy + SHAPE[1], 20 + dx : 20 + dx + SHAPE[2]]
    if upside_down:
        placed = placed[::-1]
    other = np.rot90(placed[..., ::-1] if mirror else placed, -turns, axes=(-2, -1))
    scale = -1000.0 if invert else 1000.0
    return ours.astype(np.float32), np.round(scale * other).astype(np.int16)


@pytest.mark.parametrize(
    ("turns", "mirror", "dy", "dx", "upside_down", "invert"),
    [
        (0, False, 0, 0, False, False),
        (1, True, 7, -9, False, False),
        (2, False, -12, 4, True, False),
        (3, True, 3, 11, True, True),
    ],
)
def test_the_match_finds_the_transform_the_other_volume_was_given(
    turns: int, mirror: bool, dy: int, dx: int, upside_down: bool, invert: bool
) -> None:
    ours, other = _pair(1, turns, mirror, dy, dx, upside_down, invert)

    plane, depths = compare_tomograms.compare(ours, other, VOXEL)

    assert (plane.turns, plane.mirror, plane.dy, plane.dx) == (turns, mirror, dy, dx), plane
    assert plane.inverted is invert
    assert plane.certain, plane
    assert depths.upside_down is upside_down
    assert depths.certain, depths
    assert [b - a for a, b in zip(depths.ours, depths.other, strict=True)] == [Z_OFFSET] * 3
    assert min(depths.scores) > 0.9, depths

    # Placed as the match says, the other volume's slabs are the pipeline's.
    placed = compare_tomograms.other_in_place(other, plane, depths)
    half = slab_half_width_px(VOXEL)
    sign = -1.0 if plane.inverted else 1.0
    y0, y1 = compare_tomograms.overlap(SHAPE[1], placed.shape[1], plane.dy)
    x0, x1 = compare_tomograms.overlap(SHAPE[2], placed.shape[2], plane.dx)
    for z, z_other in zip(depths.ours, depths.other, strict=True):
        mine = slab_mean(ours, 0, z, half)[y0:y1, x0:x1]
        theirs = sign * slab_mean(placed, 0, z_other, half) / 1000.0
        theirs = theirs[y0 - plane.dy : y1 - plane.dy, x0 - plane.dx : x1 - plane.dx]
        np.testing.assert_allclose(theirs, mine, atol=2e-3)


@pytest.mark.parametrize(
    ("name", "flip", "opposite"),
    [
        ("half turn about y", lambda v: v[::-1, :, ::-1], False),
        ("quarter turn about z", lambda v: np.rot90(v, 1, axes=(1, 2)), False),
        ("mirrored in x", lambda v: v[:, :, ::-1], True),
        ("mirrored in z", lambda v: v[::-1], True),
    ],
)
def test_a_mirror_image_is_told_from_a_turned_volume(name: str, flip, opposite: bool) -> None:
    ours, _ = _pair(2, 0, False, 0, 0, False, False)
    other = np.ascontiguousarray(flip(ours))

    plane, depths = compare_tomograms.compare(ours, other, VOXEL)

    assert plane.certain, (name, plane)
    assert compare_tomograms.mirror_image(plane, depths) is opposite, (name, plane, depths)


def test_noisy_volumes_are_placed_in_depth_by_all_slabs_together() -> None:
    """At a noise where one 10 nm slab correlates about 0.23 with its match, as on
    P35 against the authors' tomogram, every slab still lands at the true offset."""

    for seed in range(5):
        ours, other = _pair(seed, 1, True, 7, -9, True, False)
        rng = np.random.default_rng(1000 + seed)
        noise = 4.0 * float(ours.std())
        ours = ours + noise * rng.standard_normal(ours.shape).astype(np.float32)
        other = (other + 1000.0 * noise * rng.standard_normal(other.shape)).astype(np.float32)

        plane, depths = compare_tomograms.compare(ours, other, VOXEL)

        assert depths.upside_down, (seed, depths)
        assert depths.certain, (seed, depths)
        assert depths.offset == Z_OFFSET, (seed, depths)
        assert [b - a for a, b in zip(depths.ours, depths.other, strict=True)] == [Z_OFFSET] * 3
        assert max(depths.scores) < 0.4, depths  # the slabs alone are weak


def test_a_volume_alike_at_every_depth_is_uncertain_in_depth_and_hand() -> None:
    """Turned over or not cannot be told in a volume that is the same at every depth,
    so neither can the hand, whatever the plane says."""

    ours, _ = _pair(1, 0, False, 0, 0, False, False)
    projection = ours[SHAPE[0] // 4 : 3 * SHAPE[0] // 4].mean(axis=0)
    other = np.repeat(projection[None], SHAPE[0], axis=0)

    plane, depths = compare_tomograms.compare(ours, other, VOXEL)

    assert plane.certain, plane
    assert not depths.certain, depths
    comparison = compare_tomograms.Comparison(
        label="other",
        ours_id="TS_01:tomogram:fine:bin4",
        other_name="other.mrc",
        voxel_angstrom=VOXEL,
        plane=plane,
        depths=depths,
        header_labels=(),
    )
    caption = compare_tomograms._caption(comparison)
    assert "UNCERTAIN in depth" in caption
    assert "hand" not in caption


def test_an_unrelated_volume_is_called_uncertain() -> None:
    """Two different specimens: no transform stands out, and the page says so."""

    uncertain = 0
    for seed in range(4):
        ours, _ = _pair(seed, 0, False, 0, 0, False, False)
        _, other = _pair(seed + 100, 0, False, 0, 0, False, False)
        plane, _ = compare_tomograms.compare(ours, other, VOXEL)
        uncertain += not plane.certain
    assert uncertain >= 3, uncertain


def test_a_volume_whose_z_is_not_its_thinnest_axis_is_refused() -> None:
    ours, other = _pair(1, 0, False, 0, 0, False, False)
    with pytest.raises(ValueError, match="not its thinnest axis"):
        compare_tomograms.compare(ours, np.swapaxes(other, 0, 1), VOXEL)


def test_the_command_line_writes_a_page_per_pair(tmp_path: Path, capsys) -> None:
    ours, other = _pair(2, 1, True, 7, -9, True, False)
    store = tmp_path / "TS_01_tomogram.zarr"
    zarr.save(store, ours)
    registry = ArtifactRegistry.empty()
    registry.add(
        Artifact(
            id="TS_01:tomogram:fine:bin4",
            kind=ArtifactKind.TOMOGRAM,
            path=store,
            shape=SHAPE,
            dtype="float32",
            axis_order=AxisOrder.ZYX,
            pixel_spacing_angstrom=VOXEL,
            parameters={"tilt_series_id": "TS_01"},
        )
    )
    registry_path = tmp_path / "artifacts.json"
    registry.write(registry_path)
    authors = tmp_path / "1680.rec"
    with mrcfile.new(authors) as mrc:
        mrc.set_data(other)
        mrc.voxel_size = VOXEL
        mrc.header.label[0] = b"clip: rotx - rotation by -90 around X"
        mrc.header.nlabl = 1
    out = tmp_path / "compare.pdf"

    argv = ["--registry", str(registry_path), "--label", "authors", "--out", str(out)]
    status = compare_tomograms.main([*argv, "--pair", f"TS_01:tomogram:fine:bin4={authors}"])

    assert status == 0
    assert out.read_bytes().startswith(b"%PDF")
    printed = capsys.readouterr().out
    assert "turned 90 degrees, mirrored in x, shifted by (7, -9)" in printed
    assert "upside down" in printed
    assert "the two have the same hand" in printed
    assert "wrote" in printed

    # A tomogram the registry does not hold is refused with the series' tomograms.
    status = compare_tomograms.main([*argv, "--pair", f"TS_01:tomogram:fine:bin8={authors}"])
    assert status == 1
    assert "tomograms of TS_01: TS_01:tomogram:fine:bin4" in capsys.readouterr().err

    # Another voxel size is refused rather than resampled.
    with mrcfile.open(authors, mode="r+") as mrc:
        mrc.voxel_size = 2 * VOXEL
    status = compare_tomograms.main([*argv, "--pair", f"TS_01:tomogram:fine:bin4={authors}"])
    assert status == 1
    assert "does not resample" in capsys.readouterr().err


def test_an_mrc_stands_in_for_the_pipeline_tomogram(tmp_path: Path, capsys) -> None:
    """dose_filter_check's volumes are MRCs in the tomogram's frame; no registry is needed."""

    ours, other = _pair(2, 1, True, 7, -9, True, False)
    rebuilt = tmp_path / "TS_01_dosefiltered.mrc"
    with mrcfile.new(rebuilt) as mrc:
        mrc.set_data(ours)
        mrc.voxel_size = VOXEL
    authors = tmp_path / "1680.rec"
    with mrcfile.new(authors) as mrc:
        mrc.set_data(other)
        mrc.voxel_size = VOXEL
    out = tmp_path / "compare.pdf"

    status = compare_tomograms.main(["--out", str(out), "--pair", f"{rebuilt}={authors}"])

    assert status == 0
    assert out.read_bytes().startswith(b"%PDF")
    printed = capsys.readouterr().out
    assert f"matching {authors} to {rebuilt}" in printed
    assert "turned 90 degrees, mirrored in x, shifted by (7, -9)" in printed
    assert "the two have the same hand" in printed

    # A tomogram id still needs the registry it is in.
    with pytest.raises(SystemExit):
        compare_tomograms.main(["--out", str(out), "--pair", f"TS_01:tomogram:fine:bin4={authors}"])
    assert "needs --registry" in capsys.readouterr().err

    # An MRC without a voxel size is refused.
    with mrcfile.open(rebuilt, mode="r+") as mrc:
        mrc.voxel_size = 0.0
    status = compare_tomograms.main(["--out", str(out), "--pair", f"{rebuilt}={authors}"])
    assert status == 1
    assert "records no voxel size" in capsys.readouterr().err


def _register(registry: ArtifactRegistry, artifact_id: str, kind: ArtifactKind, volume, path: Path):
    zarr.save(path, volume)
    registry.add(
        Artifact(
            id=artifact_id,
            kind=kind,
            path=path,
            shape=tuple(volume.shape),
            dtype=str(volume.dtype),
            axis_order=AxisOrder.ZYX,
            pixel_spacing_angstrom=VOXEL,
            parameters={"tilt_series_id": "TS_01"},
        )
    )


def test_a_restored_tomogram_faces_the_tomogram_it_was_made_from(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Registry ids on both sides: restoration keeps the frame, so the match finds
    no turn, no shift and no turn-over; a restored volume left upside down is caught."""

    ours, _ = _pair(2, 0, False, 0, 0, False, False)
    rng = np.random.default_rng(5)
    restored = (ours + 0.3 * ours.std() * rng.standard_normal(ours.shape)).astype(np.float32)
    registry = ArtifactRegistry.empty()
    fine, denoised = "TS_01:tomogram:fine:bin4", "TS_01:tomogram:full:isonet2:n2n:bin4"
    _register(registry, fine, ArtifactKind.TOMOGRAM, ours, tmp_path / "fine.zarr")
    _register(registry, denoised, ArtifactKind.DENOISED_TOMOGRAM, restored, tmp_path / "n2n.zarr")
    flipped = "TS_01:tomogram:full:isonet2:flipped:bin4"
    _register(
        registry,
        flipped,
        ArtifactKind.DENOISED_TOMOGRAM,
        restored[::-1].copy(),
        tmp_path / "f.zarr",
    )
    registry_path = tmp_path / "artifacts.json"
    registry.write(registry_path)
    out = tmp_path / "restored.pdf"
    titles: list[str] = []
    scales: set[tuple[float, float]] = set()
    drawn = compare_tomograms._draw
    monkeypatch.setattr(
        compare_tomograms,
        "_draw",
        lambda axes, image, limits, title: (
            titles.append(title),
            scales.add(limits),
            drawn(axes, image, limits, title),
        ),
    )
    monkeypatch.setattr(compare_tomograms, "grey_scale", lambda images: (-7.0, 7.0))
    argv = ["--registry", str(registry_path), "--out", str(out), "--label", "n2n"]

    status = compare_tomograms.main(
        [*argv, "--ours-label", "before", "--pair", f"{fine}={denoised}"]
    )

    assert status == 0
    printed = capsys.readouterr().out
    assert f"other: {denoised}" in printed
    assert "not turned, shifted by (0, 0)" in printed
    assert "depth offset (other - this): +0 voxels" in printed
    assert "the two have the same hand" in printed
    assert "upside down" not in printed
    assert titles[0].startswith("before · z = ") and titles[3].startswith("n2n · z = ")
    assert titles[6] == "before · XZ through the middle"
    assert scales == {(-7.0, 7.0)}

    # Turned over in z by mistake: the page says so.
    status = compare_tomograms.main([*argv, "--pair", f"{fine}={flipped}"])
    assert status == 0
    assert "upside down" in capsys.readouterr().out
    assert titles[9].startswith("this pipeline · z = ")

    # An id the registry lacks, on the right, lists the series' volumes, restored ones too.
    status = compare_tomograms.main([*argv, "--pair", f"{fine}=TS_01:tomogram:full:isonet2:x:bin4"])
    assert status == 1
    assert f"tomograms of TS_01: {fine}, {flipped}, {denoised}" in capsys.readouterr().err

    # A registry id on the right needs the registry too.
    authors = tmp_path / "1680.rec"
    with mrcfile.new(authors) as mrc:
        mrc.set_data(ours)
        mrc.voxel_size = VOXEL
    with pytest.raises(SystemExit):
        compare_tomograms.main(["--out", str(out), "--pair", f"{authors}={denoised}"])
    assert "needs --registry" in capsys.readouterr().err


def test_the_grey_scale_is_the_percentile_one_on_noise() -> None:
    """On a volume that is mostly noise the scale is the 1-99 percentiles, as it was."""

    rng = np.random.default_rng(11)
    noise = [rng.normal(3.0, 2.0, (200, 300)) for _ in range(4)]

    low, high = compare_tomograms.grey_scale(noise)

    expected = np.percentile(np.concatenate([image.ravel() for image in noise]), [1, 99])
    assert low == pytest.approx(expected[0], abs=0.05 * 2.0)
    assert high == pytest.approx(expected[1], abs=0.05 * 2.0)


def test_a_denoised_volume_s_background_sits_mid_grey() -> None:
    """A narrow background with 3% dense objects far below it: the 1-99 percentiles put
    the background near white, as on the n2n pages; the grey scale puts it mid-grey,
    with the dense objects black and a fifth of the scale for the background's spread."""

    rng = np.random.default_rng(12)
    image = rng.normal(0.0, 0.1, (300, 300))
    image[rng.random(image.shape) < 0.03] = -5.0
    holes = image.copy()
    holes[:3] = np.nan

    def place(value: float, limits: tuple[float, float]) -> float:
        return (value - limits[0]) / (limits[1] - limits[0])

    old = tuple(np.percentile(image, [1, 99]))
    new = compare_tomograms.grey_scale([image, holes])

    assert place(0.0, old) > 0.9
    assert place(0.0, new) == pytest.approx(0.5, abs=0.02)
    assert place(-5.0, new) < 0
    assert 4 * 0.1 < new[1] - new[0] < 6 * 0.1
    assert compare_tomograms.grey_scale([np.full((4, 4), 2.0)]) == (1.5, 2.5)
    assert compare_tomograms.grey_scale([np.full((4, 4), np.nan)]) == (0.0, 1.0)


def test_shifts_found_on_reduced_images_are_given_in_voxels(monkeypatch) -> None:
    """With registration on images reduced by 2, the shift still comes back in voxels."""

    monkeypatch.setattr(compare_tomograms, "TARGET_PX", 64)
    ours, other = _pair(3, 1, False, 8, -10, False, False)

    plane, depths = compare_tomograms.compare(ours, other, VOXEL)

    assert (plane.turns, plane.mirror, plane.dy, plane.dx) == (1, False, 8, -10), plane
    assert [b - a for a, b in zip(depths.ours, depths.other, strict=True)] == [Z_OFFSET] * 3
