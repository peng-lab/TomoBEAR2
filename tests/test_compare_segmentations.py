from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import zarr

from tomobear.artifacts import ArtifactRegistry
from tomobear.models import Artifact, ArtifactKind, AxisOrder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_segmentations  # noqa: E402

SHAPE = (40, 24, 28)


def _plane(z: int, shape: tuple[int, int, int] = SHAPE) -> np.ndarray:
    volume = np.zeros(shape, dtype=np.uint8)
    volume[z] = 1
    return volume


@pytest.mark.parametrize(
    ("left_z", "right_z", "near"),
    [
        (10, 12, True),  # 2 voxels apart: within the tolerance
        (10, 13, False),  # 3 voxels apart: beyond it
        (15, 17, True),  # across the boundary of two chunks of 8 (16)
        (17, 15, True),  # the same, the other way round
        (6, 9, False),
    ],
)
def test_agreement_counts_voxels_within_the_tolerance_across_chunks(
    left_z: int, right_z: int, near: bool
) -> None:
    left, right = _plane(left_z), _plane(right_z)
    area = SHAPE[1] * SHAPE[2]

    found = compare_segmentations.agreement(left, right, tolerance=2, chunk=8)

    assert (found.left, found.right) == (area, area)
    assert found.left_near_right == (area if near else 0)
    assert found.right_near_left == (area if near else 0)


def test_agreement_is_not_symmetric_when_one_finds_more() -> None:
    """A membrane only one side finds counts against that side's share alone."""

    left = _plane(10)
    right = _plane(10) | _plane(30)
    area = SHAPE[1] * SHAPE[2]

    found = compare_segmentations.agreement(left, right, tolerance=2, chunk=8)

    assert (found.left, found.left_near_right) == (area, area)
    assert (found.right, found.right_near_left) == (2 * area, area)


def test_depth_profile_and_overlay_codes() -> None:
    volume = _plane(3)
    volume[5, :12] = 1

    profile = compare_segmentations.depth_profile(volume, chunk=4)

    assert profile.shape == (SHAPE[0],)
    assert profile[3] == 1.0
    assert profile[5] == pytest.approx(0.5)
    assert profile.sum() == pytest.approx(1.5)
    left = np.array([True, True, False, False])
    right = np.array([True, False, True, False])
    assert compare_segmentations.overlay_codes(left, right).tolist() == [1, 2, 3, 0]


def test_slab_any_marks_where_any_voxel_of_the_slab_is_segmented() -> None:
    volume = _plane(12)

    assert compare_segmentations.slab_any(volume, 0, 10, 2).all()
    assert not compare_segmentations.slab_any(volume, 0, 9, 2).any()


def _registry(tmp_path: Path) -> tuple[Path, ArtifactRegistry]:
    """A tomogram, a volume restored from it, another tomogram, a segmentation of each, and
    one of the tomogram's with the wrong shape."""

    def volume(name: str, kind: ArtifactKind, data: np.ndarray, **parameters: object) -> Artifact:
        path = tmp_path / f"{name}.zarr"
        zarr.save(path, data)
        return Artifact(
            id=name,
            kind=kind,
            path=path,
            shape=data.shape,
            dtype=str(data.dtype),
            axis_order=AxisOrder.ZYX,
            pixel_spacing_angstrom=7.84,
            parameters={"tilt_series_id": "TS_TEST", "tomogram_branch": "full", **parameters},
        )

    rng = np.random.default_rng(0)
    registry = ArtifactRegistry.empty()
    registry.add(volume("tomogram", ArtifactKind.TOMOGRAM, rng.normal(size=SHAPE)))
    registry.add(
        volume(
            "restored",
            ArtifactKind.DENOISED_TOMOGRAM,
            rng.normal(size=SHAPE),
            input_tomogram_id="tomogram",
        )
    )
    registry.add(volume("stranger", ArtifactKind.TOMOGRAM, rng.normal(size=SHAPE)))
    for name, source, data in (
        ("seg-tomogram", "tomogram", _plane(18)),
        ("seg-restored", "restored", _plane(19)),
        ("seg-stranger", "stranger", _plane(18)),
        ("seg-small", "tomogram", _plane(10, (20, 24, 28))),
    ):
        segmentation = volume(name, ArtifactKind.SEGMENTATION, data, input_tomogram_id=source)
        registry.add(segmentation.model_copy(update={"parent_ids": [source]}))
    path = tmp_path / "artifacts.json"
    registry.write(path)
    return path, registry


def test_a_pair_must_lie_in_one_tomograms_frame(tmp_path: Path) -> None:
    """A restored volume lies in its tomogram's frame; another tomogram does not."""

    _, registry = _registry(tmp_path)
    side = compare_segmentations._side

    tomogram, restored = side(registry, "seg-tomogram"), side(registry, "seg-restored")
    assert (tomogram.frame_id, restored.frame_id) == ("tomogram", "tomogram")
    assert restored.volume_id == "restored"
    compare_segmentations.check_pair(tomogram, restored)

    with pytest.raises(compare_segmentations.Refused, match="not one tomogram's"):
        compare_segmentations.check_pair(tomogram, side(registry, "seg-stranger"))
    with pytest.raises(compare_segmentations.Refused, match="differ in shape"):
        compare_segmentations.check_pair(tomogram, side(registry, "seg-small"))
    with pytest.raises(compare_segmentations.Refused, match="not a segmentation"):
        side(registry, "tomogram")
    with pytest.raises(compare_segmentations.Refused, match="no seg-none in the registry"):
        side(registry, "seg-none")


def test_pages_are_written_one_per_pair(tmp_path: Path, capsys) -> None:
    pytest.importorskip("matplotlib")
    registry_path, _ = _registry(tmp_path)
    out = tmp_path / "reports" / "segmentations.pdf"

    code = compare_segmentations.main(
        [
            "--registry",
            str(registry_path),
            "--pair",
            "seg-tomogram=seg-restored",
            "--pair",
            "seg-restored=seg-tomogram",
            "--left-label",
            "tomogram",
            "--right-label",
            "n2n",
            "--out",
            str(out),
        ]
    )

    assert code == 0
    pdf = out.read_bytes()
    assert pdf.count(b"/Type /Page") - pdf.count(b"/Type /Pages") == 2
    printed = capsys.readouterr().out
    assert "of the left's voxels, the right segments 100% within 2 voxels" in printed
    assert "segmented: left 2.50% of the volume, right 2.50%" in printed
    assert f"wrote {out} (2 pages)" in printed


def test_a_refused_pair_writes_nothing(tmp_path: Path, capsys) -> None:
    registry_path, _ = _registry(tmp_path)
    out = tmp_path / "reports" / "segmentations.pdf"

    code = compare_segmentations.main(
        ["--registry", str(registry_path), "--pair", "seg-tomogram=seg-stranger", "--out", str(out)]
    )

    assert code == 1
    assert not out.exists()
    assert "not one tomogram's" in capsys.readouterr().err
