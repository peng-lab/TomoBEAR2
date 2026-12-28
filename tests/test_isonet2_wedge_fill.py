from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import mrcfile
import numpy as np
import pytest
import zarr

from tomobear.artifacts import ArtifactRegistry
from tomobear.backends.isonet2 import to_isonet2_orientation
from tomobear.backends.reconstruction import _write_canonical_zarr
from tomobear.models import Artifact, ArtifactKind, AxisOrder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import isonet2_wedge_fill  # noqa: E402
from test_isonet2 import _isonet2_mw2d  # noqa: E402


def test_sampled_regions_are_isonet2s_own_mask() -> None:
    """The script's 'sampled' is the region IsoNet2's mw2D keeps, in the band."""

    dim = 64
    for tilt_min, tilt_max in ((-60.0, 21.0), (-45.0, 54.0)):
        masks = isonet2_wedge_fill.region_masks((dim, dim), tilt_min, tilt_max)
        band = masks["both"] | masks["recorded"] | masks["missing"] | masks["neither"]
        ours = masks["both"] | masks["recorded"]
        theirs = _isonet2_mw2d(dim, (90 + tilt_min, 90 - tilt_max)).astype(bool)
        disagree = (ours != theirs) & band
        assert disagree.sum() == 0, np.argwhere(disagree)


SHAPE = (128, 64, 128)
"""z, y, x: side regions of about 400 samples at -60..+21, eight slabs of 8 along y."""
LOW_TILT, HIGH_TILT = -60.0, 21.0


def _angular(rng: np.random.Generator, low: float, high: float) -> np.ndarray:
    """Random volume (IsoNet2's orientation) whose power lies at angles (low, high) of
    the (kz, kx) plane, at every ky: what a tilt range low..high samples."""

    inside = _angular_mask(low, high)
    return np.real(np.fft.ifftn(np.fft.fftn(rng.standard_normal(SHAPE)) * inside))


def _tomogram(rng: np.random.Generator, low: float = LOW_TILT, high: float = HIGH_TILT):
    """Data over low..high, over a faint isotropic floor so no region is empty."""

    return _angular(rng, low, high) + 0.05 * rng.standard_normal(SHAPE)


def _restore(
    rng: np.random.Generator, before: np.ndarray, low: float, high: float, scale: float
) -> np.ndarray:
    """What the P6 controls showed IsoNet2 doing (2026-12-28), told low..high is recorded.

    It keeps the angles it is told were recorded and replaces the rest with its
    own prediction, here noise of power `scale` squared, with a little noise on
    top so that nothing is kept exactly.
    """

    inside = _angular_mask(low, high)
    kept = np.fft.fftn(before) * inside
    predicted = scale * np.fft.fftn(rng.standard_normal(SHAPE)) * ~inside
    return np.real(np.fft.ifftn(kept + predicted)) + 0.02 * rng.standard_normal(SHAPE)


def _angular_mask(low: float, high: float) -> np.ndarray:
    kz = np.fft.fftfreq(SHAPE[0])[:, None, None]
    kx = np.fft.fftfreq(SHAPE[2])[None, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.degrees(np.arctan(kz / kx))
    phi = np.where(kx == 0, 90.0, phi)
    return np.broadcast_to((phi > low) & (phi < high), SHAPE)


def _readings(before: np.ndarray, after: np.ndarray):
    """data, and the changes on 'recorded' and on 'missing', over the slabs."""

    slabs = isonet2_wedge_fill.slab_tables(before, after, LOW_TILT, HIGH_TILT)
    return (
        isonet2_wedge_fill.estimate([isonet2_wedge_fill.data_side(t) for t in slabs]),
        *(
            isonet2_wedge_fill.estimate([isonet2_wedge_fill.side_change(t, side) for t in slabs])
            for side in ("recorded", "missing")
        ),
    )


def _paired(before: np.ndarray, first: np.ndarray, second: np.ndarray):
    pairs = zip(
        isonet2_wedge_fill.slab_tables(before, first, LOW_TILT, HIGH_TILT),
        isonet2_wedge_fill.slab_tables(before, second, LOW_TILT, HIGH_TILT),
        strict=True,
    )
    return isonet2_wedge_fill.estimate([isonet2_wedge_fill.paired_change(a, b) for a, b in pairs])


def test_the_slab_error_rarely_calls_isotropic_noise_a_side() -> None:
    """White noise before, more white noise added: no side holds data or changed more.

    At 3 standard errors over 8 slabs, about 2 in 100 such readings cross by
    chance; 20 seeds allow 3 crossings per reading, and an error too small
    (slabs not read on their own, or divided by n) gives far more.
    """

    crossed = {"data": 0, "recorded": 0, "missing": 0, "paired": 0}
    for seed in range(20):
        rng = np.random.default_rng(seed)
        before = rng.standard_normal(SHAPE)
        first = before + rng.standard_normal(SHAPE)
        data, recorded, missing = _readings(before, first)
        paired = _paired(before, first, before + rng.standard_normal(SHAPE))
        crossed["data"] += data.sign != 0
        crossed["recorded"] += recorded.sign != 0
        crossed["missing"] += missing.sign != 0
        crossed["paired"] += paired.sign != 0
    assert max(crossed.values()) <= 3, crossed


def test_the_data_reading_finds_the_side_the_data_lie_on() -> None:
    rng = np.random.default_rng(7)
    before = _tomogram(rng)
    data, _, _ = _readings(before, before)
    assert data.sign == 1 and data.above == data.count == 8

    # The data on the mirror side: the range or the orientation is the wrong way round.
    mirrored = _tomogram(rng, -HIGH_TILT, -LOW_TILT)
    data, _, _ = _readings(mirrored, mirrored)
    assert data.sign == -1, data


def test_a_run_told_the_data_side_is_missing_changes_it_whatever_it_predicts() -> None:
    """The pair reads the size of the change: a loud prediction reads like a quiet one."""

    rng = np.random.default_rng(5)
    before = _tomogram(rng)
    true_range = _restore(rng, before, LOW_TILT, HIGH_TILT, 0.05)
    for scale in (0.05, 3.0):
        mirror = _restore(rng, before, -HIGH_TILT, -LOW_TILT, scale)
        _, recorded, _ = _readings(before, mirror)
        assert recorded.sign == (-1 if scale < 1 else 1), (scale, recorded)
        assert _paired(before, true_range, mirror).sign == 1, scale


def test_the_p6_controls_read_as_written() -> None:
    """The tables of the P6 trial (job 4217469) and its mirror (job 4226452) on max.

    The earlier rule, 'missing' minus 'recorded' in the true-range run minus the
    same in the mirror, gave -3.3 here and called the orientation wrong.
    """

    true_range = {"recorded": {"change": -0.02}, "missing": {"change": 0.04}}
    mirror = {"recorded": {"change": -2.97}, "missing": {"change": 0.43}}
    assert isonet2_wedge_fill.paired_change(true_range, mirror) > 2.9


def test_against_compares_a_true_range_run_with_its_mirror(tmp_path: Path, capsys) -> None:
    """The verdict follows the paired change and the models' wedge_mirrored, not their order."""

    rng = np.random.default_rng(3)
    before = _tomogram(rng)
    as_given = _restore(rng, before, LOW_TILT, HIGH_TILT, 0.05)
    as_mirror = _restore(rng, before, -HIGH_TILT, -LOW_TILT, 0.05)
    registry = ArtifactRegistry.empty()
    registry.add(_volume_artifact(tmp_path, "TS_01:tomogram:fine", ArtifactKind.TOMOGRAM, before))
    runs = {
        # IsoNet2 reads the range as written: each run keeps the side it is told.
        "true": (False, as_given),
        "mirror": (True, as_mirror),
        "loud": (True, _restore(rng, before, -HIGH_TILT, -LOW_TILT, 3.0)),
        "repeat": (False, _restore(rng, before, LOW_TILT, HIGH_TILT, 0.05)),
        # IsoNet2 reads it mirrored: each run keeps the side it is not told.
        "upside": (True, _restore(rng, before, LOW_TILT, HIGH_TILT, 0.05)),
        "plain": (False, _restore(rng, before, -HIGH_TILT, -LOW_TILT, 0.05)),
    }
    for name, (mirrored, volume) in runs.items():
        registry.add(
            Artifact(
                id=f"isonet2_model:{name}",
                kind=ArtifactKind.RESTORATION_MODEL,
                path=tmp_path / f"{name}.pt",
                parameters={"tilt_series_ids": ["TS_01"], "wedge_mirrored": mirrored},
            )
        )
        restored = _volume_artifact(
            tmp_path,
            f"TS_01:tomogram:full:isonet2:{name}",
            ArtifactKind.DENOISED_TOMOGRAM,
            volume,
        )
        registry.add(
            restored.model_copy(
                update={
                    "parameters": {
                        **restored.parameters,
                        "input_tomogram_id": "TS_01:tomogram:fine",
                        "restoration_model_id": f"isonet2_model:{name}",
                        "tilt_min_deg": LOW_TILT,
                        "tilt_max_deg": HIGH_TILT,
                        "wedge_mirrored": mirrored,
                    }
                }
            )
        )
    path = tmp_path / "artifacts.json"
    registry.write(path)

    def against(first: str, second: str) -> str:
        capsys.readouterr()
        argv = ["--registry", str(path), "--model", f"isonet2_model:{first}"]
        assert isonet2_wedge_fill.main([*argv, "--against", f"isonet2_model:{second}"]) == 0
        return capsys.readouterr().out

    for first, second in (("true", "mirror"), ("mirror", "true"), ("true", "loud")):
        report = against(first, second)
        assert "first:      TS_01:tomogram:full:isonet2:true, given the true range" in report
        assert "IsoNet2 took it for missing when told so" in report, (first, second)
    assert "It reads the range mirrored" in against("plain", "upside")
    assert "what training alone changes" in against("true", "repeat")

    # One model's own report keeps the true range and says what IsoNet2 was told.
    capsys.readouterr()
    assert (
        isonet2_wedge_fill.main(["--registry", str(path), "--model", "isonet2_model:mirror"]) == 0
    )
    report = capsys.readouterr().out
    assert "tilt range: -60.0 .. +21.0" in report
    assert "given:      the mirror" in report
    assert "The tomogram's data lie where the tilt range says" in report
    [recorded] = [line for line in report.splitlines() if line.startswith("recorded:")]
    [missing] = [line for line in report.splitlines() if line.startswith("missing:")]
    assert recorded.endswith("IsoNet2 was told: missing"), recorded
    assert missing.endswith("IsoNet2 was told: recorded"), missing
    assert "% power" in recorded


def _volume_artifact(
    tmp_path: Path, artifact_id: str, kind: ArtifactKind, isonet2_zyx: np.ndarray
) -> Artifact:
    """Stored canonical, as the pipeline stores it: the script turns it back."""

    path = tmp_path / f"{artifact_id.replace(':', '_')}.zarr"
    canonical = to_isonet2_orientation(isonet2_zyx.astype(np.float32))
    zarr.save(path, canonical)
    return Artifact(
        id=artifact_id,
        kind=kind,
        path=path,
        shape=SHAPE,
        dtype="float32",
        axis_order=AxisOrder.ZYX,
        parameters={"tilt_series_id": "TS_01"},
    )


def _imod(program: str) -> str | None:
    found = shutil.which(program)
    if found:
        return found
    bundled = Path("/Applications/IMOD/bin") / program
    return str(bundled) if bundled.is_file() else None


@pytest.mark.skipif(_imod("tilt") is None, reason="IMOD's tilt is not installed")
def test_power_added_on_the_unrecorded_side_reads_as_missing(tmp_path: Path) -> None:
    """A stand-in for a correct fill: the same noise reconstructed over the mirrored range.

    IMOD reconstructs random images over -60..+21, and again over +60..-21 (the
    angles negated). Adding the second to the first puts power where the first
    recorded none, as a correct fill would; the script must call that side
    'missing'. Adding the first to itself must change neither side.
    """

    size = 64
    angles = np.arange(-60.0, 21.01, 3.0)
    rng = np.random.default_rng(1)
    images = rng.standard_normal((len(angles), size, size)).astype(np.float32)
    recorded = _reconstruct(tmp_path / "a", images, angles)
    mirrored = _reconstruct(tmp_path / "b", images, -angles)

    filled = isonet2_wedge_fill.compare(
        recorded, recorded + mirrored, float(angles.min()), float(angles.max())
    )
    doubled = isonet2_wedge_fill.compare(
        recorded, 2 * recorded, float(angles.min()), float(angles.max())
    )

    assert filled["missing"]["change"] > filled["recorded"]["change"] + 2.0, filled
    assert abs(doubled["missing"]["change"]) < 0.01
    assert abs(doubled["recorded"]["change"]) < 0.01


def _reconstruct(folder: Path, images: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """IMOD tilt as reconstruction.py calls it, made canonical, then given to IsoNet2."""

    tilt = _imod("tilt")
    assert tilt is not None
    folder.mkdir()
    order = np.argsort(angles)
    with mrcfile.new(folder / "noise.st") as stack:
        stack.set_data(np.ascontiguousarray(images[order]))
        stack.voxel_size = 10.0
    (folder / "noise.tlt").write_text("".join(f"{a:.2f}\n" for a in angles[order]))
    subprocess.run(
        [
            tilt,
            "-input",
            "noise.st",
            "-output",
            "noise.rec",
            "-TILTFILE",
            "noise.tlt",
            "-THICKNESS",
            str(images.shape[1]),
            "-MODE",
            "2",
            "-PERPENDICULAR",
        ],
        cwd=folder,
        env={
            "IMOD_DIR": str(Path(tilt).parent.parent),
            "PATH": f"{Path(tilt).parent}:/usr/bin:/bin",
        },
        check=True,
        capture_output=True,
    )
    _write_canonical_zarr(folder / "noise.rec", folder / "c.zarr", voxel_spacing_angstrom=10.0)
    canonical = np.asarray(cast(Any, zarr.open(folder / "c.zarr", mode="r"))[:])
    return to_isonet2_orientation(canonical)
