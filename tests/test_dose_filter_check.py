from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import mrcfile
import numpy as np
import pytest
import zarr

from tomobear.artifacts import ArtifactRegistry
from tomobear.backends.reconstruction import _write_canonical_zarr
from tomobear.models import Artifact, ArtifactKind, AxisOrder, TiltImage, TiltSeriesManifest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dose_filter_check  # noqa: E402

# Dose-symmetric: taken in this order, z values 0, 1, 2, ... as SerialEM numbers them.
ACQUIRED = [0.0, 3.0, -3.0, 6.0, -6.0, 9.0, -9.0, 12.0, -12.0]
# The stack is in tilt-angle order, as the final aligned stack is.
STACK_ANGLES = sorted(ACQUIRED)
STACK_Z = [ACQUIRED.index(angle) for angle in STACK_ANGLES]
DOSE = 5.0
PIXEL = 8.0
SIZE = 64
THICKNESS = 16
TOMOGRAM = "TS:tomogram:fine:bin4"


def _manifest(*, prior: dict[int, str | None] | None = None, dose: float = DOSE):
    images = []
    for z, angle in enumerate(ACQUIRED):
        value = f"{z * DOSE:g}" if prior is None or z not in prior else prior[z]
        images.append(
            TiltImage(
                z_value=z,
                tilt_angle_deg=angle,
                subframe_path=f"frames/TS_{z}.tif",
                num_subframes=8,
                pixel_spacing_angstrom=PIXEL / 4,
                binning=1,
                exposure_dose=dose,
                metadata={} if value is None else {"PriorRecordDose": value},
            )
        )
    return TiltSeriesManifest(
        tilt_series_id="TS",
        source_mdoc=Path("TS.mdoc"),
        raw_pixel_spacing_angstrom=PIXEL / 4,
        images=images,
    )


def test_doses_follow_the_stack_not_the_mdoc() -> None:
    doses = dose_filter_check.view_doses(_manifest(), STACK_Z)

    assert [d.tilt_angle_deg for d in doses] == STACK_ANGLES
    # -12 was taken last, 0 first, +3 second.
    assert [d.prior for d in doses] == [40.0, 30.0, 20.0, 10.0, 0.0, 5.0, 15.0, 25.0, 35.0]
    assert {d.dose for d in doses} == {DOSE}


def test_a_view_without_a_recorded_dose_is_refused() -> None:
    with pytest.raises(
        ValueError, match=r"no PriorRecordDose or no ExposureDose for z values \[4\]"
    ):
        dose_filter_check.view_doses(_manifest(prior={4: None}), STACK_Z)
    with pytest.raises(ValueError, match="not calibrated"):
        dose_filter_check.view_doses(_manifest(dose=0.0), STACK_Z)
    with pytest.raises(ValueError, match="negative"):
        dose_filter_check.view_doses(_manifest(prior={2: "-1"}), STACK_Z)
    with pytest.raises(ValueError, match=r"z values \[11\]"):
        dose_filter_check.view_doses(_manifest(), [*STACK_Z, 11])


def test_the_two_dose_fields_are_checked_against_each_other() -> None:
    assert dose_filter_check.acquisition_gap(_manifest()) == 0.0
    # Listed in tilt-angle order, the views are still taken in order of prior dose.
    manifest = _manifest()
    by_angle = sorted(manifest.images, key=lambda image: image.tilt_angle_deg)
    assert (
        dose_filter_check.acquisition_gap(manifest.model_copy(update={"images": by_angle})) == 0.0
    )
    # One view's prior dose off by 2: the gaps before and after it both show it.
    assert dose_filter_check.acquisition_gap(_manifest(prior={4: "22"})) == pytest.approx(2.0)
    assert dose_filter_check.acquisition_gap(_manifest(prior={4: None})) is None


def test_the_dose_file_is_prior_then_dose_per_section(tmp_path: Path) -> None:
    doses = dose_filter_check.view_doses(_manifest(), STACK_Z)
    path = dose_filter_check.write_dose_file(tmp_path / "dose.txt", doses)

    lines = path.read_text().splitlines()
    assert lines[0] == "40.0000 5.0000"
    assert lines[4] == "0.0000 5.0000"
    assert len(lines) == len(STACK_ANGLES)


def test_a_series_without_doses_stops_before_anything_runs(tmp_path: Path, capsys) -> None:
    project = _project(tmp_path, manifest=_manifest(prior={6: None}))

    def runner(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("nothing should run")

    status = dose_filter_check.main(
        ["--project", str(project), "--tomogram", TOMOGRAM, "--out", str(tmp_path / "out")],
        runner=runner,
    )

    assert status == 1
    assert "z values [6]" in capsys.readouterr().err


def test_a_stack_that_changed_or_another_pixel_is_refused(tmp_path: Path, capsys) -> None:
    def runner(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("nothing should run")

    argv = ["--tomogram", TOMOGRAM, "--out", str(tmp_path / "out")]
    project = _project(tmp_path / "changed", manifest=_manifest())
    (project / "TS_ctf.tlt").write_text("".join(f"{a + 1:.2f}\n" for a in STACK_ANGLES))
    status = dose_filter_check.main(["--project", str(project), *argv], runner=runner)
    assert status == 1
    assert "no longer holds the views" in capsys.readouterr().err

    project = _project(tmp_path / "pixel", manifest=_manifest())
    registry = ArtifactRegistry.load(project / "artifacts.json")
    stack = registry.get("TS:aligned:ctf_corrected:bin4")
    registry.add(stack.model_copy(update={"pixel_spacing_angstrom": 2 * PIXEL}), replace=True)
    registry.commit(project / "artifacts.json")
    status = dose_filter_check.main(["--project", str(project), *argv], runner=runner)
    assert status == 1
    assert "16.000 A pixels" in capsys.readouterr().err


def test_the_correlation_ignores_offset_and_scale() -> None:
    rng = np.random.default_rng(1)
    first = rng.standard_normal((20, 8, 8))
    other = rng.standard_normal((20, 8, 8))

    assert dose_filter_check.correlation(first + 100.0, 2.0 * first - 3.0) == pytest.approx(1.0)
    assert dose_filter_check.correlation(first + 7.0, -first) == pytest.approx(-1.0)
    mixed = first + other
    expected = np.corrcoef(first.ravel(), mixed.ravel())[0, 1]
    assert dose_filter_check.correlation(first, mixed + 50.0) == pytest.approx(expected)
    with pytest.raises(ValueError, match="shapes differ"):
        dose_filter_check.correlation(first, first[:10])


def _imod(program: str) -> str | None:
    found = shutil.which(program)
    if found:
        return found
    bundled = Path("/Applications/IMOD/bin") / program
    return str(bundled) if bundled.is_file() else None


@pytest.mark.skipif(
    _imod("tilt") is None or _imod("mtffilter") is None, reason="IMOD is not installed"
)
def test_each_view_is_filtered_by_its_own_dose_and_the_control_is_the_tomogram(
    tmp_path: Path, capsys
) -> None:
    """Real mtffilter and tilt on a dose-symmetric series stacked in tilt-angle order.

    Every view is the same image, so the filtered views differ only by the
    dose filter. Against the view taken first, a view taken after a prior
    dose P is weakened at frequency k by exp(-P / (2 Ne(k))), Ne(k) = 0.245
    k^-1.665 + 2.81 with k in 1/A (Grant and Grigorieff 2015). The control
    is compared with a tomogram reconstructed here by a tilt command written
    out by hand.
    """

    tilt = _imod("tilt")
    assert tilt is not None
    imod_dir = Path(tilt).parent.parent
    rng = np.random.default_rng(3)
    image = rng.standard_normal((SIZE, SIZE)).astype(np.float32)
    image -= image.mean()
    project = _project(tmp_path, manifest=_manifest(), images=np.stack([image] * len(STACK_ANGLES)))
    out = tmp_path / "out"

    status = dose_filter_check.main(
        [
            "--project",
            str(project),
            "--tomogram",
            TOMOGRAM,
            "--out",
            str(out),
            "--device",
            "cpu",
            "--imod-dir",
            str(imod_dir),
        ]
    )

    assert status == 0
    printed = capsys.readouterr().out
    assert "9 views, 5.00-5.00 e/A^2 each, taken after 0.0-40.0 e/A^2; 300 kV" in printed
    assert "off by 0.00 at most" in printed
    rebuilt = float(re.search(r"control against TS:tomogram:fine:bin4: r = (\S+)", printed)[1])
    assert rebuilt > 0.99999
    effect = float(re.search(r"dose-filtered against the control: r = (\S+)", printed)[1])
    assert 0.5 < effect < 0.999

    filtered = mrcfile.read(out / "TS_dosefiltered.st").astype(np.float64)
    spectra = np.abs(np.fft.fft2(filtered))
    ky, kx = np.meshgrid(np.fft.fftfreq(SIZE), np.fft.fftfreq(SIZE), indexing="ij")
    k = np.hypot(ky, kx) / PIXEL
    band = (k * PIXEL > 0.3) & (k * PIXEL <= 0.5)
    critical = 0.245 * k[band] ** -1.665 + 2.81
    first = STACK_ANGLES.index(0.0)
    priors = [STACK_Z[index] * DOSE for index in range(len(STACK_ANGLES))]
    for index, prior in enumerate(priors):
        if index == first:
            continue
        measured = np.median(np.log(spectra[index][band] / spectra[first][band]))
        expected = np.median(-prior / (2.0 * critical))
        assert measured == pytest.approx(expected, rel=0.1), (STACK_ANGLES[index], prior)

    for name in ("control", "dosefiltered"):
        with mrcfile.open(out / f"TS_{name}.mrc") as volume:
            assert volume.data.shape == (THICKNESS, SIZE, SIZE)
            assert float(volume.voxel_size.x) == pytest.approx(PIXEL)
    log = (out / "commands.log").read_text()
    assert "-pixel" in log and "0.800000" in log


def _project(tmp_path: Path, *, manifest: TiltSeriesManifest, images: np.ndarray | None = None):
    """A project holding a CTF-corrected fine stack and the tomogram tilt made from it."""

    project = tmp_path / "project"
    (project / "manifests").mkdir(parents=True)
    (project / "manifests" / "TS.json").write_text(manifest.model_dump_json())
    data = images if images is not None else np.zeros((len(STACK_ANGLES), SIZE, SIZE), np.float32)
    stack_path = project / "TS_ctf.mrc"
    with mrcfile.new(stack_path) as mrc:
        mrc.set_data(data)
        mrc.voxel_size = PIXEL
    angles = project / "TS_ctf.tlt"
    angles.write_text("".join(f"{angle:.2f}\n" for angle in STACK_ANGLES))
    registry = ArtifactRegistry.empty()
    stack = Artifact(
        id="TS:aligned:ctf_corrected:bin4",
        variant="bin4",
        kind=ArtifactKind.ALIGNED_TILT_STACK,
        path=stack_path,
        shape=tuple(int(n) for n in data.shape),
        pixel_spacing_angstrom=PIXEL,
        binning=4,
        parameters={
            "tilt_series_id": "TS",
            "purpose": "ctf_corrected",
            "alignment_stage": "fine",
            "included_z_values": STACK_Z,
            "tilt_file_path": str(angles),
        },
    )
    registry.add(stack)
    folder = project / "tomograms" / "TS"
    folder.mkdir(parents=True)
    zarr_path = folder / "TS_fine_bin4.zarr"
    # The tomogram keeps its own copy of the angles it was built from.
    used_angles = folder / "TS_fine_bin4.tlt"
    used_angles.write_text(angles.read_text())
    tilt = _imod("tilt")
    if images is not None and tilt is not None:
        subprocess.run(
            [
                tilt,
                "-input",
                str(stack_path),
                "-output",
                "TS.rec",
                "-TILTFILE",
                str(angles),
                "-THICKNESS",
                str(THICKNESS),
                "-XAXISTILT",
                "1.5",
                "-SHIFT",
                "0,-2",
                "-RADIAL",
                "0.3,0.04",
                "-FalloffIsTrueSigma",
                "-MODE",
                "2",
                "-PERPENDICULAR",
                "-AdjustOrigin",
            ],
            cwd=folder,
            env={
                "IMOD_DIR": str(Path(tilt).parent.parent),
                "PATH": f"{Path(tilt).parent}:/usr/bin:/bin",
            },
            check=True,
            capture_output=True,
        )
        _write_canonical_zarr(folder / "TS.rec", zarr_path, voxel_spacing_angstrom=PIXEL)
    else:
        zarr.save(zarr_path, np.zeros((THICKNESS, SIZE, SIZE), dtype=np.float32))
    registry.add(
        Artifact(
            id=TOMOGRAM,
            variant="bin4",
            kind=ArtifactKind.TOMOGRAM,
            path=zarr_path,
            parent_ids=[stack.id],
            shape=(THICKNESS, SIZE, SIZE),
            dtype="float32",
            axis_order=AxisOrder.ZYX,
            pixel_spacing_angstrom=PIXEL,
            binning=4,
            parameters={
                "backend": "imod-tilt",
                "tilt_series_id": "TS",
                "tomogram_branch": "full",
                "alignment_stage": "fine",
                "ctf_corrected": True,
                "included_z_values": STACK_Z,
                "thickness": THICKNESS,
                "x_axis_tilt_deg": 1.5,
                "z_shift_px": -2.0,
                "radial_cutoff": 0.3,
                "radial_falloff": 0.04,
                "tilt_angles_path": str(used_angles),
            },
        )
    )
    registry.write(project / "artifacts.json")
    return project
