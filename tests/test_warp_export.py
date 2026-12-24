from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import mrcfile
import numpy as np
import pytest

from tomobear.models import AlignmentTransform, TiltAlignment
from tomobear.warp_export import (
    WarpExport,
    WarpGeometry,
    export_series,
    imod_position,
    read_tilt_series_xml,
    shift_from_offset,
    shifts_read_back,
    sidecar_path,
    stack_path,
    tilt_series_xml,
    warp_position,
    warp_view,
    xml_path,
)


def _rotation(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    x, y, z = axis
    return np.array(
        [
            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
        ]
    )


def _imod_standard_pixel(transform: AlignmentTransform, voxel, geometry: WarpGeometry):
    """Where IMOD puts a voxel of its standard-orientation tomogram on the raw image:
    the convention scripts/relion_geometry_check.py measured with RELION and IMOD
    (tests/test_relion_export.py), not something derived here."""

    nx, ny, nz = geometry.volume_size_xyz
    centre = np.array([(nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2 - geometry.z_shift_px])
    projected = (
        _rotation((0, 1, 0), transform.tilt_angle_deg)
        @ _rotation((1, 0, 0), -geometry.x_axis_tilt_deg)
        @ (np.asarray(voxel, dtype=float) - centre)
    )[:2]
    a = np.array([[transform.a11, transform.a12], [transform.a21, transform.a22]])
    d = np.array([transform.shift_x_px, transform.shift_y_px])
    raw_centre = (np.array(geometry.imod_image_size_xy, dtype=float) - 1) / 2
    return raw_centre + np.linalg.solve(a, projected - d)


def _transform(rng, *, z=0, scale=1.0, tilt=None):
    angle = math.radians(rng.uniform(-180, 180))
    a = scale * np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    return AlignmentTransform(
        z_value=z,
        tilt_angle_deg=float(rng.uniform(-65, 65) if tilt is None else tilt),
        a11=float(a[0, 0]),
        a12=float(a[0, 1]),
        a21=float(a[1, 0]),
        a22=float(a[1, 1]),
        shift_x_px=float(rng.uniform(-80, 80)),
        shift_y_px=float(rng.uniform(-80, 80)),
    )


def _geometry(rng) -> WarpGeometry:
    imod = (int(rng.integers(300, 401)), int(rng.integers(300, 401)))  # odd and even
    return WarpGeometry(
        image_size_xy=(imod[0] - imod[0] % 2, imod[1] - imod[1] % 2),
        imod_image_size_xy=imod,
        volume_size_xyz=(
            int(rng.integers(300, 401)),
            int(rng.integers(300, 401)),
            int(rng.integers(60, 121)),
        ),
        x_axis_tilt_deg=float(rng.uniform(-3, 3)),
        z_shift_px=float(rng.uniform(-25, 25)),
        pixel_angstrom=float(rng.uniform(1, 20)),
    )


@pytest.mark.parametrize("seed", range(12))
def test_warp_projects_the_canonical_volume_where_imod_projects_the_mirrored_one(seed) -> None:
    """Warp's volume is the pipeline's canonical one: IMOD's standard orientation
    reversed in z, so canonical voxel (x, y, z) is standard (x, y, Nz - 1 - z)."""

    rng = np.random.default_rng(seed)
    geometry = _geometry(rng)
    transform = _transform(rng)
    view = warp_view(transform, geometry)
    assert view.dropped_px == pytest.approx(0.0, abs=1e-9)
    nz = geometry.volume_size_xyz[2]
    for voxel in rng.uniform(0, 1, size=(20, 3)) * np.array(geometry.volume_size_xyz):
        standard = np.array([voxel[0], voxel[1], nz - 1 - voxel[2]])
        expected = _imod_standard_pixel(transform, standard, geometry)
        np.testing.assert_allclose(warp_position(view, geometry, voxel), expected, atol=1e-8)
        np.testing.assert_allclose(imod_position(transform, geometry, voxel), expected, atol=1e-8)


# Three views and three points projected by warpylib 1.3.0 itself
# (TiltSeries.get_position_in_all_tilts_single, float32) from the XML this
# module writes: Angstrom divided by the pixel, rounded to 1e-4.
GOLDEN_GEOMETRY = WarpGeometry(
    image_size_xy=(511, 480),
    imod_image_size_xy=(511, 480),
    volume_size_xyz=(500, 470, 151),
    x_axis_tilt_deg=-1.62,
    z_shift_px=7.5,
    pixel_angstrom=5.4,
)
GOLDEN_TRANSFORMS = (
    AlignmentTransform(z_value=0, tilt_angle_deg=-54.0, a11=0.0869669, a12=0.9962116,
                       a21=-0.9962116, a22=0.0869669, shift_x_px=-11.8, shift_y_px=3.9),
    AlignmentTransform(z_value=1, tilt_angle_deg=0.0, a11=0.0816, a12=0.996665,
                       a21=-0.996665, a22=0.0816, shift_x_px=2.25, shift_y_px=-7.5),
    AlignmentTransform(z_value=2, tilt_angle_deg=51.0, a11=0.0901, a12=0.995933,
                       a21=-0.995933, a22=0.0901, shift_x_px=14.0, shift_y_px=21.0),
)  # fmt: skip
GOLDEN_POINTS = ((0, 0, 0), (250, 235, 75), (499, 13.5, 150))
WARPYLIB_PIXELS = (
    ((477.6634, 23.1095), (462.9313, -30.1164), (501.592, 104.655)),
    ((259.1218, 245.1803), (247.0954, 238.3913), (274.9209, 229.8177)),
    ((496.0258, 437.3823), (485.9737, 468.6668), (501.7509, 303.2507)),
)


def test_warp_position_is_where_warpylib_puts_the_points() -> None:
    views = [warp_view(t, GOLDEN_GEOMETRY) for t in GOLDEN_TRANSFORMS]
    for point, expected in zip(GOLDEN_POINTS, WARPYLIB_PIXELS, strict=True):
        found = [warp_position(view, GOLDEN_GEOMETRY, point) for view in views]
        np.testing.assert_allclose(found, expected, atol=2e-3)


def test_the_xml_warpylib_read_holds_the_views_as_written(tmp_path) -> None:
    views = [warp_view(t, GOLDEN_GEOMETRY) for t in GOLDEN_TRANSFORMS]
    path = tmp_path / "golden.xml"
    path.write_text(tilt_series_xml(views, GOLDEN_GEOMETRY, doses=[0, 3, 6], movie_names="abc"))
    read = read_tilt_series_xml(path)
    np.testing.assert_allclose(read.angles_deg, [v.angle_deg for v in views], atol=1e-6)
    np.testing.assert_allclose(read.axis_angles_deg, [v.axis_angle_deg for v in views], atol=1e-6)
    np.testing.assert_allclose(
        read.offsets_x_angstrom, [v.offset_x_angstrom for v in views], rtol=1e-8
    )
    assert read.use_tilt == (True, True, True)
    assert read.level_angle_x_deg == -1.62
    assert read.image_dimensions_angstrom == pytest.approx((511 * 5.4, 480 * 5.4))
    assert read.volume_dimensions_angstrom == pytest.approx((500 * 5.4, 470 * 5.4, 151 * 5.4))
    assert read.deformed_grids == ()


@pytest.mark.parametrize("seed", range(6))
def test_shift_from_offset_undoes_warp_view(seed) -> None:
    rng = np.random.default_rng(100 + seed)
    geometry = _geometry(rng)
    transform = _transform(rng, scale=float(rng.uniform(0.99, 1.01)))
    view = warp_view(transform, geometry)
    shift = shift_from_offset(transform, (view.offset_x_angstrom, view.offset_y_angstrom), geometry)
    assert shift == pytest.approx((transform.shift_x_px, transform.shift_y_px), abs=1e-9)

    moved = (view.offset_x_angstrom + 13.0, view.offset_y_angstrom - 4.5)
    x, y = shift_from_offset(transform, moved, geometry)
    again = warp_view(transform.model_copy(update={"shift_x_px": x, "shift_y_px": y}), geometry)
    assert (again.offset_x_angstrom, again.offset_y_angstrom) == pytest.approx(moved, abs=1e-9)


def test_magnification_is_reported_as_dropped() -> None:
    rng = np.random.default_rng(3)
    geometry = _geometry(rng)
    transform = _transform(rng, scale=1.002)
    view = warp_view(transform, geometry)
    half = np.array(geometry.volume_size_xyz[:2]) - 1
    assert view.dropped_px == pytest.approx(0.002 / 1.002 * np.linalg.norm(half / 2), rel=1e-6)


# A series of the registry --------------------------------------------------------


def _sources(tmp_path: Path, *, n_views=4, binning=4, nx=98, ny=88):
    rng = np.random.default_rng(11)
    raw = tmp_path / "raw.mrc"
    with mrcfile.new(raw) as mrc:
        mrc.set_data(rng.normal(size=(n_views + 1, ny, nx)).astype(np.float32))
        mrc.voxel_size = 1.5
    transforms = [_transform(rng, z=z, tilt=-30.0 + 20.0 * z) for z in range(n_views + 1)]
    alignment = TiltAlignment(
        tilt_series_id="TS_01",
        stage="fine",
        backend="imod-tiltalign",
        input_stack_id="TS_01:tilt_stack:raw",
        input_binning=binning,
        tilt_axis_angle_deg=85.0,
        transforms=transforms,
        transform_semantics="global",
    )
    images = [
        SimpleNamespace(
            z_value=z,
            local_frame_file=None,
            subframe_path=f"D:\\frames\\TS_01_{z:03d}.tif",
            metadata={},
            exposure_dose=3.0,
            tilt_angle_deg=t.tilt_angle_deg,
            defocus_um=None,
        )
        for z, t in enumerate(transforms)
    ]
    tomogram = SimpleNamespace(
        id="TS_01:tomogram:fine",
        binning=binning,
        shape=(10, ny // binning, nx // binning),
        parameters={
            "included_z_values": list(range(1, n_views + 1)),  # z 0 left out
            "x_axis_tilt_deg": 0.8,
            "z_shift_px": 1.5,
        },
    )
    return SimpleNamespace(
        name="TS_01",
        tomogram=tomogram,
        alignment=alignment,
        raw_stack=SimpleNamespace(path=raw),
        final_stack=SimpleNamespace(
            binning=binning, parameters={"raw_pixel_spacing_angstrom": 1.5}
        ),
        ctf_model=None,
        manifest=SimpleNamespace(images=images),
    )


def test_export_writes_warpylibs_layout_and_reads_back_unchanged(tmp_path) -> None:
    sources = _sources(tmp_path)
    folder = tmp_path / "warp"
    exported = export_series(sources, folder, stack_binning=2)

    assert xml_path(folder, "TS_01").is_file()
    with mrcfile.open(stack_path(folder, "TS_01")) as mrc:
        assert mrc.data.shape == (4, 44, 48)  # 49 binned columns, the odd one cut
        assert float(mrc.voxel_size.x) == pytest.approx(3.0)
        raw = mrcfile.read(tmp_path / "raw.mrc")
        # bin2 of view z 2, cropped as write_binned_mrc_stack crops (one raw column off the left)
        expected = raw[2, :, 0:98].reshape(44, 2, 49, 2).mean(axis=(1, 3))[:, :48]
        np.testing.assert_allclose(mrc.data[1], expected, rtol=1e-6)
    assert exported.z_values == (1, 2, 3, 4)
    assert not list(stack_path(folder, "TS_01").parent.glob(".*"))
    geometry = exported.geometry
    assert geometry.image_size_xy == (48, 44)
    assert geometry.imod_image_size_xy == (49, 44)
    assert geometry.volume_size_xyz == (48, 44, 20)  # the bin4 tomogram (24, 22, 10) in bin2 pixels
    assert geometry.z_shift_px == 3.0
    assert geometry.pixel_angstrom == 3.0
    assert WarpExport.from_json(sidecar_path(folder, "TS_01").read_text()) == exported

    read = read_tilt_series_xml(xml_path(folder, "TS_01"))
    back = shifts_read_back(exported, sources.alignment, read)
    for before, after in zip(sources.alignment.transforms, back, strict=True):
        assert after.z_value == before.z_value
        assert (after.shift_x_px, after.shift_y_px) == pytest.approx(
            (before.shift_x_px, before.shift_y_px), abs=1e-5
        )
        assert (after.a11, after.a12, after.tilt_angle_deg) == (
            before.a11,
            before.a12,
            before.tilt_angle_deg,
        )


def test_new_offsets_come_back_as_new_shifts_in_raw_pixels(tmp_path) -> None:
    sources = _sources(tmp_path)
    folder = tmp_path / "warp"
    exported = export_series(sources, folder, stack_binning=2)
    xml = xml_path(folder, "TS_01")
    text = xml.read_text()
    old = f"{exported.views[0].offset_x_angstrom:.9g}"
    assert text.count(old) == 1
    xml.write_text(text.replace(old, f"{exported.views[0].offset_x_angstrom + 6.0:.9g}"))

    back = shifts_read_back(exported, sources.alignment, read_tilt_series_xml(xml))
    view = warp_view(
        back[1].model_copy(
            update={"shift_x_px": back[1].shift_x_px / 2, "shift_y_px": back[1].shift_y_px / 2}
        ),
        exported.geometry,
    )
    assert view.offset_x_angstrom == pytest.approx(exported.views[0].offset_x_angstrom + 6.0)
    assert view.offset_y_angstrom == pytest.approx(exported.views[0].offset_y_angstrom)
    assert back[0] == sources.alignment.transforms[0]  # left out of the export, kept
    assert back[2:] == pytest.approx(sources.alignment.transforms[2:]) or all(
        abs(a.shift_x_px - b.shift_x_px) < 1e-5
        for a, b in zip(back[2:], sources.alignment.transforms[2:], strict=True)
    )


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda t: t.replace("<Angles>", "<Angles>5\n"), "for 5 angles"),
        (lambda t: t.replace("<UseTilt>True", "<UseTilt>False", 1), "no longer in use"),
        (lambda t: t.replace('LevelAngleX="0.8"', 'LevelAngleX="1.8"'), "LevelAngleX"),
        (
            lambda t: t.replace(
                "</TiltSeries>",
                '<GridMovementX Width="3" Height="3" Depth="4"><Node X="0" Y="0" Z="0"'
                ' Value="1.5" /></GridMovementX></TiltSeries>',
            ),
            "GridMovementX",
        ),
        (lambda t: t.replace('VolumeDimensionsAngstrom="144', 'VolumeDimensionsAngstrom="150'),
         "VolumeDimensionsAngstrom"),
    ],
)  # fmt: skip
def test_reading_back_refuses_what_an_imod_transform_cannot_hold(tmp_path, edit, message) -> None:
    sources = _sources(tmp_path)
    folder = tmp_path / "warp"
    exported = export_series(sources, folder, stack_binning=2)
    xml = xml_path(folder, "TS_01")
    edited = edit(xml.read_text())
    assert edited != xml.read_text()
    xml.write_text(edited)
    with pytest.raises(ValueError, match=message):
        shifts_read_back(exported, sources.alignment, read_tilt_series_xml(xml))


def test_a_changed_axis_angle_is_refused(tmp_path) -> None:
    sources = _sources(tmp_path)
    folder = tmp_path / "warp"
    exported = export_series(sources, folder, stack_binning=2)
    xml = xml_path(folder, "TS_01")
    old = f"{exported.views[2].axis_angle_deg:.9g}"
    xml.write_text(xml.read_text().replace(old, f"{exported.views[2].axis_angle_deg + 0.5:.9g}"))
    with pytest.raises(ValueError, match="axis angle changed by 0.5000"):
        shifts_read_back(exported, sources.alignment, read_tilt_series_xml(xml))


def test_a_binning_that_does_not_divide_the_tomograms_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="must divide"):
        export_series(_sources(tmp_path), tmp_path / "warp", stack_binning=3)


def test_notes_name_the_dose_fallback_and_no_ctf(tmp_path) -> None:
    sources = _sources(tmp_path)
    for image in sources.manifest.images:
        image.exposure_dose = None
    exported = export_series(sources, tmp_path / "warp", stack_binning=2)
    assert exported.notes == (
        "acquisition order from the z value order (no usable DateTime)",
        "no dose: every pre-exposure is 0",
        "no CTF written (miss-alignment runs with apply_ctf False)",
    )
