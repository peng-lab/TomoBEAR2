"""tomobear.m_export and scripts/export_m.py: RELION's result as M's files.

That Warp's model then places and focuses particles as RELION does is measured with
warpylib and RELION by scripts/m_geometry_check.py; these tests hold the numbers it
found right, and what the script reads and refuses.
"""

import importlib.util
import json
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import mrcfile
import numpy as np
import pytest

from tomobear import m_export
from tomobear.particles import read_star_blocks
from tomobear.relion_export import (
    RelionOptics,
    RelionTilt,
    RelionView,
    star_text,
    write_tomogram_set,
)
from tomobear.rotations import relion_euler_to_matrix

ROOT = Path(__file__).resolve().parents[1]
ANGLES = (-40.0, 0.0, 30.0)
PIXEL = 4.0


def _script():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("export_m", ROOT / "scripts" / "export_m.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["export_m"] = module
    spec.loader.exec_module(module)
    return module


def _map(path, volume, pixel):
    path.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.asarray(volume, dtype=np.float32))
        mrc.voxel_size = pixel


def _relion(root, *, hand=-1, sizes=((60, 50, 40), (60, 50, 31)), image=(24, 21)):
    """A RELION project with a finished Refine3D/job002 on series A and B."""

    root.mkdir(parents=True, exist_ok=True)
    series = {}
    for name, size in zip("AB", sizes, strict=True):
        stack = np.stack([np.full((image[1], image[0]), n + 1.0) for n in range(3)])
        stack[:, 0, 1] = 100  # x and y are told apart
        _map(root / "tilt_series" / f"{name}.mrcs", stack, PIXEL)
        views = [
            RelionView(
                image=f"{n}@tilt_series/{name}.mrcs", nominal_tilt_deg=angle,
                pre_exposure=3.0 * (n - 1), defocus_u_angstrom=31000.0, defocus_v_angstrom=30000.0,
                defocus_angle_deg=25.0, tilt=RelionTilt(-2.0, angle, 85.0, 12.0, -8.0, 0.0),
            )
            for n, angle in enumerate(ANGLES, start=1)
        ]  # fmt: skip
        series[name] = (views, size, PIXEL)
    write_tomogram_set(root, series, optics=RelionOptics(300.0, 2.7, 0.08, PIXEL), hand=hand)
    labels = (
        "rlnTomoName", *(f"rlnCenteredCoordinate{a}Angst" for a in "XYZ"),
        *(f"rlnTomoSubtomogram{a}" for a in ("Rot", "Tilt", "Psi")),
        *(f"rlnAngle{a}" for a in ("Rot", "Tilt", "Psi")),
        *(f"rlnOrigin{a}Angst" for a in "XYZ"), "rlnRandomSubset",
    )  # fmt: skip
    rows = [
        ("A", 40.0, -20.0, 30.0, 90.0, 0.0, 0.0, 10.0, 20.0, 30.0, 0.0, 0.0, 0.0, 1),
        ("B", 40.0, -20.0, 30.0, 90.0, 0.0, 0.0, 10.0, 20.0, 30.0, 4.0, 0.0, 2.0, 2),
    ]
    job = root / "Refine3D" / "job002"
    job.mkdir(parents=True)
    optics = ("rlnOpticsGroup", "rlnImageSize")
    (job / "run_data.star").write_text(
        star_text([("optics", optics, [(1, 16)]), ("particles", labels, rows)])
    )
    (job / "run_model.star").write_text("\ndata_model_general\n\n_rlnPixelSize 4.0\n")
    (job / "run_optimiser.star").write_text(
        "\ndata_optimiser_general\n\n_rlnParticleDiameter 50.0\n"
    )
    (job / "run_sampling.star").write_text("\ndata_sampling_general\n\n_rlnSymmetryGroup C6\n")
    (job / "run_optimisation_set.star").write_text(
        "\ndata_\n\n_rlnTomoParticlesFile Refine3D/job002/run_data.star\n"
        "_rlnTomoTomogramsFile tomograms.star\n"
        '_rlnTomoTrajectoriesFile ""\n'
    )
    volume = np.random.default_rng(1).normal(size=(16, 16, 16))
    _map(job / "run_half1_class001_unfil.mrc", volume, PIXEL)
    _map(job / "run_half2_class001_unfil.mrc", volume + 1, PIXEL)
    mask = np.zeros((16, 16, 16))
    mask[4:9] = 0.49
    mask[9:12] = 0.51
    _map(root / "reference" / "mask.mrc", mask, PIXEL)
    return root


def _column(root, tag):
    return root.find(tag).text.split("\n")


def _exported(tmp_path, *options, **relion):
    root = _relion(tmp_path / "relion", **relion)
    assert _script().main([str(root), *options]) == 0
    return root / "m" / "job002"


def test_a_tilt_takes_relions_shift_and_the_opposite_angle(tmp_path):
    root = _relion(tmp_path)
    found = m_export.read_tomograms(root / "tomograms.star", root)
    even = m_export.warp_tilt(found["A"].views[2], found["A"], -2.0, "x")
    assert (even.angle_deg, even.axis_angle_deg) == (-30.0, 85.0)
    # The z shift is in RELION's shift, so an even volume adds nothing.
    assert (even.offset_x_angstrom, even.offset_y_angstrom) == (12.0, -8.0)
    # An odd depth: half a pixel of depth, seen under 30 degrees; R[0, 2] and R[1, 2].
    odd = m_export.warp_tilt(found["B"].views[2], found["B"], -2.0, "x")
    x, y = np.sin(np.radians(30)) * np.cos(np.radians(-2)), np.sin(np.radians(2))
    c, s = np.cos(np.radians(85)), np.sin(np.radians(85))
    assert odd.offset_x_angstrom == pytest.approx(12.0 + 2.0 * (c * x - s * y), abs=1e-9)
    assert odd.offset_y_angstrom == pytest.approx(-8.0 + 2.0 * (s * x + c * y), abs=1e-9)


@pytest.mark.parametrize("hand, flag", [(-1, "True"), (1, "False")])
def test_the_xml_has_the_hand_and_the_ctf_by_warps_tilt_order(tmp_path, hand, flag):
    out = _exported(tmp_path, hand=hand)
    root = ElementTree.parse(out / "warp_tiltseries" / "A.xml").getroot()
    assert root.get("AreAnglesInverted") == flag
    assert "UnselectManual" not in root.attrib  # Warp cannot parse an empty one
    assert [float(v) for v in _column(root, "Angles")] == [-30.0, 0.0, 40.0]
    assert [float(v) for v in _column(root, "Dose")] == [6.0, 3.0, 0.0]
    assert _column(root, "MoviePath") == [f"../tilts/A_00{n}.mrc" for n in (1, 2, 3)]
    # The third section of the stack is the first tilt in Warp's order.
    assert [mrcfile.read(out / "tilts" / f"A_00{n}.mrc")[5, 5] for n in (1, 2, 3)] == [3, 2, 1]
    grids = {
        tag: [float(node.get("Value")) for node in root.find(tag)]
        for tag in ("GridCTF", "GridCTFDefocusDelta", "GridCTFDefocusAngle", "GridCTFPhase")
    }
    assert grids["GridCTF"] == pytest.approx([3.05] * 3)
    assert grids["GridCTFDefocusDelta"] == pytest.approx([0.1] * 3)
    assert grids["GridCTFDefocusAngle"] == [25.0] * 3 and grids["GridCTFPhase"] == [0.0] * 3
    params = {p.get("Name"): float(p.get("Value")) for p in root.find("CTF")}
    assert params == {"PixelSize": 4, "Cs": 2.7, "Voltage": 300, "Amplitude": 0.08, "Defocus": 3.05}


def test_no_number_warp_parses_is_in_exponents(tmp_path):
    assert m_export._fixed(1.2e-7) == "0.000000120"
    text = (_exported(tmp_path) / "warp_tiltseries" / "B.xml").read_text()
    root = ElementTree.fromstring(text.split("\n", 1)[1])
    values = [node.get("Value") for node in root.iter() if node.get("Value")]
    values += [v for tag in ("Angles", "AxisOffsetX", "Dose") for v in _column(root, tag)]
    assert values and not any("e" in value.lower() for value in values)


def test_series_of_different_thickness_share_one_volume_about_its_centre(tmp_path):
    out = _exported(tmp_path)
    for name in "AB":
        root = ElementTree.parse(out / "warp_tiltseries" / f"{name}.xml").getroot()
        size = [float(v) for v in root.get("VolumeDimensionsAngstrom").split(",")]
        assert size == [240.0, 200.0, 160.0]  # A's, for B's 31 sections too
        # 21 rows lose the last one.
        assert [float(v) for v in root.get("ImageDimensionsAngstrom").split(",")] == [96.0, 80.0]
    columns, rows = read_star_blocks(out / "particles.star")[""]
    first, second = (dict(zip(columns, row, strict=True)) for row in rows)
    assert first["rlnMicrographName"] == "A.tomostar"
    position = [float(first[f"rlnCoordinate{a}"]) for a in "XYZ"]
    assert position == pytest.approx([40 / 4 + 30, -20 / 4 + 25, 30 / 4 + 20])
    # B's origin (4, 0, 2) A turned by its subtomogram's 90 degrees, then taken off;
    # its z from the centre of the shared 40 sections, not of its own 31.
    turned = relion_euler_to_matrix(90.0, 0.0, 0.0) @ np.array([4.0, 0.0, 2.0])
    position = [float(second[f"rlnCoordinate{a}"]) for a in "XYZ"]
    assert position == pytest.approx(
        (np.array([40.0, -20.0, 30.0]) - turned) / 4 + [30, 25, 20], abs=1e-5
    )
    assert (first["rlnRandomSubset"], second["rlnRandomSubset"]) == ("1", "2")
    pose = relion_euler_to_matrix(*(float(first[f"rlnAngle{a}"]) for a in ("Rot", "Tilt", "Psi")))
    expected = relion_euler_to_matrix(90, 0, 0) @ relion_euler_to_matrix(10, 20, 30)
    np.testing.assert_allclose(pose, expected, atol=1e-5)


def test_relions_defocus_grows_with_minus_depth_at_hand_minus_one(tmp_path):
    root = _relion(tmp_path)
    one = m_export.read_tomograms(root / "tomograms.star", root)["A"]
    view = one.views[2]
    # 100 A along x at a y tilt of 30 degrees: RELION's depth is -100 sin 30 = -50 A.
    assert m_export.relion_defocus_um(view, one, (100.0, 0.0, 0.0)) == pytest.approx(3.055)


def test_the_folder_has_what_warp_opens(tmp_path):
    root = _relion(tmp_path / "relion")
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert _script().main([str(root)]) == 0
    out = root / "m" / "job002"
    assert all(path.read_bytes() == data for path, data in before.items())
    average = out / "tilts" / "average" / "A_001.mrc"
    assert average.is_symlink() and mrcfile.read(average).shape == (20, 24)
    assert mrcfile.read(average)[0, 1] == 100
    columns, rows = read_star_blocks(out / "tomostar" / "A.tomostar")[""]
    assert columns == ["wrpMovieName", "wrpAngleTilt", "wrpAxisAngle", "wrpDose"]
    assert rows[0][0] == "../tilts/A_001.mrc" and float(rows[0][1]) == -30.0
    mask = mrcfile.read(out / "maps" / "mask.mrc")
    assert set(np.unique(mask)) == {0.0, 1.0} and mask.sum() == 3 * 256
    job = root / "Refine3D" / "job002"
    np.testing.assert_array_equal(
        mrcfile.read(out / "maps" / "half2.mrc"),
        mrcfile.read(job / "run_half2_class001_unfil.mrc"),
    )
    record = json.loads((out / "m_export.json").read_text())
    assert (record["diameter_angstrom"], record["symmetry"]) == (50.0, "C6")
    assert record["rlnTomoHand"] == -1 and record["are_angles_inverted"] is True


def test_a_dry_run_writes_nothing_and_a_second_export_is_refused(tmp_path, capsys):
    root = _relion(tmp_path / "relion")
    script = _script()
    assert script.main([str(root), "--dry-run"]) == 0
    said = capsys.readouterr().out
    assert "2 particles (1 + 1) in 2 series" in said and "trajectories" not in said
    assert not (root / "m").exists()
    assert script.main([str(root)]) == 0
    assert script.main([str(root)]) == 2
    assert "is there already" in capsys.readouterr().err


def _replace(path, old, new):
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


JOB = Path("Refine3D/job002")


@pytest.mark.parametrize(
    "change, said",
    [
        (lambda r: (r / JOB / "run_half1_class001_unfil.mrc").unlink(), "has not finished"),
        (lambda r: (r / "reference/mask.mrc").unlink(), "mask.mrc"),
        (lambda r: _map(r / "reference/mask.mrc", np.ones((18, 18, 18)), PIXEL), "one box"),
        (lambda r: _map(r / "reference/mask.mrc", np.zeros((16, 16, 16)), PIXEL), "empty or full"),
        (lambda r: _replace(r / "tomograms.star", " -1 ", " 0 "), "not +1 or -1"),
        (lambda r: _replace(r / JOB / "run_data.star", "\nB ", "\nC "), "unknown tomograms"),
        (lambda r: _replace(r / "tilt_series/A.star", "31000", "0"), "no defocus"),
        (lambda r: _replace(r / "tilt_series/A.star", "rlnTomoXTilt", "rlnOther"), "rlnTomoXTilt"),
        (lambda r: (r / "tilt_series/B.mrcs").unlink(), "no tilt images"),
        (lambda r: (r / JOB / "run_optimiser.star").unlink(), "give --diameter"),
    ],
)
def test_what_cannot_go_to_m_is_refused(tmp_path, capsys, change, said):
    root = _relion(tmp_path / "relion")
    change(root)
    assert _script().main([str(root)]) == 2
    assert said in capsys.readouterr().err
    assert not (root / "m" / "job002").exists()


def test_what_is_not_carried_over_is_said(tmp_path, capsys):
    root = _relion(tmp_path / "relion")
    star = root / JOB / "run_data.star"
    _replace(star, "_rlnImageSize #2", "_rlnImageSize #2\n_rlnBeamTiltX #3\n_rlnMagMat00 #4")
    _replace(star, "\n1 16\n", "\n1 16 0.12 1.0\n")
    table = root / "tilt_series" / "A.star"
    lines = table.read_text().splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("1@"))
    row = lines[first].split()
    row[6] = "-1.0"  # the first view's x tilt, the others' stays -2
    table.write_text("\n".join([*lines[:first], " ".join(row), *lines[first + 1 :], ""]))
    _replace(root / JOB / "run_optimisation_set.star", '""', "Polish/job070/motion.star")
    (root / "reference" / "mask.mrc").rename(root / "own_mask.mrc")
    given = [str(root), "--dry-run", "--refine", str(JOB), "--mask", "own_mask.mrc"]
    assert _script().main(given) == 0
    said = capsys.readouterr().out
    assert "RELION's particle trajectories (Polish) are not carried over" in said
    assert "mask own_mask.mrc" in said
    assert "rlnBeamTiltX are not carried over" in said and "rlnMagMat00" not in said
    assert "A: RELION has an x tilt per view" in said and "B: RELION has" not in said


def test_another_result_is_given_by_its_files(tmp_path, capsys):
    root = _relion(tmp_path / "relion")
    job = root / JOB
    script = _script()
    given = [str(root), "--optimisation-set", str(job / "run_optimisation_set.star")]
    assert script.main(given) == 2
    assert "needs --half1, --half2, --mask, --diameter" in capsys.readouterr().err
    given += ["--half1", str(job / "run_half1_class001_unfil.mrc"),
              "--half2", f"{JOB}/run_half2_class001_unfil.mrc", "--mask", "reference/mask.mrc",
              "--diameter", "44", "--symmetry", "C1", "--out", str(tmp_path / "out")]  # fmt: skip
    assert script.main(given) == 0
    assert "--diameter 44 --sym C1" in (tmp_path / "out" / "m_commands.sh").read_text()


def _stubs(folder, correlation):
    folder.mkdir()
    for name in ("WarpTools", "MTools", "MCore"):
        text = f'#!/bin/bash\necho "{name} $*" >> "{folder}/calls"\n'
        if name == "WarpTools":
            # Warp overwrites its progress line, so the result can follow a carriage return.
            text += (
                'if [ "$1" = ts_defocus_hand ]; then '
                f"printf '0/2\\r2/2\\rAverage correlation: {correlation}\\n'; fi\n"
            )
        if name == "MTools":
            text += 'if [ "$1" = create_population ]; then mkdir m; touch m/refined.population; fi'
        (folder / name).write_text(text)
        (folder / name).chmod(0o755)
    return folder


def _run(out, stubs, step, **environment):
    return subprocess.run(
        ["bash", str(out / "m_commands.sh"), step], capture_output=True, text=True,
        env={"PATH": f"{stubs}:/usr/bin:/bin", **environment},
    )  # fmt: skip


@pytest.mark.parametrize(
    "hand, correlation, passes",
    [(-1, "-0.932", True), (-1, "0.932", False), (1, "0.932", True), (1, "-0.932", False),
     (-1, "-0.104", False), (1, "0.104", False), (-1, "nonsense", False)],
)  # fmt: skip
def test_check_stops_before_m_when_the_images_say_another_hand(tmp_path, hand, correlation, passes):
    out = _exported(tmp_path, hand=hand)
    stubs = _stubs(tmp_path / "bin", correlation)
    result = _run(out, stubs, "check")
    assert result.returncode == (0 if passes else 3), result.stderr
    calls = (stubs / "calls").read_text()
    assert ("MTools create_species" in calls) is passes
    assert (out / "m").exists() is passes
    if not passes and correlation != "nonsense":
        assert _run(out, stubs, "check", HAND="keep").returncode == 0


def test_the_commands_give_warp_the_exports_numbers(tmp_path):
    out = _exported(tmp_path, "--map-pixel", "4.5")
    stubs = _stubs(tmp_path / "bin", "-0.9")
    assert _run(out, stubs, "refine").returncode == 2  # not before check
    assert _run(out, stubs, "check").returncode == 0
    assert _run(out, stubs, "check").returncode == 2  # M is set up already
    assert _run(out, stubs, "refine", IMAGEWARP="3x3").returncode == 0
    calls = (stubs / "calls").read_text().splitlines()
    assert [" ".join(call.split()[:2]) for call in calls] == [
        "WarpTools create_settings", "WarpTools create_settings", "WarpTools fs_ctf",
        "WarpTools ts_defocus_hand", "MTools create_population", "MTools create_source",
        "MTools create_species", "MCore --population", "MCore --population", "MCore --population",
    ]  # fmt: skip
    assert calls[1].endswith("--angpix 4 --exposure 3 --tomo_dimensions 60x50x40")
    # 2.5 pixels of 4 A are beyond 7 A; defocus 3.05 um, 1 um to either side.
    assert "--range_max 10 --defocus_min 2.05 --defocus_max 4.05" in calls[2]
    assert "--voltage 300 --cs 2.7 --amplitude 0.08" in calls[2]
    # Warp wants the third number, time, too: with 2x2 fs_ctf stops (max, 29 December 2026).
    assert "--grid 2x2x1 " in calls[2]
    assert "--diameter 50 --sym C6" in calls[6] and "--angpix_resample 4.5" in calls[6]
    assert "--angpix_coords 4 --angpix_shifts 1" in calls[6]
    assert calls[7].endswith("--iter 0") and "--refine_imagewarp 3x3" in calls[8]
    assert "exhaustive" in calls[8] and "exhaustive" not in calls[9]


def test_without_warp_the_commands_say_so(tmp_path):
    result = _run(_exported(tmp_path), tmp_path, "check")
    assert result.returncode == 2 and "WARP_MODULE" in result.stderr
