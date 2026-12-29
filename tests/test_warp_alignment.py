"""A series out to Warp's tools and its shifts back as a labelled fine alignment."""

from __future__ import annotations

import json
import math
import stat
import sys
from pathlib import Path

import mrcfile
import numpy as np
import pytest
from typer.testing import CliRunner

from tomobear.artifacts import ArtifactRegistry
from tomobear.backends.warp_alignment import (
    GLOBAL_SCHEDULE,
    MISS_ALIGNMENT_BACKEND,
    WARP_XML_BACKEND,
    alignment_paths,
    export_tomogram,
    inference_config,
    miss_align,
    read_back,
)
from tomobear.cli import app
from tomobear.models import (
    AlignmentTransform,
    Artifact,
    ArtifactKind,
    TiltAlignment,
    TiltImage,
    TiltSeriesManifest,
)
from tomobear.warp_export import sidecar_path, stack_path, xml_path

NAME = "TS_01"
RAW_PIXEL = 1.5
TOMOGRAM_BINNING = 4
N_VIEWS = 5  # z 0 is in the alignment but not the tomogram


def _transforms(rng) -> list[AlignmentTransform]:
    out = []
    for z in range(N_VIEWS):
        angle = math.radians(rng.uniform(80, 90))
        scale = rng.uniform(0.99, 1.01)
        out.append(
            AlignmentTransform(
                z_value=z,
                tilt_angle_deg=-30.0 + 15.0 * z,
                a11=scale * math.cos(angle),
                a12=-scale * math.sin(angle),
                a21=scale * math.sin(angle),
                a22=scale * math.cos(angle),
                shift_x_px=float(rng.uniform(-20, 20)),
                shift_y_px=float(rng.uniform(-20, 20)),
            )
        )
    return out


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A registry holding one series the way the pipeline leaves it: raw stack,
    fine alignment, final stack, and a labelled tomogram reconstructed from it."""

    rng = np.random.default_rng(5)
    project = tmp_path / "project"
    (project / "manifests").mkdir(parents=True)
    raw = project / "raw.mrc"
    nx, ny = 98, 88
    with mrcfile.new(raw) as mrc:
        mrc.set_data(rng.normal(size=(N_VIEWS, ny, nx)).astype(np.float32))
        mrc.voxel_size = RAW_PIXEL
    transforms = _transforms(rng)
    alignment = TiltAlignment(
        tilt_series_id=NAME,
        stage="fine",
        backend="aretomo",
        input_stack_id=f"{NAME}:tilt_stack",
        input_binning=1,
        tilt_axis_angle_deg=85.0,
        transforms=transforms,
        transform_semantics="global",
    )
    fine = project / "fine.json"
    fine.write_text(alignment.model_dump_json())
    manifest = TiltSeriesManifest(
        tilt_series_id=NAME,
        source_mdoc=Path(f"{NAME}.mdoc"),
        images=[
            TiltImage(
                z_value=t.z_value,
                tilt_angle_deg=t.tilt_angle_deg,
                subframe_path=f"D:\\frames\\{NAME}_{t.z_value:03d}.tif",
                num_subframes=10,
                pixel_spacing_angstrom=RAW_PIXEL,
                binning=1,
                exposure_dose=3.0,
            )
            for t in transforms
        ],
    )
    (project / "manifests" / f"{NAME}.json").write_text(manifest.model_dump_json())
    registry = ArtifactRegistry.empty()
    registry.add(
        Artifact(
            id=f"{NAME}:tilt_stack",
            kind=ArtifactKind.TILT_STACK,
            path=raw,
            parameters={"tilt_series_id": NAME},
        )
    )
    registry.add(
        Artifact(
            id=f"{NAME}:alignment:fine:aretomo",
            variant="aretomo",
            kind=ArtifactKind.ALIGNMENT,
            path=fine,
            parent_ids=[f"{NAME}:tilt_stack"],
            parameters={
                "tilt_series_id": NAME,
                "stage": "fine",
                "backend": "aretomo",
                "axis_z_shift_applied_in_alignment": True,
                "included_z_values": list(range(N_VIEWS)),
                "excluded_z_values": [],
            },
        )
    )
    registry.add(
        Artifact(
            id=f"{NAME}:aligned_tilt_stack:final:bin4-aretomo",
            variant="bin4-aretomo",
            kind=ArtifactKind.ALIGNED_TILT_STACK,
            path=project / "final.mrc",
            binning=TOMOGRAM_BINNING,
            parent_ids=[f"{NAME}:tilt_stack", f"{NAME}:alignment:fine:aretomo"],
            parameters={
                "tilt_series_id": NAME,
                "purpose": "final_alignment",
                "raw_pixel_spacing_angstrom": RAW_PIXEL,
            },
        )
    )
    registry.add(
        Artifact(
            id=f"{NAME}:tomogram:fine:bin4-aretomo",
            variant="bin4-aretomo",
            kind=ArtifactKind.TOMOGRAM,
            path=project / "tomogram.zarr",
            binning=TOMOGRAM_BINNING,
            shape=(10, ny // TOMOGRAM_BINNING, nx // TOMOGRAM_BINNING),
            parent_ids=[
                f"{NAME}:aligned_tilt_stack:final:bin4-aretomo",
                f"{NAME}:alignment:fine:aretomo",
            ],
            parameters={
                "tilt_series_id": NAME,
                "tomogram_branch": "full",
                "included_z_values": list(range(1, N_VIEWS)),
                "x_axis_tilt_deg": 0.8,
                "z_shift_px": 0.0,
                "thickness": 10,
            },
        )
    )
    registry.write(project / "artifacts.json")
    return project


def _manifest(project: Path) -> TiltSeriesManifest:
    return TiltSeriesManifest.model_validate_json(
        (project / "manifests" / f"{NAME}.json").read_text()
    )


def _start(project: Path) -> TiltAlignment:
    return TiltAlignment.model_validate_json((project / "fine.json").read_text())


FAKE_MISS_ALIGNMENT = """#!{python}
# Stands in for `miss-alignment infer`: moves each view's offset by a known
# amount per iteration and keeps each iteration's XMLs in iterN/, as infer does.
import json, re, sys
from pathlib import Path

args = sys.argv[1:]
assert args[0] == "infer", args
config = Path(args[args.index("--config-file") + 1])
folder = Path(args[args.index("--data-directory") + 1])
steps = json.loads(config.read_text())["general"]["iteration_settings"]
for xml in sorted(folder.glob("*.xml")):
    text = xml.read_text()
    def moved(tag, step, text):
        body = re.search(f"<{{tag}}>(.*?)</{{tag}}>", text, re.S).group(1)
        values = [float(v) + step(i) for i, v in enumerate(body.split())]
        return text.replace(body, "\\n".join(repr(v) for v in values))
    for k in range(1, len(steps) + 1):
        text = moved("AxisOffsetX", lambda i: 2.0 * (i + 1), text)
        text = moved("AxisOffsetY", lambda i: -3.0, text)
        xml.write_text(text)
        out = folder / f"iter{{k}}"
        out.mkdir(exist_ok=True)
        (out / xml.name).write_text(text)
        # As miss_alignment/alignment/statistics.py writes it.
        losses = [2.0 / k, 1.5 / k, 1.0 / k]
        (out / f"{{xml.stem}}_alignment_loss.json").write_text(json.dumps({{
            "tilt_series": xml.stem, "final_loss": losses[-1], "all_loss_values": losses,
            "n_optimization_steps": len(losses)}}))
        (out / "model_source.txt").write_text(f"/models/easymode-d4e9a07/iter{{k}}/model.ckpt\\n")
print("aligned", len(steps), "iterations")
"""


def _fake(tmp_path: Path) -> Path:
    path = tmp_path / "miss-alignment"
    path.write_text(FAKE_MISS_ALIGNMENT.format(python=sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_an_unchanged_export_reads_back_as_the_alignment_it_was_made_from(project):
    registry_path = project / "artifacts.json"
    registry = ArtifactRegistry.load(registry_path)
    tomogram = registry.get(f"{NAME}:tomogram:fine:bin4-aretomo")
    folder = project / "warp"
    exported = export_tomogram(registry_path, tomogram, folder, stack_binning=2)
    assert exported.alignment_id == f"{NAME}:alignment:fine:aretomo"
    assert stack_path(folder, NAME).is_file() and sidecar_path(folder, NAME).is_file()

    paths = alignment_paths(project, NAME, "warp")
    alignment, qc = read_back(
        registry, _manifest(project), folder, paths, label="warp", backend=WARP_XML_BACKEND
    )

    read = TiltAlignment.model_validate_json(paths.canonical.read_text())
    for new, old in zip(read.transforms, _start(project).transforms, strict=True):
        assert new.model_dump(exclude={"shift_x_px", "shift_y_px"}) == old.model_dump(
            exclude={"shift_x_px", "shift_y_px"}
        )
        assert new.shift_x_px == pytest.approx(old.shift_x_px, abs=1e-5)
        assert new.shift_y_px == pytest.approx(old.shift_y_px, abs=1e-5)
    assert read.backend == WARP_XML_BACKEND
    assert alignment.id == f"{NAME}:alignment:fine:warp" and alignment.variant == "warp"
    # The alignment it started from, and not the tomogram, whose CTF model and
    # tomogram would then be ancestors of every tomogram made from this one.
    assert alignment.parent_ids == [f"{NAME}:alignment:fine:aretomo"]
    assert alignment.parameters["source_tomogram_id"] == tomogram.id
    assert alignment.parameters["recommended_x_axis_tilt_deg"] == 0.8
    assert alignment.parameters["recommended_unbinned_thickness_px"] == 40
    assert alignment.parameters["axis_z_shift_applied_in_alignment"] is True
    assert qc.parent_ids == [alignment.id] and qc.parameters["qc_type"] == "fine_alignment"
    document = json.loads(paths.report.read_text())
    assert document["views_refined"] == N_VIEWS - 1
    assert document["views_kept_z_values"] == [0]
    assert document["view_move_max_nm"] == pytest.approx(0.0, abs=1e-5)
    assert paths.final_transform.read_text().count("\n") == N_VIEWS


def test_miss_alignment_runs_infer_and_reads_the_last_iteration_back(project, tmp_path):
    registry_path = project / "artifacts.json"
    registry = ArtifactRegistry.load(registry_path)
    tomogram = registry.get(f"{NAME}:tomogram:fine:bin4-aretomo")

    alignment, qc = miss_align(
        registry,
        registry_path,
        _manifest(project),
        tomogram,
        project,
        label="missalign",
        executable=_fake(tmp_path),
        iterations=3,
        stack_binning=2,
    )

    paths = alignment_paths(project, NAME, "missalign")
    config = json.loads(paths.config.read_text())["general"]
    assert config["apply_ctf"] is False
    assert config["iteration_settings"] == list(GLOBAL_SCHEDULE[:3])
    assert "aligned 3 iterations" in paths.log.read_text()
    # Each exported view i moved by (6 (i + 1), -9) A after three iterations: the
    # shift changes by -A d / p (d in pixels of the bin-2 stack), times 2 in raw pixels.
    stack_pixel = 2 * RAW_PIXEL
    start = {t.z_value: t for t in _start(project).transforms}
    read = TiltAlignment.model_validate_json(alignment.path.read_text())
    for t in read.transforms:
        old = start[t.z_value]
        if t.z_value == 0:  # not in the tomogram, so not exported: kept
            assert (t.shift_x_px, t.shift_y_px) == (old.shift_x_px, old.shift_y_px)
            continue
        offset = np.array([6.0 * t.z_value, -9.0]) / stack_pixel
        matrix = np.array([[old.a11, old.a12], [old.a21, old.a22]])
        expected = np.array([old.shift_x_px, old.shift_y_px]) - 2 * matrix @ offset
        assert (t.shift_x_px, t.shift_y_px) == pytest.approx(tuple(expected), abs=1e-4)
    assert alignment.parameters["backend"] == MISS_ALIGNMENT_BACKEND
    assert alignment.parameters["miss_alignment_iterations"] == 3
    assert alignment.parameters["miss_alignment_model"].endswith("iter3/model.ckpt")
    assert alignment.software_versions == {"miss-alignment": "unknown"}
    document = json.loads(qc.path.read_text())
    assert sorted(document["miss_alignment_losses"]) == ["iter1", "iter2", "iter3"]
    assert document["status"] == "pass"
    # Every view moved by -9 A in y and by different amounts in x: some of it common.
    assert document["view_move_max_nm"] > 0.1


def test_the_report_reads_what_the_backend_records(project, tmp_path):
    """The report's page for a refined alignment reads the QC miss_align writes, not
    a copy of its shape: the moves of each view by z value, the common move, and
    each iteration's score with the mode it ran in."""

    from tomobear.reports.collect import lineage_qc, load_alignment

    registry_path = project / "artifacts.json"
    registry = ArtifactRegistry.load(registry_path)
    tomogram = registry.get(f"{NAME}:tomogram:fine:bin4-aretomo")
    alignment, qc = miss_align(
        registry,
        registry_path,
        _manifest(project),
        tomogram,
        project,
        label="missalign",
        executable=_fake(tmp_path),
        iterations=3,
        stack_binning=2,
    )
    registry.add(alignment)
    registry.add(qc)
    refined_tomogram = tomogram.model_copy(
        update={
            "id": f"{NAME}:tomogram:fine:bin4-missalign",
            "variant": "bin4-missalign",
            "parent_ids": [alignment.id],
        }
    )
    registry.add(refined_tomogram)

    info = load_alignment(registry, refined_tomogram, lineage_qc(registry, [refined_tomogram]))

    assert info is not None and info.method == "miss-alignment"
    refinement = info.refinement
    assert refinement is not None
    assert refinement.source_method == "AreTomo2" and refinement.source_status is None
    document = json.loads(qc.path.read_text())
    rows = {row["z_value"]: row for row in document["per_view"]}
    for view, z in enumerate(info.z_value.tolist()):
        if z not in rows:  # z 0 is not in the tomogram, so it was not refined
            assert np.isnan(refinement.move_x_nm[view])
            continue
        assert refinement.move_x_nm[view] == pytest.approx(rows[z]["move_x_nm"])
        assert refinement.move_y_nm[view] == pytest.approx(rows[z]["move_y_nm"])
        assert refinement.move_after_common_nm[view] == pytest.approx(
            rows[z]["move_after_common_nm"]
        )
    assert refinement.common_move_nm == pytest.approx(tuple(document["common_move_nm"]))
    assert [(one.iteration, one.mode, one.downsample) for one in refinement.scores] == [
        (k, step["alignment"], step["downsample"])
        for k, step in enumerate(GLOBAL_SCHEDULE[:3], start=1)
    ]
    for k, one in enumerate(refinement.scores, start=1):
        assert one.values.tolist() == pytest.approx([2.0 / k, 1.5 / k, 1.0 / k])


def test_miss_alignment_refuses_a_registered_label_before_it_runs(project, tmp_path):
    registry_path = project / "artifacts.json"
    registry = ArtifactRegistry.load(registry_path)
    tomogram = registry.get(f"{NAME}:tomogram:fine:bin4-aretomo")
    args = (registry, registry_path, _manifest(project), tomogram, project)
    registry.extend(miss_align(*args, label="missalign", executable=_fake(tmp_path)))

    ran = []

    def runner(command, *, cwd, env, stdin=None):
        ran.append(command)
        raise AssertionError("must not run")

    with pytest.raises(FileExistsError, match="already registered"):
        miss_align(*args, label="missalign", executable=_fake(tmp_path), runner=runner)
    assert ran == []


def test_a_failed_runs_folder_is_cleared_without_overwrite(project, tmp_path):
    # A run that failed registered nothing and left its Warp folder; the lane says
    # to resume from the step, with no --overwrite.
    registry_path = project / "artifacts.json"
    registry = ArtifactRegistry.load(registry_path)
    tomogram = registry.get(f"{NAME}:tomogram:fine:bin4-aretomo")
    left = alignment_paths(project, NAME, "missalign").warp_folder
    left.mkdir(parents=True)
    (left / "stale.xml").write_text("<TiltSeries/>")

    alignment, _ = miss_align(
        registry,
        registry_path,
        _manifest(project),
        tomogram,
        project,
        label="missalign",
        executable=_fake(tmp_path),
        iterations=1,
        stack_binning=2,
    )

    assert not (left / "stale.xml").exists()
    assert alignment.parameters["miss_alignment_iterations"] == 1


def test_the_backend_runs_from_the_relative_paths_a_lane_gives_it(project, tmp_path, monkeypatch):
    # A lane runs each step from the clone's root with paths relative to it, and
    # miss-alignment runs in the alignment's folder (max, job 4252459: it could not
    # find its config, given as outputs/ryr1-tutorial/alignments/...).
    _fake(tmp_path)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        app,
        [
            "fine-align-tilt-series",
            "--manifest",
            f"project/manifests/{NAME}.json",
            "--registry",
            "project/artifacts.json",
            "--out",
            "project",
            "--backend",
            "miss-alignment",
            "--variant",
            "m",
            "--miss-alignment-executable",
            "./miss-alignment",
            "--miss-alignment-from",
            "bin4-aretomo",
            "--miss-alignment-iterations",
            "1",
            "--miss-alignment-stack-binning",
            "2",
        ],
    )

    assert result.exit_code == 0, result.output
    alignment = ArtifactRegistry.load(Path("project/artifacts.json")).get(
        f"{NAME}:alignment:fine:m"
    )
    assert alignment.parameters["miss_alignment_executable"] == str(tmp_path / "miss-alignment")


@pytest.mark.parametrize("iterations", [0, 5, 8])
def test_only_the_global_iterations_of_the_schedule_can_run(iterations):
    with pytest.raises(ValueError, match="local 3 x 3 mode"):
        inference_config(iterations)


def _cli(project: Path, *args: str):
    return CliRunner().invoke(
        app,
        [
            args[0],
            "--manifest",
            str(project / "manifests" / f"{NAME}.json"),
            "--registry",
            str(project / "artifacts.json"),
            "--out",
            str(project),
            *args[1:],
        ],
    )


def test_export_and_import_through_the_cli(project):
    result = _cli(project, "export-warp", "--variant", "bin4-aretomo", "--stack-binning", "2")
    assert result.exit_code == 0, result.output
    folder = project / "warp" / f"{NAME}_bin4-aretomo"
    assert xml_path(folder, NAME).is_file()
    again = _cli(project, "export-warp", "--variant", "bin4-aretomo")
    assert again.exit_code != 0 and "--overwrite" in again.output

    imported = _cli(project, "import-warp-alignment", "--folder", str(folder), "--variant", "m")
    assert imported.exit_code == 0, imported.output
    registry = ArtifactRegistry.load(project / "artifacts.json")
    assert registry.get(f"{NAME}:alignment:fine:m").parameters["backend"] == WARP_XML_BACKEND
    twice = _cli(project, "import-warp-alignment", "--folder", str(folder), "--variant", "m")
    assert twice.exit_code != 0 and "already registered" in twice.output


def test_the_miss_alignment_backend_needs_a_label_and_its_own_options(project, tmp_path):
    no_label = _cli(
        project,
        "fine-align-tilt-series",
        "--backend",
        "miss-alignment",
        "--miss-alignment-executable",
        str(_fake(tmp_path)),
        "--miss-alignment-from",
        "bin4-aretomo",
    )
    assert no_label.exit_code != 0 and "needs --variant" in no_label.output
    aretomo_key = _cli(
        project,
        "fine-align-tilt-series",
        "--backend",
        "miss-alignment",
        "--variant",
        "m",
        "--aretomo-gpu",
        "0",
    )
    assert aretomo_key.exit_code != 0 and "only apply to --backend aretomo" in aretomo_key.output
    stray = _cli(project, "fine-align-tilt-series", "--miss-alignment-iterations", "2")
    assert stray.exit_code != 0 and "only apply to --backend miss-alignment" in stray.output

    ran = _cli(
        project,
        "fine-align-tilt-series",
        "--backend",
        "miss-alignment",
        "--variant",
        "m",
        "--miss-alignment-executable",
        str(_fake(tmp_path)),
        "--miss-alignment-from",
        "bin4-aretomo",
        "--miss-alignment-iterations",
        "2",
        "--miss-alignment-stack-binning",
        "2",
    )
    assert ran.exit_code == 0, ran.output
    registry = ArtifactRegistry.load(project / "artifacts.json")
    alignment = registry.get(f"{NAME}:alignment:fine:m")
    assert alignment.parameters["source_tomogram_id"] == f"{NAME}:tomogram:fine:bin4-aretomo"
    assert alignment.parameters["miss_alignment_iterations"] == 2
    assert registry.get(f"{NAME}:qc:alignment:fine:m").parameters["status"] == "pass"
