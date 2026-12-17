"""Colour in the lane scripts' output: only for a person at a terminal, never in a
pipe, a log or what the assistant reads."""

import io
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import show_failure  # noqa: E402
import show_folder  # noqa: E402
import show_imports  # noqa: E402
import show_project  # noqa: E402
import submit_lanes  # noqa: E402
import terminal_colors  # noqa: E402
from test_show_failure import _config as failure_config  # noqa: E402
from test_show_failure import _project as failure_project  # noqa: E402
from test_show_project import _config, _project  # noqa: E402

ESCAPE = re.compile(r"\033\[[0-9;]*m")


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture
def person(monkeypatch):
    """A person's shell: no assistant, no NO_COLOR, a terminal that shows colour."""
    for name in (*terminal_colors.ASSISTANT_MARKERS, "NO_COLOR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")


def test_the_assistant_is_known_as_submit_lanes_knows_it():
    assert terminal_colors.ASSISTANT_MARKERS == submit_lanes.ASSISTANT_MARKERS


def test_colour_only_on_a_terminal(person):
    assert terminal_colors.wanted(Terminal())
    assert terminal_colors.red("refused: x", Terminal()) == "\033[31mrefused: x\033[0m"
    # A pipe, a file, a test's capture.
    assert not terminal_colors.wanted(io.StringIO())
    assert terminal_colors.red("refused: x", io.StringIO()) == "refused: x"


@pytest.mark.parametrize("name, value", [
    ("NO_COLOR", "1"), ("TERM", "dumb"), ("CLAUDECODE", "1"), ("TOMOBEAR_ASSISTANT", "1"),
    ("CODEX_THREAD_ID", "abc"),
])
def test_no_colour_when_asked_or_for_the_assistant(person, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert not terminal_colors.wanted(Terminal())
    assert terminal_colors.green("ok", Terminal()) == "ok"


def test_the_table_is_the_same_text_with_colour_and_lines_up(tmp_path):
    _project(tmp_path)
    summary = show_project.summarize(_config(), tmp_path, series=["A", "B"], slurm=False)
    plain = show_project.render(summary)
    coloured = show_project.render(summary, color=True)
    assert [ESCAPE.sub("", line) for line in coloured] == plain
    row_b = next(line for line in coloured if ESCAPE.sub("", line).startswith("B "))
    assert "\033[31mX139\033[0m" in row_b
    assert "\033[31mF\033[0m" in row_b
    assert "\033[32mok\033[0m" in "\n".join(coloured)


def test_a_padded_cell_lines_up_with_colour_as_without():
    assert terminal_colors.padded("F", 4, terminal_colors.RED, on=False) == "F   "
    assert terminal_colors.padded("F", 4, terminal_colors.RED) == "\033[31mF\033[0m   "
    assert terminal_colors.padded("2", 4, terminal_colors.RED, right=True) == "   \033[31m2\033[0m"


@pytest.mark.parametrize("state, colour", [
    ("COMPLETED", terminal_colors.GREEN), ("TIMEOUT", terminal_colors.RED),
    ("CANCELLED by 1234", terminal_colors.RED), ("OUT_OF_MEMORY", terminal_colors.RED),
    ("RUNNING", None), ("PENDING", None),
])
def test_slurm_states(state, colour):
    assert terminal_colors.slurm_colour(state) == colour


def test_the_failures_read_the_same_with_colour_and_a_crash_is_red(tmp_path):
    failure_project(tmp_path)
    result = show_failure.failures(failure_config(), tmp_path, slurm=False)
    plain = show_failure.render(result)
    coloured = show_failure.render(result, color=True)
    assert [ESCAPE.sub("", line) for line in coloured] == plain
    [crash] = [line for line in coloured if "B  generate-fiducial-seed  crashed" in line]
    assert crash.startswith("\033[31mB  generate-fiducial-seed  crashed, exit 139")
    assert crash.endswith("\033[0m")


def test_an_import_refusal_is_red_and_a_question_yellow():
    asked = show_imports.Answer("pixel_size_angstrom", question="the pixel size, in A")
    given = show_imports.Answer("input", "tomograms", "the files")
    refused = show_imports.Reading("tomograms", "x", answers=[asked, given],
                                   refusals=["no .mrc or .rec volume here"])
    plain, coloured = show_imports.render(refused), show_imports.render(refused, color=True)
    assert ESCAPE.sub("", coloured) == plain
    assert "\033[31m  - no .mrc or .rec volume here\033[0m" in coloured
    assert "\033[33m  pixel_size_angstrom" in coloured
    accepted = show_imports.Reading("tomograms", "x", answers=[given])
    assert "\033[32mLane input: tomograms." in show_imports.render(accepted, color=True)


def test_a_series_verdict_is_coloured_in_its_own_column():
    row = {"series": "TS_01", "read_as": "frames", "tilts": 41, "angle_min": -60.0,
           "angle_max": 60.0, "steps": ["3"], "frames": [10], "pixel": 1.5,
           "verdict": "refused"}
    plain, coloured = show_folder.row_text(row), show_folder.row_text(row, color=True)
    assert ESCAPE.sub("", coloured) == plain
    assert coloured.endswith("\033[31mrefused\033[0m")
