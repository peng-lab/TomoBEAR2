"""The per-step time and disk table, over rows of both kinds run_series.py has written."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _row(series: str, step: str, **size: int) -> dict:
    return {"series": series, "step": step, "seconds": 60.0, "exit_code": 0,
            "lane": "l", "variant": "v", "label": None,
            "finished_at": "2026-12-29T12:00:00+00:00", **size}


def _show(project: Path) -> str:
    ran = subprocess.run([sys.executable, str(ROOT / "scripts" / "show_timings.py"),
                          "--project", str(project)], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr
    return ran.stdout


def test_a_row_counts_what_the_registry_gained_and_an_older_one_its_walk(tmp_path):
    rows = [_row("A", "pick-particles", disk_delta_bytes=2_000_000_000),
            _row("A", "extract-particles", registered_delta_bytes=1_000_000_000)]
    (tmp_path / "step_timings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    shown = _show(tmp_path)
    [series] = [line for line in shown.splitlines() if line.startswith("A ")]
    assert series.split()[3] == "+3.00", shown
    assert "1 of 2 rows are older" in shown


def test_no_note_of_the_walk_when_every_row_read_the_registry(tmp_path):
    rows = [_row("A", "pick-particles", registered_delta_bytes=0)]
    (tmp_path / "step_timings.jsonl").write_text(json.dumps(rows[0]) + "\n")
    assert "are older" not in _show(tmp_path)
