"""The Python examples run as written on the tiny models (v1 and Glance-X)."""

import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_example(name, monkeypatch, *args):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", [name, *args])
    return runpy.run_path(str(ROOT / "examples" / name), run_name="__main__")


@pytest.mark.slow
@pytest.mark.parametrize("model", ["tiny", "tiny-x"])
def test_quickstart_runs(model, monkeypatch):
    scope = run_example("quickstart.py", monkeypatch, "--model", model)
    assert len(scope["answers"]) == len(scope["questions"]) and len(scope["image_id"]) == 64


@pytest.mark.slow
def test_cached_scan_runs_on_glance_x(monkeypatch):
    scope = run_example("cached_scan.py", monkeypatch, "--model", "tiny-x")
    assert scope["r"]["n"] == len(scope["images"]) and "encode" not in scope["r"]["latency_ms"]
