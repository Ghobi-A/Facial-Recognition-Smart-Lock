"""The Raspberry Pi demo's door logic, with the camera, models and relay replaced."""

import importlib.util
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def run(monkeypatch):
    """Run the demo on a list of per-frame decisions; return its exit code and relay calls."""
    path = Path(__file__).parents[1] / "pi" / "door_demo.py"
    spec = importlib.util.spec_from_file_location("door_demo", path)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    seconds = itertools.count()
    relay = []

    def start(decisions, *options):
        frames = iter(decisions)
        screen = SimpleNamespace(load_threshold=lambda path: 0.5)
        camera = SimpleNamespace(read=lambda: (True, None), release=lambda: None)
        fakes = {
            "FacePipeline": lambda *args: None,
            "PresentationDetector": lambda *args: None,
            "TemplateVault": lambda *args: None,
            "Screen": lambda *args: screen,
            "Relay": lambda pin: SimpleNamespace(
                set=relay.append, close=lambda: relay.append(False)
            ),
            "cv2": SimpleNamespace(VideoCapture=lambda index: camera),
            "time": SimpleNamespace(monotonic=lambda: next(seconds), sleep=lambda wait: None),
            "verification_decision": lambda *args: next(frames, False),
        }
        for name, fake in fakes.items():
            monkeypatch.setattr(demo, name, fake)
        monkeypatch.setattr(sys, "argv", ["door_demo.py", "alice", "--policy", "p.json", *options])
        return demo.main(), relay

    return start


def test_opens_once_after_consecutive_accepted_frames(run):
    assert run([True, True, False, True, True, True]) == (0, [True, False, False])


def test_a_rejected_frame_starts_the_count_again(run):
    assert run([True, True, False] * 10) == (1, [False])


@pytest.mark.parametrize("frames", ["0", "-1"])
def test_refuses_to_open_without_any_accepted_frame(run, frames, capsys):
    with pytest.raises(SystemExit) as error:
        run([False], "--frames", frames)
    assert error.value.code == 2
    assert "--frames must be at least 1" in capsys.readouterr().err
