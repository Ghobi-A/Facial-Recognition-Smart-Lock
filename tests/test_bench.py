"""The edge benchmark must fail loudly, count probes correctly and run without Unix's getrusage."""

import os
from concurrent.futures.process import BrokenProcessPool

import cv2
import numpy as np
import pytest

from edgeauth.study import bench


def _broken_probe():
    raise ValueError("the model could not be loaded")


def test_worker_errors_reach_the_caller_instead_of_hanging():
    assert bench._fresh_process(os.getpid) != os.getpid()
    with pytest.raises(ValueError, match="could not be loaded"):
        bench._fresh_process(_broken_probe)
    with pytest.raises(BrokenProcessPool):  # e.g. killed for lack of memory on a small board
        bench._fresh_process(os._exit, 9)


@pytest.mark.parametrize("probe_seconds", [0.04, 0.7, 1.035, 2.5])
def test_steady_probing_has_steady_throughput(monkeypatch, probe_seconds):
    clock = [0.0]
    monkeypatch.setattr(bench.time, "perf_counter", lambda: clock[0])

    def probe(_path):
        clock[0] += probe_seconds

    result = bench.sustained(probe, ["a.jpg", "b.jpg"], duration=60)
    assert result["fps"] == pytest.approx([1 / probe_seconds] * len(result["fps"]))
    assert result["fps_drift"] == pytest.approx(0, abs=1e-9)
    assert result["t"][-1] == pytest.approx(60, abs=1 + probe_seconds)


def test_slowdown_is_reported(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(bench.time, "perf_counter", lambda: clock[0])

    def probe(_path):
        clock[0] += 0.05 if clock[0] < 30 else 0.1  # throttles to half speed half-way through

    assert bench.sustained(probe, ["a.jpg"], duration=60)["fps_drift"] == pytest.approx(-0.5)


def test_start_temperature_is_read_before_the_timed_probes(monkeypatch, tmp_path):
    events = []

    class Embedder:
        recognizers = {"sface-fp32": None}

        def __init__(self, _models_dir):
            pass

        def detect(self, _image):
            events.append("probe")

    monkeypatch.setattr(bench.embedders, "SFaceEmbedder", Embedder)
    monkeypatch.setattr(bench, "soc_temperature", lambda: events.append("temperature") or 40.0)
    path = str(tmp_path / "face.png")
    cv2.imwrite(path, np.zeros((8, 8, 3), np.uint8))
    result = bench._measure("sface-fp32", [path] * 4, "models", warmup=1, duration=0)
    assert events == ["probe", "temperature", "probe", "probe", "probe"]
    assert result["temp_c_start"] == 40.0
    assert result["probes"] == 3


def test_memory_is_recorded_as_unavailable_when_the_platform_does_not_report_it(monkeypatch):
    run = {
        "latency_ms_p50": 10.0,
        "latency_ms_p95": 12.0,
        "throughput_fps": 99.0,
        "peak_rss_mb": None,
        "probes": 5,
        "power_w_idle": None,
        "power_w_load": None,
        "temp_c_start": None,
        "sustained": None,
    }
    monkeypatch.setattr(bench, "_run_once", lambda *_: dict(run))
    monkeypatch.setattr(bench, "model_bytes", lambda *_: 1)
    entry = bench.benchmark([], None, ["sface-fp32"])["models"]["sface-fp32"]
    assert entry["peak_rss_mb"] is None
    assert entry["peak_rss_mb_repeats"] == [None, None, None]
    assert entry["latency_ms_p50"] == 10.0


def test_memory_source_matches_what_is_measured():
    measured = bench._rss_mb()
    source = bench.measurement_sources()["memory"]
    assert (measured is None) == (source == "unavailable")
    assert measured is None or measured > 1
