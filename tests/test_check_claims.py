"""The claim checker must accept benchmarks that skip the optional dlib baseline."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "reports" / "audit" / "check_claims.py"


@pytest.fixture(scope="module")
def check_claims():
    spec = importlib.util.spec_from_file_location("check_claims", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model(latency: float, size: int) -> dict:
    return {"latency_ms_p50": latency, "model_bytes": size}


def test_derived_covers_every_benchmark_and_tolerates_missing_dlib(check_claims):
    results = {
        # sorts first, as benchmark_pi3-pilot does, and has no dlib entry
        "benchmark_pi": {
            "models": {"sface-fp32": _model(1000.0, 40), "sface-int8": _model(980.0, 10)}
        },
        "benchmark_x86": {
            "models": {
                "dlib-legacy": _model(150.0, 30),
                "sface-fp32": _model(50.0, 40),
                "sface-int8": _model(55.0, 10),
            }
        },
    }

    derived = check_claims.derived(results)

    assert derived["x86: dlib/SFace latency"] == pytest.approx(3.0)
    assert derived["x86: |INT8/FP32 latency - 1|"] == pytest.approx(0.10)
    assert derived["pi: |INT8/FP32 latency - 1|"] == pytest.approx(0.02)
    assert derived["pi: INT8 size reduction"] == pytest.approx(0.75)
    assert "pi: dlib/SFace latency" not in derived
