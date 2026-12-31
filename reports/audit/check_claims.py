"""Check every percentage and ratio quoted in the docs against the generated results.

    python reports/audit/check_claims.py            # exit 1 if any number is unsupported

Two layers:

1. **Headline claims** (HEADLINES) are bound to one JSON path each, recomputed at their stated
   precision and required to appear in the documents that quote them. This check is strict.
2. **Every other** percentage and ratio is screened against the pool of result values. This
   catches typos and stale numbers, but it is permissive because the pool is large (about 60%
   of random two-decimal percentages below 10% would pass), so it is not proof on its own.

A number passes the screen if, at the precision it is written with, it equals:
* a rate, ratio, count or timing in reports/results/*.json (rates also as percentages);
* a ratio of two such values listed in DERIVED below (each with its formula); or
* a methodological constant listed in CONSTANTS (FAR targets, confidence level, ...).

Curves and per-second series are excluded from the pool so they can't match by accident.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = [
    "README.md",
    "MODEL_CARD.md",
    "reports/findings.md",
    "reports/portfolio_summary.md",
    "RELEASE_NOTES.md",
    "reports/audit/AUDIT.md",
]
SKIP_KEYS = {"curve", "sustained", "t", "fps", "temp_c", "power_w"}
# methodological constants, not results
CONSTANTS = {1, 0.1, 0.01, 95, 10, 100, 0.5, 2, 3, 2.5, 97.5, 50, 80, 20, 30}
CLAIM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s?(%|×)")


def flatten(node, out: list[float]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key not in SKIP_KEYS and not key.endswith("_repeats"):
                flatten(value, out)
    elif isinstance(node, list):
        for value in node:
            flatten(value, out)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        out.append(float(node))


def load_pool() -> tuple[list[float], dict]:
    pool: list[float] = []
    results = {}
    for path in sorted((ROOT / "reports" / "results").glob("*.json")):
        data = json.loads(path.read_text())
        results[path.stem] = data
        flatten(data, pool)
    pool += [v * 100 for v in pool if abs(v) <= 1]
    return pool, results


def derived(results: dict) -> dict[str, float]:
    """Quantities computed from two results values; the key documents the formula."""
    lfw = results.get("lfw_verification", {}).get("models", {})
    out: dict[str, float] = {}
    if lfw:
        people = results["lfw_verification"]["people"]
        groups = lfw["sface-fp32"]["subgroups"]["far_1e-03"]
        out["LFW share White"] = groups["ethnicity"]["white"]["people"] / people
        out["LFW share male"] = groups["sex"]["male"]["people"] / people
        dlib_frr = lfw["dlib-legacy"]["operating_points"]["far_1e-04"]["frr"][0]
        sface_frr = lfw["sface-fp32"]["operating_points"]["far_1e-04"]["frr"][0]
        out["FRR@1e-4 dlib/SFace"] = dlib_frr / sface_frr
        out["FRR@1e-3 dlib/SFace"] = (
            lfw["dlib-legacy"]["operating_points"]["far_1e-03"]["frr"][0]
            / lfw["sface-fp32"]["operating_points"]["far_1e-03"]["frr"][0]
        )
        sens = [m["audit"]["threshold_sensitivity"]["width_inflation"] for m in lfw.values()]
        out.update({f"sensitivity {i}": v for i, v in enumerate(sens)})
    for name, bench in results.items():
        if not name.startswith("benchmark_"):
            continue
        label, models = name.removeprefix("benchmark_"), bench["models"]
        fp32, int8 = models["sface-fp32"], models["sface-int8"]
        out[f"{label}: INT8 size reduction"] = 1 - int8["model_bytes"] / fp32["model_bytes"]
        out[f"{label}: |INT8/FP32 latency - 1|"] = abs(
            int8["latency_ms_p50"] / fp32["latency_ms_p50"] - 1
        )
        if "dlib-legacy" in models:  # optional on a Pi, see pi/README.md
            out[f"{label}: dlib/SFace latency"] = (
                models["dlib-legacy"]["latency_ms_p50"] / fp32["latency_ms_p50"]
            )
        for model, entry in models.items():
            run = entry.get("sustained")
            if run:
                first = run["fps_first_window"]
                if all(isinstance(count, int) for count in run["fps"]):
                    # older runs stored whole counts, with one probe too many in the first second
                    first -= 1 / run["window_s"]
                out[f"{label}: {model} |sustained drift|"] = abs(run["fps_last_window"] / first - 1)
    return out


def supported(text: str, unit: str, pool: list[float], extra: list[float]) -> bool:
    value = float(text)
    decimals = len(text.split(".")[1]) if "." in text else 0
    tolerance = 0.5 * 10**-decimals + 1e-9
    candidates = list(CONSTANTS) + extra + pool
    if unit == "%":
        candidates += [v * 100 for v in extra]
    return any(abs(value - c) <= tolerance for c in candidates)


def _m(results, dataset, model):
    return results[f"{dataset}_verification"]["models"][model]


def _sub(results, dataset, model, key, value, field, policy="far_1e-03"):
    return _m(results, dataset, model)["subgroups"][policy][key][value][field]


# Headline claims, each bound to one JSON path: (text that must appear, value, scale, decimals,
# documents that must quote it). The value is recomputed and formatted at the stated precision.
HEADLINES = [
    (
        "8.7%",
        lambda r: _m(r, "lfw", "dlib-legacy")["operating_points"]["far_1e-03"]["frr"][0],
        100,
        1,
        ["README.md", "reports/findings.md", "reports/portfolio_summary.md"],
    ),
    (
        "1.5%",
        lambda r: _m(r, "lfw", "sface-fp32")["operating_points"]["far_1e-03"]["frr"][0],
        100,
        1,
        ["README.md", "reports/findings.md", "reports/portfolio_summary.md"],
    ),
    (
        "6.0%",
        lambda r: _sub(r, "lfw", "dlib-legacy", "ethnicity", "asian", "far")[0],
        100,
        1,
        ["README.md", "reports/findings.md", "reports/portfolio_summary.md"],
    ),
    (
        "2.9%",
        lambda r: _sub(r, "lfw", "dlib-legacy", "ethnicity", "black", "far")[0],
        100,
        1,
        ["reports/findings.md"],
    ),
    (
        "0.04%",
        lambda r: _sub(r, "lfw", "dlib-legacy", "ethnicity", "white", "far")[0],
        100,
        2,
        ["README.md", "reports/findings.md", "reports/portfolio_summary.md"],
    ),
    (
        "139×",
        lambda r: _sub(r, "lfw", "dlib-legacy", "ethnicity", "asian", "far_ratio_vs_white")[0],
        1,
        0,
        ["README.md", "reports/findings.md", "reports/portfolio_summary.md"],
    ),
    (
        "101–186",
        lambda r: _sub(r, "lfw", "dlib-legacy", "ethnicity", "asian", "far_ratio_vs_white")[1:],
        1,
        0,
        ["README.md", "reports/findings.md"],
    ),
    (
        "66×",
        lambda r: _sub(r, "lfw", "dlib-legacy", "ethnicity", "black", "far_ratio_vs_white")[0],
        1,
        0,
        ["README.md", "reports/findings.md"],
    ),
    (
        "3.9×",
        lambda r: _sub(r, "lfw", "sface-fp32", "ethnicity", "black", "far_ratio_vs_white")[0],
        1,
        1,
        ["README.md", "reports/findings.md"],
    ),
    (
        "2.2×",
        lambda r: _sub(r, "lfw", "sface-fp32", "sex", "female", "far_ratio_vs_male")[0],
        1,
        1,
        ["README.md", "reports/findings.md"],
    ),
    (
        "2.5×",
        lambda r: _sub(r, "lfw", "sface-fp32", "sex", "female", "frr_ratio_vs_male")[0],
        1,
        1,
        ["README.md", "reports/findings.md"],
    ),
    (
        "1.91×",
        lambda r: _sub(r, "celeba", "sface-fp32", "sex", "female", "frr_ratio_vs_male")[0],
        1,
        2,
        ["reports/findings.md"],
    ),
    (
        "1.76×",
        lambda r: _sub(r, "celeba", "sface-fp32", "sex", "female", "far_ratio_vs_male")[0],
        1,
        2,
        ["reports/findings.md"],
    ),
    (
        "29.9%",
        lambda r: _m(r, "lfw", "dlib-legacy")["operating_points"]["far_1e-04"]["frr"][0],
        100,
        1,
        ["README.md"],
    ),
    (
        "2.9%",
        lambda r: _m(r, "lfw", "sface-fp32")["operating_points"]["far_1e-04"]["frr"][0],
        100,
        1,
        ["README.md"],
    ),
    (
        "86%",
        lambda r: _m(r, "cfp-fp", "dlib-legacy")["operating_points"]["far_1e-03"]["frr"][0],
        100,
        0,
        ["README.md"],
    ),
    (
        "27%",
        lambda r: _m(r, "cfp-fp", "sface-fp32")["operating_points"]["far_1e-03"]["frr"][0],
        100,
        0,
        ["README.md"],
    ),
    ("0.80%", lambda r: _m(r, "lfw", "sface-fp32")["eer"][0], 100, 2, ["reports/findings.md"]),
    ("1.37%", lambda r: _m(r, "lfw", "dlib-legacy")["eer"][0], 100, 2, ["reports/findings.md"]),
    (
        "74%",
        lambda r: (
            1
            - r["benchmark_x86_64-dev"]["models"]["sface-int8"]["model_bytes"]
            / r["benchmark_x86_64-dev"]["models"]["sface-fp32"]["model_bytes"]
        ),
        100,
        0,
        ["README.md", "reports/findings.md"],
    ),
    (
        "5,781",
        lambda r: sum(r[f"{d}_verification"]["people"] for d in ("lfw", "cfp-ff", "celeba")),
        1,
        0,
        ["README.md", "reports/findings.md", "reports/portfolio_summary.md"],
    ),
    (
        "22,396",
        lambda r: sum(
            r[f"{d}_verification"]["pairs"] for d in ("lfw", "cfp-ff", "cfp-fp", "celeba")
        ),
        1,
        0,
        ["README.md", "reports/findings.md", "reports/portfolio_summary.md"],
    ),
]


def check_headlines(results: dict) -> list[str]:
    failures = []
    for text, value_fn, scale, decimals, docs in HEADLINES:
        value = value_fn(results)
        values = value if isinstance(value, (list, tuple)) else [value]
        rendered = "–".join(f"{v * scale:,.{decimals}f}" for v in values)
        number = re.sub(r"[%×]", "", text)
        if rendered != number:
            failures.append(f"headline {text!r}: results give {rendered}")
        for doc in docs:
            path = ROOT / doc
            if path.exists() and text not in path.read_text(encoding="utf-8"):
                failures.append(f"headline {text!r} missing from {doc}")
    return failures


def main() -> int:
    pool, results = load_pool()
    extra = list(derived(results).values())
    failures = []
    for name in DOCS:
        path = ROOT / name
        if not path.exists():
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "claim-check: skip" in line:
                continue
            for match in CLAIM.finditer(line):
                if not supported(match.group(1), match.group(2), pool, extra):
                    failures.append(f"{name}:{number}: {match.group(0)!r} in: {line.strip()[:100]}")
    failures += check_headlines(results)
    for failure in failures:
        print(failure)
    print(f"{'FAIL' if failures else 'OK'}: {len(failures)} unsupported numbers", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
