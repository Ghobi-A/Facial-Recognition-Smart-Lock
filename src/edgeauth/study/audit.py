"""Release-audit diagnostics computed alongside the main analysis.

* FRR decomposition: failure to acquire (detector) vs recognition rejects (matcher);
* a common-acquired population, so models are compared on identical attempts;
* ratios between subgroups with paired bootstrap intervals;
* effective sample size and concentration of false accepts at each FAR target;
* sensitivity of FRR intervals to threshold-calibration uncertainty.
"""

import numpy as np

from . import dense
from .stats import (
    Rate,
    accepted,
    effective_sample_size,
    pair_weights,
    person_bootstrap,
    ratio_ci,
    threshold_at_far,
)

REFERENCE_GROUPS = {"sex": "male", "ethnicity": "white"}
SENSITIVITY_REPS = 200


def frr_decomposition(
    genuine_scores: np.ndarray,
    genuine_accept: np.ndarray,
    people: tuple[np.ndarray, np.ndarray],
    draws: np.ndarray,
) -> dict:
    """Split attempt-level FRR into detector failures and matcher rejections (shares of attempts)."""
    missing = ~np.isfinite(genuine_scores)
    matcher_reject = ~genuine_accept & ~missing
    acquired = ~missing
    return {
        "frr_failure_to_acquire": person_bootstrap(missing, *people, draws),
        "frr_recognition": person_bootstrap(matcher_reject, *people, draws),
        "frr_given_acquired": person_bootstrap(
            ~genuine_accept[acquired], people[0][acquired], people[1][acquired], draws
        ),
    }


def add_ratios(groups: dict) -> None:
    """Annotate demographic subgroup cells with ratios to the reference group (in place)."""
    for key, reference in REFERENCE_GROUPS.items():
        table = groups.get(key)
        if not table or reference not in table:
            continue
        ref = table[reference]
        for value, cell in table.items():
            if value == reference:
                continue
            cell[f"far_ratio_vs_{reference}"] = ratio_ci(cell.get("far"), ref.get("far"))
            cell[f"frr_ratio_vs_{reference}"] = ratio_ci(cell.get("frr"), ref.get("frr"))


def concentration(matrices, far: Rate, frr: Rate) -> dict:
    """How many people stand behind the false accepts at an operating point."""
    total = sum(m.sum() for m in matrices) / 2  # symmetric matrices count each pair twice
    people = sum(int(np.count_nonzero(np.asarray(m.sum(axis=1)).ravel())) for m in matrices)
    values = np.concatenate([np.asarray(m.tocoo().data) for m in matrices])
    top = np.sort(values)[::-1][: 2 * 10].sum() / 2 if len(values) else 0.0
    return {
        "false_accept_image_pairs": float(total),
        "people_in_false_accepts": people,
        "person_pairs_in_false_accepts": int(sum(m.nnz for m in matrices) / 2),
        "top10_person_pairs_share": float(top / total) if total else None,
        "far_effective_n": effective_sample_size(far),
        "far_effective_events": (
            effective_sample_size(far) * far[0] if effective_sample_size(far) else None
        ),
        "frr_effective_n": effective_sample_size(frr),
    }


def threshold_sensitivity(
    blocks: list[dense.Block],
    target: float,
    genuine_scores: np.ndarray,
    genuine_half: np.ndarray,
    genuine_people: tuple[np.ndarray, np.ndarray],
    draws: np.ndarray,
    fixed_frr: Rate,
) -> dict:
    """FRR interval when the fixed-FAR threshold is re-calibrated inside every resample.

    The main intervals hold each half's threshold fixed. Here each resample re-weights the
    calibration half's dense stranger pairs by c[i]*c[j], picks that resample's threshold, and
    applies it to the same resample's weighted genuine pairs in the other half.
    """
    draws = draws[:SENSITIVITY_REPS]
    halves = []
    for block in blocks:
        scores, i, j = block.impostor_pairs()
        order = np.argsort(-scores, kind="stable")
        halves.append((scores[order], block.people[i[order]], block.people[j[order]]))
    weights = pair_weights(draws, *genuine_people)
    estimates = []
    for rep, c in enumerate(draws):
        thresholds = []
        for h in (0, 1):
            scores, pi, pj = halves[1 - h]  # calibrate on the other half
            w = c[pi] * c[pj]
            cumulative = np.cumsum(w)
            limit = target * cumulative[-1]
            k = int(np.searchsorted(cumulative, limit, side="right"))
            thresholds.append(
                float(np.nextafter(scores[k], np.inf)) if k < len(scores) else -np.inf
            )
        applied = np.array(thresholds)[genuine_half]
        reject = ~accepted(genuine_scores, applied)
        total = weights[rep].sum()
        estimates.append((weights[rep] @ reject) / total if total else np.nan)
    estimates = np.array(estimates)
    finite = estimates[np.isfinite(estimates)]
    low, high = np.percentile(finite, (2.5, 97.5))
    fixed_width = fixed_frr[2] - fixed_frr[1]
    return {
        "target_far": target,
        "reps": len(draws),
        "frr_fixed_threshold": list(fixed_frr),
        "frr_recalibrated_ci": [float(fixed_frr[0]), float(low), float(high)],
        "width_inflation": float((high - low) / fixed_width) if fixed_width else None,
    }


def check_threshold_consistency(scores: np.ndarray, target: float) -> float:
    """Achieved in-sample FAR of :func:`threshold_at_far` (used by the audit tests)."""
    return float(np.mean(accepted(scores, threshold_at_far(scores, target))))
