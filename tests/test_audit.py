"""Independent checks of the study's statistics (release audit).

Tests marked ``data`` use the local study cache (.edgeauth-study/) and are skipped without it.
"""

from pathlib import Path

import numpy as np
import pytest

from edgeauth.study import audit, dense
from edgeauth.study.stats import (
    Rate,
    effective_sample_size,
    pair_weights,
    person_bootstrap,
    person_draws,
    ratio_ci,
    threshold_at_far,
)

CACHE = Path(__file__).resolve().parents[1] / ".edgeauth-study"
LFW_FILES = (
    CACHE / "datasets" / "lfw" / "dataset.json",
    CACHE / "embeddings" / "lfw" / "sface-fp32.npz",
)
needs_cache = pytest.mark.skipif(
    not all(path.exists() for path in LFW_FILES),
    reason="LFW dataset and SFace embeddings not in the local study cache",
)


def explicit_resample(outcomes, a, b, counts):
    """Materialise a person resample: copy k of person p is a distinct new person.

    A genuine pair of person p appears once per copy of p; a stranger pair (p, q) appears once
    per (copy of p, copy of q) combination. Returns the plain mean over the expanded pairs.
    """
    expanded = []
    for outcome, left, right in zip(outcomes, a, b):
        copies = counts[left] if left == right else counts[left] * counts[right]
        expanded += [outcome] * int(copies)
    return np.mean(expanded) if expanded else np.nan


def test_pigeonhole_weights_equal_explicit_resampling():
    rng = np.random.default_rng(11)
    people = 12
    a = rng.integers(0, people, 80)
    b = np.where(rng.random(80) < 0.4, a, rng.integers(0, people, 80))
    outcomes = (rng.random(80) < 0.3).astype(float)
    draws = person_draws(people, rng, 50)
    weights = pair_weights(draws, a, b)
    for rep in range(50):
        total = weights[rep].sum()
        weighted = (weights[rep] @ outcomes) / total if total else np.nan
        explicit = explicit_resample(outcomes, a, b, draws[rep])
        if np.isnan(explicit):
            assert np.isnan(weighted)
        else:
            assert weighted == pytest.approx(explicit, abs=1e-12)


def test_dense_far_equals_explicit_resampling():
    rng = np.random.default_rng(4)
    vectors = rng.normal(size=(24, 3))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    person = np.repeat(np.arange(8), 3)
    block = dense.Block(vectors, person, np.arange(8), "cosine")
    threshold = 0.2
    draws = person_draws(8, rng, 30)
    rate = dense.far_with_ci([block], [dense.accepted_matrix(block, threshold)], draws)
    for rep in range(30):
        hits = attempts = 0.0
        for i in range(24):
            for j in range(24):
                if person[i] != person[j]:
                    weight = draws[rep][person[i]] * draws[rep][person[j]]
                    attempts += weight
                    hits += weight * (vectors[i] @ vectors[j] >= threshold)
        expected = hits / attempts if attempts else np.nan
        assert rate.samples[rep] == pytest.approx(expected, abs=1e-12, nan_ok=True)


def test_threshold_at_far_with_heavy_ties_never_exceeds_target():
    scores = np.r_[np.full(500, 0.5), np.linspace(0, 0.4, 9500), [-np.inf] * 10]
    for target in (0.01, 0.05, 0.1):
        achieved = audit.check_threshold_consistency(scores, target)
        assert achieved <= target
    # 500 tied scores can't be split: a 1% target must exclude all of them
    assert threshold_at_far(scores, 0.01) > 0.5


def test_ratio_interval_uses_paired_resamples():
    rng = np.random.default_rng(0)
    base = rng.normal(0.01, 0.002, 1000)
    numerator = Rate((0.02, None, None), 2 * base)
    denominator = Rate((0.01, None, None), base)
    point, low, high = ratio_ci(numerator, denominator)
    assert point == pytest.approx(2.0)
    assert low == pytest.approx(2.0) and high == pytest.approx(2.0)  # perfectly correlated


def test_effective_sample_size_recovers_binomial_n():
    outcomes = (np.random.default_rng(2).random(2000) < 0.1).astype(float)
    people = np.arange(2000)
    rate = person_bootstrap(
        outcomes, people, people, person_draws(2000, np.random.default_rng(3), 2000)
    )
    assert effective_sample_size(rate) == pytest.approx(2000, rel=0.15)


def test_frr_decomposition_adds_up():
    genuine = np.array([0.9, np.nan, 0.1, 0.8, np.nan, 0.2])
    accept = np.nan_to_num(genuine, nan=-np.inf) >= 0.5
    people = (np.arange(6), np.arange(6))
    draws = person_draws(6, np.random.default_rng(0), 100)
    parts = audit.frr_decomposition(genuine, accept, people, draws)
    total = parts["frr_failure_to_acquire"][0] + parts["frr_recognition"][0]
    assert total == pytest.approx(np.mean(~accept))
    assert parts["frr_given_acquired"][0] == pytest.approx(0.5)


def test_recalibrated_threshold_interval_is_sane():
    rng = np.random.default_rng(8)
    vectors = rng.normal(size=(200, 6))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    person = np.repeat(np.arange(50), 4)
    blocks = [
        dense.Block(vectors[:100], person[:100], np.arange(25), "cosine"),
        dense.Block(vectors[100:], person[100:] - 25, np.arange(25, 50), "cosine"),
    ]
    genuine = rng.normal(0.6, 0.2, 100)
    half = np.repeat([0, 1], 50)
    owners = np.r_[np.arange(50), np.arange(50)]
    draws = person_draws(50, rng, 100)
    fixed = person_bootstrap(genuine < 0.5, owners, owners, draws)
    result = audit.threshold_sensitivity(
        blocks, 0.05, genuine, half, (owners, owners), draws, fixed
    )
    low, high = result["frr_recalibrated_ci"][1:]
    assert 0 <= low <= high <= 1
    assert result["width_inflation"] > 0


@pytest.mark.data
@needs_cache
def test_dense_far_matches_brute_force_on_real_embeddings():
    from edgeauth.study import datasets, embedders
    from edgeauth.study.datasets import half_of

    data = datasets.load(CACHE / "datasets" / "lfw")
    index, vectors, _ = embedders.load(CACHE / "embeddings" / "lfw" / "sface-fp32.npz")
    images = {}
    for row in data.rows:
        if half_of(row.fold) == 0:
            images[row.image_a], images[row.image_b] = row.person_a, row.person_b
    names = sorted(images)[:300]
    people = sorted({images[n] for n in names})
    local = {p: i for i, p in enumerate(people)}
    person = np.array([local[images[n]] for n in names])
    block = dense.Block(
        vectors[[index[n] for n in names]], person, np.arange(len(people)), "cosine"
    )
    threshold = 0.3
    v = vectors[[index[n] for n in names]]
    hits = attempts = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if person[i] != person[j]:
                attempts += 1
                hits += float(v[i] @ v[j]) >= threshold
    rate = dense.far_with_ci(
        [block],
        [dense.accepted_matrix(block, threshold)],
        person_draws(len(people), np.random.default_rng(0), 50),
    )
    assert len(block.impostor_scores()) == attempts
    assert rate[0] == pytest.approx(hits / attempts)


@pytest.mark.data
@needs_cache
@pytest.mark.parametrize("name", ["lfw", "cfp-ff", "cfp-fp", "celeba"])
def test_prepared_datasets_have_no_leakage(name):
    from edgeauth.study import datasets
    from edgeauth.study.datasets import half_of

    directory = CACHE / "datasets" / name
    if not (directory / "dataset.json").exists():
        pytest.skip(f"{name} not prepared")
    data = datasets.load(directory)  # raises on person leakage
    image_half: dict[str, int] = {}
    for row in data.rows:
        for image in (row.image_a, row.image_b):
            assert image_half.setdefault(image, half_of(row.fold)) == half_of(row.fold)
        assert row.genuine == (row.person_a == row.person_b)
