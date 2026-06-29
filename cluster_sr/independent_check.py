#!/usr/bin/env python3
"""Independent sanity check for the SR paired readout.

This file is a second opinion on the analysis. It re-derives the load-bearing steps of the
paired discrimination statistic without importing ``discrimination.py`` or ``dataset.py``,
so a conceptual mistake in the production decoder cannot quietly validate itself through
``validation.py`` (which imports that decoder on purpose for regression coverage).

It re-implements four things from scratch.

  - PN spike times become a per-glomerulus firing-rate vector.
  - Each run's odorA and odorB windows are differenced, which cancels the shared per-run
    excitability state.
  - The presentation-order effect is removed using the counterbalanced run types.
  - The paired AUC is scored against a sign-flip null.

Treat this as a small external cross-check rather than a replacement for the main pipeline.
Run it locally with ``python3 independent_check.py``. The self-test is hand-checkable and
needs neither GeNN, PyTables, nor any cluster output.
"""

from __future__ import annotations

import numpy as np


# These mirror constants.py on purpose rather than importing them. A wrong shared constant
# should not be able to validate itself through its own cross-check.
N_GLOM = 160
PN_PER_GLOM = 5


def rate_vector_independent(spikes, t0, t1, n_glom=N_GLOM, pn_per_glom=PN_PER_GLOM):
    """Return the per-glomerulus PN firing rate in Hz over the window from t0 up to t1.

    The production reader uses ``np.bincount(...).reshape(...)``. This version counts spikes
    with an explicit loop instead, so the two arrive at the same rates by different routes.
    """
    if t1 <= t0:
        raise ValueError(f"window must satisfy t1 > t0, got [{t0}, {t1})")
    spikes = np.asarray(spikes, float)
    if spikes.size == 0:
        spikes = np.zeros((0, 2), float)
    if spikes.ndim != 2 or spikes.shape[1] != 2:
        raise ValueError(f"spikes must have shape (n, 2), got {spikes.shape}")
    if not np.isfinite(spikes).all():
        raise ValueError("spikes contain NaN or Inf")

    n_pn = int(n_glom) * int(pn_per_glom)
    counts = np.zeros(n_pn, float)
    in_window = (spikes[:, 0] >= t0) & (spikes[:, 0] < t1)
    ids = spikes[:, 1]
    if not np.allclose(ids, np.round(ids)):
        raise ValueError("PN spike ids must be integer-valued")
    bad = (ids < 0) | (ids >= n_pn)
    if bad.any():
        examples = ids[bad][:5].astype(int).tolist()
        raise ValueError(f"PN spike ids outside [0, {n_pn}): {examples}")
    for neuron_id in ids[in_window].astype(int):
        counts[neuron_id] += 1.0

    per_glom = counts.reshape(int(n_glom), int(pn_per_glom)).sum(axis=1)
    window_seconds = (t1 - t0) / 1000.0
    return per_glom / (int(pn_per_glom) * window_seconds)


def paired_differences_independent(xa, xb, pos_a):
    """Return one order-corrected odorA-minus-odorB vector per run.

    A-first runs give ``A - B = odor + order`` and A-second runs give ``A - B = odor - order``,
    so the order term is half the gap between the two run-type means. Subtracting it leaves a
    clean ``odor + independent noise`` vector for every run.
    """
    xa = np.asarray(xa, float)
    xb = np.asarray(xb, float)
    pos = np.asarray(list(pos_a))
    if xa.shape != xb.shape:
        raise ValueError(f"xa and xb must share a shape, got {xa.shape} and {xb.shape}")
    if xa.ndim != 2 or len(pos) != len(xa):
        raise ValueError("xa and xb must be trial matrices whose length matches pos_a")
    if not (np.isfinite(xa).all() and np.isfinite(xb).all()):
        raise ValueError("xa and xb must contain only finite values")
    unknown_positions = sorted(set(pos.tolist()) - {"first", "second"})
    if unknown_positions:
        raise ValueError(f"pos_a contains unknown position labels: {unknown_positions}")

    diff = xa - xb
    first = diff[pos == "first"]
    second = diff[pos == "second"]
    if len(first) < 2 or len(second) < 2:
        raise ValueError("need at least two A-first runs and two A-second runs")

    order = (first.mean(axis=0) - second.mean(axis=0)) / 2.0
    return np.vstack([first - order, second + order])


def _fold_ids(n, k, rng):
    """Return random fold labels that always leave more than one fold populated.

    This stays separate from ``discrimination._fold_ids`` so the two cannot share a bug.
    """
    k = min(int(k), int(n))
    if k < 2:
        raise ValueError("cross-validation needs at least two folds")
    for _ in range(100):
        labels = rng.integers(0, k, n)
        if np.unique(labels).size > 1:
            return labels
    labels = np.arange(n) % k
    rng.shuffle(labels)
    return labels


def _auc_tieaware(a, b):
    """Return P(a > b) plus half of P(a == b), kept independent of ``discrimination.auc``."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    greater = (a[:, None] > b[None, :]).sum()
    equal = (a[:, None] == b[None, :]).sum()
    return float((greater + 0.5 * equal) / (len(a) * len(b)))


def cv_projection_scores_independent(o, k=5, seed=0):
    """Project each held-out paired-difference vector onto its training-set mean direction."""
    o = np.asarray(o, float)
    if o.ndim != 2 or len(o) < 2:
        raise ValueError("o must be a 2D matrix holding at least two runs")
    rng = np.random.default_rng(seed)
    folds = _fold_ids(len(o), k, rng)
    scores = np.zeros(len(o), float)
    for fold in np.unique(folds):
        direction = o[folds != fold].mean(axis=0)
        direction = direction / (np.linalg.norm(direction) + 1e-12)
        scores[folds == fold] = o[folds == fold] @ direction
    return scores


def paired_auc_signflip_independent(o, n_perm=2000, seed=0, exact_limit=12):
    """Return the paired AUC, its sign-flip p-value, and the mean of the null distribution.

    Small run counts enumerate every sign pattern exactly. Larger ones fall back to a random
    sample of patterns with the usual add-one correction.
    """
    o = np.asarray(o, float)
    n = len(o)
    exact = n <= exact_limit

    observed_scores = cv_projection_scores_independent(o, seed=seed)
    observed = _auc_tieaware(observed_scores, -observed_scores)

    if exact:
        signs = 2.0 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) - 1.0
    else:
        rng = np.random.default_rng(seed + 1)
        signs = np.where(rng.random((int(n_perm), n)) < 0.5, -1.0, 1.0)

    null = np.empty(len(signs), float)
    for i, sign in enumerate(signs):
        flipped_scores = cv_projection_scores_independent(o * sign[:, None], seed=seed)
        null[i] = _auc_tieaware(flipped_scores, -flipped_scores)

    if exact:
        p_value = float(np.mean(null >= observed))
    else:
        p_value = float((np.sum(null >= observed) + 1) / (len(null) + 1))
    return observed, p_value, float(null.mean())


def paired_auc_from_trials_independent(xa, xb, pos_a, **kwargs):
    """Run the full independent path from trial matrices to a paired AUC and p-value."""
    o = paired_differences_independent(xa, xb, pos_a)
    return paired_auc_signflip_independent(o, **kwargs)


# ---------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------
def _counterbalanced_condition(n_runs, n_features, signal, rng, order=1.8, glom=0):
    """Build one counterbalanced condition with a shared per-run state and a known signal.

    Every run shares an additive fluctuation across both odor windows, which mimics the
    simulator's within-run excitability state. The first window is scaled by ``order`` to
    plant a large presentation-order effect. When ``signal`` is non-zero, odorA gets a steady
    bump in one glomerulus, which is the only true odor difference the check should recover.
    """
    a_first, b_second, b_first, a_second = [], [], [], []

    for _ in range(n_runs):
        fluctuation = rng.standard_normal(n_features)
        a = np.maximum(order + fluctuation, 0.0)
        b = np.maximum(1.0 + fluctuation, 0.0)
        a[glom] += signal
        a_first.append(a)
        b_second.append(b)

    for _ in range(n_runs):
        fluctuation = rng.standard_normal(n_features)
        b = np.maximum(order + fluctuation, 0.0)
        a = np.maximum(1.0 + fluctuation, 0.0)
        a[glom] += signal
        b_first.append(b)
        a_second.append(a)

    xa = np.vstack([a_first, a_second])
    xb = np.vstack([b_second, b_first])
    pos_a = ["first"] * n_runs + ["second"] * n_runs
    return xa, xb, pos_a


def selftest():
    """Run a few hand-checkable fixtures and report whether the independent math holds up."""
    checks = []

    print("Independent SR cross-check")
    print("=" * 60)
    print(f"{'Check':<24} {'Observation':<50} Result")
    print("-" * 60)

    def record(name, observation, ok):
        checks.append(bool(ok))
        status = "passed" if ok else "needs attention"
        print(f"{name:<24} {observation:<50} {status}")

    # 1. One-dimensional algebra. The order term should cancel and leave the odor term.
    odor, order = 0.4, 1.0
    xa = np.array([[odor + order]] * 4 + [[0.0]] * 4)
    xb = np.array([[0.0]] * 4 + [[order - odor]] * 4)
    pos = ["first"] * 4 + ["second"] * 4
    recovered = paired_differences_independent(xa, xb, pos).mean()
    algebra_ok = abs(recovered - odor) < 1e-12
    record("Order isolation", f"recovered {recovered:+.3f}, expected {odor:+.3f}", algebra_ok)

    # 2. Reader cross-check. The rate is the mean per-PN firing rate inside a glomerulus, so
    # two in-window spikes in glom 0 over two seconds across five PNs read as 2 / (5 * 2) Hz.
    # The fixture also checks the [t0, t1) boundary and the glomerulus assignment by id.
    spikes = np.array([
        [1000.0, 0],   # neuron 0 is in glom 0, sits exactly on t0, so it counts
        [2500.0, 1],   # neuron 1 is in glom 0, inside the window
        [3000.0, 0],   # exactly on t1, so it is excluded
        [900.0, 0],    # before t0, so it is excluded
        [1500.0, 5],   # neuron 5 is the first PN of glom 1
    ])
    rate = rate_vector_independent(spikes, 1000.0, 3000.0)
    glom0_ok = abs(rate[0] - 2.0 / (PN_PER_GLOM * 2.0)) < 1e-12
    glom1_ok = abs(rate[1] - 1.0 / (PN_PER_GLOM * 2.0)) < 1e-12
    rest_ok = abs(rate[2:].sum()) < 1e-12
    reader_ok = glom0_ok and glom1_ok and rest_ok
    expected_rates = f"{2.0 / (PN_PER_GLOM * 2.0):.3f} and {1.0 / (PN_PER_GLOM * 2.0):.3f}"
    record("Rate reader", f"glom0 {rate[0]:.3f}, glom1 {rate[1]:.3f}, expected {expected_rates}", reader_ok)

    # 3. Reader guard. Bad PN ids should fail loudly, not disappear from the check.
    try:
        rate_vector_independent(np.array([[1500.0, N_GLOM * PN_PER_GLOM]]), 1000.0, 3000.0)
        guard_ok = False
    except ValueError:
        guard_ok = True
    record("Reader guard", "bad PN id is rejected", guard_ok)

    # 4. Exact sign-flip path. A tiny null with no odor difference should not look significant.
    rng = np.random.default_rng(7)
    xa, xb, pos = _counterbalanced_condition(4, 6, signal=0.0, rng=rng)
    _, exact_p, _ = paired_auc_from_trials_independent(xa, xb, pos, seed=7)
    exact_ok = exact_p >= 0.05
    record("Exact sign-flip", f"small null p {exact_p:.3f}, want at least 0.05", exact_ok)

    # 5. False-positive rate. Many true nulls should rarely cross the significance line.
    n_reps = 40
    false_positives = 0
    for rep in range(n_reps):
        rng = np.random.default_rng(rep)
        xa, xb, pos = _counterbalanced_condition(15, 12, signal=0.0, rng=rng)
        _, p, _ = paired_auc_from_trials_independent(xa, xb, pos, n_perm=600, seed=rep)
        false_positives += int(p < 0.05)
    fpr = false_positives / n_reps
    fpr_ok = fpr <= 0.15
    record("Null false positives", f"rate {fpr:.3f} across {n_reps} fixtures, limit 0.15", fpr_ok)

    # 6. Power. A real, steady odor difference should come out clearly significant.
    rng = np.random.default_rng(123)
    xa, xb, pos = _counterbalanced_condition(20, 12, signal=0.65, rng=rng)
    auc, p, null_mean = paired_auc_from_trials_independent(xa, xb, pos, n_perm=1000, seed=0)
    signal_ok = p < 0.05
    record("Planted signal", f"AUC {auc:.3f}, null {null_mean:.3f}, p {p:.3f}", signal_ok)

    passed = sum(checks)
    print("-" * 60)
    print(f"{passed} of {len(checks)} checks passed.")
    if all(checks):
        print("Everything in this independent check looks healthy.")
    else:
        print("One or more checks need attention before trusting this path.")
    print("=" * 60)
    return all(checks)


if __name__ == "__main__":
    raise SystemExit(0 if selftest() else 1)
