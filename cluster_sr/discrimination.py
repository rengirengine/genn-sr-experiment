"""Matched-filter odor discrimination and detection metrics.

Pure NumPy — no file I/O, no plotting, no domain constants — so both the analysis
driver and the validation suite can import it without pulling in PyTables/matplotlib.

The decoder is a *diagonal* (per-feature) matched filter. With ~160 glomeruli and
only tens of trials we are firmly in the p>>n regime: a full covariance inverse is
not estimable and over-fits (held-out AUC drops below chance), whereas the diagonal
form has no off-diagonal parameters, so its no-signal floor sits at chance.

Two readouts live here, and the distinction is load-bearing for this design:
  * the UNPAIRED matched filter (``discriminate``) pools all odorA trials against all
    odorB trials. It is the natural readout *only when trials are independent*.
  * the PAIRED readout (``discriminate_paired``) is the correct one for this protocol,
    where each run presents BOTH odor windows under one membrane-noise realization, so
    odorA[i] and odorB[i] share a large per-run excitability state. That shared state is
    a between-class nuisance the unpaired filter cannot see: it inflates the per-feature
    variance and, with random CV folds, anti-correlates the held-out class means, driving
    the unpaired AUC *below* chance (verified: it inverts even on orthogonal odors that
    are trivially discriminable). Differencing odorA-odorB WITHIN each run cancels the
    shared state exactly, turning discrimination into a one-sample detection on the
    per-run difference vectors. The paired AUC is then the rank area of the held-out
    difference projections against their sign-flip null -- bounded in [0,1] and immune
    both to the pairing and to firing-rate rising with the injected noise. Its NULL level
    is the empirical sign-flip floor: ~0.5, but it drifts slightly *above* 0.5 when a
    shared within-run state skews the per-run differences (the Combrisson & Jerbi 2015
    "empirical chance != 0.5" effect), so significance is read against that per-condition
    sign-flip null (``signflip_auc_p``), not a hard-coded 0.5.
"""

import numpy as np


def _trial_matrix(x, label):
    """Float ``(n_trials, n_features)`` matrix with clear errors for bad callers."""
    arr = np.asarray(x, float)
    if arr.ndim != 2:
        raise ValueError(f"{label} must be a 2D trial matrix, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{label} must have at least one trial and one feature")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN/Inf")
    return arr


def _paired_matrices(xa, xb):
    xa = _trial_matrix(xa, "xa")
    xb = _trial_matrix(xb, "xb")
    if xa.shape[1] != xb.shape[1]:
        raise ValueError(f"xa/xb feature dimensions differ: {xa.shape[1]} vs {xb.shape[1]}")
    return xa, xb


def _fold_ids(n, k, rng):
    """Random fold labels with at least one training sample in every used fold.

    The decoder is sometimes used by controls with the minimum accepted sample size
    (four trials/class). Plain independent ``rng.integers(0, k, n)`` can put every
    trial of a class into the same fold; that fold then has an empty training class
    and propagates NaNs through the matched filter. Keep the random-fold behaviour
    used for the analysis, but reject that one degenerate allocation and fall back to
    a shuffled balanced split if an extremely unlucky RNG stream repeats it.
    """
    n = int(n)
    k = min(int(k), n)
    if k < 2:
        raise ValueError("cross-validation requires at least two trials and two folds")
    for _ in range(100):
        f = rng.integers(0, k, n)
        if np.unique(f).size > 1:
            return f
    f = np.arange(n) % k
    rng.shuffle(f)
    return f


def matched_filter(xa, xb, shrink=0.2):
    """Weights w_i = (mu_Ai - mu_Bi) / var_i and the matching bias.

    The per-feature variance is shrunk toward its mean so that silent glomeruli
    neither blow up (tiny variance) nor dominate the projection.
    """
    xa, xb = _paired_matrices(xa, xb)
    mu_a, mu_b = xa.mean(0), xb.mean(0)
    v = 0.5 * (xa.var(0) + xb.var(0))                  # pooled per-feature variance
    vbar = v.mean()
    v = (1 - shrink) * v + shrink * vbar + 1e-9 * (vbar + 1e-12)
    w = (mu_a - mu_b) / v
    return w, -0.5 * w @ (mu_a + mu_b)


def _remove_order(xa, xb, pos_a, pos_b):
    """Subtract the presentation-order main effect, keeping the grand mean.

    The first odor window fires far more than the second. The design is globally
    counterbalanced, but random CV folds break that balance, and the large order
    nuisance then anti-correlates between train and test, pushing AUC below chance.
    Each order group is odor-balanced, so centering it preserves the odor contrast.
    """
    allx = np.r_[xa, xb]
    pos = np.asarray(list(pos_a) + list(pos_b))
    grand = allx.mean(0)
    for p in np.unique(pos):
        allx[pos == p] -= allx[pos == p].mean(0) - grand
    return allx[:len(xa)], allx[len(xa):]


def cross_val(xa, xb, k=5, reps=5, rng=None):
    """Repeated random k-subsample cross-validated decision scores for both classes.

    Each repeat assigns every trial a random fold label and scores it from a model
    trained on the rest; averaging the held-out scores over the repeats removes the
    single-split fold-seed variance (Varma & Simon 2006) without optimism, since every
    score still comes from a model that never saw that trial. (sklearn's RepeatedKFold
    was tried here and dropped: balanced 5-fold partitions were measurably *less* stable
    on these small samples — it failed the CV-stability control in validation.py.)
    """
    xa, xb = _paired_matrices(xa, xb)
    rng = rng or np.random.default_rng(0)
    k = min(int(k), len(xa), len(xb))
    if k < 2:
        raise ValueError("cross-validation requires at least two trials per class")
    da, db = np.zeros(len(xa)), np.zeros(len(xb))
    for _ in range(reps):
        fa, fb = _fold_ids(len(xa), k, rng), _fold_ids(len(xb), k, rng)
        for f in range(k):
            w, bias = matched_filter(xa[fa != f], xb[fb != f])
            da[fa == f] += xa[fa == f] @ w + bias
            db[fb == f] += xb[fb == f] @ w + bias
    return da / reps, db / reps


def d_prime(a, b):
    """Standardised separation of the two score clouds."""
    spread = np.sqrt(0.5 * (a.var() + b.var()))
    return (a.mean() - b.mean()) / max(spread, 1e-9)


def error_rate(a, b):
    """Balanced error at the score median.

    A fixed 0 threshold is unreliable here: after order removal the per-fold bias
    does not perfectly centre the held-out scores, so a hard 0 can fall outside both
    clouds and peg P_e at 0.5 even when the classes rank-separate. The median centres
    the cut so P_e tracks AUC / d'. Scores exactly on the threshold are counted as
    half-errors; otherwise quantized / tied spike-count scores can make an all-tie
    condition look spuriously perfect.
    """
    thr = np.median(np.concatenate([a, b]))
    err_a = np.mean((a < thr) + 0.5 * (a == thr))
    err_b = np.mean((b > thr) + 0.5 * (b == thr))
    return 0.5 * (err_a + err_b)


def auc(a, b):
    """ROC area = P(score for an odorA trial > score for an odorB trial).

    This is the Mann-Whitney probability form (== sklearn.metrics.roc_auc_score for
    binary labels), implemented directly because it is called inside bootstrap and
    permutation loops thousands of times. Ties count as 1/2. That matters for sparse
    spike-count data: at low rates many held-out scores are identical, and an argsort
    rank implementation assigns arbitrary within-tie order that can bias chance away
    from 0.5.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    bs = np.sort(b)
    n_less = np.searchsorted(bs, a, side="left")
    n_less_equal = np.searchsorted(bs, a, side="right")
    return float((n_less + 0.5 * (n_less_equal - n_less)).sum() / (len(a) * len(b)))


def discriminate(xa, xb, pos_a=None, pos_b=None, ci=True):
    """Discriminate odorA trials from odorB trials.

    Returns (d', P_e, AUC, AUC_lo, AUC_hi, n_trials), or None if there is too little
    data. When `pos_a`/`pos_b` (each trial's 'first'/'second' window position) are
    given, the order main effect is removed first. `ci=False` skips the bootstrap CI
    for the permutation/control loops that call this thousands of times.
    """
    try:
        xa, xb = _paired_matrices(xa, xb)
    except ValueError:
        return None
    if len(xa) < 4 or len(xb) < 4:
        return None
    # No within-trial variability and no odor contrast at all (silent or exactly
    # identical deterministic network at the sub-threshold left end): report chance.
    # If the responses are deterministic but A and B have different means, keep going:
    # that is real baseline discriminability, and the regularized diagonal filter can
    # classify it perfectly.
    if (xa.var(0).sum() + xb.var(0).sum() < 1e-12
            and np.square(xa.mean(0) - xb.mean(0)).sum() < 1e-12):
        return 0.0, 0.5, 0.5, 0.5, 0.5, len(xa)
    if pos_a is not None and pos_b is not None:
        xa, xb = _remove_order(xa, xb, pos_a, pos_b)

    da, db = cross_val(xa, xb)
    a = auc(da, db)
    if ci:
        # 95% bootstrap CI on AUC by resampling the held-out scores; a condition is
        # above chance only if its lower bound clears 0.5.
        brng = np.random.default_rng(0)
        na, nb = len(da), len(db)
        boot = np.array([auc(da[brng.integers(0, na, na)], db[brng.integers(0, nb, nb)])
                         for _ in range(2000)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
    else:
        lo = hi = float("nan")
    return d_prime(da, db), error_rate(da, db), a, lo, hi, len(xa)


def paired_differences(xa, xb, pos_a):
    """Per-run, order-removed odorA-odorB difference vectors (one per run).

    Each run yields a paired (odorA-window, odorB-window) under a single noise seed, so
    the within-run difference ``odorA - odorB`` cancels the run's shared excitability
    state. With counterbalancing, that difference is ``odor + order`` on the runs where A
    was presented first (``pos_a == "first"``) and ``odor - order`` where A was second; the
    order term has opposite sign on the two run types, so averaging isolates and removes it,
    leaving ``~ odor + independent noise`` -- one clean difference vector per run. Returns
    ``None`` if the design is not paired (unequal A/B counts) or a presentation order is
    missing (fewer than two runs of either type), which would make the order removal
    degenerate.
    """
    try:
        xa, xb = _paired_matrices(xa, xb)
    except ValueError:
        return None
    pos = np.asarray(list(pos_a))
    if len(xa) != len(xb) or len(pos) != len(xa):
        return None
    diff = xa - xb                                   # A_window - B_window, per run (paired)
    dA = diff[pos == "first"]                        # A-first runs: odor + order
    dB = diff[pos == "second"]                       # A-second runs: odor - order
    if len(dA) < 2 or len(dB) < 2:
        return None
    order = (dA.mean(0) - dB.mean(0)) / 2.0          # counterbalancing isolates the order term
    return np.vstack([dA - order, dB + order])       # ~ odor + noise, one vector per run


def cv_projection_scores(o, k=5, reps=5, rng=None):
    """Cross-validated projection of each per-run difference vector onto the odor axis.

    For every held-out fold the odor direction is estimated as the *training* mean
    difference (a one-sample matched filter on the difference vectors), unit-normalised,
    and the held-out vectors are projected onto it. Because the held-out vectors never
    enter their own training direction, ``E[s] = 0`` under the null (mean-0 differences,
    direction independent of the held-out data) and ``> 0`` when the differences share a
    consistent odor direction. Repeated random folds (as in :func:`cross_val`) average out
    the fold-seed variance. Returns the held-out score vector ``s`` (one score per run).
    """
    o = _trial_matrix(o, "o")
    rng = rng or np.random.default_rng(0)
    n = len(o)
    k = min(int(k), n)
    if k < 2:
        raise ValueError("cross-validation requires at least two runs and two folds")
    s = np.zeros(n)
    for _ in range(reps):
        fr = _fold_ids(n, k, rng)
        for f in range(k):
            w = o[fr != f].mean(0)
            w = w / (np.linalg.norm(w) + 1e-12)
            s[fr == f] += o[fr == f] @ w
    return s / reps


def signflip_auc_p(o, s_obs=None, n_perm=1000, rng=None, exact_limit=12, fold_seed=0):
    """Sign-flip permutation p-value and empirical chance level for the paired AUC.

    The paired AUC ``auc(s, -s)`` is a rank statistic on the held-out per-run odor
    projections; it is immune to firing rate, but when a shared within-run state skews the
    per-run difference vectors its NULL level drifts slightly *above* the theoretical 0.5
    (Combrisson & Jerbi 2015). The exact null for this matched design flips each run's odor
    label, which flips that run's whole difference vector ``o_i -> -o_i`` -- so the flip must
    be applied to the difference vectors and the out-of-fold projection RE-RUN (a post-hoc
    flip of the scores ``s`` is wrong: flipping ``o_i`` also changes the training direction
    for the other folds, the very coupling that biases the statistic). This is the AUC analog
    of :func:`paired_differences`'s sign-flip test (``validation.paired_diff_test``). The CV
    folds are held fixed (``fold_seed``) across the observed and every flip, so the sign flip
    is the only thing that varies. Returns

      * ``p_value`` -- one-sided ``P(AUC_null >= AUC_obs)``, the empirically-correct
        "above chance" test for the headline statistic,
      * ``null_mean`` -- the data-driven chance level the observed AUC must beat, and
      * ``observed_auc``.

    With <= ``exact_limit`` runs all ``2**n`` sign patterns are enumerated (the observed
    all-+1 pattern is included, so ``p >= 1/2**n``); otherwise ``n_perm`` random patterns are
    drawn with the ``(#>=obs + 1)/(n_perm + 1)`` correction.
    """
    o = np.asarray(o, float)
    n = len(o)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    if s_obs is None:
        s_obs = cv_projection_scores(o, rng=np.random.default_rng(fold_seed))
    obs = auc(s_obs, -s_obs)
    rng = rng or np.random.default_rng(0)
    if n <= exact_limit:
        m = 2 ** n
        signs = 2.0 * ((np.arange(m)[:, None] >> np.arange(n)) & 1) - 1.0
        exact = True
    else:
        signs = np.where(rng.random((n_perm, n)) < 0.5, -1.0, 1.0)
        exact = False
    null = np.empty(len(signs))
    for b, sign in enumerate(signs):
        sb = cv_projection_scores(o * sign[:, None], rng=np.random.default_rng(fold_seed))
        null[b] = auc(sb, -sb)
    if exact:
        p = float(np.mean(null >= obs))                  # observed pattern is in the set
    else:
        p = float((np.sum(null >= obs) + 1) / (len(null) + 1))
    return p, float(null.mean()), float(obs)


def discriminate_paired(xa, xb, pos_a, ci=True, perm=1000, rng=None):
    """Paired (within-run) odor discrimination -- the correct readout for this design.

    Returns ``(paired_AUC, paired_d', AUC_lo, AUC_hi, n_runs, p_signflip, auc_null)`` or
    ``None`` if the data is not a usable paired design. The per-run difference vectors
    (:func:`paired_differences`, shared run-state and order removed) are projected out of fold
    (:func:`cv_projection_scores`) to held-out scores ``s``; then

      * ``paired_AUC = auc(s, -s)`` -- the rank area of the held-out odor-difference
        projections against their own sign-flip. ->1 when the odor difference is reliable.
        Bounded and, unlike the unpaired AUC, immune to the within-run shared state; unlike
        the raw mean projection, immune to firing rate (so it does not rise with noise just
        because spike counts do).
      * ``paired_d' = mean(s) / sd(s)`` -- the standardised one-sample separation.
      * ``p_signflip`` / ``auc_null`` (:func:`signflip_auc_p`) -- the sign-flip null p-value
        and the EMPIRICAL chance level for ``paired_AUC``. Read significance against these,
        not against a fixed 0.5: the null floor sits slightly above 0.5 under a shared
        within-run state. ``perm=0`` skips them (they are ``nan``).

    ``ci=True`` adds a 95% bootstrap CI on ``paired_AUC`` by resampling the held-out run
    scores (a spread descriptor; for "above chance" use ``p_signflip`` against the empirical
    ``auc_null``, since the bootstrap CI is referenced to the biased 0.5).
    """
    try:
        xa, xb = _paired_matrices(xa, xb)
    except ValueError:
        return None
    if len(xa) != len(xb) or len(xa) < 4:
        return None
    o = paired_differences(xa, xb, pos_a)
    if o is None or len(o) < 4:
        return None
    rng = rng or np.random.default_rng(0)
    s = cv_projection_scores(o, rng=np.random.default_rng(0))   # fixed folds (matches the null)
    pauc = auc(s, -s)
    spread = s.std()
    dpr = float(s.mean() / spread) if spread > 1e-12 else 0.0
    if ci:
        brng = np.random.default_rng(0)
        n = len(s)
        boot = np.empty(2000)
        for b in range(2000):
            idx = brng.integers(0, n, n)
            sb = s[idx]
            boot[b] = auc(sb, -sb)
        lo, hi = np.percentile(boot, [2.5, 97.5])
    else:
        lo = hi = float("nan")
    if perm:
        p_sf, auc_null, _ = signflip_auc_p(o, s_obs=s, n_perm=perm, rng=rng, fold_seed=0)
    else:
        p_sf = auc_null = float("nan")
    return pauc, dpr, float(lo), float(hi), len(o), float(p_sf), float(auc_null)


def maxT_noise_benefit_test(pairs, noises, aucs, baseline=None, n_perm=10000, rng=None,
                            exact_limit=14):
    """Pair-level maxT sign-flip test for a noise-driven AUC improvement.

    This is the SECONDARY, directional selection-corrected test: it asks only whether
    *some* noise level beats the no-noise baseline, so a purely monotone "more noise is
    better" curve also passes it. The PRIMARY SR-specific endpoint is the inverted-U
    :func:`sr_shape_test` (rise-then-fall); cite this test as the directional support, not
    as the confirmatory SR result.

    Data model
    ----------
    Each odor pair supplies a whole AUC-vs-noise curve. Let
    ``d[p, j] = AUC[p, noise_j] - AUC[p, baseline]``. The observed statistic is
    ``T = max_{j != baseline} mean_p d[p, j]``: the best improvement of the *mean* curve
    over the no-noise baseline. Crucially, the maximum is recomputed inside every null
    sample, so the test accounts for scanning multiple noise levels and reporting the
    best one.

    Null
    ----
    Under "no systematic noise benefit", the sign of each odor pair's whole difference
    vector is arbitrary (paired one-sample sign-flip null). For every sign pattern, compute
    ``max_j mean_p sign[p] * d[p, j]``. This preserves the covariance among noise levels
    within a pair and gives a maxT familywise-corrected one-sided p-value for a positive
    noise benefit. With <= ``exact_limit`` pairs the test enumerates all sign patterns;
    otherwise it samples ``n_perm`` random sign patterns.

    Returns a dict, or ``None`` when the group lacks a complete pair-by-noise matrix or has
    fewer than two odor pairs. The smallest exact p-value is ``1 / 2**n_pairs``; with a
    2-pair pioneer, the test is therefore a sanity check, not a significance machine.
    """
    rng = rng or np.random.default_rng(0)
    df = {}
    for p, n, a in zip(pairs, noises, aucs):
        if not (np.isfinite(float(n)) and np.isfinite(float(a))):
            continue
        df.setdefault(p, {})[float(n)] = float(a)
    noise_levels = sorted({n for row in df.values() for n in row})
    if len(noise_levels) < 2:
        return None
    base_noise = min(noise_levels) if baseline is None else float(baseline)
    test_noises = [n for n in noise_levels if n != base_noise]
    good_pairs = [p for p, row in df.items()
                  if base_noise in row and all(n in row for n in test_noises)]
    if len(good_pairs) < 2 or not test_noises:
        return None
    d = np.array([[df[p][n] - df[p][base_noise] for n in test_noises]
                  for p in good_pairs], float)
    mean_diff = d.mean(0)
    j = int(np.argmax(mean_diff))
    obs = float(mean_diff[j])
    a_opt = float(test_noises[j])

    n_pairs = len(good_pairs)
    if n_pairs <= exact_limit:
        # Enumerate all 2^n sign patterns exactly. `bits` shape = (2^n, n_pairs).
        m = 2 ** n_pairs
        bits = ((np.arange(m)[:, None] >> np.arange(n_pairs)) & 1).astype(float)
        signs = 2.0 * bits - 1.0
        null = (signs @ d / n_pairs).max(1)
        p_value = float(np.mean(null >= obs))
        n_used = int(m)
        exact = True
    else:
        signs = np.where(rng.random((n_perm, n_pairs)) < 0.5, -1.0, 1.0)
        null = (signs @ d / n_pairs).max(1)
        p_value = float((np.sum(null >= obs) + 1) / (n_perm + 1))
        n_used = int(n_perm)
        exact = False

    return dict(
        n_pairs=int(n_pairs),
        n_noise=int(len(test_noises) + 1),
        baseline_noise=float(base_noise),
        a_opt=a_opt,
        baseline_auc=float(np.mean([df[p][base_noise] for p in good_pairs])),
        peak_auc=float(np.mean([df[p][a_opt] for p in good_pairs])),
        mean_benefit=obs,
        p_value=p_value,
        n_perm=n_used,
        exact=exact,
        null_mean=float(null.mean()),
        null_95=float(np.percentile(null, 95)),
        pair_ids=list(good_pairs),
    )


def sr_shape_test(pairs, noises, aucs, n_perm=20000, rng=None):
    """Permutation test for a STOCHASTIC-RESONANCE (inverted-U) discrimination curve.

    This is the SR-specific test. :func:`maxT_noise_benefit_test` only asks whether *some*
    noise level beats the no-noise baseline, so a purely monotone "more noise is better" curve
    (noise-enabled detection, no optimum) passes it. Stochastic resonance is the stronger claim
    that discrimination is non-monotone in noise: it rises to a peak at an *interior* noise
    level and then *falls* again. This test targets exactly that shape.

    Statistic
    ---------
    On the pair-averaged curve ``m_j = mean_p AUC[p, noise_j]`` (noise levels sorted ascending,
    j = 0..K-1)::

        T = max_{0 < j < K-1} m_j  -  max(m_0, m_{K-1})

    ``T > 0`` iff some interior noise level gives strictly better mean discrimination than BOTH
    the quiet end (A=0) and the loud end (A_max) -- i.e. a rise-then-fall. A monotone curve has
    its maximum at an endpoint, so its interior peak cannot beat both ends and ``T <= 0``; a flat
    curve gives ``T ~ 0``. So large ``T`` is specific to the inverted-U.

    Null
    ----
    Under "discrimination does not depend on noise", each pair's AUC values are exchangeable
    across noise levels. The null permutes the noise labels *within each pair independently* and
    recomputes ``T``; this preserves each pair's marginal AUC distribution and the cross-pair
    structure while destroying any genuine noise dependence. One-sided p-value
    ``(#{T_null >= T_obs} + 1) / (n_perm + 1)``.

    Needs >= 2 pairs and >= 3 noise levels (one interior). Returns a dict, or ``None`` if the
    group lacks a complete pair-by-noise matrix.
    """
    rng = rng or np.random.default_rng(0)
    table = {}
    for p, n, a in zip(pairs, noises, aucs):
        if np.isfinite(float(n)) and np.isfinite(float(a)):
            table.setdefault(p, {})[float(n)] = float(a)
    levels = sorted({n for row in table.values() for n in row})
    if len(levels) < 3:
        return None
    good = [p for p, row in table.items() if all(n in row for n in levels)]
    if len(good) < 2:
        return None
    M = np.array([[table[p][n] for n in levels] for p in good], float)   # (n_pairs, K)
    n_pairs, K = M.shape

    m = M.mean(0)
    interior = m[1:K - 1]
    j_star = int(np.argmax(interior)) + 1
    T_obs = float(interior.max() - max(m[0], m[K - 1]))

    # Null: independently permute each pair's noise labels, recompute the inverted-U statistic.
    perms = rng.random((n_perm, n_pairs, K)).argsort(axis=2)
    Mp = np.take_along_axis(np.broadcast_to(M, (n_perm, n_pairs, K)), perms, axis=2)
    mp = Mp.mean(axis=1)                                                 # (n_perm, K)
    Tn = mp[:, 1:K - 1].max(axis=1) - np.maximum(mp[:, 0], mp[:, K - 1])
    p_value = float((np.sum(Tn >= T_obs) + 1) / (n_perm + 1))

    return dict(
        n_pairs=int(n_pairs),
        n_noise=int(K),
        a_opt=float(levels[j_star]),
        baseline_auc=float(m[0]),
        peak_auc=float(m[j_star]),
        max_noise_auc=float(m[K - 1]),
        rise=float(m[j_star] - m[0]),               # peak above the quiet end
        fall=float(m[j_star] - m[K - 1]),           # peak above the loud end (the SR downturn)
        sr_stat=T_obs,                              # = min(rise, fall) at the best interior level
        p_value=p_value,
        n_perm=int(n_perm),
        null_95=float(np.percentile(Tn, 95)),
        pair_ids=list(good),
    )


def bh_fdr(pvalues):
    """Benjamini-Hochberg FDR-adjusted q-values for a family of p-values (NaNs preserved).

    Controls the false-discovery rate across the several (rho, concentration) cells the SR test
    is run in, so that "significant in cell X" accounts for having looked at all of them. Pure
    NumPy, returns an array aligned with the input order.
    """
    p = np.asarray(pvalues, float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    vals = p[ok]
    n = vals.size
    order = np.argsort(vals)
    ranked = vals[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]      # enforce monotone non-decreasing q
    q = np.empty(n)
    q[order] = np.clip(ranked, 0.0, 1.0)
    out[ok] = q
    return out
