#!/usr/bin/env python3
"""Validation & control suite for the SR odor-discrimination pipeline.

The goal is to show that the stochastic-resonance result (discrimination rising with
injected noise) is a property of the *data*, not an artifact manufactured by the
*analysis*. The suite drives the real decoder from ``discrimination.py`` — it validates
the actual pipeline, not a reimplementation.

Two layers
----------
1. PIPELINE validation (synthetic; runs anywhere, NumPy only). Drive the real decoder
   with surrogate data whose ground truth we control, and check it behaves: negative
   controls return chance, positive controls return the planted signal, and known
   confounds (presentation order, firing-rate-rising-with-noise, trial non-independence)
   cannot by themselves produce a noise-driven rise.
2. DATA validation (real sim outputs; needs the BeeGenn image for the HDF5 reads).
   Permutation tests, same-odor and responsive-glomeruli controls, and the matched-design
   paired test — applied to the actual simulation outputs.

Why these tests (literature)
----------------------------
- Permutation testing of classifier performance: Ojala & Garriga, JMLR 11 (2010);
  Good, *Permutation, Parametric, and Bootstrap Tests of Hypotheses* (2005). The empirical
  null (shuffle labels, rerun the whole pipeline) is the reference the effect must beat.
- Empirical vs theoretical chance: Combrisson & Jerbi, J. Neurosci. Methods 250 (2015):
  with small samples a decoder's chance level is not exactly 0.5, so the permutation null
  is the correct reference (this is why our near-silent corners can read below 0.5).
- Cross-validation: Varma & Simon, BMC Bioinformatics 7 (2006); Kohavi (1995).
- Signal detection theory (d', ROC/AUC): Green & Swets (1966); Macmillan & Creelman (2005).
- Bootstrap CIs: Efron & Tibshirani (1993). Surrogate data: Theiler et al., Physica D (1992).
- Stochastic resonance: McDonnell & Abbott, PLoS Comput. Biol. 5 (2009); Gammaitoni et al.,
  Rev. Mod. Phys. 70 (1998). Suprathreshold SR: Stocks, PRL 84 (2000).

Run
---
  python3 validation.py io                          # I/O + pooling self-test (local)
  python3 validation.py synthetic                  # pipeline validation (local)
  python3 validation.py data --outputs outputs --index ../data_sr/sim_index.csv
                                                   # real-data controls (in the image)
"""

import argparse

import numpy as np
from scipy.stats import norm

import discrimination as D
from constants import N_GLOM, PN_PER_GLOM

CHANCE = 0.5

# Antennal-lobe dimensions used by the synthetic generator (match dataset.N_GLOM /
# dataset.PN_PER_GLOM); RESP responsive glomeruli, WIN-second readout window.
NG, RESP, PN, WIN = N_GLOM, 8, PN_PER_GLOM, 2.0


# =====================================================================================
# Synthetic data model — reproduces every suspicious property of the real simulations
# =====================================================================================
def _profile(active, weights=None):
    p = np.zeros(NG)
    p[active] = 1.0 if weights is None else weights
    return p


def synth_condition(rate, signal=0.0, order=1.8, n=15, rng=None, rho_like=True,
                    shared_state=0.0, pair_noise=0.0):
    """One counterbalanced condition: 2n odorA trials + 2n odorB trials with position
    labels, including the simulator's per-run pairing (one run -> one odorA and one odorB
    window under a single noise seed; ``pair_noise`` > 0 makes xa[i] and xb[i] share that
    fluctuation).

    Reproduces: a large first>second order effect (``order``), Poisson spike counts,
    firing rate set by ``rate`` (so it can rise with 'noise'), an optional weak distributed
    odor difference (``signal``, ~rho 0.99 when small), and an optional shared per-condition
    state (``shared_state``) that makes trials non-independent — the property most likely to
    bias cross-validation.
    """
    rng = rng or np.random.default_rng(0)
    act = np.arange(RESP)
    profA = _profile(act)
    if rho_like:                                    # weak distributed difference (few %)
        profB = _profile(act, 1.0 + signal * rng.standard_normal(RESP))
    else:                                           # strong on/off difference
        profB = _profile(act)
        if signal:
            profB[RESP - 1], profB[RESP] = 0.0, 1.0
    # a fixed per-glomerulus offset shared by every trial of this condition (non-independence)
    common = shared_state * rng.standard_normal(NG)

    def run_pair(prof_first, prof_second, k):
        """k runs; each yields a (first-window, second-window) pair. The per-run fluctuation
        fl is additive and identical to both windows — like a shared excitability state — so
        it correlates the pair yet cancels in a within-run A-B comparison (it must not be
        scaled by the order factor, or it would survive order removal as a spurious
        difference). The order effect scales only the first window's drive."""
        firsts, seconds = [], []
        for _ in range(k):
            fl = pair_noise * rng.standard_normal(NG)
            lf = np.maximum((prof_first * order + common + fl) * rate * WIN * PN, 1e-9)
            ls = np.maximum((prof_second + common + fl) * rate * WIN * PN, 1e-9)
            firsts.append(rng.poisson(lf) / (PN * WIN))
            seconds.append(rng.poisson(ls) / (PN * WIN))
        return np.array(firsts), np.array(seconds)

    Af, Bs = run_pair(profA, profB, n)              # _ab runs: A first, B second (paired)
    Bf, As = run_pair(profB, profA, n)              # _ba runs: B first, A second (paired)
    xa = list(np.r_[Af, As]); pa = ["first"] * n + ["second"] * n     # A: first(ab)+second(ba)
    xb = list(np.r_[Bs, Bf]); pb = ["second"] * n + ["first"] * n     # B: second(ab)+first(ba)
    return xa, xb, pa, pb


# =====================================================================================
# Shared statistics used by several controls
# =====================================================================================
def auc_point(xa, xb, pos_a=None, pos_b=None):
    r = D.discriminate(xa, xb, pos_a, pos_b, ci=False)     # ci=False: skip the bootstrap
    return None if r is None else r[2]


def permutation_null(xa, xb, pos_a, pos_b, reps=500, rng=None):
    """AUC distribution under shuffled odor labels (position labels kept on each trial).

    Ojala & Garriga (2010): the p-value is the fraction of label-permuted runs whose AUC
    is >= the observed AUC — the empirically correct chance distribution for this data,
    accounting for sample size, order structure and any decoder bias.
    """
    rng = rng or np.random.default_rng(0)
    allx = np.array(xa + xb)
    pos = np.array(list(pos_a) + list(pos_b))
    na = len(xa)
    out = []
    for _ in range(reps):
        p = rng.permutation(len(allx))
        a = D.discriminate(list(allx[p][:na]), list(allx[p][na:]),
                           list(pos[p][:na]), list(pos[p][na:]), ci=False)
        if a is not None:
            out.append(a[2])
    return np.array(out)


def _paired_odor(xa, xb, pos_a):
    """Per-run within-run odor-difference vectors with shared run-noise AND order removed.

    Thin alias for :func:`discrimination.paired_differences` (the canonical decoder home),
    so this validation harness and ``analyze.py`` build the paired statistic from exactly
    one implementation. See that function for the differencing / order-removal rationale.
    """
    return D.paired_differences(xa, xb, pos_a)


def _cv_projection(o, k=5):
    """Cross-validated mean projection of the per-run difference vectors onto their own
    training-set mean direction. E[stat] = 0 under the null (held-out vectors are mean-0 and
    independent of the training direction) and > 0 when the differences share a consistent
    odor direction. Unbiased and centred at 0 under the null (unlike an o-vs-(-o) AUC)."""
    n = len(o)
    k = min(k, n)
    fr = D._fold_ids(n, k, np.random.default_rng(0))
    proj = np.empty(n)
    for f in range(k):
        w = o[fr != f].mean(0)
        w = w / (np.linalg.norm(w) + 1e-12)
        proj[fr == f] = o[fr == f] @ w
    return proj.mean()


def paired_diff_test(xa, xb, pos_a, reps=1000, rng=None):
    """One-sample paired odor test. Returns (effect, p): the CV mean-projection statistic of
    the within-run odor-difference vectors and its sign-flip permutation p-value (negate each
    run's difference at random -> the valid null for a matched design). Does not degenerate
    under within-run pairing, because differencing removes the shared-noise variance."""
    o = _paired_odor(xa, xb, pos_a)
    if o is None:
        return float("nan"), float("nan")
    rng = rng or np.random.default_rng(0)
    real = _cv_projection(o)
    null = np.array([_cv_projection(o * np.where(rng.random(len(o)) < 0.5, -1.0, 1.0)[:, None])
                     for _ in range(reps)])
    p = (np.sum(null >= real) + 1) / (len(null) + 1)
    return real, p


def same_odor_null(xa, pos_a, reps=200, rng=None):
    """Discriminate odorA against itself (random split). Must be chance: with no class
    difference, any structure here is a decoder/data artifact, not odor."""
    rng = rng or np.random.default_rng(0)
    x = np.array(xa); pos = np.array(pos_a); n = len(x)
    out = []
    for _ in range(reps):
        idx = rng.permutation(n); h = n // 2
        r = D.discriminate(list(x[idx[:h]]), list(x[idx[h:]]),
                           list(pos[idx[:h]]), list(pos[idx[h:]]), ci=False)
        if r is not None:
            out.append(r[2])
    return np.array(out)


def responsive_mask(xa, xb, frac=0.05):
    """Label-blind feature selection: keep glomeruli whose pooled mean rate exceeds
    ``frac`` of the maximum. Cuts the p>>n dimensionality to the responsive channels
    without using odor labels (so no leakage)."""
    m = np.r_[np.array(xa), np.array(xb)].mean(0)
    keep = m > frac * m.max() if m.max() > 0 else np.zeros(len(m), bool)
    return keep


# =====================================================================================
# LAYER 1 — pipeline validation on synthetic data
# =====================================================================================
NOISE = [0.0, 0.5, 1.0, 1.4, 2.0, 4.0]
RATE = [0.05, 0.5, 1.5, 2.5, 4.0, 7.0]           # responsive-glom Hz, rises with 'noise'


def _sweep_mean(make_kwargs, seeds=60):
    out = []
    for rate in RATE:
        a = []
        for s in range(seeds):
            rng = np.random.default_rng(7000 + s)
            xa, xb, pa, pb = synth_condition(rate, rng=rng, **make_kwargs(rng))
            v = auc_point(xa, xb, pa, pb)
            if v is not None:
                a.append(v)
        out.append(np.mean(a))
    return np.array(out)


def run_synthetic():
    print("=" * 78)
    print("LAYER 1 — PIPELINE VALIDATION (synthetic; ground truth known)")
    print("=" * 78)
    rng = np.random.default_rng(0)
    results = {}

    # T1 metric sanity: the real PN readout is sparse and quantized, especially at the
    # low-concentration / low-noise corner, so ties in held-out decoder scores are common.
    # A no-information all-tie score vector must be exactly chance, not spuriously below
    # or above it.
    tie_auc = D.auc(np.zeros(8), np.zeros(8))
    tie_pe = D.error_rate(np.zeros(8), np.zeros(8))
    mixed_tie_auc = D.auc(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    print("\n[T1] TIE handling — quantized decoder scores count ties as half")
    print(f"     all-tie AUC={tie_auc:.2f}  all-tie P_e={tie_pe:.2f}  "
          f"mixed-tie AUC={mixed_tie_auc:.2f}")
    results["T1 ties score at chance"] = (
        abs(tie_auc - CHANCE) < 1e-12
        and abs(tie_pe - CHANCE) < 1e-12
        and abs(mixed_tie_auc - CHANCE) < 1e-12
    )

    # T2 deterministic edge case: a zero-noise condition can be deterministic. If the two
    # deterministic response vectors differ, that is real baseline discriminability and
    # must not be collapsed to chance by the "silent network" guard.
    det_a = np.tile(np.r_[np.ones(4), np.zeros(NG - 4)], (8, 1))
    det_b = np.tile(np.r_[np.zeros(4), np.ones(4), np.zeros(NG - 8)], (8, 1))
    det = D.discriminate(det_a, det_b, ci=False)
    silent = D.discriminate(np.zeros((8, NG)), np.zeros((8, NG)), ci=False)
    print("\n[T2] DETERMINISTIC edge cases — distinct zero-variance responses are signal")
    print(f"     deterministic-separated AUC={det[2]:.2f} P_e={det[1]:.2f}; "
          f"silent-identical AUC={silent[2]:.2f} P_e={silent[1]:.2f}")
    results["T2 deterministic signal not collapsed"] = (
        det[2] > 0.99 and det[1] < 0.01
        and abs(silent[2] - CHANCE) < 1e-12
        and abs(silent[1] - CHANCE) < 1e-12
    )

    # T3 small-n CV robustness: the real data normally has many more trials, but the
    # validation controls and smoke tests intentionally exercise the minimum accepted
    # sample size. Random fold assignment must never put every trial of a class into
    # one held-out fold, which would leave an empty training class and produce NaNs.
    rsmall = np.random.default_rng(0)
    xa4 = rsmall.normal(size=(4, 4))
    xb4 = rsmall.normal(size=(4, 4)) + 0.2
    da4, db4 = D.cross_val(xa4, xb4, rng=np.random.default_rng(7))
    small_auc = D.auc(da4, db4)
    small_ok = np.isfinite(da4).all() and np.isfinite(db4).all() and np.isfinite(small_auc)
    print("\n[T3] SMALL-n cross-validation — finite held-out scores at n=4/class")
    print(f"     finite={small_ok}  AUC={small_auc:.2f}")
    results["T3 small-n CV finite"] = small_ok

    # C1 negative control: NULL (no odor difference). Must be flat ~chance vs noise.
    null = _sweep_mean(lambda r: dict(signal=0.0))
    print("\n[C1] NEGATIVE control — no odor difference (rate rises with noise + order effect)")
    print("     mean AUC vs A:", " ".join(f"{v:.2f}" for v in null))
    results["C1 null flat at chance"] = np.all(np.abs(null - CHANCE) < 0.05)

    # C2 negative control: NULL with non-independent trials (shared state). Still chance.
    nullni = _sweep_mean(lambda r: dict(signal=0.0, shared_state=0.5))
    print("\n[C2] NEGATIVE control — null + non-independent trials (shared per-cond state)")
    print("     mean AUC vs A:", " ".join(f"{v:.2f}" for v in nullni))
    results["C2 null+nonindep flat at chance"] = np.all(np.abs(nullni - CHANCE) < 0.07)

    # P1 positive control: weak distributed (~rho 0.99) signal. Must rise with noise.
    sig = _sweep_mean(lambda r: dict(signal=0.12))
    print("\n[P1] POSITIVE control — weak distributed signal (~rho=0.99)")
    print("     mean AUC vs A:", " ".join(f"{v:.2f}" for v in sig))
    results["P1 weak signal rises"] = (sig[-1] - sig[0] > 0.15) and (sig[-1] > 0.65)

    # M1 metric consistency: AUC, d', P_e must agree (Macmillan & Creelman 2005). Graded
    # weak signals put AUC in the informative 0.5-0.95 range. The d'-implied error rate is
    # the standard-normal CDF of -d'/2 (equal-variance Gaussian SDT).
    print("\n[M1] METRIC consistency — measured P_e vs d'-implied P_e (intermediate AUC)")
    ok = True
    for s, rate in [(0.0, 3.0), (0.08, 3.0), (0.15, 4.0), (0.30, 5.0)]:
        xa, xb, pa, pb = synth_condition(rate, signal=s, n=60, rng=rng)
        dp, pe, a, lo, hi, n = D.discriminate(xa, xb, pa, pb)
        exp = norm.cdf(-dp / 2)
        ok &= abs(pe - exp) < 0.08
        print(f"     signal={s:>4}: AUC={a:.2f}  P_e={pe:.2f}  d'-implied P_e={exp:.2f}")
    results["M1 metrics consistent"] = ok

    # C3 permutation FALSE-POSITIVE RATE. The significance claim rests on the label-permutation
    # p-value, so its type-I error must be calibrated: over many TRUE nulls (including the
    # near-silent, non-independent regime that reads below chance), the fraction with p<0.05
    # must be ~0.05, not inflated. This shows the below-chance corners and the 'significant'
    # cells are scored honestly. Fast (ci=False) AUCs throughout.
    print("\n[C3] PERMUTATION false-positive rate over true nulls (target ~0.05)")
    for tag, kw in [("independent", dict()), ("non-independent", dict(shared_state=1.0)),
                    ("near-silent", dict(shared_state=0.8))]:
        rate = (0.08 if tag == "near-silent" else 4.0)
        nreal, fp = 0, 0
        for s in range(120):
            r2 = np.random.default_rng(20000 + s)
            xa, xb, pa, pb = synth_condition(rate, signal=0.0, n=15, rng=r2, **kw)
            real = auc_point(xa, xb, pa, pb)
            nd = permutation_null(xa, xb, pa, pb, reps=150, rng=r2)
            if real is None or len(nd) == 0:
                continue
            nreal += 1
            fp += ((np.sum(nd >= real) + 1) / (len(nd) + 1)) < 0.05
        fpr = fp / max(nreal, 1)
        print(f"     {tag:>15}: FPR={fpr:.3f}  ({fp}/{nreal} nulls flagged 'significant')")
        results[f"C3 FPR calibrated ({tag})"] = fpr <= 0.10

    # C4 PAIRED permutation. The real design is paired (one run -> one odorA and one odorB
    # vector under one seed). On paired null data the unpaired shuffle is the wrong null and
    # mis-scores it (this is what produces the 'anti?' corners); the paired sign-flip null
    # differences within each run first — cancelling shared noise and, via counterbalancing,
    # the order term — then runs a one-sample sign-flip test (Good 2005; Pesarin & Salmaso
    # 2010). (a) FPR on paired nulls; (b) power on a real paired signal.
    print("\n[C4] PAIRED-DIFFERENCE one-sample test (within-run differencing; matched design)")
    fp = nr = 0
    for s in range(150):
        r2 = np.random.default_rng(30000 + s)
        xa, xb, pa, pb = synth_condition(0.1, signal=0.0, pair_noise=1.0, n=15, rng=r2)
        eff, p = paired_diff_test(xa, xb, pa, reps=250, rng=r2)
        if np.isnan(p):
            continue
        nr += 1
        fp += p < 0.05
    print(f"     paired NULL (near-silent, strong pairing): FPR={fp/max(nr,1):.3f} "
          f"({fp}/{nr})  (target ~0.05)")
    results["C4a paired-diff FPR calibrated"] = (fp / max(nr, 1)) <= 0.10
    xa, xb, pa, pb = synth_condition(4.0, signal=0.12, pair_noise=0.5, n=20, rng=rng)
    eff, p = paired_diff_test(xa, xb, pa, reps=500, rng=rng)
    print(f"     paired SIGNAL (weak rho~0.99 + pairing): effect={eff:+.2f}  p={p:.3f}")
    results["C4b paired-diff detects signal"] = p < 0.05

    # C5 HEADLINE paired-AUC sign-flip null. The headline statistic is auc(s,-s) from
    # discriminate_paired; under a shared within-run state its RAW null floor sits above 0.5
    # (the Combrisson & Jerbi effect), so "above chance" must be judged by signflip_auc_p, not
    # by the bootstrap CI vs a fixed 0.5. (a) the raw pAUC IS biased up on the paired null
    # (documents why the empirical reference is needed); (b) the sign-flip FPR is nonetheless
    # calibrated on that same null; (c) it still detects a real paired signal.
    print("\n[C5] HEADLINE paired-AUC sign-flip null (empirical chance for auc(s,-s))")
    raw, fp, nr = [], 0, 0
    for s in range(150):
        r2 = np.random.default_rng(31000 + s)
        xa, xb, pa, pb = synth_condition(0.1, signal=0.0, pair_noise=1.0, n=15, rng=r2)
        res = D.discriminate_paired(xa, xb, pa, ci=False, perm=400, rng=r2)
        if res is None:
            continue
        nr += 1
        raw.append(res[0])                 # raw paired AUC under the null
        fp += res[5] < 0.05                # sign-flip p
    fpr = fp / max(nr, 1)
    print(f"     paired NULL (shared state): raw pAUC mean={np.mean(raw):.3f} (>0.5 = the bias) "
          f"| sign-flip FPR={fpr:.3f} ({fp}/{nr})  (target ~0.05)")
    results["C5a paired-AUC raw null floor above 0.5"] = np.mean(raw) > 0.51
    results["C5b paired-AUC sign-flip FPR calibrated"] = fpr <= 0.10
    xa, xb, pa, pb = synth_condition(4.0, signal=0.12, pair_noise=0.5, n=20, rng=rng)
    res = D.discriminate_paired(xa, xb, pa, ci=False, perm=2000, rng=rng)
    print(f"     paired SIGNAL: pAUC={res[0]:.2f} vs empirical chance~{res[6]:.2f} p={res[5]:.3f}")
    results["C5c paired-AUC sign-flip detects signal"] = res[5] < 0.05

    # X1 permutation specificity: label shuffle must collapse a real signal to chance.
    xa, xb, pa, pb = synth_condition(5.0, signal=1.0, rho_like=False, n=20, rng=rng)
    real = auc_point(xa, xb, pa, pb)
    nd = permutation_null(xa, xb, pa, pb, reps=500, rng=rng)
    p = (np.sum(nd >= real) + 1) / (len(nd) + 1)
    print(f"\n[X1] PERMUTATION specificity — real AUC={real:.2f} vs shuffled mean={nd.mean():.2f} "
          f"(95th={np.percentile(nd,95):.2f})  p={p:.3f}")
    results["X1 permutation separates signal"] = (p < 0.05) and (nd.mean() < 0.6)

    # S1 CV stability: AUC must not swing wildly with the fold seed.
    xa, xb, pa, pb = synth_condition(4.0, signal=0.12, n=30, rng=rng)
    xs, xbs = np.array(xa), np.array(xb)
    keep = responsive_mask(xa, xb)
    vals = []
    for seed in range(40):
        da, db = D.cross_val(xs[:, keep], xbs[:, keep], rng=np.random.default_rng(seed))
        vals.append(D.auc(da, db))
    print(f"\n[S1] CV stability — AUC across 40 fold-seeds: mean={np.mean(vals):.2f} "
          f"sd={np.std(vals):.3f}")
    results["S1 cv stable (sd<0.06)"] = np.std(vals) < 0.06

    # B-series: the PRIMARY selection-corrected NOISE-BENEFIT test. The raw SR statistic
    # is max_A mean_pair[AUC(A)-AUC(A=0)]; taking the max over noise levels biases it upward
    # on flat curves. The pair-level maxT test fixes that by sign-flipping each odor pair's
    # whole difference vector and recomputing the max inside every null sample.
    flat_mid = [1.5] * len(NOISE)                 # flat, intermediate AUC (~0.6-0.7)
    flat_chance = [0.05] * len(NOISE)             # flat, near chance
    rising = [0.05, 0.3, 0.8, 1.5, 3.0, 6.0]     # AUC climbs with noise (true SR-like)

    raw = []
    for s in range(80):
        r = _group_curve_result(flat_mid, signal=0.12, seed=4000 + s, n_pairs=6)
        if r is not None:
            raw.append(r["mean_benefit"])
    print("\n[B0] SELECTION BIAS — raw max-over-noise benefit on FLAT groups")
    print(f"     mean raw group benefit={np.mean(raw):.3f} (should be >0: peak-selection bias)")
    results["B0 raw max-over-noise benefit biased up"] = np.mean(raw) > 0.03

    for tag, rates, signal in [("flat mid-AUC", flat_mid, 0.12), ("flat chance", flat_chance, 0.0)]:
        fp = nr = 0
        for s in range(120):
            r = _group_curve_result(rates, signal=signal, seed=5000 + 2000 * (tag == "flat chance") + s,
                                    n_pairs=6)
            if r is None:
                continue
            nr += 1; fp += r["p_value"] < 0.05
        fpr = fp / max(nr, 1)
        print(f"\n[B1] maxT benefit-test FPR on {tag} groups: FPR={fpr:.3f} "
              f"({fp}/{nr})  (target ~0.05)")
        results[f"B1 maxT benefit FPR calibrated ({tag})"] = fpr <= 0.10

    det = 0
    for s in range(60):
        r = _group_curve_result(rising, signal=0.12, seed=9000 + s, n_pairs=6)
        if r is not None and r["p_value"] < 0.05:
            det += 1
    power = det / 60
    print(f"\n[B2] maxT benefit-test power on true rising groups: {det}/60 detected "
          f"(power={power:.2f})")
    results["B2 maxT benefit-test detects real rise"] = power >= 0.75

    # SR-series: the PRIMARY stochastic-resonance (inverted-U) test. Unlike the maxT benefit
    # test, it must be SPECIFIC to a rise-then-fall: a monotone "more noise is better" curve and
    # a rise-then-plateau are NOT stochastic resonance and must NOT be flagged, while a true
    # interior peak must be. This is what separates an SR claim from noise-enabled detection.
    NK = len(NOISE)

    def sr_p(shape, n_pairs=10, sd=0.10, seed=0):
        base = {"flat": np.full(NK, 0.60),
                "monotone": 0.50 + 0.40 * np.arange(NK) / (NK - 1),       # peak at the loud end
                "plateau": 0.50 + 0.35 * np.minimum(np.arange(NK) / 2, 1.0),  # rise then flat
                "inverted": 0.50 + 0.40 * np.exp(-((np.arange(NK) - 2) / 1.3) ** 2)}[shape]
        rng = np.random.default_rng(seed)
        pairs, noises, aucs = [], [], []
        for p in range(n_pairs):
            c = np.clip(base + rng.normal(0, sd, NK), 0, 1)
            for j, A in enumerate(NOISE):
                pairs.append(p); noises.append(A); aucs.append(c[j])
        r = D.sr_shape_test(pairs, noises, aucs, n_perm=4000, rng=np.random.default_rng(seed + 1))
        return None if r is None else r["p_value"]

    print("\n[SR] STOCHASTIC-RESONANCE inverted-U test — must be SPECIFIC to rise-then-fall")
    for shape, target, is_power in [("flat", "FPR~.05", False), ("monotone", "must NOT flag", False),
                                    ("plateau", "must NOT flag", False), ("inverted", "must detect", True)]:
        hits = np.array([sr_p(shape, seed=600 + s) < 0.05 for s in range(120)])
        rate = hits.mean()
        ok = (rate >= 0.75) if is_power else (rate <= 0.10)
        print(f"     {shape:>9}: p<0.05 in {rate:.3f}  ({target})  -> {'PASS' if ok else 'FAIL'}")
        results[f"SR specific/powered ({shape})"] = bool(ok)

    # FDR helper: BH q-values are monotone, bounded, and equal the p-values when all are 1.
    q = D.bh_fdr(np.array([0.001, 0.01, 0.04, 0.5, np.nan]))
    fdr_ok = (np.nanmax(q) <= 1.0 and q[0] <= q[1] <= q[2] and np.isnan(q[4])
              and q[0] >= 0.001)
    print(f"\n[FDR] Benjamini-Hochberg q-values: {np.round(q, 4)}  -> {'PASS' if fdr_ok else 'FAIL'}")
    results["FDR bh_fdr monotone+bounded"] = bool(fdr_ok)

    _report(results)
    return results


def _group_curve_result(rates, signal, seed, n_pairs=6):
    """Synthetic group-level AUC-vs-noise matrix -> maxT benefit test result."""
    pairs, noises, aucs = [], [], []
    for p in range(n_pairs):
        for j, rate in enumerate(rates):
            rng = np.random.default_rng(seed * 1000 + p * 100 + j)
            xa, xb, pa, pb = synth_condition(rate, signal=signal, n=15, rng=rng)
            a = auc_point(xa, xb, pa, pb)
            if a is None:
                continue
            pairs.append(p); noises.append(NOISE[j]); aucs.append(a)
    return D.maxT_noise_benefit_test(pairs, noises, aucs, rng=np.random.default_rng(seed + 77))


# =====================================================================================
# LAYER 2 — controls on the real simulation outputs
# =====================================================================================
def run_data(outputs, index_path):
    import pandas as pd

    from dataset import condition_report, iter_conditions

    index_df = pd.read_csv(index_path)
    rng = np.random.default_rng(0)
    print("=" * 100)
    print("LAYER 2 — CONTROLS ON REAL SIM OUTPUTS")
    print("  pAUC=PAIRED within-run AUC (the valid readout; matches analyze.py headline)")
    print("  chance=EMPIRICAL sign-flip null floor for pAUC (≈0.5, drifts up under shared state)")
    print("  p_sf=pAUC vs its sign-flip null (the headline 'above chance' test, beats a fixed 0.5)")
    print("  real=unpaired AUC (DIAGNOSTIC ONLY: inverts below chance under within-run pairing)")
    print("  p_pair=PAIRED-DIFFERENCE test p (primary): within-run A-B differencing (cancels")
    print("  shared run-noise + order) then one-sample sign-flip test | p_unp=unpaired shuffle p")
    print("  same=odorA-vs-odorA null (~chance) | resp=responsive-glom readout | SIGNAL if paired p<0.05")
    print("=" * 100)
    # Counterbalance/completeness gate: never run the data controls on a half-counterbalanced
    # cell (only one presentation order), whose order removal is degenerate. Report what is
    # dropped so an incomplete sweep is visible rather than silently mis-scored.
    report = condition_report(outputs, index_df, require="balanced", trim=True)
    dropped = report[~report["accept"]]
    print(f"  completeness gate: {int(report['accept'].sum())}/{len(report)} conditions "
          f"counterbalanced; {len(dropped)} dropped")
    for _, r in dropped.iterrows():
        print(f"    DROP {r['condition']:>20}  {r['reason']}")
    print("=" * 100)
    print(f"{'condition':>20} {'rho':>5} {'A':>4} {'n':>3}  {'pAUC':>5} {'chance':>6} {'p_sf':>6} "
          f"{'real':>5} {'p_pair':>7} {'p_unp':>6}  {'same':>5}  {'resp':>5}  verdict")
    rows = []
    for name, meta, xa, xb, pa, pb in iter_conditions(outputs, index_df,
                                                      require="balanced", trim=True):
        if len(xa) < 4 or len(xb) < 4:
            continue
        real = auc_point(xa, xb, pa, pb)                              # unpaired (diagnostic)
        pres = D.discriminate_paired(xa, xb, pa, ci=False)            # paired (valid readout)
        pauc = float("nan") if pres is None else pres[0]
        p_sf = float("nan") if pres is None else pres[5]             # headline-stat sign-flip p
        auc_null = float("nan") if pres is None else pres[6]         # empirical chance for pAUC
        perm = permutation_null(xa, xb, pa, pb, reps=500, rng=rng)
        p_unp = (np.sum(perm >= real) + 1) / (len(perm) + 1)
        _, p_pair = paired_diff_test(xa, xb, pa, reps=1000, rng=rng)   # matched-design test
        p_primary = p_unp if np.isnan(p_pair) else p_pair              # paired is primary
        same = same_odor_null(xa, pa, reps=200, rng=rng).mean()
        keep = responsive_mask(xa, xb)
        resp = (auc_point(list(np.array(xa)[:, keep]), list(np.array(xb)[:, keep]), pa, pb)
                if keep.sum() >= 2 else float("nan"))
        verdict = "SIGNAL" if p_primary < 0.05 else "chance"
        print(f"{name:>20} {meta['rho_realized']:>5} {meta['orn_noise']:>4} {len(xa):>3}  "
              f"{pauc:>5.2f} {auc_null:>6.2f} {p_sf:>6.3f} {real:>5.2f} {p_pair:>7.3f} {p_unp:>6.3f}  "
              f"{same:>5.2f}  {resp:>5.2f}  {verdict}")
        rows.append(dict(name=name, rho=meta["rho_realized"], A=meta["orn_noise"], pauc=pauc,
                         auc_null=auc_null, p_sf=p_sf, real=real, p_pair=p_pair, p_unp=p_unp,
                         same=same, resp=resp, verdict=verdict))
    _data_summary(rows)
    return rows


# =====================================================================================
def _report(results):
    print("\n" + "-" * 78)
    print("PIPELINE VERDICT")
    for k, v in results.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    verdict = ("ALL PASS — analysis does not force signal" if all(results.values())
               else "SOME FAIL — investigate")
    print(f"  => {verdict}")
    print("-" * 78)


# =====================================================================================
# LAYER 0 — I/O + pooling self-test on a synthetic HDF5 fixture
# =====================================================================================
# Layers 1 (synthetic) and 2 (data) both feed the decoder. Layer 1 builds rate vectors
# in-memory and never touches dataset.py; layer 2 needs the real cluster outputs. So the
# reader that turns sim files into the decoder's input — rate_vector / odor_windows /
# iter_conditions — has no check that runs without the GPU sims. A regression there
# (window boundary, settle offset, Hz normalization, or the _ab/_ba pooling that the
# whole counterbalanced design rests on) would silently corrupt every result while the
# decoder-level controls still pass. This builds a tiny HDF5 fixture with a known answer
# and asserts the reader reconstructs it. Needs pandas + tables (present in the image),
# but no GeNN and no real outputs.
def run_io_selftest():
    import tempfile
    from pathlib import Path

    import pandas as pd
    import tables

    from dataset import (N_GLOM, PN_PER_GLOM, SETTLE_MS,
                         iter_conditions, odor_windows, rate_vector)

    print("=" * 78)
    print("LAYER 0 — I/O + POOLING SELF-TEST (synthetic HDF5 fixture; known answer)")
    print("=" * 78)
    results = {}

    # R1 rate_vector: per-glomerulus Hz = (spikes in [t0,t1)) / (PN_PER_GLOM * seconds),
    # summed over the 5 PNs of a glomerulus; t0 inclusive, t1 exclusive.
    t0, t1 = 1000.0, 3000.0
    dur_s = (t1 - t0) / 1000.0
    spikes = np.array([
        [1500.0, 0], [1600.0, 0], [1700.0, 2],   # glom 0: 3 spikes (PN ids 0..4)
        [2000.0, 5],                              # glom 1: 1 spike  (PN ids 5..9)
        [1000.0, 7],                              # exactly t0  -> included (glom 1)
        [999.9, 9],                               # just below t0 -> excluded
        [3000.0, 1],                              # exactly t1  -> excluded
    ], float)
    rv = rate_vector(spikes, t0, t1)
    exp0, exp1 = 3 / (PN_PER_GLOM * dur_s), 2 / (PN_PER_GLOM * dur_s)
    print(f"\n[R1] rate_vector — glom0={rv[0]:.3f}Hz (exp {exp0:.3f}), "
          f"glom1={rv[1]:.3f}Hz (exp {exp1:.3f}), len={len(rv)}")
    results["R1 rate_vector Hz + [t0,t1) boundary"] = (
        abs(rv[0] - exp0) < 1e-9 and abs(rv[1] - exp1) < 1e-9
        and len(rv) == N_GLOM and rv.sum() == exp0 + exp1)

    with tempfile.TemporaryDirectory() as tmp:
        outputs = Path(tmp) / "outputs"
        outputs.mkdir(parents=True)
        rng = np.random.default_rng(0)

        def write_sim(name, order, n_runs, signal):
            d = outputs / name
            (d / "runs").mkdir(parents=True)
            ev = ([("odorA", 0.0, 3000.0), ("odorB", 6000.0, 9000.0)] if order == "ab"
                  else [("odorB", 0.0, 3000.0), ("odorA", 6000.0, 9000.0)])
            pd.DataFrame([dict(odor_name=o, t_start=s, t_end=e) for o, s, e in ev]
                         ).to_csv(d / "events.csv", index=False)
            for r in range(n_runs):
                sp = []
                for o, s, e in ev:
                    w0, w1 = s + SETTLE_MS, e
                    gain = 1.5 if s == 0.0 else 1.0          # first window fires more (order effect)
                    rates = np.full(8, 4.0)
                    if signal and o == "odorA":
                        rates = rates + np.array([3., 2., 1., 0., 0., 0., 0., 0.])
                    if signal and o == "odorB":
                        rates = rates + np.array([0., 0., 0., 0., 1., 2., 3., 0.])
                    rates = rates * gain
                    for g, rate in enumerate(rates):
                        k = rng.poisson(rate * PN_PER_GLOM * (w1 - w0) / 1000.0)
                        if k:
                            ids = g * PN_PER_GLOM + rng.integers(0, PN_PER_GLOM, k)
                            ts = rng.uniform(w0, w1, k)
                            sp += list(zip(ts, ids))
                arr = np.array(sp, float) if sp else np.zeros((0, 2))
                with tables.open_file(str(d / "runs" / f"tracked_vars_{r}.h5"), "w") as f:
                    grp = f.create_group("/", "pn")
                    f.create_array(grp, "spikes", arr)

        # null condition (r0), planted-signal condition (r1), and an incomplete sim (r2, no runs/)
        write_sim("sr_p0_r0_c0_n0_ab", "ab", 8, signal=False)
        write_sim("sr_p0_r0_c0_n0_ba", "ba", 7, signal=False)
        write_sim("sr_p0_r1_c0_n0_ab", "ab", 8, signal=True)
        write_sim("sr_p0_r1_c0_n0_ba", "ba", 7, signal=True)
        (outputs / "sr_p0_r2_c0_n0_ab").mkdir()             # started but no runs/ -> must be skipped
        idx = pd.DataFrame([
            dict(sim=s, pair=0, rho_target=rt, rho_realized=rt, cos_realized=rt,
                 binding_sep=1.0, concentration=1e-6, orn_noise=0.0)
            for s, rt in [("sr_p0_r0_c0_n0_ab", 0.0), ("sr_p0_r0_c0_n0_ba", 0.0),
                          ("sr_p0_r1_c0_n0_ab", 0.99), ("sr_p0_r1_c0_n0_ba", 0.99),
                          ("sr_p0_r2_c0_n0_ab", 0.99)]])

        # R2 odor_windows: settle offset is added to t_start only (t_end untouched); a
        # missing events.csv yields {} so an incomplete sim is skipped, not crashed.
        win = odor_windows(outputs / "sr_p0_r0_c0_n0_ab")
        empty = odor_windows(outputs / "does_not_exist")
        print(f"\n[R2] odor_windows — odorA={win.get('odorA')} (start+{SETTLE_MS:.0f}), "
              f"missing-csv -> {empty}")
        results["R2 odor_windows settle + missing-csv"] = (
            win.get("odorA") == (0.0 + SETTLE_MS, 3000.0) and empty == {})

        conds = {n: (m, xa, xb, pa, pb)
                 for n, m, xa, xb, pa, pb in iter_conditions(outputs, idx)}

        # R3 pooling: _ab/_ba collapse into one condition keyed by the shared stem; the
        # incomplete r2 sim (no runs/) is dropped.
        print(f"\n[R3] iter_conditions — groups={sorted(conds)} "
              f"(r2 incomplete sim dropped: {'sr_p0_r2_c0_n0' not in conds})")
        results["R3 pooling groups _ab/_ba, skips incomplete"] = (
            sorted(conds) == ["sr_p0_r0_c0_n0", "sr_p0_r1_c0_n0"])

        # R4 identity keying + position labels: odorA is always the odorA-window trial,
        # whatever time slot it occupied; counts and first/second labels pool correctly.
        ok_r4 = "sr_p0_r1_c0_n0" in conds
        if ok_r4:
            _, xa, xb, pa, pb = conds["sr_p0_r1_c0_n0"]
            xa_arr, xb_arr = np.array(xa), np.array(xb)
            # odorA carries the [3,2,1,...] glom-0..2 bump, odorB the glom-4..6 bump,
            # regardless of presentation order -> the means must separate on those gloms.
            a_peak = xa_arr.mean(0)[:3].sum() > xa_arr.mean(0)[4:7].sum()
            b_peak = xb_arr.mean(0)[4:7].sum() > xb_arr.mean(0)[:3].sum()
            ok_r4 = (len(xa) == 15 and len(xb) == 15
                     and pa == ["first"] * 8 + ["second"] * 7
                     and pb == ["second"] * 8 + ["first"] * 7
                     and a_peak and b_peak)
            print(f"\n[R4] identity keying — nA={len(xa)} nB={len(xb)} (exp 15 each); "
                  f"posA pooled={pa == ['first']*8 + ['second']*7}; "
                  f"odorA/B bumps on the right gloms={a_peak and b_peak}")
        results["R4 odor identity keying + position labels"] = ok_r4

        # R5 end-to-end: the planted signal must read as a clear signal and the null must
        # not be significantly above chance — driving the REAL decoder through the reader.
        sig = D.discriminate(*conds["sr_p0_r1_c0_n0"][1:5])
        nul = D.discriminate(*conds["sr_p0_r0_c0_n0"][1:5])
        print(f"\n[R5] end-to-end — SIGNAL AUC={sig[2]:.2f} CI[{sig[3]:.2f},{sig[4]:.2f}] "
              f"Pe={sig[1]:.2f} | NULL AUC={nul[2]:.2f} CI[{nul[3]:.2f},{nul[4]:.2f}] Pe={nul[1]:.2f}")
        results["R5 end-to-end signal>chance, null not above"] = (
            sig[3] > 0.5 and sig[2] > 0.9 and nul[3] <= 0.5)

    _report(results)
    return results


def _data_summary(rows):
    if not rows:
        print("\nno conditions found.")
        return
    sig = [r for r in rows if r["verdict"] == "SIGNAL"]
    same_bad = [r for r in rows if abs(r["same"] - CHANCE) > 0.12]
    flipped = [r for r in rows if (not np.isnan(r["p_pair"]))
               and (r["p_unp"] < 0.05) != (r["p_pair"] < 0.05)]
    print("\n" + "-" * 64)
    print(f"  conditions: {len(rows)} | PAIRED-permutation-significant (p<0.05): {len(sig)}")
    print(f"  same-odor controls off chance by >0.12: {len(same_bad)} (should be ~0)")
    print(f"  conditions where paired vs unpaired verdict disagrees: {len(flipped)}")
    print("  SIGNAL = observed AUC beats its PAIRED sign-flip null — the correct empirical")
    print("  chance reference for this matched design (Good 2005; Combrisson & Jerbi 2015).")
    print("  Paired-vs-unpaired agreement on the signal cells = the result is not an artifact")
    print("  of the pairing; disagreements are expected only at no-signal corners.")
    print("-" * 64)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("io")
    sub.add_parser("synthetic")
    d = sub.add_parser("data")
    d.add_argument("--outputs", default="outputs")
    d.add_argument("--index", default="../data_sr/sim_index.csv")
    args = ap.parse_args()
    if args.cmd == "io":
        run_io_selftest()
    elif args.cmd == "synthetic":
        run_synthetic()
    else:
        run_data(args.outputs, args.index)
