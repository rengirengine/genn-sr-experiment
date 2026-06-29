#!/usr/bin/env python3
"""
Adversarial audits for the cluster_sr decoder. 

I synthesize PN-rate data to reproduce:
    (i)   large first>second order effect
    (ii)  firing rate that climbs with the noise level
    (iii) sparse Poisson counts
    (iv)  counterbalanced _ab/_ba pooling

and feed it through the *actual* (canon?) discriminate(). 

The decisive test is the NULL/identical odorA/odorB statistics. If discriminate still rises above chance when 'noise' grows, this proves that things went horribly.

Note: this is an early scratch audit kept for reference. The canonical, maintained
control suite is ``cluster_sr/validation.py`` (run ``validation.py synthetic``), which
exercises the same decoder with calibrated false-positive-rate checks.
"""
import sys
from pathlib import Path

import numpy as np

# Make the cluster_sr modules importable no matter the current working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cluster_sr"))
import discrimination as an  # noqa: E402

NG, RESP, PN, WIN = 160, 8, 5, 2.0 # glomeruli, responsive ones, PN/glom, window(s)
NOISE = [0.0, 0.5, 1.0, 1.4, 2.0, 4.0]
RATE  = [0.05, 0.5, 1.5, 2.5, 4.0, 7.0] # mean Hz of responsive gloms. RISES with noise
FIRST, SECOND = 1.8, 1.0 # order effect: first window fires 1.8x the second
N = 15 # trials per (odor, order) group (this is same as what I did with the pilot)


def profile(shift=0):
    p = np.zeros(NG)
    p[(np.arange(RESP) + shift) % NG] = 1.0  # glomeruli that odor drives
    return p


def draw(prof, rate, mult, n, rng):
    """n Poisson rate-vectors (Hz/PN), like analyze.rate_vector, at a given order mult."""
    lam = prof * rate * mult * WIN * PN      # expected spike count per a glomerulus
    counts = rng.poisson(np.maximum(lam, 1e-9), size=(n, NG))
    return counts / (PN * WIN)               # -> Hz per PN


def condition(profA, profB, rate, rng):
    """
    Build one counterbalanced condition (30 A-trials, 30 B-trials) and order labels.
    """
    Af, As = draw(profA, rate, FIRST, N, rng), draw(profA, rate, SECOND, N, rng)
    Bf, Bs = draw(profB, rate, FIRST, N, rng), draw(profB, rate, SECOND, N, rng)
    xa = list(np.r_[Af, As]); pa = ["first"] * N + ["second"] * N # (ab) + (ba)
    xb = list(np.r_[Bs, Bf]); pb = ["second"] * N + ["first"] * N     
    return xa, xb, pa, pb


def sweep(name, profA, profB, rng, single=True):
    print(f"\n{name}")
    print(f"  {'A':>5} {'meanHz':>7} {'AUC':>6} {'95% CI':>13} {'P_e':>5}  flags")
    for A, rate in zip(NOISE, RATE):
        xa, xb, pa, pb = condition(profA, profB, rate, rng)
        res = an.discriminate(xa, xb, pa, pb)
        mh = np.mean(xa + xb)
        if res is None:
            print(f"  {A:>5} {mh:>7.2f}    None"); continue
        dp, pe, a, lo, hi, n = res
        sig = "ABOVE chance" if lo > 0.5 else ("below" if hi < 0.5 else "~chance")
        print(f"  {A:>5} {mh:>7.2f} {a:>6.2f} [{lo:>5.2f},{hi:>5.2f}] {pe:>5.2f}  {sig}")


def sweep_mean(name, make_profB, seeds=60):
    """
    Average AUC per noise over many independent draws reveals the systematic bias.
    """
    print(f"\n{name}  (mean AUC over {seeds} seeds; reveals the true floor/trend)")
    print(f"  {'A':>5} " + " ".join(f"{a:>5}" for a in NOISE))
    means = []
    for A, rate in zip(NOISE, RATE):
        aucs = []
        for s in range(seeds):
            rng = np.random.default_rng(1000 + s)
            profB = make_profB(rng)
            xa, xb, pa, pb = condition(profile(0), profB, rate, rng)
            r = an.discriminate(xa, xb, pa, pb)
            if r is not None:
                aucs.append(r[2])
        means.append(np.mean(aucs))
    print("  mean: " + " ".join(f"{m:>5.2f}" for m in means))


def permutation_test(profA, profB, rate, rng, reps=300):
    """
    Real AUC vs AUC under shuffled odor labels at one noise level. 
    """
    xa, xb, pa, pb = condition(profA, profB, rate, rng)
    real = an.discriminate(xa, xb, pa, pb)[2]
    allx = np.array(xa + xb); pos = np.array(pa + pb); nA = len(xa)
    null = []
    for _ in range(reps):
        perm = rng.permutation(len(allx))
        xs, ps = allx[perm], pos[perm]
        r = an.discriminate(list(xs[:nA]), list(xs[nA:]), list(ps[:nA]), list(ps[nA:]))
        if r is not None:
            null.append(r[2])
    null = np.array(null)
    p = (np.sum(null >= real) + 1) / (len(null) + 1)
    print(f"\nPERMUTATION TEST (signal data, A=2.0): real AUC={real:.2f}  "
          f"shuffled-label AUC mean={null.mean():.2f} (95th pct={np.percentile(null,95):.2f})  "
          f"p={p:.3f}")


def weak_profB(rng):
    """ρ≈0.99-style weak signal. All 8 responsive gloms kept, scaled by a small fixed
    per-glomerulus factor near 1."""
    p = profile(0).copy()
    idx = np.flatnonzero(p)
    p[idx] *= (1.0 + rng.uniform(-0.15, 0.15, len(idx)))
    return p


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # NULL: odorA and odorB statistically identical -> must stay at chance
    sweep("NULL  (no odor difference; rate rises with noise + 1.8x order effect)",
          profile(0), profile(0), rng)
    sweep_mean("NULL floor", lambda r: profile(0))
    # WEAK: detectable only once spikes accumulate (the expected noise-enabled rise)
    sweep_mean("WEAK graded signal (~rho=0.99)", weak_profB)
    # STRONG: signal single draw and label-permutation null
    pB = profile(0).copy(); pB[RESP - 1] = 0.0; pB[RESP] = 1.0
    sweep("STRONG SIGNAL (one responsive glom on/off)", profile(0), pB, rng)
    permutation_test(profile(0), pB, 4.0, rng)
