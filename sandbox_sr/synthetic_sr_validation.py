"""
Odor discrimination analysis on synthetic data.

Two odors are encoded as populations of noisy threshold units.
Sub-threshold discriminability should peak at a non-zero noise level.
You can just replace make_trials() with actual RN firing-rate vectors to run the same analysis on simulation output.
"""

import numpy as np
from scipy.special import ndtr # standard normal CDF
import matplotlib.pyplot as plt

threshold = 1.0
odor_scale = 0.10 # spread of drive of glomeruli
n_glom = 160
n_pool = 200 # neurons x time-bins averaged in one rate estimate


def make_odor_pair(rho, margin, rng):
    a = rng.standard_normal(n_glom)
    b = rng.standard_normal(n_glom)
    b = rho * a + np.sqrt(1 - rho ** 2) * b # now corr(a, b) ~ rho
    base = threshold - margin
    return base + odor_scale * a, base + odor_scale * b


def make_trials(drive, noise, n_trials, rng):
    # use pooled firing rate of the threshold units, one value per glomerulus
    p = ndtr((drive - threshold) / noise)
    return np.array([rng.binomial(n_pool, p) / n_pool for _ in range(n_trials)])


def matched_filter(xa, xb, shrink=0.2):
    # Fisher LDA direction. Shrink the covariance because we have far more
    # glomeruli than trials (p >> n)
    mu_a, mu_b = xa.mean(0), xb.mean(0)
    cov = np.cov(np.vstack([xa - mu_a, xb - mu_b]), rowvar=False)
    cov = (1 - shrink) * cov + shrink * np.trace(cov) / len(cov) * np.eye(len(cov))
    w = np.linalg.solve(cov, mu_a - mu_b)
    bias = -0.5 * w @ (mu_a + mu_b)
    return w, bias


def cross_val(xa, xb, k=5, rng=None):
    # k-fold; return held-out decision values (> 0 votes A, < 0 votes B)
    rng = rng or np.random.default_rng()
    fa = rng.integers(0, k, len(xa))
    fb = rng.integers(0, k, len(xb))
    da, db = np.empty(len(xa)), np.empty(len(xb))
    for f in range(k):
        w, bias = matched_filter(xa[fa != f], xb[fb != f])
        da[fa == f] = xa[fa == f] @ w + bias
        db[fb == f] = xb[fb == f] @ w + bias
    return da, db


def d_prime(a, b):
    spread = np.sqrt(0.5 * (a.var() + b.var()))
    return (a.mean() - b.mean()) / max(spread, 1e-9)


def error_rate(a, b):
    # Count threshold ties as half-errors; sparse synthetic counts can otherwise make an
    # all-tie no-information condition look artificially perfect.
    return 0.5 * (np.mean((a < 0)+ 0.5 * (a == 0)) +
                  np.mean((b > 0) + 0.5 * (b == 0)))


def auc(a, b):
    # P(score_A > score_B) + 0.5 P(tie), matching ROC AUC's tie convention.
    bs = np.sort(b)
    less = np.searchsorted(bs, a, side="left")
    leq = np.searchsorted(bs, a, side="right")
    return float((less + 0.5 * (leq - less)).sum() / (len(a) * len(b)))


def bits(pe):
    pe = min(max(pe, 1e-12), 1 - 1e-12)
    return 1 + pe * np.log2(pe) + (1 - pe) * np.log2(1 - pe)


def bootstrap_d_prime(a, b, n=400, rng=None):
    rng = rng or np.random.default_rng()
    vals = [d_prime(a[rng.integers(0, len(a), len(a))],
                    b[rng.integers(0, len(b), len(b))] ) for _ in range(n)]
    return np.percentile(vals, [2.5, 50, 97.5])


def sweep(rho, margin, noise_levels, n_trials=120, seed=0):
    rng = np.random.default_rng(seed)
    drive_a, drive_b = make_odor_pair(rho,  margin, rng)
    realized = np.corrcoef(drive_a, drive_b)[0, 1]
    print(f"\nrho ~ {realized:.3f}, margin = {margin:+.2f}")
    print(f"{'noise':>7}{'d_prime':>9}{'P_e':>7}{'AUC':>7}{'bits':>7}")

    lo, mid, hi = [], [], []
    for noise in noise_levels:
        xa = make_trials(drive_a, noise, n_trials, rng)
        xb = make_trials(drive_b, noise, n_trials, rng)
        da, db = cross_val(xa, xb, rng=rng)
        pe = error_rate(da, db)
        print(f"{noise:7.2f}{d_prime(da, db):9.2f}{pe:7.2f}{auc(da, db):7.2f}{bits(pe):7.2f}")
        l, m, h = bootstrap_d_prime(da, db, rng=rng)
        lo.append(l)
        mid.append(m)
        hi.append(h)
    return np.array(lo), np.array(mid), np.array(hi)


def main():
    rho = 0.96
    noise_levels = np.linspace(0.1, 3.0, 16)

    plt.figure(figsize=(6, 4))
    for margin, label in [(0.6, "sub-threshold (expect SR peak)"),
                          (0.0, "at-threshold (control)")]:
        lo, mid, hi = sweep(rho, margin,  noise_levels)
        plt.plot(noise_levels, mid, "o-", label=label)
        plt.fill_between(noise_levels, np.clip(lo, 1e-2, None), hi, alpha=0.2)
        peak = int(np.argmax(mid))
        interior = 0 < peak < len(mid) - 1
        print(f"  best d' at noise {noise_levels[peak]:.2f}, interior peak: {interior}")

    plt.yscale("log")
    plt.xlabel("injected noise (std)")
    plt.ylabel("d' (log scale)")
    plt.title(f"SR pipeline check (rho ~ {rho})")
    plt.legend()
    plt.tight_layout()
    plt.savefig("sr_synthetic_validation.png", dpi=150)
    print("\nsaved sr_synthetic_validation.png")


if __name__ == "__main__":
    main()