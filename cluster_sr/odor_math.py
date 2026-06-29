"""Odor-vector construction and similarity helpers for the SR experiment.

The headline generator, the similarity figure, and config audits all need to agree on
what an "odor" is. Keeping the math here avoids copy/paste drift. The functions are
deliberately small and NumPy-only so they run locally on the Mac and inside the cluster
image.

Important reproducibility note
------------------------------
``random_odor`` and ``correlated_partner`` are used by ``gen_experiment.py``. Their RNG
draw order and floating-point operations determine every generated protocol. If you
change them, existing cluster outputs are no longer tied to the regenerated configs.
Run the manifest/byte-diff checks in the runbook before reusing any previous output.
"""

from __future__ import annotations

import numpy as np

from constants import N_GLOM, PEAK_BINDING


def _odor_vector(x, label="odor"):
    """Validate an odor binding vector without changing valid generated values."""
    arr = np.asarray(x, float)
    if arr.shape != (N_GLOM,):
        raise ValueError(f"{label} must have shape ({N_GLOM},), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN/Inf")
    return arr


def _odor_pair(a, b):
    a = _odor_vector(a, "odor a")
    b = _odor_vector(b, "odor b")
    return a, b


def gaussian_bump(midpoint, sigma):
    """Unit-peak Gaussian bump over the glomerular ring (circular distance)."""
    if sigma <= 0 or not np.isfinite(sigma):
        raise ValueError(f"sigma must be positive and finite, got {sigma!r}")
    i = np.arange(N_GLOM)
    d = np.abs(i - midpoint)
    d = np.minimum(d, N_GLOM - d)
    return np.exp(-(d ** 2) / (2 * sigma ** 2))


def random_odor(rng):
    """Random Gaussian binding vector with a fixed peak.

    Only spatial identity (position/width and the partner perturbation) varies across
    pairs; intensity is controlled exclusively by concentration.
    """
    sigma = max(float(rng.normal(3.0, 0.5)), 1.5)
    return gaussian_bump(rng.integers(N_GLOM), sigma) * PEAK_BINDING


def pearson(a, b):
    """Population-vector correlation of two binding patterns."""
    a, b = _odor_pair(a, b)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def cosine(a, b):
    """Cosine overlap of two raw, non-negative binding vectors."""
    a, b = _odor_pair(a, b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / (denom + 1e-12)) if denom > 0 else float("nan")


def correlated_partner(base, rho, rng):
    """Build a non-negative partner odor with corr(base, partner) approximately ``rho``.

    A perturbation orthogonal to the mean-centred base vector is scaled by bisection.
    Because the result is clipped to non-negative values, the realized correlation is
    measured after clipping and the scale is adjusted to hit the requested target. The
    partner is finally rescaled to the shared fixed peak so discrimination is about the
    spatial pattern, not total activity.
    """
    base = _odor_vector(base, "base odor")
    rho = float(rho)
    if not np.isfinite(rho) or rho < 0.0 or rho > 1.0:
        raise ValueError(f"rho must be finite and in [0, 1], got {rho!r}")
    if base.std() == 0:
        raise ValueError("base odor must have non-zero variance")

    centered = base - base.mean()
    direction = rng.standard_normal(N_GLOM)
    direction -= direction.mean()
    direction -= (direction @ centered) / (centered @ centered + 1e-12) * centered
    direction /= direction.std() + 1e-12
    scale = base.std() + 1e-12

    def realized(t):
        partner = np.clip(base + t * scale * direction, 0.0, None)
        return float(np.corrcoef(base, partner)[0, 1])

    lo, hi = 0.0, 50.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if realized(mid) > rho:
            lo = mid
        else:
            hi = mid

    partner = np.clip(base + 0.5 * (lo + hi) * scale * direction, 0.0, None)
    peak = float(partner.max())
    return partner / peak * PEAK_BINDING if peak > 0 else partner
