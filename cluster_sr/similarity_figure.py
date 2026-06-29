#!/usr/bin/env python3
"""Illustrative figure for the similarity grounding (sr_similarity.md).

Two panels, both built from the real odor constructor in gen_experiment.py:
  (A) the constructor hits its target — realized correlation rho vs requested rho;
  (B) why concentration is a difficulty axis — a saturating (Hill) receptor stage warps
      the similarity the network actually receives, even though the binding-vector
      similarity is concentration-invariant.

Writes ../sr_similarity.png and ../sr_similarity.pdf. NumPy + matplotlib + seaborn only
(runs locally).
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from odor_math import correlated_partner, pearson, random_odor
from plot_style import save_publication_figure, set_publication_style

K_HALF = 1e-4        # receptor half-activation drive (b*c at half occupancy); near the sweep
HILL = 1.0


def hill(drive):
    """Saturating receptor activation r in [0,1) for a binding drive b*c."""
    x = np.power(np.maximum(drive, 0.0), HILL)
    return x / (x + K_HALF ** HILL)


def panel_constructor(ax, rng):
    targets = np.linspace(0.0, 0.99, 12)
    realized = np.array([[pearson(b, correlated_partner(b, t, rng))
                          for b in [random_odor(rng) for _ in range(8)]]
                         for t in targets])
    ax.plot([0, 1], [0, 1], color="0.6", ls="--", lw=1, label="identity")
    ax.errorbar(targets, realized.mean(1), yerr=realized.std(1), fmt="o-",
                color=sns.color_palette("viridis_r")[1], capsize=3, lw=2)
    ax.set(xlabel="requested similarity ρ", ylabel="realized ρ (mean ± sd over 8 pairs)",
           title="A  the constructor hits its target", xlim=(-0.03, 1.03), ylim=(-0.03, 1.03))
    ax.legend(frameon=False, loc="upper left")


def panel_warping(ax, rng):
    concentrations = np.logspace(-7, -3, 40)
    rhos = [0.0, 0.7, 0.9, 0.99]
    for color, rho in zip(sns.color_palette("viridis_r", len(rhos)), rhos):
        b = random_odor(rng)
        partner = correlated_partner(b, rho, rng)
        # input discriminability proxy: Euclidean separation of the activation patterns
        sep = [np.linalg.norm(hill(b * c) - hill(partner * c)) for c in concentrations]
        ax.plot(concentrations, sep, "-", color=color, lw=2, label=f"ρ≈{rho:.2f}")
    ax.set_xscale("log")
    ax.set(xlabel="concentration $c$  (intensity axis)",
           ylabel=r"$\Vert r_A(c)-r_B(c)\Vert$   (input separation $\propto d'$)",
           title="B  concentration tunes input discriminability through the receptor nonlinearity")
    ax.axvspan(1e-6, 8e-6, color="0.85", zorder=0)          # the swept near-threshold window
    ax.legend(title="binding ρ", frameon=False, loc="upper left")


def main():
    set_publication_style()
    rng = np.random.default_rng(0)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    panel_constructor(axA, rng)
    panel_warping(axB, rng)
    sns.despine(fig)
    fig.tight_layout()
    out = Path(__file__).resolve().parent.parent / "sr_similarity.png"
    written = save_publication_figure(fig, out)
    print("wrote " + ", ".join(str(p) for p in written))


if __name__ == "__main__":
    main()
