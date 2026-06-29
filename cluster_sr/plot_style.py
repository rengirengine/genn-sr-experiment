"""Shared plotting style for SR analysis figures.

This is deliberately small and conservative: readable fonts, thin axes, colorblind-safe
sequential palettes, high-resolution PNGs, and vector PDFs. It is only used by the
SR-specific plotting scripts in ``cluster_sr/``; Fantoni's original plotting modules under
``src/beegenn/plots`` are intentionally untouched.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np
import seaborn as sns

PUBLICATION_DPI = 450


def set_publication_style() -> None:
    """Apply a coherent publication-oriented Matplotlib/Seaborn style."""
    sns.set_theme(
        style="ticks",
        context="paper",
        rc={
            "figure.dpi": 150,
            "savefig.dpi": PUBLICATION_DPI,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.title_fontsize": 8,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.30,
            "lines.linewidth": 1.8,
            "lines.markersize": 4.5,
            "patch.linewidth": 0.7,
        },
    )
    mpl.rcParams.update({
        "pdf.fonttype": 42,      # editable text in Illustrator/Inkscape
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
    })


def save_publication_figure(fig, filename, *, dpi: int = PUBLICATION_DPI, pdf: bool = True,
                            **kwargs) -> list[Path]:
    """Save ``fig`` as a high-resolution PNG and, by default, a vector PDF.

    Returns the paths written so command-line drivers can report only files that were
    actually produced.
    """
    path = Path(filename)
    save_kwargs = {"bbox_inches": "tight", "facecolor": "white"}
    save_kwargs.update(kwargs)
    fig.savefig(path, dpi=dpi, **save_kwargs)
    written = [path]
    if pdf and path.suffix.lower() != ".pdf":
        pdf_path = path.with_suffix(".pdf")
        fig.savefig(pdf_path, dpi=dpi, **save_kwargs)
        written.append(pdf_path)
    return written


def sci_label(value: float, *, precision: int = 2) -> str:
    """Compact mathtext scientific notation, e.g. ``8×10^{-6}``."""
    x = float(value)
    if not np.isfinite(x):
        return "nan"
    if x == 0.0:
        return "0"
    exponent = int(np.floor(np.log10(abs(x))))
    coeff = x / (10 ** exponent)
    if np.isclose(coeff, 1.0, rtol=0, atol=10 ** -precision):
        return rf"$10^{{{exponent}}}$"
    if np.isclose(coeff, round(coeff), rtol=0, atol=10 ** -precision):
        coeff_s = str(int(round(coeff)))
    else:
        coeff_s = f"{coeff:.{precision}g}"
    return rf"${coeff_s}\times10^{{{exponent}}}$"
