"""Editorial-grade (Nature/Economist style) theme for presentation figures.

Reusable across all flex plots: restrained palette, soft ink text, whisper
gridlines, exact HPD contours, analytical Gaussian ellipses.

Usage in a plotting script (before creating figures):

    from _editorial import PALETTE, apply_editorial_theme
    apply_editorial_theme()
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Ellipse

PALETTE = {
    "ink": "#1F2933",        # primary text (softer than #000)
    "muted": "#616E7C",      # secondary text, subtitles, leader lines
    "grid": "#E4E7EB",       # whisper-light gridlines
    "hpd_99": "#DCEAF5",     # 99% HPD fill
    "hpd_95": "#8CB8D8",     # 95% HPD fill
    "hpd_68": "#1D4E78",     # 68% HPD fill (hero)
    "accent": "#C44536",     # single warm accent (Laplace failure / inadmissible)
    "rose_bg": "#FBEAEA",    # soft inadmissible region wash
    # Restrained marker trio for the 3 ridge points
    "pt_a": "#8E44AD",       # muted plum
    "pt_b": "#1B7F6E",       # deep emerald (truth)
    "pt_c": "#D97706",       # warm amber
}


def apply_editorial_theme():
    sns.set_theme(
        style="ticks",
        rc={
            "figure.dpi": 300,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "text.color": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "axes.edgecolor": "#CBD2D9",
            "axes.linewidth": 0.9,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "axes.labelsize": 10.5,
            "axes.titlesize": 11.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": False,
            "legend.fontsize": 9.2,
        },
    )


def hpd_thresholds(density: np.ndarray, probs=(0.99, 0.95, 0.68)):
    """Exact Highest Posterior Density contour thresholds on a 2D grid."""
    flat = np.sort(density.ravel())[::-1]
    cdf = np.cumsum(flat)
    cdf /= cdf[-1]
    return [float(flat[np.searchsorted(cdf, p)]) for p in probs]


def add_laplace_ellipse(ax, mean, cov, prob=0.95, **kwargs):
    """Exact analytical chi-square Gaussian ellipse (2 DOF)."""
    chi2_val = -2.0 * np.log(1.0 - prob)  # 5.9915 for 95%
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = np.maximum(vals[order], 1e-18), vecs[:, order]
    angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2.0 * np.sqrt(chi2_val * vals)
    ell = Ellipse(xy=mean, width=w, height=h, angle=angle, **kwargs)
    ax.add_patch(ell)
    return ell


def editorial_header(fig, title, subtitle, x=0.07, y_title=0.945, y_sub=0.895):
    """Left-aligned editorial header: bold ink title + muted subtitle."""
    fig.text(
        x, y_title, title,
        fontsize=14, fontweight="bold", color=PALETTE["ink"], ha="left",
    )
    fig.text(
        x, y_sub, subtitle,
        fontsize=10, color=PALETTE["muted"], ha="left",
    )


def panel_title(ax, letter, text):
    """Nature-style panel label: 'a   Title' left-aligned, semibold."""
    ax.set_title(f"{letter}   {text}", loc="left", pad=10, fontweight="semibold")


def despine(*axes):
    for ax in axes:
        sns.despine(ax=ax, offset=6)
