"""Editorial-grade (Nature/Economist style) redesign of Flex 2 using Seaborn + Matplotlib.

Usage:
    uv run python scripts/plot_flex2_editorial.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _ensure_pytensor_flag(key: str, value: str) -> None:
    flags = os.environ.get("PYTENSOR_FLAGS", "")
    if f"{key}=" not in flags:
        os.environ["PYTENSOR_FLAGS"] = (
            f"{flags},{key}={value}" if flags else f"{key}={value}"
        )


# Project-local PyTensor compiledir + long lock timeout (see generate_flex_figures.py).
_ensure_pytensor_flag("compiledir", (ROOT / ".pytensor_cache").as_posix())
_ensure_pytensor_flag("compile__timeout", "600")

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pytensor import config as pt_config
from scipy.ndimage import zoom
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from _editorial import (
    PALETTE,
    add_laplace_ellipse,
    apply_editorial_theme,
    editorial_header,
    hpd_thresholds,
    panel_title,
)
from mcmc_pmb.forward_model import MaterialBalanceModel, prepare_production_dataset
from mcmc_pmb.frequentist import run_nls_laplace
from mcmc_pmb.pvt import MaterialBalancePVT
from mcmc_pmb.synthetic import generate_synthetic_dataset

OUT_DIR = ROOT / "outputs" / "presentation"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_flex2_editorial():
    apply_editorial_theme()

    # --- 1. Data & model ---
    pvt = MaterialBalancePVT(initial_pressure=3200.0, bubble_point=3200.0)
    df = generate_synthetic_dataset(
        pvt_params=pvt,
        true_N=100.0,
        true_m=0.5,
        aquifer_J=0.0,
        n_steps=20,
        measurement_noise=15.0,
        random_seed=11,
    )
    model = MaterialBalanceModel(pvt_params=pvt)
    ds = prepare_production_dataset(df)
    pred = lambda th: model.predict_pressures_numpy(np.asarray(th, float), ds)  # NumPy, no compile; batchable
    idx = ds.obs_indices
    y_obs = ds.pressure_measured[idx]
    y_true = df["Pressure_truth"].to_numpy()
    t = ds.time_days

    # --- 2. High-resolution exact posterior density (smooth via bicubic upsample) ---
    Ns_c = np.linspace(45.0, 195.0, 75)
    ms_c = np.linspace(0.02, 1.35, 70)
    # One batched NumPy solve for the whole 75x70 grid (was 5250 compiled calls).
    NN, MM = np.meshgrid(Ns_c, ms_c)
    _thetas = np.column_stack([NN.ravel(), MM.ravel(), np.zeros(NN.size), np.full(NN.size, 1e6)])
    _prs = model.predict_pressures_numpy(_thetas, ds)[:, idx]
    _ll = np.sum(norm.logpdf(y_obs[None, :], loc=_prs, scale=15.0), axis=1)
    _lp = (norm.logpdf(np.log(NN.ravel()), np.log(80.0), 0.5)
           + norm.logpdf(np.log(MM.ravel()), np.log(0.3), 0.6)
           - np.log(NN.ravel()) - np.log(MM.ravel()))
    Z_c = (_ll + _lp).reshape(len(ms_c), len(Ns_c))

    # Upsample smooth log-posterior 3x -> 225x210 for razor-sharp contours
    Z = zoom(Z_c, 3, order=3)
    Ns = np.linspace(Ns_c[0], Ns_c[-1], Z.shape[1])
    ms = np.linspace(ms_c[0], ms_c[-1], Z.shape[0])
    P = np.exp(Z - np.max(Z))
    t99, t95, t68 = hpd_thresholds(P, probs=(0.99, 0.95, 0.68))

    # Laplace baseline
    nls = run_nls_laplace(ds, model, initial={"N": 80.0, "m": 0.3}, names=("N", "m"))

    # --- 3. Pick 3 reservoirs along the exact ridge spine ---
    ridge_specs = [
        (68.0, PALETTE["pt_a"], "Small oil, large cap", (118, 1.05)),
        (100.0, PALETTE["pt_b"], "True reservoir", (142, 0.69)),
        (150.0, PALETTE["pt_c"], "Large oil, small cap", (158, 0.45)),
    ]
    ridge_pts = []
    for N_fix, col, label, text_xy in ridge_specs:
        if N_fix == 100.0:
            m_opt = 0.50
        else:
            res = minimize_scalar(
                lambda m: float(
                    np.sum(
                        (
                            pred(np.array([N_fix, m, 0.0, 1e6], pt_config.floatX))[idx]
                            - y_true[idx]
                        )
                        ** 2
                    )
                ),
                bounds=(0.01, 1.4),
                method="bounded",
            )
            m_opt = float(res.x)
        curve = pred(np.array([N_fix, m_opt, 0.0, 1e6], pt_config.floatX))
        ridge_pts.append((N_fix, m_opt, col, label, text_xy, curve))

    # --- 4. Layout: Left = Ridge | Right = Pressure + Δp strip ---
    fig = plt.figure(figsize=(12.2, 5.4))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.32, top=0.80, bottom=0.12, left=0.07, right=0.97)
    ax_ridge = fig.add_subplot(outer[0])

    right_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1], height_ratios=[2.7, 1.15], hspace=0.14
    )
    ax_p = fig.add_subplot(right_gs[0])
    ax_dp = fig.add_subplot(right_gs[1], sharex=ax_p)

    # --- Left Panel: Smooth HPD Contours on Pure White ---
    ax_ridge.contourf(
        Ns,
        ms,
        P,
        levels=[t99, t95, t68, P.max() * 1.01],
        colors=[PALETTE["hpd_99"], PALETTE["hpd_95"], PALETTE["hpd_68"]],
        antialiased=True,
        zorder=2,
    )
    ax_ridge.contour(
        Ns,
        ms,
        P,
        levels=[t95],
        colors=[PALETTE["hpd_68"]],
        linewidths=0.9,
        alpha=0.65,
        zorder=3,
    )

    # Soft inadmissible region m < 0
    ax_ridge.axhspan(-0.22, 0.0, color=PALETTE["rose_bg"], zorder=1)
    ax_ridge.axhline(0.0, color=PALETTE["accent"], lw=1.0, alpha=0.8, zorder=4)
    ax_ridge.text(
        50,
        -0.12,
        "Physically inadmissible region  (m < 0)",
        color=PALETTE["accent"],
        fontsize=8.8,
        style="italic",
        va="center",
    )

    # Analytical Laplace 95% ellipse
    add_laplace_ellipse(
        ax_ridge,
        mean=(nls["N"], nls["m"]),
        cov=nls["cov"][:2, :2],
        prob=0.95,
        facecolor="none",
        edgecolor=PALETTE["accent"],
        ls=(0, (5, 3)),
        lw=1.7,
        zorder=5,
    )
    ax_ridge.annotate(
        "Laplace 95% ellipse\n(misses curvature, spills to m < 0)",
        xy=(149, 0.04),
        xytext=(55, 0.14),
        fontsize=8.6,
        color=PALETTE["accent"],
        ha="left",
        va="center",
        arrowprops=dict(
            arrowstyle="-", color=PALETTE["accent"], lw=0.9, connectionstyle="arc3,rad=0.14"
        ),
        zorder=8,
    )

    # Subtle HPD key in upper right corner (clean micro-legend, zero border)
    ax_ridge.text(
        191,
        1.27,
        "Exact posterior\n68% / 95% / 99% HPD",
        ha="right",
        va="top",
        fontsize=8.5,
        color=PALETTE["hpd_68"],
    )

    # Clean circular markers + leader lines placed in pure white space (zero collisions)
    for Nv, mv, col, lab, (tx, ty), _ in ridge_pts:
        ax_ridge.scatter(
            [Nv],
            [mv],
            s=72,
            color=col,
            edgecolor="white",
            linewidth=1.8,
            zorder=9,
        )
        ax_ridge.annotate(
            f"{lab}\nN = {Nv:.0f} MMSTB, m = {mv:.2f}",
            xy=(Nv, mv),
            xytext=(tx, ty),
            fontsize=8.6,
            color=PALETTE["ink"],
            ha="left",
            va="center",
            arrowprops=dict(
                arrowstyle="-", color=PALETTE["muted"], lw=0.85, shrinkA=3, shrinkB=6
            ),
            zorder=10,
        )
        # Tiny colored dot accent next to label text
        ax_ridge.scatter([tx - 3.5], [ty + 0.032], s=26, color=col, zorder=11)

    ax_ridge.set_xlim(45, 195)
    ax_ridge.set_ylim(-0.22, 1.33)
    ax_ridge.set_xlabel("Original oil in place, N  (MMSTB)")
    ax_ridge.set_ylabel("Gas-cap ratio, m  (dimensionless)")
    panel_title(ax_ridge, "a", "Curved posterior ridge vs. Gaussian approximation")

    # --- Right Top Panel: Pressure Histories ---
    ax_p.fill_between(
        t,
        y_true - 30.0,
        y_true + 30.0,
        color="#CBD2D9",
        alpha=0.38,
        lw=0,
        label=r"$\pm 2\sigma$ gauge noise ($\pm 30$ psi)",
    )
    ax_p.scatter(
        t[idx],
        ds.pressure_measured[idx],
        s=26,
        color=PALETTE["ink"],
        edgecolor="white",
        linewidth=0.6,
        zorder=7,
        label="Measured BHP gauges",
    )
    for Nv, mv, col, lab, _, curve in ridge_pts:
        ax_p.plot(
            t,
            curve,
            color=col,
            lw=2.0 if Nv == 100.0 else 1.7,
            ls="-" if Nv == 100.0 else "--",
            alpha=0.92,
            zorder=6 if Nv == 100.0 else 5,
            label=f"N = {Nv:.0f}, m = {mv:.2f}",
        )

    ax_p.set_ylabel("Reservoir pressure  (psia)")
    panel_title(ax_p, "b", "Forward pressure response of the three models")
    ax_p.legend(loc="upper right", ncol=1, handlelength=2.2)
    plt.setp(ax_p.get_xticklabels(), visible=False)

    # --- Right Bottom Panel: Difference from Truth (The Visual Proof!) ---
    ax_dp.axhspan(-30.0, 30.0, color="#CBD2D9", alpha=0.28, lw=0)
    ax_dp.axhline(0.0, color=PALETTE["muted"], lw=0.8, ls=":")
    ax_dp.scatter(
        t[idx],
        ds.pressure_measured[idx] - y_true[idx],
        s=20,
        color=PALETTE["ink"],
        alpha=0.75,
        zorder=4,
    )
    max_diff = 0.0
    for Nv, mv, col, _, _, curve in ridge_pts:
        diff = curve - y_true
        max_diff = max(max_diff, float(np.max(np.abs(diff))))
        ax_dp.plot(
            t,
            diff,
            color=col,
            lw=1.8 if Nv == 100.0 else 1.6,
            ls="-" if Nv == 100.0 else "--",
            zorder=6,
        )

    ax_dp.text(
        1480,
        -27,
        f"Max separation: {max_diff:.1f} psi  (noise SD = 15 psi)",
        fontsize=8.4,
        color=PALETTE["muted"],
        va="center",
    )
    ax_dp.set_ylim(-36, 36)
    ax_dp.set_yticks([-30, 0, 30])
    ax_dp.set_xlabel("Production time  (days)")
    ax_dp.set_ylabel(r"$\Delta p$ vs. truth  (psi)")

    sns.despine(ax=ax_ridge, offset=6)
    sns.despine(ax=ax_p, offset=6)
    sns.despine(ax=ax_dp, offset=6)

    # --- Editorial Left-Aligned Header (Title + Muted Subtitle) ---
    editorial_header(
        fig,
        "Equifinality in material balance: 2.2x different reserves hide inside gauge noise",
        "Gas-cap reservoir (true N = 100 MMSTB, m = 0.50, sigma = 15 psi). "
        "Gaussian Laplace misses the curved manifold and leaks into m < 0.",
    )

    out_path = OUT_DIR / "flex2_banana_editorial.png"
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    plot_flex2_editorial()
