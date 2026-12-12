"""Generate presentation-grade 'flex' figures (300 dpi) under outputs/presentation/.

Only two flexes are kept:
    flex2  banana editorial  -> outputs/presentation/flex2_banana_editorial.png
    flex6  VOI + S-curve     -> outputs/presentation/flex6_voi_and_scurve.png

Usage:
    uv run python scripts/generate_flex_figures.py            # flex2 + flex6
    uv run python scripts/generate_flex_figures.py --only 6   # replot flex6 only
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _ensure_pytensor_flag(key: str, value: str) -> None:
    # Project-local compiledir + long lock timeout (avoids global PyTensor lock contention).
    flags = os.environ.get("PYTENSOR_FLAGS", "")
    if f"{key}=" not in flags:
        os.environ["PYTENSOR_FLAGS"] = (
            f"{flags},{key}={value}" if flags else f"{key}={value}"
        )


_ensure_pytensor_flag("compiledir", (ROOT / ".pytensor_cache").as_posix())
_ensure_pytensor_flag("compile__timeout", "600")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

from _common import OUT, get_idata
from _editorial import PALETTE, apply_editorial_theme
from mcmc_pmb.field_cases import verify_field_case
from mcmc_pmb.forward_model import MaterialBalanceModel, prepare_production_dataset
from mcmc_pmb.mcmc import NUTSConfig
from mcmc_pmb.priors import PriorParameters
from mcmc_pmb.pymc_model import run_sampler
from mcmc_pmb.synthetic import make_scenarios

PRES_OUT = OUT / "presentation"
PRES_OUT.mkdir(parents=True, exist_ok=True)

apply_editorial_theme()

NAVY = PALETTE["hpd_68"]
ORANGE = PALETTE["pt_c"]
TEAL = PALETTE["pt_b"]
MAGENTA = PALETTE["accent"]
SKY = PALETTE["hpd_95"]
GOLD = PALETTE["pt_a"]


# =============================================================================
# FLEX 2: THE PHYSICS BEHIND THE BANANA (RIDGE <-> IDENTICAL PRESSURE CURVES)
# =============================================================================
def flex2():
    """Editorial redesign lives in plot_flex2_editorial.py (shared _editorial theme)."""
    from plot_flex2_editorial import plot_flex2_editorial

    plot_flex2_editorial()


# =============================================================================
# FLEX 6: SLICING THE BANANA (VOI) + INDUSTRY RESERVES S-CURVE (P90/P50/P10)
# =============================================================================
def flex6():
    """Left: Unified VOI banana-slicing visual. Right: Dake Field Reserves Exceedance S-Curve."""
    sc = make_scenarios()
    df_g, truth_g, pvt_g = sc["gas_cap"]
    mod_g = MaterialBalanceModel(pvt_params=pvt_g)
    ds_g = prepare_production_dataset(df_g)

    prior_loose = PriorParameters(
        mode="gas_cap",
        median_N=80.0,
        log_std_N=0.5,
        median_m=0.3,
        log_std_m=0.6,
        median_J=10.0,
        log_std_J=1.5,
        median_C=5e5,
        log_std_C=1.5,
        use_aquifer=True,
    )
    prior_goc = PriorParameters(
        mode="gas_cap",
        median_N=80.0,
        log_std_N=0.5,
        median_m=0.48,
        log_std_m=0.15,
        rho_log_N_m=-0.6,
        median_J=10.0,
        log_std_J=1.5,
        median_C=5e5,
        log_std_C=1.5,
        use_aquifer=True,
    )

    def _run_case(prior):
        def _b():
            r = run_sampler(
                NUTSConfig(n_samples=400, n_tune=400, n_chains=4, target_accept=0.90, random_seed=3),  # dense-mass: 0.90 suffices
                prior,
                ds_g,
                mod_g,
                sampler_type="nuts",
            )
            return r.idata, r.runtime_sec
        return _b

    # Loose case reuses generate_figures cache; tight case uses its own key
    # (median_m=0.48, log_std_m=0.15) so stale median_m=0.3 draws are not reused.
    id_lo = get_idata("fig3_gas_cap", _run_case(prior_loose))
    id_hi = get_idata("flex6_tight_goc_m048", _run_case(prior_goc))

    ver = verify_field_case()
    ds_f = prepare_production_dataset(ver["df"])
    prior_f = PriorParameters(
        mode="gas_cap",
        median_N=80.0,
        log_std_N=0.6,
        median_m=0.3,
        log_std_m=0.7,
        use_aquifer=False,
    )

    def _run_field():
        r = run_sampler(
            NUTSConfig(n_samples=400, n_tune=400, n_chains=4, target_accept=0.90, random_seed=4),
            prior_f,
            ds_f,
            ver["model"],
            sampler_type="nuts",
        )
        return r.idata, r.runtime_sec

    id_field = get_idata("fig5_field", _run_field)

    fig = plt.figure(figsize=(14, 6.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 0.28, 1.25], height_ratios=[0.28, 1.0], wspace=0.22, hspace=0.06)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)
    ax_scurve = fig.add_subplot(gs[:, 2])

    th_lo = id_lo.posterior["theta"].values.reshape(-1, 4)
    th_hi = id_hi.posterior["theta"].values.reshape(-1, 4)

    ax_main.scatter(th_lo[:, 0], th_lo[:, 1], s=10, alpha=0.25, color=SKY, label="Production data alone")
    ax_main.scatter(th_hi[:, 0], th_hi[:, 1], s=14, alpha=0.45, color=ORANGE, label="+ 1 GOC Log (m~0.48, log-sd 0.15)")
    ax_main.plot(100.0, 0.5, "*", color="k", ms=15, zorder=10, label="Truth")
    ax_main.set_xlim(30, 210)
    ax_main.set_ylim(0.05, 1.05)
    ax_main.set_xlabel("OOIP N [MMSTB]")
    ax_main.set_ylabel("Gas-Cap Ratio m [-]")
    ax_main.legend(loc="upper right", fontsize=9.5)

    # Top & Right collapsing marginals
    xn = np.linspace(30, 210, 300)
    ax_top.fill_between(xn, gaussian_kde(th_lo[:, 0])(xn), color=SKY, alpha=0.35)
    ax_top.plot(xn, gaussian_kde(th_lo[:, 0])(xn), color=NAVY, lw=2.0)
    ax_top.fill_between(xn, gaussian_kde(th_hi[:, 0])(xn), color=ORANGE, alpha=0.45)
    ax_top.plot(xn, gaussian_kde(th_hi[:, 0])(xn), color=ORANGE, lw=2.2)
    sd_cut = (1.0 - np.std(th_hi[:, 0]) / np.std(th_lo[:, 0])) * 100.0
    ax_top.set_title(f"Slicing the Banana: OOIP SD Cut by {sd_cut:.0f}%!", color=ORANGE)
    ax_top.set_yticks([])
    plt.setp(ax_top.get_xticklabels(), visible=False)

    ym = np.linspace(0.05, 1.05, 300)
    ax_right.fill_betweenx(ym, gaussian_kde(th_lo[:, 1])(ym), color=SKY, alpha=0.35)
    ax_right.plot(gaussian_kde(th_lo[:, 1])(ym), ym, color=NAVY, lw=2.0)
    ax_right.fill_betweenx(ym, gaussian_kde(th_hi[:, 1])(ym), color=ORANGE, alpha=0.45)
    ax_right.plot(gaussian_kde(th_hi[:, 1])(ym), ym, color=ORANGE, lw=2.2)
    ax_right.set_xticks([])
    plt.setp(ax_right.get_yticklabels(), visible=False)

    # Right panel: SPE-PRMS Exceedance S-Curve for Field Case
    Nf = np.sort(id_field.posterior["N"].values.reshape(-1))
    exc = 100.0 * (1.0 - np.arange(1, len(Nf) + 1) / len(Nf))
    p90, p50, p10 = np.percentile(Nf, [10, 50, 90])

    ax_scurve.plot(Nf, exc, color=NAVY, lw=3.2, label="Bayesian Exceedance S-Curve")
    ax_scurve.fill_between(Nf, exc, color=SKY, alpha=0.14)

    for val, prob, tag, col in [
        (p90, 90, f"P90 (Proved)\n{p90:.1f} MMSTB", TEAL),
        (p50, 50, f"P50 (Best)\n{p50:.1f} MMSTB", NAVY),
        (p10, 10, f"P10 (Upside)\n{p10:.1f} MMSTB", ORANGE),
    ]:
        ax_scurve.plot([Nf[0], val, val], [prob, prob, 0], color=col, ls="--", lw=1.6)
        ax_scurve.scatter([val], [prob], color=col, s=65, zorder=8)
        ax_scurve.annotate(
            tag,
            xy=(val, prob),
            xytext=(10, 6),
            textcoords="offset points",
            color=col,
            fontsize=9.5,
            fontweight="bold",
        )

    ho_N = ver["havlena_odeh"]["N"]
    nls_N = ver["nls"]["N"]
    ho_p = 100.0 * np.mean(Nf >= ho_N)
    nls_p = 100.0 * np.mean(Nf >= nls_N)
    ax_scurve.scatter(
        [ho_N], [ho_p], marker="X", s=140, color=MAGENTA, zorder=10, edgecolor="k",
        label=f"Havlena-Odeh ({ho_N:.1f} -> P{ho_p:.0f}, no error bar!)",
    )
    ax_scurve.scatter(
        [nls_N], [nls_p], marker="s", s=95, color=GOLD, zorder=10, edgecolor="k",
        label=f"NLS Point Est. ({nls_N:.1f} -> P{nls_p:.0f})",
    )
    ax_scurve.set_xlabel("Field OOIP N [MMSTB]")
    ax_scurve.set_ylabel("Probability of Exceeding N  [%]")
    ax_scurve.set_ylim(0, 103)
    ax_scurve.set_title("Dake Field Case: SPE-PRMS Reserves S-Curve")
    ax_scurve.legend(loc="lower left", fontsize=9.2, frameon=True)

    fig.suptitle(
        "From Posterior Geometry to Decision Value & Proved Reserves",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )
    fig.savefig(PRES_OUT / "flex6_voi_and_scurve.png", bbox_inches="tight")
    plt.close(fig)
    print("[saved] flex6_voi_and_scurve.png")

FUNCS = {2: flex2, 6: flex6}

if __name__ == "__main__":
    only = None
    if "--only" in sys.argv:
        only = [int(x) for x in sys.argv[sys.argv.index("--only") + 1].split(",")]
    for i in (only or list(FUNCS)):
        print(f"=== Running flex{i} ===")
        FUNCS[i]()
