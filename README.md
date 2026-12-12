# MCMC Probabilistic Material Balance (graduate-upgraded)

Probabilistic material balance (PMB) for OOIP `N` [MMSTB], gas-cap ratio `m`,
Fetkovich aquifer `J` [rb/day/psi] / `C` [rb/psi], with exact implicit-function
theorem (IFT) gradients, smooth-clamp analytical PVT, multi-chain NUTS (NumPyro/JAX) and
random-walk Metropolis, NLS+Laplace and Havlena-Odeh baselines.

## Quick start
```bash
uv run pytest -q                      # PVT / forward / IFT / NLS tests (+ slow NUTS smoke)
uv run pytest -m slow -q              # multi-chain NUTS smoke test only
uv run python scripts/generate_figures.py            # all 6 figures (cached MCMC in outputs/cache/)
uv run python scripts/generate_figures.py --only 1,3
uv run python scripts/generate_flex_figures.py            # presentation flex2 + flex6 only
uv run python scripts/generate_flex_figures.py --only 6   # replot flex6 (VOI tight prior: median_m=0.48, log_std_m=0.15)
uv run python main.py                 # end-to-end pipeline (gas-cap scenario, NUTS)
```

## Key design (no prior leakage, consistent units)
- **PVT** (`src/mcmc_pmb/pvt.py`): Standing (1947) `Bo/Rs` evaluated analytically (no spline)
  with a pressure-space softplus smooth clamp at `pb` (`delta_p`=20 psi when `pi>pb`, 0 when
  `pi==pb`): saturated branch at `smooth_min(p,pb)`, exponential compressibility on
  `smooth_max(p-pb,0)` — C-infinity, no overshoot above `Rsi`/`Bob`. Dranchuk-Abou-Kassem
  `Bg = 0.005035 z T_R/p` **[rb/scf]** is interpolated as a C2 cubic spline on `Eg=1/Bg`.
  Lab tables (`PVTEngine.from_table(...)` / `TabulatedPVT(bubble_point=...)`) use unmodified
  PCHIP split at `pb` for `Rs/Bo` below `pb` plus the same smooth join / `Eg` spline above.
- **Forward model** (`forward_model.py`): Fetkovich aquifer with step-average pressure
  `pbar=(p_{n-1}+p_n)/2`; safeguarded Newton (15 iters) on *detached* inputs, then exact
  IFT root `p_diff = p* - R_live/disconnected_grad(dR/dp)` with live `(N,m,J,C,p_prev,We_prev)`.
  `forward_components(theta, ds)` returns `(p, We, F, Eo, Eg, Efw)`; drive indices sum to 1.
- **Thermodynamic consistency**: `undersaturated` mode fixes `m=0` (requires `pi>pb`);
  `gas_cap` mode requires `pi=pb`. Priors are LogNormal (strictly positive), never centred
  on truth (e.g. median N=80 MMSTB, log-sd 0.5); optional GOC-coupled `rho(logN,logm)<=0`.
  Observation noise `sigma` is inferred (`HalfNormal`), likelihood over `t>0` only.
  `likelihood="student_t"` uses `nu=2+Exponential` (finite variance).
- **Diagnostics**: multi-chain `arviz.InferenceData` is never flattened for R-hat/ESS;
  rejected MH draws are retained. `summarize_chain` reports P10/P50/P90, HDI, R-hat,
  ESS-bulk/tail, MCSE, prior->posterior contraction and posterior z-scores.
- `vis_lag.ipynb` (fabricated EIV posterior) has been **removed**.

## Verification scenarios (`synthetic.make_scenarios`, Arps decline)
1. Undersaturated depletion: pi=3500, pb=2600, m=0, J=0
2. Saturated gas cap: pi=pb=3200, m=0.50, J=5, C=5e5
3. Infinite-acting aquifer: J=15, C=1e6 (JT/C=0.036, C weakly identified)
4. Finite aquifer: J=30, C=5e4 (JT/C=1.44, C identified; 5 psi gauge noise for the pair)

## Field benchmark
`data/field_case_dake_gascap.csv` + `src/mcmc_pmb/field_cases.py`: saturated gas-cap
benchmark in the Havlena & Odeh (1963, *SPEJ* 3(2):217-229) / Dake (1978, Ch.3) worked-example
form, with tabulated PVT (Standing/DAK at 180F, API 35, gamma_g 0.65). `verify_field_case()`
cross-checks the Havlena-Odeh straight line against the forward-model NLS fit
(HO: N≈50 MMSTB, m≈0.55, R²≈0.97; NLS: N≈57, m≈0.44, RMSE≈1.5 psi — HO biased by using
measured pressures on both axes, as expected).

## Figures (300 dpi, `outputs/`)
`fig1_pvt_validation.png`, `fig2_geometry_and_samplers.png` (+ `fig2_benchmark.csv`),
`fig3_regime_recovery_ppc.png`, `fig4_aquifer_identifiability.png`,
`fig5_field_validation_and_drives.png`, `fig6_voi_goc_prior.png`.
Presentation (`outputs/presentation/`, via `scripts/generate_flex_figures.py`):
`flex2_banana_editorial.png` (editorial redesign in `scripts/plot_flex2_editorial.py` +
`scripts/_editorial.py`) and `flex6_voi_and_scurve.png` (VOI banana-slicing with tight GOC
prior `median_m=0.48, log_std_m=0.15, rho=-0.6` + Dake field SPE-PRMS S-curve).
MCMC runs are cached as NetCDF under `outputs/cache/` (delete to regenerate).
