"""End-to-end pipeline (new API): non-cheating priors, inferred sigma, multi-chain NUTS/MH."""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd, arviz as az
from .analysis import make_diagnostics, plot_posterior_predictive, plot_probabilistic_drive_indices, summarize_chain, plot_N_m_joint, plot_N_m_J_3d
from .forward_model import MaterialBalanceModel, prepare_production_dataset
from .mcmc import MetropolisHastingsConfig, NUTSConfig
from .priors import PriorParameters
from .priors import volumetric_N_mmstb
from .pvt import MaterialBalancePVT
from .synthetic import make_scenarios
from .pymc_model import run_sampler

def main(sampler="nuts", scenario="gas_cap", n_samples=500, n_tune=500) -> None:
    root=Path(__file__).resolve().parents[2]; out=root/"outputs"; out.mkdir(exist_ok=True)
    scenarios=make_scenarios(); df,truth,pvt=scenarios[scenario]
    model=MaterialBalanceModel(pvt_params=pvt); ds=prepare_production_dataset(df)
    mode="undersaturated" if scenario=="undersaturated_depletion" else "gas_cap"
    use_aq=truth["J"]>0
    prior=PriorParameters(mode=mode, median_N=80.0, log_std_N=0.5, median_m=0.3, log_std_m=0.6,
                          median_J=10.0, log_std_J=1.5, median_C=5e5, log_std_C=1.5, use_aquifer=use_aq)
    if sampler.lower()=="nuts":
        config=NUTSConfig(n_samples=n_samples,n_tune=n_tune,n_chains=4,target_accept=0.9)
    else:
        proposal_std=tuple([0.1,0.2]+([0.3,0.3] if use_aq else [])+[0.2])
        config=MetropolisHastingsConfig(n_iterations=4000,burn_in=1500,proposal_std=proposal_std,use_adaptive=True)
    result=run_sampler(config,prior,ds,model,sampler_type=sampler.lower())
    if result.idata is not None: result.idata.to_netcdf(out/"idata.nc")
    summ=summarize_chain(result.idata,truth=truth,prior=prior,runtime_sec=result.runtime_sec)
    summ.to_csv(out/"summary.csv",index=False); print(summ.to_string()); print("health",summ.attrs.get("meta"))
    make_diagnostics(result.idata,out,runtime_sec=result.runtime_sec) if False else make_diagnostics(result.idata,out)
    plot_posterior_predictive(result.idata,model,ds,out)
    plot_probabilistic_drive_indices(result.idata,model,ds,out)
    try: plot_N_m_joint(result.idata,out)
    except Exception as e: print("joint plot skipped",e)
    print(f"sampler={sampler} runtime={result.runtime_sec:.1f}s acceptance={result.acceptance_rate:.3f}")

if __name__=="__main__":
    import sys; main(sys.argv[1] if len(sys.argv)>1 else "nuts")
