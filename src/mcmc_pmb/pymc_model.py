"""PyMC model: LogNormal (N,m) [optional GOC rho], LogNormal J/C, inferred sigma/nu, t>0 likelihood."""
from __future__ import annotations
from typing import Any
import time, numpy as np, pymc as pm, pytensor.tensor as pt
from .forward_model import MaterialBalanceModel, ProductionDataset, prepare_production_dataset
from .mcmc import MetropolisHastingsResult
from .priors import PriorParameters

def n_free_vars(prior):
    n=1 if prior.mode=="undersaturated" else 2
    return n+(2 if prior.use_aquifer else 0)

def build_model(prior, dataset, model, *, likelihood=None, sigma_scale=None):
    prior.validate_for(model)
    ds=prepare_production_dataset(dataset); lik=likelihood or prior.likelihood; ss=float(sigma_scale or prior.sigma_scale)
    idx=ds.obs_indices
    with pm.Model() as pm_model:
        if prior.mode=="gas_cap":
            # Ancillary (non-centered) bivariate lognormal: marginally LogNormal(N), LogNormal(m), corr(logN,logm)=rho
            logN=pm.Normal("log_N", mu=np.log(prior.median_N), sigma=prior.log_std_N)
            z_m=pm.Normal("z_m", mu=0.0, sigma=1.0)
            zN=(logN-np.log(prior.median_N))/prior.log_std_N
            logm=pm.Deterministic("log_m", np.log(prior.median_m)+prior.log_std_m*(prior.rho_log_N_m*zN+np.sqrt(max(1-prior.rho_log_N_m**2,0.0))*z_m))
            N=pm.Deterministic("N", pt.exp(logN)); m=pm.Deterministic("m", pt.exp(logm))
        else:
            N=pm.LogNormal("N", mu=np.log(prior.median_N), sigma=prior.log_std_N)
            m=pm.Deterministic("m", pt.zeros(()))
        if prior.use_aquifer:
            J=pm.LogNormal("J", mu=np.log(prior.median_J), sigma=prior.log_std_J)
            C=pm.LogNormal("C", mu=np.log(prior.median_C), sigma=prior.log_std_C)
        else:
            J=pm.Deterministic("J", pt.zeros(())); C=pm.Deterministic("C", pt.full((),1e6))
        sigma=pm.HalfNormal("sigma", sigma=ss)
        pressures=model.symbolic_pressures(N,m,J,C,ds)
        pm.Deterministic("pressures", pressures)
        pm.Deterministic("theta", pt.stack([N,m,J,C]))
        y=ds.pressure_measured[idx]; mu=pressures[idx]
        if lik=="student_t":
            nu=pm.Deterministic("nu", 2.0+pm.Exponential("nu_minus_2", lam=1/10.0))
            pm.StudentT("obs", nu=nu, mu=mu, sigma=sigma, observed=y)
        elif lik=="normal":
            pm.Normal("obs", mu=mu, sigma=sigma, observed=y)
        else: raise ValueError(lik)
    return pm_model

# backward-compat name (sigma arg now interpreted as HalfNormal scale if given)
def _build_pymc_model(prior,dataset,model,sigma=None):
    return build_model(prior,dataset,model,sigma_scale=sigma)

def find_map(pm_model):
    with pm_model: return pm.find_MAP(progressbar=False)

def _theta_from_idata(idata):
    return idata.posterior["theta"].values  # (chain,draw,4) NEVER flattened for diagnostics

def run_sampler(config, prior, data, model, sigma=None, sampler_type="nuts"):
    ds=prepare_production_dataset(data)
    pm_model=build_model(prior,ds,model,sigma_scale=sigma)
    prior.validate_for(model)
    t0=time.time()
    with pm_model:
        if sampler_type=="nuts":
            config.validate()
            idata=pm.sample(draws=config.n_samples,tune=config.n_tune,chains=config.n_chains,target_accept=config.target_accept,max_treedepth=config.max_treedepth,random_seed=config.random_seed,progressbar=True,nuts_sampler="numpyro",return_inferencedata=True)
            burn_in=0; thinning=1
        elif sampler_type=="metropolis":
            nf=n_free_vars(prior)+1  # + inferred sigma (transformed space); config.validate(n_free=nf)
            S=np.diag(np.asarray(config.proposal_std,float)**2)
            step=pm.Metropolis(S=S,tune=config.use_adaptive,blocked=True)  # joint block; PyMC per-var splitting is broken with matrix S in this version pair
            idata=pm.sample(draws=config.n_iterations,tune=config.burn_in,chains=getattr(config,"n_chains",1),step=step,random_seed=config.random_seed,progressbar=True,discard_tuned_samples=True,return_inferencedata=True)
            burn_in=0; thinning=config.thinning
        else: raise ValueError(sampler_type)
        pm.compute_log_likelihood(idata)
        try: pm.sample_posterior_predictive(idata, extend_inferencedata=True, progressbar=False)
        except Exception as e: print(f"posterior_predictive skipped: {e}")
    runtime=time.time()-t0
    theta=_theta_from_idata(idata)  # chains retained
    raw_chain=theta.reshape(-1,4)  # flattened ONLY for legacy .chain convenience; idata retains chains & rejected repeats
    # acceptance: fraction of draws != previous draw within chain (retained repeats count as rejections)
    acc=[]
    for c in range(theta.shape[0]):
        a=np.any(theta[c,1:]!=theta[c,:-1],axis=1); acc.append(np.concatenate([[True],a]))
    accepted=np.concatenate(acc)
    # log posterior per draw (legacy): loglik + prior if available
    try: ll=idata.log_likelihood["obs"].sum(dim="obs_dim_0").values.reshape(-1)
    except Exception: ll=np.zeros(len(raw_chain))
    logpost=ll.copy()
    try:
        if hasattr(idata,"prior") and idata.prior is not None:
            pr=sum(idata.prior[v].values.reshape(-1) if idata.prior[v].shape[-1:]!=() else np.zeros(len(raw_chain)) for v in idata.prior.data_vars if v not in ("pressures","theta"))
            # prior group from pm logs transformed vars; best-effort only
            if len(pr)==len(ll): logpost=ll+pr
    except Exception: pass
    try: mp=find_map(pm_model)
    except Exception: mp=None
    return MetropolisHastingsResult(raw_chain=raw_chain,log_posteriors=logpost,accepted=accepted,burn_in=burn_in,thinning=thinning,idata=idata,map_estimate=mp,runtime_sec=runtime)

__all__=["build_model","_build_pymc_model","run_sampler","find_map","n_free_vars"]
