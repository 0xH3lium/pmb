"""PyMC model: LogNormal (N,m) [optional GOC rho], LogNormal J/C, inferred sigma/nu, t>0 likelihood."""
from __future__ import annotations
import os
# Must precede any jax import (pymc pulls jax in): expose 4 CPU devices so
# NumPyro "parallel" chains run concurrently instead of serially.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
from typing import Any
import time, numpy as np, pymc as pm, pytensor.tensor as pt
import xarray as xr
from scipy.stats import norm as _norm_dist, t as _t_dist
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
            # Reparameterize (J,C) -> (J, tau=C/J): fetkovich_we depends on J*dt/C=dt/tau,
            # so (logJ, log_tau) aligns with the aquifer time constant and removes the
            # J*C ridge. Ancillary construction preserves the *exact* original prior:
            # logJ~N(muJ,sJ), log_tau~N(muC-muJ, s_tau) with corr(logJ,log_tau)=-sJ/s_tau
            # implies logC=logJ+log_tau ~ N(muC,sC) independent of logJ.
            sJ,sC=float(prior.log_std_J),float(prior.log_std_C); s_tau=float(np.hypot(sJ,sC))
            rho_tau=-sJ/s_tau if s_tau>0 else 0.0
            logJ=pm.Normal("log_J", mu=np.log(prior.median_J), sigma=sJ)
            z_tau=pm.Normal("z_tau", mu=0.0, sigma=1.0)
            zJ=(logJ-np.log(prior.median_J))/sJ if sJ>0 else pt.zeros(())
            log_tau=pm.Deterministic("log_tau", (np.log(prior.median_C)-np.log(prior.median_J))+s_tau*(rho_tau*zJ+np.sqrt(max(1-rho_tau**2,0.0))*z_tau))
            J=pm.Deterministic("J", pt.exp(logJ)); C=pm.Deterministic("C", pt.exp(logJ+log_tau))
        else:
            J=pm.Deterministic("J", pt.zeros(())); C=pm.Deterministic("C", pt.full((),1e6))
        sigma=pm.HalfNormal("sigma", sigma=ss)
        pressures=model.symbolic_pressures(N,m,J,C,ds,use_aquifer=prior.use_aquifer)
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

def _add_loglik_ppd_numpy(idata, ds, prior, seed):
    """log_likelihood + posterior_predictive from posterior['pressures'] in <1ms.
    Replaces pm.compute_log_likelihood + pm.sample_posterior_predictive, each of
    which compiles a fresh PyTensor C graph and re-solves chains*draws forwards."""
    if "pressures" not in idata.posterior:
        return False
    idx=ds.obs_indices; mu=idata.posterior["pressures"].values[...,idx]
    sig=idata.posterior["sigma"].values[...,None]; y=ds.pressure_measured[idx]
    rng=np.random.default_rng(seed)
    if prior.likelihood=="student_t" and "nu" in idata.posterior:
        nu=idata.posterior["nu"].values[...,None]
        ll=_t_dist.logpdf(y,df=nu,loc=mu,scale=sig)
        obs_pp=mu+sig*rng.standard_t(df=np.broadcast_to(nu,mu.shape))
    else:
        ll=_norm_dist.logpdf(y,loc=mu,scale=sig)
        obs_pp=rng.normal(loc=mu,scale=sig)
    coords={d:idata.posterior.coords[d] for d in ("chain","draw") if d in idata.posterior.coords}
    def da(arr):
        nobs=len(idx)
        return xr.DataArray(arr,dims=["chain","draw","obs_dim_0"],coords={**coords,"obs_dim_0":np.arange(nobs)})
    idata.add_groups(log_likelihood={"obs":da(ll)},posterior_predictive={"obs":da(obs_pp)})
    return True

def run_sampler(config, prior, data, model, sigma=None, sampler_type="nuts", compute_map=None):
    ds=prepare_production_dataset(data)
    pm_model=build_model(prior,ds,model,sigma_scale=sigma)
    prior.validate_for(model)
    t0=time.time()
    with pm_model:
        if sampler_type=="nuts":
            config.validate()
            chain_method=getattr(config,"chain_method","parallel")
            if chain_method=="parallel":
                try:
                    import jax as _jax
                    if _jax.local_device_count()<config.n_chains: chain_method="vectorized"
                except Exception:
                    chain_method="vectorized"
            nuts_kwargs={"dense_mass":bool(getattr(config,"dense_mass",True)),"chain_method":chain_method}
            try:
                idata=pm.sample(draws=config.n_samples,tune=config.n_tune,chains=config.n_chains,target_accept=config.target_accept,max_treedepth=config.max_treedepth,random_seed=config.random_seed,progressbar=True,nuts_sampler="numpyro",nuts_sampler_kwargs=nuts_kwargs,return_inferencedata=True)
            except TypeError:
                # Older pymc/numpyro-adapter without nuts_sampler_kwargs: dense mass is
                # then unavailable, but sampling still works rather than crashing.
                print(f"warning: nuts_sampler_kwargs unsupported, ignoring {nuts_kwargs}")
                idata=pm.sample(draws=config.n_samples,tune=config.n_tune,chains=config.n_chains,target_accept=config.target_accept,max_treedepth=config.max_treedepth,random_seed=config.random_seed,progressbar=True,nuts_sampler="numpyro",return_inferencedata=True)
            burn_in=0; thinning=1
        elif sampler_type=="metropolis":
            nf=n_free_vars(prior)+1  # + inferred sigma (transformed space); config.validate(n_free=nf)
            S=np.diag(np.asarray(config.proposal_std,float)**2)
            step=pm.Metropolis(S=S,tune=config.use_adaptive,blocked=True)  # joint block; PyMC per-var splitting is broken with matrix S in this version pair
            idata=pm.sample(draws=config.n_iterations,tune=config.burn_in,chains=getattr(config,"n_chains",1),step=step,random_seed=config.random_seed,progressbar=True,discard_tuned_samples=True,return_inferencedata=True)
            burn_in=0; thinning=config.thinning
        else: raise ValueError(sampler_type)
        if not _add_loglik_ppd_numpy(idata,ds,prior,config.random_seed if isinstance(config.random_seed,(int,np.integer)) else 0):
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
    do_map=getattr(config,"compute_map",False) if compute_map is None else compute_map
    if do_map:
        try: mp=find_map(pm_model)
        except Exception: mp=None
    else:
        mp=None  # opt-in only: find_MAP compiles a separate gradient graph + BFGS, unused by callers
    return MetropolisHastingsResult(raw_chain=raw_chain,log_posteriors=logpost,accepted=accepted,burn_in=burn_in,thinning=thinning,idata=idata,map_estimate=mp,runtime_sec=runtime)

__all__=["build_model","_build_pymc_model","run_sampler","find_map","n_free_vars"]
