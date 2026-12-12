"""Multi-chain ArviZ diagnostics, dual-band PPC, probabilistic drive indices via forward_components."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Optional, Sequence
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
import numpy as np, pandas as pd, arviz as az
import pytensor.tensor as pt
from pytensor import config as pt_config, function
from .forward_model import ProductionDataset, prepare_production_dataset

COLORS={"data":"#222222","median":"#0072B2","epi":"#56B4E9","pred":"#D55E00","resid":"#CC79A7"}
def _style():
    plt.rcParams.update({"figure.dpi":300,"font.family":"sans-serif","axes.linewidth":1.1,"axes.grid":True,"grid.alpha":0.3,"legend.frameon":False,"font.size":10})

def _to_idata(chain_or_idata, names=("N","m","J","C")):
    if hasattr(chain_or_idata,"posterior"): return chain_or_idata
    a=np.asarray(chain_or_idata); return az.from_dict(posterior={n:a[None,:,i] for i,n in enumerate(names[:a.shape[1]])})

def _prior_var(prior):
    if prior is None: return {}
    out={}
    for name,med,ls in [("N",prior.median_N,prior.log_std_N),("m",prior.median_m if prior.mode=="gas_cap" else 0,prior.log_std_m),("J",prior.median_J,prior.log_std_J),("C",prior.median_C,prior.log_std_C)]:
        out[name]=(np.exp(ls**2)-1)*np.exp(2*np.log(med)+ls**2) if med>0 else 0.0
    return out

def summarize_chain(chain_or_idata, parameter_names=("N","m","J","C"), map_estimate=None, truth=None, prior=None, runtime_sec=None):
    idata=_to_idata(chain_or_idata,parameter_names)
    avail=[v for v in parameter_names if v in idata.posterior]
    summ=az.summary(idata,var_names=avail,kind="all",hdi_prob=0.95)
    rows=[]
    pv=_prior_var(prior)
    for v in avail:
        x=idata.posterior[v].values.reshape(-1); r=summ.loc[v]
        row={"parameter":v,"mean":float(np.mean(x)),"sd":float(np.std(x,ddof=1)),"P10":float(np.percentile(x,10)),"P50":float(np.percentile(x,50)),"P90":float(np.percentile(x,90)),
             "hdi_5%":float(r.get("hdi_2.5%",r.get("hdi_5%",np.percentile(x,2.5)))),"hdi_95%":float(r.get("hdi_97.5%",r.get("hdi_95%",np.percentile(x,97.5)))),
             "r_hat":float(r.get("r_hat",np.nan)),"ess_bulk":float(r.get("ess_bulk",np.nan)),"ess_tail":float(r.get("ess_tail",np.nan)),"mcse_mean":float(r.get("mcse_mean",np.nan))}
        if v in pv and pv[v]>0 and np.var(x)>0: row["prior_post_contraction"]=1-float(np.var(x,ddof=1))/pv[v]
        if truth is not None and v in truth: row["posterior_z"]=(row["mean"]-float(truth[v]))/row["sd"] if row["sd"]>0 else np.nan; row["truth"]=float(truth[v])
        rows.append(row)
    df=pd.DataFrame(rows)
    meta={}
    try: meta["divergences"]=int(idata.sample_stats["diverging"].values.sum())
    except Exception: meta["divergences"]=None
    meta["runtime_sec"]=runtime_sec
    if runtime_sec: df["ess_per_sec"]=df["ess_bulk"]/float(runtime_sec)
    df.attrs["meta"]=meta
    return df

def chain_health(idata, runtime_sec=None):
    out={}
    try: out["divergences"]=int(idata.sample_stats["diverging"].values.sum())
    except Exception: out["divergences"]=None
    try: out["bfmi_min"]=float(az.bfmi(idata).min())
    except Exception: out["bfmi_min"]=None
    out["runtime_sec"]=runtime_sec
    return out

def estimate_map(chain,log_posteriors): return np.asarray(chain)[int(np.argmax(log_posteriors))]

def make_diagnostics(chain_or_idata, output_dir, log_posteriors=None, map_estimate=None, parameter_names=("N","m","J","C")):
    _style(); output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    idata=_to_idata(chain_or_idata,parameter_names)
    axes=az.plot_trace(idata,var_names=[v for v in parameter_names if v in idata.posterior],compact=False)
    fig=axes.flatten()[0].figure; fig.suptitle("Trace & marginals (multi-chain)",y=1.02); fig.savefig(output_dir/"trace_plots.png",bbox_inches="tight"); plt.close(fig)
    ax=az.plot_pair(idata,var_names=[v for v in parameter_names if v in idata.posterior],kind="kde",marginals=True,point_estimate="median")
    plt.gcf().suptitle("Joint posterior"); plt.gcf().savefig(output_dir/"joint_density_contours.png",bbox_inches="tight"); plt.close("all")
    az.plot_posterior(idata,hdi_prob=0.95,point_estimate="mean"); plt.gcf().savefig(output_dir/"posterior_marginals.png",bbox_inches="tight"); plt.close("all")
    if log_posteriors is not None:
        fig,ax=plt.subplots(figsize=(10,4)); ax.plot(log_posteriors,lw=0.5,color="gray"); ax.set_xlabel("draw"); ax.set_ylabel("log posterior"); fig.savefig(output_dir/"log_posterior_convergence.png",bbox_inches="tight"); plt.close(fig)

def _flat_indices(n, max_n, rng):
    if n>max_n: return np.sort(rng.choice(n,max_n,replace=False))
    return np.arange(n)

def _draws_theta(chain_or_idata, max_n=300, rng=None):
    arr,idata,_=_draws_theta_idx(chain_or_idata,max_n,rng); return arr, idata

def _draws_theta_idx(chain_or_idata, max_n=300, rng=None):
    """Theta subsample + flat (chain-major) indices into the full posterior, so
    pressures/sigma/ppd rows can be picked with the *same* draws."""
    idata=_to_idata(chain_or_idata) if hasattr(chain_or_idata,"posterior") or isinstance(chain_or_idata,np.ndarray) else None
    if idata is not None and "theta" in idata.posterior: arr=idata.posterior["theta"].values.reshape(-1,4)
    elif idata is not None: arr=np.column_stack([idata.posterior[v].values.reshape(-1) for v in ["N","m","J","C"] if v in idata.posterior])
    else: arr=np.asarray(chain_or_idata)
    rng=rng or np.random.default_rng(0)
    idx=_flat_indices(len(arr),max_n,rng)
    return arr[idx], idata, idx

def posterior_predictive_bands(chain_or_idata, model, dataset, max_curves=300):
    ds=prepare_production_dataset(dataset); theta,idata,flat=_draws_theta_idx(chain_or_idata,max_curves)
    # Reuse posterior['pressures'] (already the exact forward solve per draw) when
    # present; only fall back to re-solving (NumPy, batched) for bare chains.
    if idata is not None and "pressures" in idata.posterior:
        preds=idata.posterior["pressures"].values.reshape(-1,idata.posterior["pressures"].values.shape[-1])[flat]
    else:
        preds=model.predict_pressures_numpy(theta,ds)
    epi_lo,epi_hi=np.percentile(preds,2.5,axis=0),np.percentile(preds,97.5,axis=0)
    pred=None
    if idata is not None and hasattr(idata,"posterior_predictive") and idata.posterior_predictive is not None and "obs" in idata.posterior_predictive:
        pp_all=idata.posterior_predictive["obs"].values.reshape(-1,idata.posterior_predictive["obs"].shape[-1])
        if pp_all.shape[1]==len(ds.obs_indices) and pp_all.shape[0]==idata.posterior["theta"].values.reshape(-1,4).shape[0]:
            pp=pp_all[flat]; pred_full=np.full((pp.shape[0],ds.n_steps),np.nan); pred_full[:,ds.obs_indices]=pp; pred=pred_full
        elif pp_all.shape[1]==len(ds.obs_indices):
            pred_full=np.full((pp_all.shape[0],ds.n_steps),np.nan); pred_full[:,ds.obs_indices]=pp_all; pred=pred_full
    if pred is None:
        rng=np.random.default_rng(1); sig=np.full(len(theta),50.0)
        if idata is not None and "sigma" in idata.posterior:
            s_all=idata.posterior["sigma"].values.reshape(-1); sig=s_all[flat] if len(s_all)==len(flat) or s_all.size>= (flat.max()+1 if len(flat) else 0) and s_all.size==idata.posterior["theta"].values.reshape(-1,4).shape[0] else np.resize(s_all,len(theta))
        if idata is not None and "nu" in idata.posterior:
            nu_all=idata.posterior["nu"].values.reshape(-1); nu=nu_all[flat] if nu_all.size==idata.posterior["theta"].values.reshape(-1,4).shape[0] else np.resize(nu_all,len(theta))
            pred=preds+sig[:,None]*rng.standard_t(df=np.broadcast_to(nu[:,None],preds.shape))
        else:
            pred=preds+rng.normal(scale=sig[:,None],size=preds.shape)
    return {"theta":theta,"preds":preds,"epi_lo":epi_lo,"epi_hi":epi_hi,"pred_lo":np.nanpercentile(pred,2.5,axis=0),"pred_hi":np.nanpercentile(pred,97.5,axis=0),"pred_median":np.nanmedian(pred,axis=0),"epi_median":np.median(preds,axis=0)}

def plot_posterior_predictive(chain_or_idata, model, production_data, output_dir, idata=None, n_curves=300, ax_pair=None):
    _style(); ds=prepare_production_dataset(production_data); src=idata if idata is not None else chain_or_idata
    b=posterior_predictive_bands(src,model,ds,n_curves); t=ds.time_days; y=ds.pressure_measured; idx=ds.obs_indices
    rmse=float(np.sqrt(np.mean((y[idx]-b["epi_median"][idx])**2))); cov=float(np.mean((y[idx]>=b["pred_lo"][idx])&(y[idx]<=b["pred_hi"][idx]))*100)
    if ax_pair is None:
        fig=plt.figure(figsize=(10,7)); gs=gridspec.GridSpec(2,1,height_ratios=[3,1],hspace=0.05); ax=plt.subplot(gs[0]); axr=plt.subplot(gs[1],sharex=ax)
    else: ax,axr=ax_pair
    ax.fill_between(t,b["pred_lo"],b["pred_hi"],color=COLORS["pred"],alpha=0.18,label="95% posterior predictive")
    ax.fill_between(t,b["epi_lo"],b["epi_hi"],color=COLORS["epi"],alpha=0.35,label="95% epistemic credible (mean)")
    ax.plot(t,b["epi_median"],color=COLORS["median"],lw=2,label="Posterior median mean")
    ax.scatter(t[idx],y[idx],color=COLORS["data"],s=18,zorder=5,label="Measured (t>0)")
    ax.set_ylabel("Pressure [psia]"); ax.set_title(f"PPC: RMSE={rmse:.1f} psi, 95% predictive coverage={cov:.0f}%"); ax.legend(ncol=2,fontsize=8)
    sig=np.std(y[idx]-b["epi_median"][idx]); axr.scatter(t[idx],(y[idx]-b["epi_median"][idx])/(sig if sig>0 else 1),color=COLORS["resid"],s=16)
    axr.axhline(0,color="k",ls="--",lw=1); axr.set_ylabel("Std. residual"); axr.set_xlabel("Time [days]"); axr.set_ylim(-4,4)
    if ax_pair is None:
        Path(output_dir).mkdir(parents=True,exist_ok=True); plt.savefig(Path(output_dir)/"ppc_scientific.png",bbox_inches="tight"); plt.close()
    return {"rmse":rmse,"coverage95":cov}

def plot_probabilistic_drive_indices(chain_or_idata, model, production_data, output_dir, n_curves=200, axes=None):
    _style(); ds=prepare_production_dataset(production_data); theta,idata,flat=_draws_theta_idx(chain_or_idata,n_curves)
    keys=["DDI","SDI","WDI","EDI"]
    pressures=None
    if idata is not None and "pressures" in idata.posterior:
        pressures=idata.posterior["pressures"].values.reshape(-1,idata.posterior["pressures"].values.shape[-1])[flat]
    di=model.drive_indices_batch(theta,ds,pressures=pressures)  # one vectorized pass, no per-draw re-solves
    arr={k:di[k] for k in keys}
    if axes is None: fig,axes=plt.subplots(4,1,figsize=(10,9),sharex=True)
    cols=[COLORS["median"],COLORS["pred"],COLORS["epi"],"#009E73"]
    for ax,k,c in zip(axes,keys,cols):
        a=np.array(arr[k]); med=np.nanmedian(a,axis=0); lo=np.nanpercentile(a,5,axis=0); hi=np.nanpercentile(a,95,axis=0)
        m=ds.obs_mask; ax.fill_between(ds.time_days[m],lo[m],hi[m],color=c,alpha=0.3,label="90% CrI"); ax.plot(ds.time_days[m],med[m],color=c,lw=2,label="median")
        ax.set_ylim(0,1); ax.set_ylabel(k); ax.legend(fontsize=8)
    axes[-1].set_xlabel("Time [days]")
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True,exist_ok=True)
        plt.savefig(Path(output_dir)/"probabilistic_drive_indices.png",bbox_inches="tight")
        if axes is not None and hasattr(axes[0],"figure"): plt.close(axes[0].figure)
    return {k:np.nanmedian(np.array(v),axis=0) for k,v in arr.items()}

def plot_N_m_joint(chain_or_idata,output_dir,**kw):
    _style(); idata=_to_idata(chain_or_idata); fig,ax=plt.subplots(figsize=(7,6)); az.plot_pair(idata,var_names=["N","m"],kind="kde",marginals=True,ax=ax); Path(output_dir).mkdir(parents=True,exist_ok=True); plt.savefig(Path(output_dir)/"joint_N_m.png",bbox_inches="tight"); plt.close()
def plot_N_m_J_3d(chain_or_idata,output_dir,**kw):
    _style(); theta,_=_draws_theta(chain_or_idata,2000); fig=plt.figure(figsize=(8,6)); ax=fig.add_subplot(111,projection="3d"); ax.scatter(theta[:,0],theta[:,1],theta[:,2],s=4,alpha=0.4); ax.set_xlabel("N [MMSTB]"); ax.set_ylabel("m"); ax.set_zlabel("J"); Path(output_dir).mkdir(parents=True,exist_ok=True); fig.savefig(output_dir/"joint_3d_N_m_J.png",bbox_inches="tight"); plt.close()

__all__=["summarize_chain","make_diagnostics","plot_posterior_predictive","plot_probabilistic_drive_indices","estimate_map","chain_health","posterior_predictive_bands","plot_N_m_joint","plot_N_m_J_3d"]
