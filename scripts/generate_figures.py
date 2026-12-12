"""Generate 6 publication figures (300 dpi). Usage: uv run python scripts/generate_figures.py [--only 1,3]"""
from __future__ import annotations
import os, sys
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")  # before any jax import: parallel chains
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[1]/"src")); sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent))
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import arviz as az, pytensor.tensor as pt
from pytensor import config as pt_config
from _common import OUT, get_idata, runtime_of, ROOT
from mcmc_pmb.pvt import MaterialBalancePVT, bg_rb_scf
from mcmc_pmb.forward_model import MaterialBalanceModel, prepare_production_dataset
from mcmc_pmb.synthetic import make_scenarios
from mcmc_pmb.priors import PriorParameters
from mcmc_pmb.mcmc import NUTSConfig, MetropolisHastingsConfig
from mcmc_pmb.pymc_model import run_sampler
from mcmc_pmb.frequentist import run_nls_laplace, run_havlena_odeh
from mcmc_pmb.analysis import summarize_chain, posterior_predictive_bands, plot_probabilistic_drive_indices
from mcmc_pmb.field_cases import field_case_model_and_pvt, verify_field_case, load_field_case
from scipy.stats import norm, gaussian_kde

plt.rcParams.update({"figure.dpi":300,"font.size":10,"font.family":"sans-serif","axes.linewidth":1.1,"axes.grid":True,"grid.alpha":0.3,"legend.frameon":False})
CB=["#0072B2","#D55E00","#009E73","#CC79A7","#56B4E9","#E69F00"]

def _prior_for(name,truth,tight_m=False,rho=0.0):
    mode="undersaturated" if name=="undersaturated_depletion" else "gas_cap"
    return PriorParameters(mode=mode,median_N=80.,log_std_N=0.5,median_m=0.3,log_std_m=0.15 if tight_m else 0.6,
        rho_log_N_m=rho,median_J=10.,log_std_J=1.5,median_C=5e5,log_std_C=1.5,use_aquifer=truth["J"]>0)

def _run(name,ds,model,prior,target_accept=0.90):  # dense-mass NUTS: 0.90-0.92 suffices (was 0.98 diagonal-mass)
    def b():
        r=run_sampler(NUTSConfig(n_samples=400,n_tune=400,n_chains=4,target_accept=target_accept,random_seed=3),prior,ds,model,sampler_type="nuts")
        return r.idata, r.runtime_sec
    return get_idata(name,b)

def _scenario(name):
    sc=make_scenarios(); df,truth,pvt=sc[name]; model=MaterialBalanceModel(pvt_params=pvt); ds=prepare_production_dataset(df); return df,truth,model,ds

def fig1():
    pvt=MaterialBalancePVT(); e=pvt.build_engine(); p=np.unique(np.concatenate([np.linspace(100,4200,400),np.linspace(2540,2660,300)]))
    bo,dbo=e.oil_fvf_numpy(p); bg,dbg=e.gas_fvf_numpy(p); rs,drs=e.solution_gor_numpy(p)
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True)
    for ax,y,lab,col in [(axes[0,0],bo,"Bo [rb/stb]",CB[0]),(axes[0,1],bg,"Bg [rb/scf]",CB[1]),(axes[0,2],rs,"Rs [scf/stb]",CB[2]),
                         (axes[1,0],dbo,"dBo/dp [rb/stb/psi]",CB[0]),(axes[1,1],dbg,"dBg/dp [rb/scf/psi]",CB[1]),(axes[1,2],drs,"dRs/dp [scf/stb/psi]",CB[2])]:
        ax.plot(p,y,color=col,lw=1.8); ax.axvline(pvt.bubble_point,color="k",ls="--",lw=1); ax.set_ylabel(lab)
    axes[0,0].set_title(f"Bo(pi)={float(e.oil_fvf_numpy(3500.)[0]):.2f} rb/stb"); axes[0,1].set_title(f"Bg(3500)={bg_rb_scf(3500.):.5f} rb/scf")
    axes[0,2].set_title("Rs continuous, no dip at pb"); axes[1,0].axhline(0,color="gray",lw=0.8)
    for ax in axes[1]: ax.set_xlabel("p [psia]")
    fig.suptitle("Fig1 PVT validation: Standing/DAK on PCHIP splines (C1 across pb=2600 psia)",fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT/"fig1_pvt_validation.png",bbox_inches="tight"); plt.close(fig); print("fig1")

def _acf(x,maxlag=50):
    x=x-np.mean(x); d=np.dot(x,x)
    return np.array([np.dot(x[:-k],x[k:])/d if k>0 else 1.0 for k in range(maxlag)])

def fig2():
    df,truth,model,ds=_scenario("gas_cap")
    # 2D problem: fix J=5? Use no-aquifer subproblem for exact 2D geometry as specified
    from mcmc_pmb.synthetic import generate_synthetic_dataset
    df2=generate_synthetic_dataset(pvt_params=MaterialBalancePVT(initial_pressure=3200,bubble_point=3200),true_N=100.,true_m=0.5,aquifer_J=0.,n_steps=20,measurement_noise=15.,random_seed=11)
    ds2=prepare_production_dataset(df2); model2=MaterialBalanceModel(pvt_params=MaterialBalancePVT(initial_pressure=3200,bubble_point=3200))
    nls=run_nls_laplace(ds2,model2,initial={"N":70.,"m":0.2},names=("N","m")); sigma=nls["sigma"]
    idx=ds2.obs_indices; y=ds2.pressure_measured[idx]
    Ns=np.linspace(30,220,45); ms=np.linspace(0.02,1.6,35); Z=np.zeros((len(ms),len(Ns)))
    prior=PriorParameters(mode="gas_cap",median_N=80.,log_std_N=0.5,median_m=0.3,log_std_m=0.6,use_aquifer=False)
    # Vectorized grid solve (was 1575 compiled-function calls): one batched NumPy pass.
    NN,MM=np.meshgrid(Ns,ms); thetas=np.column_stack([NN.ravel(),MM.ravel(),np.zeros(NN.size),np.full(NN.size,1e6)])
    prs=model2.predict_pressures_numpy(thetas,ds2)[:,idx]
    ll=np.sum(norm.logpdf(y[None,:],loc=prs,scale=max(sigma,5.)),axis=1)
    lp=norm.logpdf(np.log(NN.ravel()),np.log(80),0.5)+norm.logpdf(np.log(MM.ravel()),np.log(0.3),0.6)-np.log(NN.ravel())-np.log(MM.ravel())
    Z=(ll+lp).reshape(len(ms),len(Ns))
    def nuts_b():
        r=run_sampler(NUTSConfig(n_samples=400,n_tune=400,n_chains=2,target_accept=0.9,random_seed=2),prior,ds2,model2,sampler_type="nuts"); return r.idata,r.runtime_sec
    idata_n=get_idata("fig2_nuts",nuts_b)
    def mh_b():
        cfg=MetropolisHastingsConfig(n_iterations=6000,burn_in=1000,proposal_std=(0.08,0.15,0.20),use_adaptive=False,n_chains=1)
        r=run_sampler(cfg,prior,ds2,model2,sampler_type="metropolis"); return r.idata,r.runtime_sec
    idata_m=get_idata("fig2_mh",mh_b)
    fig=plt.figure(figsize=(13,9)); gs=fig.add_gridspec(2,2)
    ax=fig.add_subplot(gs[0,0]); Zc=np.clip(Z-Z.max(),-30,0); cs=ax.contourf(Ns,ms,Zc,levels=np.linspace(-30,0,16),cmap="Blues"); fig.colorbar(cs,ax=ax,label="logpost-max (clipped -30)")
    cov=nls["cov"][:2,:2]
    rng=np.random.default_rng(0); draws=rng.multivariate_normal([nls["N"],nls["m"]],cov,size=4000); ax.scatter(draws[:,0],draws[:,1],s=2,color=CB[1],alpha=0.25,label="Laplace draws (unbounded ridge)")
    ax.set_xlim(20,240); ax.set_ylim(0,1.7)
    ax.plot(100,0.5,"*",color="k",ms=14,label="truth")
    nuts=idata_n.posterior["theta"].values[0]; ax.plot(nuts[:,0],nuts[:,1],color=CB[0],lw=0.7,alpha=0.8,label="NUTS chain0")
    mh=idata_m.posterior["theta"].values[0]; ax.plot(mh[::8,0],mh[::8,1],color=CB[3],lw=0.6,alpha=0.9,label="RWMH (all steps, thinned display)")
    ax.set_xlabel("N [MMSTB]"); ax.set_ylabel("m"); ax.set_title("Exact 2D log-posterior ridge vs samplers"); ax.legend(fontsize=7,loc="upper right")
    ax2=fig.add_subplot(gs[0,1]); ax2.plot(_acf(nuts[:,0]),color=CB[0],label="NUTS"); ax2.plot(_acf(mh[:,0]),color=CB[3],label="RWMH"); ax2.axhline(0,color="k",lw=0.8); ax2.set_xlabel("lag"); ax2.set_ylabel("ACF(N)"); ax2.legend(); ax2.set_title("Autocorrelation (rejections retained)")
    rows=[]
    for lab,idata in [("NUTS",idata_n),("RWMH",idata_m)]:
        s=summarize_chain(idata); r=s[s.parameter=="N"].iloc[0]
        rows.append({"sampler":lab,"ess_bulk_N":r["ess_bulk"],"r_hat_N":r["r_hat"],"runtime_s":runtime_of("fig2_nuts" if lab=="NUTS" else "fig2_mh"),"divergences":int(idata.sample_stats["diverging"].values.sum()) if "diverging" in getattr(idata,"sample_stats",{}) else 0})
    pd.DataFrame(rows).assign(ess_per_sec=lambda d:d.ess_bulk_N/d.runtime_s).to_csv(OUT/"fig2_benchmark.csv",index=False)
    for axx,idata_,ttl in [(fig.add_subplot(gs[1,0]),idata_n,"NUTS traces"),(fig.add_subplot(gs[1,1]),idata_m,"RWMH traces")]:
        for ch in range(idata_.posterior["N"].values.shape[0]):
            axx.plot(idata_.posterior["N"].values[ch],color=CB[0],lw=0.5,alpha=0.7,label="N"); axx.plot(idata_.posterior["m"].values[ch],color=CB[1],lw=0.5,alpha=0.7,label="m")
        axx.set_title(ttl); axx.legend(fontsize=7)
    fig.suptitle("Fig2 Geometry & samplers: same 2D (N,m) gas-cap problem",fontweight="bold"); fig.tight_layout()
    fig.savefig(OUT/"fig2_geometry_and_samplers.png",bbox_inches="tight"); plt.close(fig); print("fig2",rows)

def fig3():
    names=["undersaturated_depletion","gas_cap","finite_aquifer"]; fig,axes=plt.subplots(2,3,figsize=(14,8),sharex=False)
    for col,name in enumerate(names):
        df,truth,model,ds=_scenario(name); prior=_prior_for(name,truth)
        idata=_run(f"fig3_{name}",ds,model,prior)
        b=posterior_predictive_bands(idata,model,ds,250); t=ds.time_days; y=ds.pressure_measured; idx=ds.obs_indices
        rmse=np.sqrt(np.mean((y[idx]-b["epi_median"][idx])**2)); cov=np.mean((y[idx]>=b["pred_lo"][idx])&(y[idx]<=b["pred_hi"][idx]))*100
        ax=axes[0,col]; ax.fill_between(t,b["pred_lo"],b["pred_hi"],color=CB[1],alpha=0.18,label="95% predictive"); ax.fill_between(t,b["epi_lo"],b["epi_hi"],color=CB[0],alpha=0.3,label="95% epistemic")
        ax.plot(t,b["epi_median"],color=CB[0],lw=2); ax.scatter(t[idx],y[idx],color="k",s=16,label="data t>0")
        ax.set_title(f"{name}\nRMSE={rmse:.1f} psi cov={cov:.0f}%"); ax.set_ylabel("p [psia]"); ax.legend(fontsize=7)
        axr=axes[1,col]; axr.scatter(t[idx],(y[idx]-b["epi_median"][idx])/max(rmse,1e-9),color=CB[3],s=16); axr.axhline(0,color="k",ls="--"); axr.set_ylim(-4,4); axr.set_xlabel("days"); axr.set_ylabel("std residual")
        summ=summarize_chain(idata,truth=truth,prior=prior,runtime_sec=runtime_of(f"fig3_{name}")); summ.to_csv(OUT/f"fig3_summary_{name}.csv",index=False); print(name,summ[["parameter","mean","sd","r_hat"]].to_dict("records"))
    axes[1,0].set_ylim(-4,4); axes[1,1].set_ylim(-4,4); axes[1,2].set_ylim(-4,4)
    fig.suptitle("Fig3 Regime recovery PPC (dual bands; shared residual scale)",fontweight="bold"); fig.tight_layout(); fig.savefig(OUT/"fig3_regime_recovery_ppc.png",bbox_inches="tight"); plt.close(fig); print("fig3")

def fig4():
    fig,axes=plt.subplots(1,3,figsize=(13,4.5)); rows=[]
    for k,name in enumerate(["infinite_aquifer","finite_aquifer"]):
        df,truth,model,ds=_scenario(name); prior=_prior_for(name,truth); idata=_run(f"fig4_{name}" if name=="infinite_aquifer" else "fig3_finite_aquifer",ds,model,prior)
        summ=summarize_chain(idata,truth=truth,prior=prior,runtime_sec=runtime_of(f"fig4_{name}"))
        for par in ["C","J"]:
            post=np.log10(idata.posterior[par].values.reshape(-1)); rng=np.random.default_rng(0); pri=rng.lognormal(np.log(prior.median_C if par=="C" else prior.median_J), prior.log_std_C if par=="C" else prior.log_std_J,20000)
            ax=axes[k]; ax.hist(np.log10(pri),bins=40,density=True,alpha=0.3,color="gray",label=f"{par} prior" if k==0 else None); ax.hist(post,bins=40,density=True,alpha=0.7,color=CB[k],label=f"{par} post ({name})")
        axes[k].set_title(f"{name} JT/C={truth['J']*2400/truth['C']:.3f}"); axes[k].legend(fontsize=7)
        r=summ[summ.parameter=="C"].iloc[0]; _lc=np.log10(idata.posterior["C"].values.reshape(-1)); _cont=1-np.var(_lc)/ (prior.log_std_C/np.log(10))**2; rows.append({"scenario":name,"JT_C":truth["J"]*2400/truth["C"],"C_contraction_log10":_cont,"C_contraction":r.get("prior_post_contraction"),"C_mean":r["mean"],"C_sd":r["sd"]})
    ax=axes[2]; ax.bar([r["scenario"] for r in rows],[r["C_contraction_log10"] for r in rows],color=CB[:2]); ax.set_ylabel("prior->post contraction in log10(C)"); ax.set_title("C identifiability")
    for i,r in enumerate(rows): ax.text(i,r["C_contraction_log10"]+0.02,f"{r['C_contraction_log10']:.2f}",ha="center")
    pd.DataFrame(rows).to_csv(OUT/"fig4_contraction.csv",index=False)
    fig.suptitle("Fig4 Aquifer identifiability: JT/C<<1 (C unidentified) vs JT/C~O(1)",fontweight="bold"); fig.tight_layout(); fig.savefig(OUT/"fig4_aquifer_identifiability.png",bbox_inches="tight"); plt.close(fig); print("fig4",rows)

def fig5():
    ver=verify_field_case(); model=ver["model"]; df=ver["df"]; ds=prepare_production_dataset(df)
    prior=PriorParameters(mode="gas_cap",median_N=80.,log_std_N=0.6,median_m=0.3,log_std_m=0.7,use_aquifer=False)
    def b():
        r=run_sampler(NUTSConfig(n_samples=400,n_tune=400,n_chains=4,target_accept=0.9,random_seed=4),prior,ds,model,sampler_type="nuts"); return r.idata,r.runtime_sec
    idata=get_idata("fig5_field",b); th=idata.posterior["theta"].values.reshape(-1,4)
    fig=plt.figure(figsize=(12,7)); gs=fig.add_gridspec(1,2)
    ax=fig.add_subplot(gs[0,0]); ax.scatter(th[:,0],th[:,1],s=8,alpha=0.4,color=CB[0],label="posterior (N,m)")
    ax.plot(ver["havlena_odeh"]["N"],ver["havlena_odeh"]["m"],"X",color=CB[1],ms=12,label=f"HO N={ver['havlena_odeh']['N']:.1f} m={ver['havlena_odeh']['m']:.2f} R2={ver['havlena_odeh']['R2']:.2f}")
    ax.plot(ver["nls"]["N"],ver["nls"]["m"],"s",color=CB[2],ms=8,label=f"NLS N={ver['nls']['N']:.1f} m={ver['nls']['m']:.2f}")
    ax.set_xlabel("N [MMSTB]"); ax.set_ylabel("m"); ax.legend(); ax.set_title("Field posterior vs HO/NLS")
    ax2=fig.add_subplot(gs[0,1]); plot_probabilistic_drive_indices(idata,model,ds,None,n_curves=120,axes=None) if False else None
    # drive indices on ax2 as stacked median lines
    from mcmc_pmb.analysis import _draws_theta_idx
    thetas,_,_flat=_draws_theta_idx(idata,120)
    _press=idata.posterior["pressures"].values.reshape(-1,idata.posterior["pressures"].values.shape[-1])[_flat] if "pressures" in idata.posterior else None
    di=model.drive_indices_batch(thetas,ds,pressures=_press)
    for key,col in zip(["DDI","SDI","WDI","EDI"],CB):
        arr=di[key]; med=np.nanmedian(arr,axis=0); lo=np.nanpercentile(arr,5,axis=0); hi=np.nanpercentile(arr,95,axis=0); msk=ds.obs_mask
        ax2.fill_between(ds.time_days[msk],lo[msk],hi[msk],color=col,alpha=0.25); ax2.plot(ds.time_days[msk],med[msk],color=col,label=key)
    ax2.set_xlabel("days"); ax2.set_ylabel("drive fraction"); ax2.legend(ncol=4,fontsize=8); ax2.set_title("Probabilistic drive indices (90% CrI)")
    summ=summarize_chain(idata,prior=prior); summ.to_csv(OUT/"fig5_summary.csv",index=False)
    N=th[:,0]; rf=df["Np"].iloc[-1]/(np.median(N)*1e6)
    tab=pd.DataFrame({"quantity":["OOIP N [MMSTB]","Recoverable at observed RF [MMSTB]"],"P90":[np.percentile(N,10),np.percentile(N,10)*rf],"P50":[np.percentile(N,50),np.percentile(N,50)*rf],"P10":[np.percentile(N,90),np.percentile(N,90)*rf]})
    tab.to_csv(OUT/"fig5_reserves.csv",index=False); print(tab)
    fig.suptitle("Fig5 Field validation (Havlena-Odeh/Dake Ch.3 form) + drives",fontweight="bold"); fig.tight_layout(); fig.savefig(OUT/"fig5_field_validation_and_drives.png",bbox_inches="tight"); plt.close(fig); print("fig5",ver["havlena_odeh"],ver["nls"])

def fig6():
    df,truth,model,ds=_scenario("gas_cap")
    idata_lo=_run("fig3_gas_cap",ds,model,_prior_for("gas_cap",truth))
    prior_tight=_prior_for("gas_cap",truth,tight_m=True,rho=-0.6)
    idata_hi=_run("fig6_tight_goc",ds,model,prior_tight,target_accept=0.90)
    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    for ax,idata,lab,col in [(axes[0],idata_lo,"log_std_m=0.6, rho=0",CB[0]),(axes[1],idata_hi,"log_std_m=0.15, rho=-0.6",CB[1])]:
        th=idata.posterior["theta"].values.reshape(-1,4); ax.scatter(th[:,0],th[:,1],s=8,alpha=0.4,color=col); ax.set_xlabel("N"); ax.set_ylabel("m"); ax.set_title(lab); ax.set_xlim(20,240); ax.set_ylim(0,1.0)
    rows=[]
    for lab,idata,prior in [("loose",idata_lo,_prior_for("gas_cap",truth)),("tight+GOC",idata_hi,prior_tight)]:
        s=summarize_chain(idata,prior=prior); r=s[s.parameter=="N"].iloc[0]; rows.append({"prior":lab,"N_mean":r["mean"],"N_sd":r["sd"],"N_contraction":r.get("prior_post_contraction")})
    axes[2].bar([r["prior"] for r in rows],[r["N_sd"] for r in rows],color=CB[:2]); axes[2].set_ylabel("posterior SD(N) [MMSTB]"); axes[2].set_title("VOI: tightening m prior collapses Var(N)")
    pd.DataFrame(rows).to_csv(OUT/"fig6_voi.csv",index=False)
    fig.suptitle("Fig6 VOI / GOC-coupled prior sensitivity along (N,m) ridge",fontweight="bold"); fig.tight_layout(); fig.savefig(OUT/"fig6_voi_goc_prior.png",bbox_inches="tight"); plt.close(fig); print("fig6",rows)

FUNCS={1:fig1,2:fig2,3:fig3,4:fig4,5:fig5,6:fig6}
if __name__=="__main__":
    only=None
    if "--only" in sys.argv: only=[int(x) for x in sys.argv[sys.argv.index("--only")+1].split(",")]
    for i in (only or list(FUNCS)): FUNCS[i]()
