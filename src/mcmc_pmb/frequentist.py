"""NLS+Laplace (log-space, precompiled predict/jacobian) and Havlena-Odeh baselines."""
from __future__ import annotations
import numpy as np, pytensor.tensor as pt
from pytensor import function, config as pt_config
from scipy.optimize import least_squares
from .forward_model import MaterialBalanceModel, ProductionDataset, prepare_production_dataset

PARAM_INDEX={"N":0,"m":1,"J":2,"C":3}
def _default_theta(names, initial=None):
    base={"N":80.0,"m":0.0,"J":0.0,"C":1e6}
    if initial is not None:
        if isinstance(initial,dict): base.update(initial)
        else:
            for k,v in zip(names,initial): base[k]=float(v)
    return base

def run_nls_laplace(dataset, model, initial=None, names=("N","m","J","C"), fixed=None):
    ds=prepare_production_dataset(dataset); names=tuple(names)
    base=_default_theta(names,initial)
    if fixed: base.update(fixed)
    # fixed values for non-free params
    full0=np.array([base["N"],base.get("m",0.0),base.get("J",0.0),base.get("C",1e6)],float)
    idx_free=[PARAM_INDEX[n] for n in names]; idx_obs=ds.obs_indices
    # Pure-NumPy predict + central-FD Jacobian in log-space (~ms). Replaces
    # compiling pt.jacobian(scan(...)) via g++ (one of the slowest compiles here).
    def predict_fn(thv):
        return model.predict_pressures_numpy(np.asarray(thv,float),ds)[:,idx_obs] if np.asarray(thv).ndim>1 else model.predict_pressures_numpy(np.asarray(thv,float),ds)[idx_obs]
    def jac_fn(thv):  # d pred_obs / d theta (physical), for backward compat
        thv=np.asarray(thv,float); J=np.empty((len(idx_obs),4))
        for j in range(4):
            h=max(abs(thv[j])*1e-6,1e-9); tp=thv.copy(); tm=thv.copy(); tp[j]+=h; tm[j]-=h
            J[:,j]=(predict_fn(tp)-predict_fn(tm))/(2*h)
        return J
    def unpack(z):
        thv=full0.copy(); thv[idx_free]=np.exp(z); return thv
    def resid(z):
        return predict_fn(unpack(z))-ds.pressure_measured[idx_obs]
    def jac_z(z):
        # central FD in log space: d pred / d log theta_free
        h=1e-6; J=np.empty((len(idx_obs),len(z)))
        for j in range(len(z)):
            zp=z.copy(); zm=z.copy(); zp[j]+=h; zm[j]-=h
            J[:,j]=(predict_fn(unpack(zp))-predict_fn(unpack(zm)))/(2*h)
        return J
    z0=np.log(np.array([base[n] for n in names],float))
    lb=np.log(np.array([1e-3,1e-6,1e-6,1.0],float)[idx_free]); ub=np.log(np.array([1e4,5.0,1e4,1e10],float)[idx_free])
    sol=least_squares(resid,z0,jac=jac_z,bounds=(lb,ub),xtol=1e-12,ftol=1e-12,gtol=1e-12)
    th_hat=unpack(sol.x); rss=float(np.sum(sol.fun**2)); n=len(idx_obs); k=len(names)
    sigma2=rss/max(n-k,1)
    Jz=jac_z(sol.x)
    try: cov_log=sigma2*np.linalg.inv(Jz.T@Jz)
    except np.linalg.LinAlgError: cov_log=sigma2*np.linalg.pinv(Jz.T@Jz)
    theta_free=th_hat[idx_free]
    cov_phys=cov_log*np.outer(theta_free,theta_free)  # delta method
    cov_full=np.full((4,4),np.nan); 
    for a,ia in enumerate(idx_free):
        for b,ib in enumerate(idx_free): cov_full[ia,ib]=cov_phys[a,b]
    se=np.sqrt(np.diag(cov_full))
    return {"theta_hat":th_hat,"names":names,"free_values":dict(zip(names,theta_free)),"N":float(th_hat[0]),"m":float(th_hat[1]),"J":float(th_hat[2]),"C":float(th_hat[3]),"rss":rss,"sigma2":sigma2,"sigma":float(np.sqrt(sigma2)),"cov":cov_full,"std_errors":se,"jac_log":Jz,"predict_fn":predict_fn,"jac_fn":jac_fn,"result":sol,"success":bool(sol.success)}

def run_havlena_odeh(dataset, model, m_guess=0.3):
    """Uses MEASURED pressures in PVT (classic EIV flaw). No-aquifer assumption.
    Gas-cap: F/Eo1 = N + (N*m)*(Eg1/Eo1)  (Efw neglected, documented). Depletion m=0: F vs Et."""
    ds=prepare_production_dataset(dataset); p=ds.pressure_measured.copy(); p[0]=model._context.initial_pressure
    ctx=model._context; e=model.pvt_engine
    Bo,_=e.oil_fvf_numpy(p); Bg,_=e.gas_fvf_numpy(p); Rs,_=e.solution_gor_numpy(p)
    F=ds.Np*(Bo+(ds.Rp-Rs)*Bg)+ds.Wp*ctx.Bw
    Eo1=(Bo-ctx.Boi)+(ctx.Rsi-Rs)*Bg
    Eg1=ctx.Boi*((Bg/ctx.Bgi)-1.0)
    Efw0=ctx.Boi*ctx.eff_compressibility*(ctx.initial_pressure-p)  # per unit (1+m) factor handled in regression
    mask=ds.obs_mask & (np.abs(Eo1+Efw0)>1e-12)
    # F = N*(Eo1+Efw0) + (N*m)*(Eg1+Efw0)  -> regress F/(Eo1+Efw0) on (Eg1+Efw0)/(Eo1+Efw0)
    y=F[mask]/(Eo1[mask]+Efw0[mask]); x=(Eg1[mask]+Efw0[mask])/(Eo1[mask]+Efw0[mask])
    A=np.vstack([np.ones_like(x),x]).T; coef,res,_,_=np.linalg.lstsq(A,y,rcond=None)
    N_est, Nm = float(coef[0]/1e6), float(coef[1]/1e6)  # STB -> MMSTB
    m_est=float(Nm/N_est) if N_est!=0 else np.nan
    yhat=A@coef; ss_res=float(np.sum((y-yhat)**2)); ss_tot=float(np.sum((y-y.mean())**2)); R2=1-ss_res/ss_tot if ss_tot>0 else np.nan
    # depletion-only (F vs Eo1+Efw1 with m=0)
    Et=Eo1+ctx.Boi*ctx.eff_compressibility*(ctx.initial_pressure-p)
    Ad=np.vstack([np.ones(mask.sum()),Et[mask]]).T; cd,_,_,_=np.linalg.lstsq(Ad,F[mask],rcond=None)
    return {"N":N_est,"m":m_est,"intercept_N":N_est,"slope_Nm":Nm,"R2":R2,"F":F,"Eo_per_N":Eo1,"Eg_per_N":Eg1,"x":x,"y":y,"depletion_slope_N":float(cd[1]/1e6),"depletion_intercept":float(cd[0]),"mask":mask}

def run_frequentist(dataset,model,initial_guess=None,names=("N","m","J","C")):
    r=run_nls_laplace(dataset,model,initial=initial_guess,names=names)
    return {"N":r["N"],"m":r["m"],"J":r["J"],"C":r["C"],"sse":r["rss"],"success":r["success"],"theta_hat":r["theta_hat"],"cov":r["cov"],"sigma":r["sigma"]}
__all__=["run_nls_laplace","run_havlena_odeh","run_frequentist"]
