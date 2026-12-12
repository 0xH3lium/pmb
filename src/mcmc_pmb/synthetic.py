"""Arps-declining synthetic generator; physically consistent scenarios."""
from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np, pandas as pd
from .forward_model import MaterialBalanceModel, ProductionDataset, prepare_production_dataset
from .pvt import MaterialBalancePVT

def arps_schedule(time_days, final_Np=8e6, b=0.5, Di=0.0015):
    """Hyperbolic decline q=qi/(1+b Di t)^(1/b), scaled so cumulative=trapz hits final_Np."""
    t=np.asarray(time_days,float)
    q_shape=1.0/(1+b*Di*t)**(1/b)
    cum=np.zeros_like(t)
    if len(t)>1: cum[1:]=np.cumsum(0.5*(q_shape[1:]+q_shape[:-1])*np.diff(t))
    scale=final_Np/cum[-1] if cum[-1]>0 else 0
    rates=q_shape*scale; cum*=scale
    return rates,cum

def instantaneous_gor(p, params, engine, gas_coeff=0.8):
    rs,_=engine.solution_gor_numpy(float(p)); rs=float(rs)
    if p>=params.bubble_point: return rs
    return rs + gas_coeff*max(params.bubble_point-p,0.0)

def generate_synthetic_dataset(output_csv=None,n_steps=25,true_N=100.0,true_m=0.0,true_parameters=None,
    pvt_params=None,measurement_noise=15.0,gas_prod_coefficient=0.8,random_seed=2026,
    max_prod=8e6,aquifer_J=0.0,aquifer_C=1e6,final_Np=None):
    if true_parameters is not None: true_N,true_m=true_parameters
    if final_Np is None: final_Np=max_prod
    rng=np.random.default_rng(random_seed)
    params=pvt_params or MaterialBalancePVT()
    model=MaterialBalanceModel(pvt_params=params,aquifer_index=aquifer_J,aquifer_capacity=aquifer_C)
    engine=model.pvt_engine
    t=np.linspace(0,2400,n_steps)
    rates,Np_sched=arps_schedule(t,final_Np=final_Np)
    # WOR logistic rising; Wp cumulative = integral WOR*q dt (trapezoid per step)
    wor=1.2/(1+np.exp(-(t-0.6*t[-1])/(0.15*t[-1]+1e-9)))
    Wp=np.zeros(n_steps)
    if n_steps>1: Wp[1:]=np.cumsum(0.5*(wor[1:]*rates[1:]+wor[:-1]*rates[:-1])*np.diff(t))
    pressures=np.zeros(n_steps); Rp=np.zeros(n_steps); pressures[0]=params.initial_pressure
    Rsi=float(engine.rs_at_initial); Rp[0]=Rsi; cum_gas=0.0; we=0.0; p_cur=params.initial_pressure
    for i in range(1,n_steps):
        dNp=Np_sched[i]-Np_sched[i-1]
        gor=instantaneous_gor(p_cur,params,engine,gas_prod_coefficient)
        cum_gas+=gor*dNp; rp=cum_gas/Np_sched[i] if Np_sched[i]>0 else Rsi; Rp[i]=rp
        p_cur,we=model.solve_single_step(p_cur,we,t[i]-t[i-1],true_N,true_m,Np_sched[i],rp,Wp[i],aquifer_index=aquifer_J,aquifer_capacity=aquifer_C)
        pressures[i]=p_cur
    noisy=pressures+rng.normal(scale=measurement_noise,size=n_steps); noisy[0]=pressures[0]
    df=pd.DataFrame({"time_days":t,"Np":Np_sched,"Rp":Rp,"Wp":Wp,"Pressure_truth":pressures,"Pressure_measured":noisy,"oil_rate_stb_d":rates})
    if output_csv is not None:
        output_csv=Path(output_csv); output_csv.parent.mkdir(parents=True,exist_ok=True); df.to_csv(output_csv,index=False)
    return df

_scenario_cache={}
def make_scenarios(seed=2026,n_steps=25,noise=15.0):
    key=(seed,n_steps,noise)
    if key in _scenario_cache: return dict(_scenario_cache[key])  # copy of dict; DataFrames shared (callers don't mutate)
    """3 regimes (+aquifer pair = 4 datasets). Truth N=100 MMSTB in all (priors must NOT use this)."""
    specs={
      "undersaturated_depletion": dict(pvt=MaterialBalancePVT(initial_pressure=3500,bubble_point=2600),m=0.0,J=0.0,C=1e6),
      "gas_cap": dict(pvt=MaterialBalancePVT(initial_pressure=3200,bubble_point=3200),m=0.50,J=5.0,C=5e5),
      "infinite_aquifer": dict(pvt=MaterialBalancePVT(initial_pressure=3200,bubble_point=3200),m=0.20,J=15.0,C=1.0e6),
      "finite_aquifer": dict(pvt=MaterialBalancePVT(initial_pressure=3200,bubble_point=3200),m=0.20,J=30.0,C=5.0e4),
    }
    out={}
    for _i,(name,s) in enumerate(specs.items()):
        df=generate_synthetic_dataset(pvt_params=s["pvt"],true_N=100.0,true_m=s["m"],aquifer_J=s["J"],aquifer_C=s["C"],n_steps=n_steps,measurement_noise=(5.0 if 'aquifer' in name else noise),random_seed=seed+101*_i)
        truth={"N":100.0,"m":s["m"],"J":s["J"],"C":s["C"],"pi":s["pvt"].initial_pressure,"pb":s["pvt"].bubble_point}
        out[name]=(df,truth,s["pvt"])
    _scenario_cache[key]=out
    return dict(out)

__all__=["generate_synthetic_dataset","make_scenarios","arps_schedule","instantaneous_gor"]
