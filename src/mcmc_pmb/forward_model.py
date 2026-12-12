
"""Forward material balance: Fetkovich(pbar) + safeguarded Newton + exact IFT via disconnected_grad."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence, Union
import numpy as np, pandas as pd
import pytensor.tensor as pt
from pytensor import config as pt_config, function, scan
from pytensor.gradient import disconnected_grad
from .pvt import MaterialBalancePVT, PVTEngine

@dataclass(frozen=True, slots=True)
class ProductionDataset:
    time_days: np.ndarray; Np: np.ndarray; Rp: np.ndarray; Wp: np.ndarray; step_days: np.ndarray; pressure_measured: np.ndarray; pressure_truth: Optional[np.ndarray]=None
    @property
    def n_steps(self): return self.time_days.size
    @property
    def obs_mask(self): return self.time_days>0
    @property
    def obs_indices(self): return np.where(self.time_days>0)[0]

def prepare_production_dataset(data):
    if isinstance(data,ProductionDataset): return data
    req={"time_days","Np","Rp","Pressure_measured"}
    if not req.issubset(data.columns): raise ValueError(f"Missing {req-set(data.columns)}")
    df=data.sort_values("time_days") if not data["time_days"].is_monotonic_increasing else data
    t=df["time_days"].to_numpy(float); steps=np.maximum(np.diff(t,prepend=t[0]),0.0)
    # step for first row should be 0 if t0 is start; diff prepend gives 0 already
    wp=df["Wp"].to_numpy(float) if "Wp" in df else np.zeros_like(t)
    return ProductionDataset(t,df["Np"].to_numpy(float),df["Rp"].to_numpy(float),wp,steps,df["Pressure_measured"].to_numpy(float),df["Pressure_truth"].to_numpy(float) if "Pressure_truth" in df else None)

@dataclass(frozen=True, slots=True)
class SolverContext:
    engine: PVTEngine; eff_compressibility: float; initial_pressure: float; pressure_bounds: tuple; jacobian_epsilon: float; damping: float; tolerance: float; newton_steps: int; Boi: float; Bgi: float; Rsi: float; aquifer_index: float; aquifer_capacity: float; Bw: float

def fetkovich_we(p, p_prev, we_prev, J, C, dt, pi):
    """Delta We with step-average pbar=(p_prev+p)/2. Returns we_total, dWe/dp."""
    C_safe=pt.maximum(C,1e-9)
    pbar=0.5*(p_prev+p)
    pa_prev=pi-we_prev/C_safe
    factor=1.0-pt.exp(-J*dt/C_safe)
    dwe=C_safe*(pa_prev-pbar)*factor
    return we_prev+dwe, -0.5*C_safe*factor

def _residual(p,N,m,Np_t,Rp_t,Wp_t,we_prev,p_prev,dt,ctx,J,C):
    e=ctx.engine; Bo,dBo,Bg,dBg,Rs,dRs=e.evaluate_all(p)
    Ns=pt.maximum(N,1e-9)*1e6
    lhs=Np_t*(Bo+(Rp_t-Rs)*Bg)+Wp_t*ctx.Bw
    dlhs=Np_t*(dBo+(Rp_t-Rs)*dBg-dRs*Bg)
    Eo=Ns*((Bo-ctx.Boi)+(ctx.Rsi-Rs)*Bg); dEo=Ns*(dBo-dRs*Bg+(ctx.Rsi-Rs)*dBg)
    Eg=Ns*m*ctx.Boi*((Bg/ctx.Bgi)-1.0); dEg=Ns*m*ctx.Boi*(dBg/ctx.Bgi)
    Efw=Ns*ctx.Boi*(1.0+m)*ctx.eff_compressibility*(ctx.initial_pressure-p); dEfw=-Ns*ctx.Boi*(1.0+m)*ctx.eff_compressibility
    we,dwe=fetkovich_we(p,p_prev,we_prev,J,C,dt,ctx.initial_pressure)
    R=lhs-(Eo+Eg+Efw+we); dR=dlhs-(dEo+dEg+dEfw+dwe)
    return R,dR,we,(lhs,Eo,Eg,Efw)

def _newton_ifT(p_guess,p_prev,we_prev,dt,N,m,Np_t,Rp_t,Wp_t,ctx,J,C):
    lo,hi=ctx.pressure_bounds
    # detached Newton loop (no autodiff through iterations)
    p_d=disconnected_grad(pt.clip(p_guess,lo,hi))
    Nd=disconnected_grad(N); md=disconnected_grad(m); Jd=disconnected_grad(J); Cd=disconnected_grad(C)
    ppd=disconnected_grad(p_prev); wed=disconnected_grad(we_prev)
    Npd=disconnected_grad(Np_t); Rpd=disconnected_grad(Rp_t); Wpd=disconnected_grad(Wp_t); dtd=disconnected_grad(dt)
    p=p_d
    for _ in range(ctx.newton_steps):
        R,dR,_,_= _residual(p,Nd,md,Npd,Rpd,Wpd,wed,ppd,dtd,ctx,Jd,Cd)
        eps=1e-12
        dR_safe=pt.switch(pt.abs(dR)<eps, pt.switch(pt.lt(dR,0),-eps,eps), dR)
        cand=pt.clip(p-R/dR_safe,lo,hi)
        # converged when detached residual tiny relative (use abs scaled) : keep p
        conv=pt.lt(pt.abs(R), ctx.tolerance)
        p=pt.switch(conv,p,cand)
    p_star=disconnected_grad(p)
    # live residual at detached root, live params
    R_live,dR_live,_,_=_residual(p_star,N,m,Np_t,Rp_t,Wp_t,we_prev,p_prev,dt,ctx,J,C)
    dR_safe=pt.switch(pt.abs(dR_live)<1e-12, pt.switch(pt.lt(dR_live,0),-1e-12,1e-12), dR_live)
    p_diff=p_star - R_live/disconnected_grad(dR_safe)
    we_diff,_=fetkovich_we(p_diff,p_prev,we_prev,J,C,dt,ctx.initial_pressure)
    return p_diff, we_diff

# alias old name
def _newton_solve(p_prev,we_prev,dt,N,m,Np_t,Rp_t,Wp_t,ctx,J,C):
    return _newton_ifT(p_prev,p_prev,we_prev,dt,N,m,Np_t,Rp_t,Wp_t,ctx,J,C)

@dataclass(frozen=True, slots=True)
class MaterialBalanceModel:
    pvt_params: MaterialBalancePVT = field(default_factory=MaterialBalancePVT)
    pvt_engine: Optional[PVTEngine]=None
    connate_water_saturation: float=0.20
    pore_compressibility: float=4.0e-6
    water_compressibility: float=3.0e-6
    aquifer_index: float=0.0
    aquifer_capacity: float=1.0e6
    water_fvf: float=1.0
    pressure_bounds: tuple=(100.0,5000.0)
    newton_steps: int=15
    newton_damping: float=1.0
    newton_tol: float=1e-6
    jacobian_epsilon: float=1e-12
    _context: SolverContext=field(init=False,repr=False)
    _single_step_fn: object=field(init=False,repr=False,default=None)
    _predict_cache: dict=field(init=False,repr=False,default_factory=dict)
    def __post_init__(self):
        engine=self.pvt_engine or self.pvt_params.build_engine()
        lo=max(float(engine.knots[0]),self.pvt_params.pressure_min,self.pressure_bounds[0]); hi=min(float(engine.knots[-1]),self.pressure_bounds[1])
        if lo>=hi: raise ValueError("bounds")
        ceff=(self.water_compressibility*self.connate_water_saturation+self.pore_compressibility)/max(1-self.connate_water_saturation,1e-9)
        # initial pressure from engine params; if tabulated, params holds pi
        pi=float(engine.params.initial_pressure)
        ctx=SolverContext(engine,ceff,pi,(lo,hi),self.jacobian_epsilon,self.newton_damping,self.newton_tol,int(self.newton_steps),float(engine.oil_at_initial),max(float(engine.gas_at_initial),1e-12),float(engine.rs_at_initial),self.aquifer_index,self.aquifer_capacity,self.water_fvf)
        object.__setattr__(self,"_context",ctx); object.__setattr__(self,"pvt_engine",engine)
        if self.pvt_engine is not None: object.__setattr__(self,"pvt_params",engine.params)
    @property
    def eff_compressibility(self): return self._context.eff_compressibility
    def symbolic_pressures(self,N,m,J,C,dataset,Np_seq=None,Rp_seq=None):
        dtype=pt_config.floatX
        Np=pt.as_tensor_variable(dataset.Np.astype(dtype)) if Np_seq is None else pt.as_tensor_variable(Np_seq)
        Rp=pt.as_tensor_variable(dataset.Rp.astype(dtype)) if Rp_seq is None else pt.as_tensor_variable(Rp_seq)
        Wp=pt.as_tensor_variable(dataset.Wp.astype(dtype)); steps=pt.as_tensor_variable(dataset.step_days.astype(dtype))
        ctx=self._context
        def step(np_t,rp_t,wp_t,dt_t,prev_p,prev_we,Np_,mp_,J_,C_):
            # t=0 handled naturally (root=pi) but enforce exact when dt==0 and Np==0
            p_next,we_next=_newton_ifT(prev_p,prev_p,prev_we,dt_t,Np_,mp_,np_t,rp_t,wp_t,ctx,J_,C_)
            return p_next,we_next
        out,_=scan(step,sequences=[Np,Rp,Wp,steps],outputs_info=[pt.as_tensor_variable(np.array(ctx.initial_pressure,dtype=dtype)),pt.as_tensor_variable(np.array(0.0,dtype=dtype))],non_sequences=[N,m,J,C],strict=False)
        return out[0]
    def symbolic_components(self,N,m,J,C,dataset):
        return self.symbolic_pressures(N,m,J,C,dataset)
    def make_predict_function(self,dataset):
        key=id(dataset)
        if key in self._predict_cache: return self._predict_cache[key]
        th=pt.vector("theta",dtype=pt_config.floatX)
        # support 2,3,4 length via padded inputs? require 4 for predict_fn; frequentist builds own graph for subsets
        pressures=self.symbolic_pressures(th[0],th[1],th[2],th[3],dataset)
        fn=function([th],pressures); self._predict_cache[key]=fn; return fn
    def predict_pressures(self,parameters,production_data):
        ds=production_data if isinstance(production_data,ProductionDataset) else prepare_production_dataset(production_data)
        th=np.asarray(parameters,dtype=float)
        if th.size==2: th=np.array([th[0],th[1],0.0,1e6])
        elif th.size==3: th=np.array([th[0],th[1],th[2],1e6])
        elif th.size!=4: raise ValueError("theta len 2-4")
        return self.make_predict_function(ds)(th.astype(pt_config.floatX))
    def _build_single_step_fn(self):
        if self._single_step_fn is not None: return self._single_step_fn
        dtype=pt_config.floatX
        vals=[pt.scalar(n,dtype=dtype) for n in ["p_prev","we_prev","dt","N","m","Np","Rp","Wp","J","C"]]
        p_next,we_next=_newton_ifT(vals[0],vals[0],vals[1],vals[2],vals[3],vals[4],vals[5],vals[6],vals[7],self._context,vals[8],vals[9])
        fn=function(vals,[p_next,we_next]); object.__setattr__(self,"_single_step_fn",fn); return fn
    def solve_single_step(self,initial_pressure,we_prev,dt,N,m,Np,Rp,Wp,aquifer_index=None,aquifer_capacity=None):
        J=self.aquifer_index if aquifer_index is None else aquifer_index
        C=self.aquifer_capacity if aquifer_capacity is None else aquifer_capacity
        p,w=self._build_single_step_fn()(float(initial_pressure),float(we_prev),float(dt),float(N),float(m),float(Np),float(Rp),float(Wp),float(J),float(C))
        return float(p),float(w)
    def forward_components(self,theta,dataset):
        """Return (pressures, We, F, Eo, Eg, Efw) numpy trajectories at theta=(N,m,J,C)."""
        ds=dataset if isinstance(dataset,ProductionDataset) else prepare_production_dataset(dataset)
        th=np.asarray(theta,float); 
        if th.size==2: th=np.array([th[0],th[1],0.,1e6])
        if th.size==3: th=np.array([th[0],th[1],th[2],1e6])
        N,m,J,C=th; pressures=self.predict_pressures(th,ds)
        Bo,_=self.pvt_engine.oil_fvf_numpy(pressures); Bg,_=self.pvt_engine.gas_fvf_numpy(pressures); Rs,_=self.pvt_engine.solution_gor_numpy(pressures)
        ctx=self._context; Ns=N*1e6
        F=ds.Np*(Bo+(ds.Rp-Rs)*Bg)+ds.Wp*ctx.Bw
        Eo=Ns*((Bo-ctx.Boi)+(ctx.Rsi-Rs)*Bg)
        Eg=Ns*m*ctx.Boi*((Bg/ctx.Bgi)-1.0)
        Efw=Ns*ctx.Boi*(1+m)*ctx.eff_compressibility*(ctx.initial_pressure-pressures)
        We=np.zeros_like(pressures); we_prev=0.0
        for i in range(len(pressures)):
            if i==0: We[i]=0.0; continue
            dt=ds.step_days[i]; Cs=max(C,1e-9)
            pa=ctx.initial_pressure-we_prev/Cs; pbar=0.5*(pressures[i-1]+pressures[i])
            we_prev=we_prev+Cs*(pa-pbar)*(1-np.exp(-J*dt/Cs)); We[i]=we_prev
        return pressures,We,F,Eo,Eg,Efw
    def drive_indices(self,theta,dataset):
        p,We,F,Eo,Eg,Efw=self.forward_components(theta,dataset)
        tot=F.copy(); tot[tot==0]=np.nan
        return {"DDI":Eo/tot,"SDI":Eg/tot,"WDI":We/tot,"EDI":Efw/tot,"pressures":p,"We":We,"F":F,"Eo":Eo,"Eg":Eg,"Efw":Efw}
    # backward compat aliases
    def forward_trajectory(self,theta,dataset): return self.forward_components(theta,dataset)

__all__=["ProductionDataset","prepare_production_dataset","MaterialBalanceModel","SolverContext","fetkovich_we"]
