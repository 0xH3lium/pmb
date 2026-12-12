"""Non-cheating, strictly-positive priors. N in MMSTB, m dimensionless, J rb/d/psi, C rb/psi."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

def volumetric_N_mmstb(area_acres, net_pay_ft, porosity, Swc, Boi):
    """7758 bbl/acre-ft bulk; returns MMSTB."""
    return 7758.0*area_acres*net_pay_ft*porosity*(1.0-Swc)/Boi/1e6

@dataclass(frozen=True)
class PriorParameters:
    mode: str = "gas_cap"          # "undersaturated" (m=0, pi>pb) | "gas_cap" (m>0, pi=pb)
    median_N: float = 80.0         # MMSTB, volumetric order-of-magnitude, NOT truth
    log_std_N: float = 0.5
    median_m: float = 0.30
    log_std_m: float = 0.6
    rho_log_N_m: float = 0.0       # GOC-coupled correlation, <=0 recommended
    median_J: float = 10.0
    log_std_J: float = 1.5
    median_C: float = 5.0e5
    log_std_C: float = 1.5
    use_aquifer: bool = True
    sigma_scale: float = 50.0      # HalfNormal scale for inferred sigma [psi]
    likelihood: str = "normal"     # or "student_t"
    # --- legacy aliases (mean_* were log-space for J/C in old code; kept as properties) ---
    @property
    def correlation(self): return self.rho_log_N_m
    @property
    def mean_N(self): return self.median_N
    @property
    def mean_m(self): return self.median_m
    @property
    def mean_J(self): return float(np.log(self.median_J))
    @property
    def mean_C(self): return float(np.log(self.median_C))
    @property
    def std_N(self): return self.log_std_N
    @property
    def std_m(self): return self.log_std_m
    @property
    def std_J(self): return self.log_std_J
    @property
    def std_C(self): return self.log_std_C
    def validate_for(self, model=None):
        if self.mode not in ("undersaturated","gas_cap"): raise ValueError("mode")
        if not (-0.999 < self.rho_log_N_m <= 0.0): raise ValueError("rho_log_N_m must be in (-1,0]")
        for v in [self.median_N,self.median_m,self.median_J,self.median_C]:
            if v<=0: raise ValueError("medians positive")
        if model is not None:
            pi=float(model._context.initial_pressure); pb=float(model.pvt_engine.params.bubble_point)
            if self.mode=="undersaturated" and not pi>pb: raise ValueError("undersaturated requires pi>pb")
            if self.mode=="gas_cap" and abs(pi-pb)>1e-9: raise ValueError("gas_cap requires pi==pb")
        return self
    def to_mean_vector(self): return np.array([self.median_N,self.median_m,self.median_J,self.median_C],float)
    def to_covariance_matrix(self):
        rho=self.rho_log_N_m
        return np.array([[self.log_std_N**2,rho*self.log_std_N*self.log_std_m,0,0],[rho*self.log_std_N*self.log_std_m,self.log_std_m**2,0,0],[0,0,self.log_std_J**2,0],[0,0,0,self.log_std_C**2]],float)

# alias
ReservoirPrior = PriorParameters
__all__=["PriorParameters","ReservoirPrior","volumetric_N_mmstb"]
