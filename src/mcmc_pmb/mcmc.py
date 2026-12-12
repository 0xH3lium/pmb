"""Sampler configs. MH proposal_std is in transformed (log) space, length = n_free."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence
import numpy as np
from typing import Any

@dataclass(frozen=True)
class MetropolisHastingsConfig:
    n_iterations: int = 8000
    burn_in: int = 2000
    thinning: int = 1
    proposal_std: Sequence[float] = (0.10, 0.20, 0.30, 0.30)
    random_seed: Optional[int] = 42
    use_adaptive: bool = True
    initial_covariance: Optional[Sequence[Sequence[float]]] = None
    adaptation_start: int = 100
    adaptation_interval: int = 100
    n_chains: int = 1
    def validate(self, n_free=None):
        if self.n_iterations<=0 or self.burn_in<0 or self.thinning<=0: raise ValueError("counts")
        if self.burn_in>=self.n_iterations: raise ValueError("burn_in<n_iterations")
        if len(self.proposal_std)==0 or any(s<=0 for s in self.proposal_std): raise ValueError("proposal_std positive")
        if n_free is not None and len(self.proposal_std)!=n_free: raise ValueError(f"proposal_std len {len(self.proposal_std)} != n_free {n_free}")
        if self.use_adaptive and (self.adaptation_start<0 or self.adaptation_interval<=0): raise ValueError("adaptation")

@dataclass
class MetropolisHastingsResult:
    raw_chain: np.ndarray; log_posteriors: np.ndarray; accepted: np.ndarray; burn_in: int; thinning: int; idata: Any|None=None; map_estimate: Any|None=None; runtime_sec: float|None=None
    @property
    def acceptance_rate(self): return float(np.mean(self.accepted)) if len(self.accepted) else 0.0
    @property
    def chain(self):
        c=self.raw_chain[self.burn_in:]
        return c[::self.thinning] if self.thinning>1 else c
    @property
    def log_posteriors_chain(self):
        c=self.log_posteriors[self.burn_in:]
        return c[::self.thinning] if self.thinning>1 else c

@dataclass(frozen=True)
class NUTSConfig:
    n_samples: int = 1000; n_tune: int = 1000; target_accept: float = 0.9; max_treedepth: int = 10; random_seed: Optional[int]=42; n_chains: int=4
    dense_mass: bool = True        # 3-8x fewer leapfrogs on the correlated (logN,logm)/(logJ,logtau) ridge
    chain_method: str = "parallel" # "parallel" | "vectorized" | "sequential" (auto-downgrades if <n_chains JAX devices)
    compute_map: bool = False      # find_MAP costs a separate gradient-graph compile; no caller uses it
    def validate(self):
        if self.n_samples<=0 or self.n_tune<0 or not (0<self.target_accept<1) or self.max_treedepth<=0 or self.n_chains<2: raise ValueError("NUTS config (final runs: n_chains>=2, prefer 4)")
        if self.chain_method not in ("parallel","vectorized","sequential"): raise ValueError("chain_method")

__all__=["MetropolisHastingsConfig","MetropolisHastingsResult","NUTSConfig"]
