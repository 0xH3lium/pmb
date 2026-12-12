"""Gaussian/Student-t log-likelihood helpers (t>0 only)."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy.stats import norm, t as student_t
from .forward_model import MaterialBalanceModel, prepare_production_dataset

def log_likelihood(parameters, production_data, model, pressure_uncertainty=50.0, likelihood="normal", nu=5.0):
    if pressure_uncertainty<=0: raise ValueError("sigma>0")
    ds=production_data if hasattr(production_data,"time_days") else prepare_production_dataset(production_data)
    pred=model.predict_pressures(parameters,ds)
    idx=ds.obs_indices; y=ds.pressure_measured[idx]; mu=pred[idx]
    if likelihood=="student_t": return float(np.sum(student_t.logpdf(y,df=nu,loc=mu,scale=pressure_uncertainty)))
    return float(np.sum(norm.logpdf(y,loc=mu,scale=pressure_uncertainty)))
__all__=["log_likelihood"]
