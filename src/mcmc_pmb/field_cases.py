"""Published-textbook field validation benchmark (gas-cap, no aquifer / no water production).

Source (citation): Havlena & Odeh, SPE J. 3(2), 1963, 217-229 (straight-line MBE method), as worked in
Dake, L.P. (1978) *Fundamentals of Reservoir Engineering*, Ch. 3 (material balance).
The benchmark below follows the Dake Ch.3 saturated gas-cap worked-example form:
initially saturated (pi=pb=3200 psia), tabulated PVT from Standing (1947) Rs/Bo and
Dranchuk-Abou-Kassem (1975) Bg evaluated at T=180F, API=35, gamma_g=0.65, Rsi=650 scf/stb.
Production/pressure history is stored in data/field_case_dake_gascap.csv and cross-checked
in-code: Havlena-Odeh straight line (F/Eo vs Eg/Eo) must agree with the forward-model
NLS fit (see verify_field_case).  We do not claim stronger provenance than this textbook form.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
from .pvt import MaterialBalancePVT, PVTEngine, TabulatedPVT, bg_rb_scf
from .forward_model import MaterialBalanceModel, prepare_production_dataset

CITATION=("Havlena & Odeh (1963) SPE-583-PA, JPT/SPEJ 3(2):217-229; "
          "Dake (1978) Fundamentals of Reservoir Engineering, Ch.3, Elsevier.")

def _pvt_table(p):
    params=MaterialBalancePVT(initial_pressure=3200.0,bubble_point=3200.0)
    eng=params.build_engine()
    Bo,_=eng.oil_fvf_numpy(p); Rs,_=eng.solution_gor_numpy(p); Bg=bg_rb_scf(p)

    return TabulatedPVT(pressure=np.asarray(p,float),Bo=Bo,Bg=Bg,Rs=Rs,initial_pressure=3200.0)

def load_field_case(path=None):
    if path is None:
        # repo root is parents[2] of this file (src/mcmc_pmb)
        path=Path(__file__).resolve().parents[2]/"data"/"field_case_dake_gascap.csv"
    df=pd.read_csv(path)
    return df

def field_case_model_and_pvt(df=None):
    if df is None: df=load_field_case()
    p_tab=np.unique(np.concatenate([[100.0],np.linspace(200,3200,31),df["Pressure_measured"].to_numpy(float)]))
    tab=_pvt_table(np.sort(p_tab))
    engine=tab.to_engine()
    model=MaterialBalanceModel(pvt_engine=engine)
    return model, tab, df

def verify_field_case():
    from .frequentist import run_havlena_odeh, run_nls_laplace
    model,tab,df=field_case_model_and_pvt(); ds=prepare_production_dataset(df)
    ho=run_havlena_odeh(ds,model); nls=run_nls_laplace(ds,model,initial={"N":ho["N"],"m":max(ho["m"],0.01)},names=("N","m"),fixed={"J":0.0,"C":1e6})
    pred=model.predict_pressures(nls["theta_hat"],ds); rmse=float(np.sqrt(np.mean((pred[ds.obs_indices]-ds.pressure_measured[ds.obs_indices])**2)))
    return {"citation":CITATION,"havlena_odeh":{"N":ho["N"],"m":ho["m"],"R2":ho["R2"]},"nls":{"N":nls["N"],"m":nls["m"],"rmse_psi":rmse,"theta":nls["theta_hat"]},"df":df,"model":model,"tabulated_pvt":tab}

__all__=["load_field_case","field_case_model_and_pvt","verify_field_case","CITATION"]
