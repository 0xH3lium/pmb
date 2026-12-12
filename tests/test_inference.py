import numpy as np, pytest, arviz as az
from mcmc_pmb.pvt import MaterialBalancePVT
from mcmc_pmb.forward_model import MaterialBalanceModel, prepare_production_dataset
from mcmc_pmb.synthetic import generate_synthetic_dataset
from mcmc_pmb.priors import PriorParameters
from mcmc_pmb.mcmc import NUTSConfig
from mcmc_pmb.pymc_model import run_sampler
from mcmc_pmb.analysis import summarize_chain

@pytest.mark.slow
def test_nuts_smoke():
    df=generate_synthetic_dataset(pvt_params=MaterialBalancePVT(initial_pressure=3200,bubble_point=3200),true_N=100.,true_m=0.5,aquifer_J=0.,n_steps=15,measurement_noise=10.,random_seed=7)
    ds=prepare_production_dataset(df); mod=MaterialBalanceModel(pvt_params=MaterialBalancePVT(initial_pressure=3200,bubble_point=3200))
    prior=PriorParameters(mode="gas_cap",median_N=80.,log_std_N=0.5,median_m=0.3,log_std_m=0.6,use_aquifer=False)
    res=run_sampler(NUTSConfig(n_samples=300,n_tune=300,n_chains=2,target_accept=0.9,random_seed=1),prior,ds,mod,sampler_type="nuts")
    idata=res.idata
    assert idata.posterior["theta"].values.shape[0]==2  # chains retained, not flattened in idata
    summ=summarize_chain(idata,truth={"N":100.,"m":0.5},prior=prior,runtime_sec=res.runtime_sec)
    print(summ.to_string())
    assert (summ.loc[summ.sd>0,"r_hat"]<1.05).all()
    div=int(idata.sample_stats["diverging"].values.sum()); assert div==0
    for name,true in [("N",100.),("m",0.5)]:
        r=summ[summ.parameter==name].iloc[0]; assert r["hdi_5%"]<=true<=r["hdi_95%"], (name,r.to_dict())
    assert "obs" in idata.posterior_predictive
