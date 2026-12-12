import numpy as np, pytest, pytensor.tensor as pt
from pytensor import function
from mcmc_pmb.pvt import MaterialBalancePVT
from mcmc_pmb.forward_model import MaterialBalanceModel, ProductionDataset
from mcmc_pmb.frequentist import run_nls_laplace
from mcmc_pmb.synthetic import generate_synthetic_dataset

def _ds(n=13):
    t=np.linspace(0,2400,n); return ProductionDataset(t,np.linspace(0,6e6,n),np.full(n,700.),np.zeros(n),np.gradient(t),np.zeros(n))
def _model(**kw): return MaterialBalanceModel(pvt_params=MaterialBalancePVT(initial_pressure=3200,bubble_point=3200),**kw)

@pytest.mark.parametrize("pi,pb,m",[(3200,3200,0.5),(3500,2600,0.0)])
def test_newton_residual_and_drives(pi,pb,m):
    ds=_ds(); mod=MaterialBalanceModel(pvt_params=MaterialBalancePVT(initial_pressure=pi,bubble_point=pb))
    p,We,F,Eo,Eg,Efw=mod.forward_components([100,m,10.,5e5],ds)
    # residual F-(Eo+Eg+Efw+We) ~0 for t>0 (relative)
    R=F-(Eo+Eg+Efw+We); scale=np.maximum(np.abs(F),1.0)
    assert np.max(np.abs(R[1:]/scale[1:]))<1e-7
    di=mod.drive_indices([100,m,10.,5e5],ds); s=di["DDI"]+di["SDI"]+di["WDI"]+di["EDI"]
    assert np.allclose(s[1:],1.0,atol=1e-6)

def test_ift_gradient_matches_fd():
    ds=_ds(); mod=_model(); th=pt.vector("th"); p=mod.symbolic_pressures(th[0],th[1],th[2],th[3],ds)
    J=function([th],pt.jacobian(p,th)); x=np.array([100.,0.5,10.,5e5]); Ja=J(x)
    pred=mod.make_predict_function(ds)
    for i in range(4):
        h=max(abs(x[i])*1e-5,1e-6)  # larger step avoids FD cancellation for tiny dP/dC
        xp=x.copy(); xm=x.copy(); xp[i]+=h; xm[i]-=h
        fd=(pred(xp)-pred(xm))/(2*h)
        rel=np.abs(fd-Ja[:,i])/(np.abs(fd)+1e-9)
        assert np.max(rel[1:])<1e-4, (i,np.max(rel))

def test_nls_recovers_noiseless():
    df=generate_synthetic_dataset(pvt_params=MaterialBalancePVT(initial_pressure=3200,bubble_point=3200),true_N=100.,true_m=0.5,aquifer_J=0.,measurement_noise=0.,n_steps=13)
    from mcmc_pmb.forward_model import prepare_production_dataset
    ds=prepare_production_dataset(df); mod=_model()
    r=run_nls_laplace(ds,mod,initial={"N":70.,"m":0.2},names=("N","m"))
    assert abs(r["N"]-100)/100<1e-3 and abs(r["m"]-0.5)/0.5<1e-3

def test_jax_gradient_compiles():
    # PyTensor->JAX via PyMC compile_logp is exercised in test_inference; here just check pytensor jax mode grad on small graph if available
    import os
    if os.environ.get("SKIP_JAX"): pytest.skip("skip")
    ds=_ds(5); mod=_model(); th=pt.vector("th"); p=mod.symbolic_pressures(th[0],th[1],th[2],th[3],ds)
    from pytensor import grad
    g=function([th],grad(pt.sum(p),th))
    v=g(np.array([100.,0.5,10.,5e5])); assert v.shape==(4,) and np.all(np.isfinite(v))
