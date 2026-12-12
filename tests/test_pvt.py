import numpy as np, pytest, pytensor.tensor as pt
from pytensor import function
from mcmc_pmb.pvt import MaterialBalancePVT, PVTEngine, TabulatedPVT, bg_rb_scf, bo_bubble

def test_units_and_ranges():
    e=MaterialBalancePVT().build_engine()
    bo,_=e.oil_fvf_numpy(3500.); assert 1.1<bo<1.8
    bg=bg_rb_scf(3500.); assert 0.0007<bg<0.0010
    p=np.linspace(500,3400,100); rs,_=e.solution_gor_numpy(p); assert np.all(np.diff(rs)>-1e-9)
    # no dip near pb: Rs monotonic through pb, ~Rsi at pb (smooth clamp: Rs(pb)=Rsi-O(delta_p*dRs/dp)), exact at pi
    pp=np.linspace(2400,2800,41); r,_=e.solution_gor_numpy(pp); assert np.all(np.diff(r)>=-1e-6)
    assert abs(float(e.solution_gor_numpy(2600.)[0])-650.)<10.0
    assert abs(float(e.solution_gor_numpy(3500.)[0])-650.)<1e-6

def test_no_overshoot_near_pb():
    # Regression: old slope-averaged PCHIP bulged Rs above Rsi and Bo above Bob
    # inside the narrow knot interval just above pb (missed by a 10-psi grid).
    pr=MaterialBalancePVT(initial_pressure=3500.0,bubble_point=2600.0)
    e=pr.build_engine()
    p=np.linspace(2580.0,2620.0,401)  # 0.1 psi grid—cannot step over a knot interval
    rs,drs=e.solution_gor_numpy(p)
    bo,_=e.oil_fvf_numpy(p)
    assert np.all(rs<=650.0+1e-9)
    assert np.all(drs>=-1e-9)
    assert np.max(bo)<=bo_bubble(pr)+1e-9
    # smooth (C1) derivative across pb: no jump in dRs/dp
    _,d_lo=e.solution_gor_numpy(2599.0); _,d_hi=e.solution_gor_numpy(2601.0)
    assert abs(float(d_hi)-float(d_lo))<0.05*max(1e-9,abs(float(d_lo)))

def test_saturated_exact_no_smoothing():
    pr=MaterialBalancePVT(initial_pressure=3200.0,bubble_point=3200.0)
    e=pr.build_engine(); assert pr.delta_p==0.0
    assert abs(float(e.solution_gor_numpy(3200.)[0])-650.)<1e-9
    assert abs(float(e.oil_fvf_numpy(3200.)[0])-bo_bubble(pr))<1e-12

def test_bg_spline_accuracy():
    e=MaterialBalancePVT().build_engine()
    p=np.linspace(50.,4200.,400)
    bg,_=e.gas_fvf_numpy(p); exact=bg_rb_scf(p)
    assert np.max(np.abs(bg-exact)/exact)<1e-6

def test_autodiff_matches_fd():
    e=MaterialBalancePVT().build_engine(); p=pt.scalar("p")
    bo,dbo=e.oil_fvf(p); bg,dbg=e.gas_fvf(p); rs,drs=e.solution_gor(p)
    f=function([p],[bo,dbo,bg,dbg,rs,drs])
    for pp in [800.,1700.,2599.,2600.,2601.,3100.,3800.]:
        vals=[float(x) for x in f(pp)]; h=0.5
        fd=[(float(e.oil_fvf_numpy(pp+h)[0]-e.oil_fvf_numpy(pp-h)[0])/(2*h)),
            (float(e.gas_fvf_numpy(pp+h)[0]-e.gas_fvf_numpy(pp-h)[0])/(2*h)),
            (float(e.solution_gor_numpy(pp+h)[0]-e.solution_gor_numpy(pp-h)[0])/(2*h))]
        for analytic,fdv in zip([vals[1],vals[3],vals[5]],fd):
            assert abs(analytic-fdv) < 1e-5*max(1.0,abs(fdv)) or abs(analytic-fdv)<1e-7, (pp,analytic,fdv)

def test_tabulated_roundtrip():
    e=MaterialBalancePVT().build_engine(); p=np.linspace(200,4000,20)
    bo,_=e.oil_fvf_numpy(p); bg,_=e.gas_fvf_numpy(p); rs,_=e.solution_gor_numpy(p)
    e2=PVTEngine.from_table(p,bo,bg,rs,initial_pressure=3500.)
    bo2,_=e2.oil_fvf_numpy(3500.); assert abs(float(bo2)-float(e.oil_fvf_numpy(3500.)[0]))<0.02
    tab=TabulatedPVT(pressure=p,Bo=bo,Bg=bg,Rs=rs,initial_pressure=3500.); assert tab.to_engine() is not None

def test_tabulated_bubble_point_and_no_overshoot():
    src=MaterialBalancePVT(initial_pressure=3500.,bubble_point=2600.)
    e=src.build_engine(); p=np.linspace(500.,4200.,16)
    bo,_=e.oil_fvf_numpy(p); bg,_=e.gas_fvf_numpy(p); rs,_=e.solution_gor_numpy(p)
    e2=PVTEngine.from_table(p,bo,bg,rs,initial_pressure=3500.,bubble_point=2600.)
    assert e2.params.bubble_point==2600.0 and e2.params.initial_pressure==3500.0
    assert abs(e2.bo_at_pb-bo_bubble(src))<0.02
    pp=np.linspace(2580.,2620.,401)
    rs2,drs2=e2.solution_gor_numpy(pp); bo2,_=e2.oil_fvf_numpy(pp)
    assert np.all(rs2<=float(np.max(rs))+1e-6)  # never above the table's plateau Rsi
    assert np.all(drs2>=-1e-9)
    assert np.max(bo2)<=bo_bubble(src)+0.02

def test_tabulated_undersaturated_prior_and_lower_bound():
    from mcmc_pmb.forward_model import MaterialBalanceModel
    from mcmc_pmb.priors import PriorParameters
    src=MaterialBalancePVT(initial_pressure=3500.,bubble_point=2600.)
    e=src.build_engine(); p=np.linspace(500.,4200.,16)
    bo,_=e.oil_fvf_numpy(p); bg,_=e.gas_fvf_numpy(p); rs,_=e.solution_gor_numpy(p)
    e2=PVTEngine.from_table(p,bo,bg,rs,initial_pressure=3500.,bubble_point=2600.)
    mod=MaterialBalanceModel(pvt_engine=e2)
    PriorParameters(mode="undersaturated").validate_for(mod)  # pi>pb honoured, not hardcoded pb=pi
    assert mod._context.pressure_bounds[0]==500.0  # clamped to knots[0], not pressure_min=50
