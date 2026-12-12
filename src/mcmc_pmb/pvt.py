
"""PVT: analytical Standing correlations (C-infinity smooth clamp at pb) + tabulated lab PVT.

Units: p psia, Bo rb/stb, Bg rb/scf, Rs scf/stb.

Architecture (see review notes):
* Analytical (``MaterialBalancePVT``): Standing Rs/Bo evaluated *directly* (no spline)
  in NumPy/PyTensor with exact closed-form derivatives. The saturated branch is
  evaluated at ``p_eff = smooth_min(p, pb)`` and the undersaturated exponential at
  ``dp_pos = smooth_max(p-pb, 0)`` (softplus in *pressure*, width ``delta_p``), so
  Rs <= Rsi and Bo <= Bob strictly, with C-infinity smoothness and curvature
  O(1/delta_p) across pb instead of a PCHIP 1/h wall. When pi == pb, delta_p = 0
  and the saturated branch is used exactly (no smoothing bias).
* Bg (both paths): a C2 not-a-knot ``CubicSpline`` is fitted to the gas expansion
  factor Eg = 1/Bg (nearly linear in p), and Bg = 1/Eg, Bg' = -Eg'/Eg^2.
* Tabulated (``TabulatedPVT``): *unmodified* PCHIP (Fritsch-Carlson monotonicity
  preserved) for Rs_sat/Bo_sat on knots p <= pb only; above pb, Rs = const and
  Bo = Bo_sat(p_eff) * exp(-co * dp_pos) with co least-squares fitted to the
  undersaturated points. Joined via the same smooth clamp when pi > pb.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pytensor.tensor as pt
from pytensor import config as pt_config
from scipy.interpolate import PchipInterpolator, CubicSpline
FloatArray = np.ndarray

# --------------------------------------------------------------------------- #
#  MaterialBalancePVT parameters
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class MaterialBalancePVT:
    initial_pressure: float = 3500.0
    bubble_point: float = 2600.0
    solution_gor_initial: float = 650.0
    oil_compress_above_pb: float = 12e-6
    reservoir_temperature_f: float = 180.0
    gas_specific_gravity: float = 0.65
    api_gravity: float = 35.0
    smooth_transition_psi: float = 20.0   # delta_p; 15-25 psi (< CCE pb uncertainty)
    pressure_min: float = 50.0
    pressure_multiplier: float = 1.2
    spline_size: int = 256                # knots for the C2 1/Bg spline
    def __post_init__(self):
        if self.bubble_point > self.initial_pressure: raise ValueError("pb>pi")
        if self.bubble_point <= 0: raise ValueError("pb>0")
        if self.reservoir_temperature_f + 459.67 == 0: raise ValueError("T")
        if self.smooth_transition_psi < 0: raise ValueError("delta_p>=0")
        if self.pressure_min <= 0: raise ValueError("pressure_min>0")
    @property
    def pressure_max(self): return self.initial_pressure * self.pressure_multiplier
    @property
    def delta_p(self):
        """Effective transition width: 0 for saturated reservoirs (pi==pb)."""
        return 0.0 if self.initial_pressure <= self.bubble_point else float(self.smooth_transition_psi)
    def build_engine(self, *, spline_size=None):
        n = int(spline_size or self.spline_size)
        knots = np.unique(np.concatenate([
            np.linspace(self.pressure_min, self.pressure_max, max(n, 32)),
            [self.bubble_point, self.initial_pressure]]))
        eg_coeffs = _cubic_spline_coeffs(knots, 1.0 / _bg_rb_scf(self, knots))
        return PVTEngine.analytic(params=self, eg_knots=knots, eg_coefficients=eg_coeffs)

# --------------------------------------------------------------------------- #
#  Standing Rs/Bo (numpy helpers, kept for tabulated-table generation etc.)
# --------------------------------------------------------------------------- #
def bg_rb_scf(p, T_f=180.0, gg=0.65):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, None)
    z = z_factor_dak(p, T_f, gg)
    return 0.005035 * z * (T_f + 459.67) / p

def _gamma_o(api): return 141.5 / (api + 131.5)
def _rs_scale(pr):
    return 10 ** (0.0125 * pr.api_gravity - 0.00091 * pr.reservoir_temperature_f) / 18.2
def _rs_raw(p, pr):
    x = np.asarray(p, dtype=float) * _rs_scale(pr)
    return pr.gas_specific_gravity * np.maximum(x, 0) ** 1.2048
def _rs_cal(pr):
    raw = float(_rs_raw(np.array([pr.bubble_point]), pr)[0])
    return pr.solution_gor_initial / raw if raw > 0 else 1.0
def _rs_numpy(pr, p):
    """Saturated-branch Rs (calibrated so Rs(pb)=Rsi), constant above pb (sharp)."""
    p = np.asarray(p, dtype=float); pb = pr.bubble_point
    return np.where(p >= pb, pr.solution_gor_initial, _rs_cal(pr) * _rs_raw(np.maximum(p, 1e-9), pr))
def bo_bubble(pr):
    gg = pr.gas_specific_gravity; go = _gamma_o(pr.api_gravity); T = pr.reservoir_temperature_f
    return 0.9759 + 0.00012 * (pr.solution_gor_initial * np.sqrt(gg / go) + 1.25 * T) ** 1.2
def _bo_numpy(pr, p):
    p = np.asarray(p, dtype=float); pb = pr.bubble_point; Bob = bo_bubble(pr)
    rs = _rs_numpy(pr, p); gg = pr.gas_specific_gravity; go = _gamma_o(pr.api_gravity); T = pr.reservoir_temperature_f
    below = 0.9759 + 0.00012 * (rs * np.sqrt(gg / go) + 1.25 * T) ** 1.2
    above = Bob * np.exp(-pr.oil_compress_above_pb * (p - pb))
    return np.where(p >= pb, above, below)
def _bg_rb_scf(pr, p): return bg_rb_scf(p, pr.reservoir_temperature_f, pr.gas_specific_gravity)

def z_factor_dak(p_psia, T_f, gg):
    p = np.asarray(p_psia, dtype=float)
    tpc = 169.2 + 349.5 * gg - 74 * gg ** 2; ppc = 756.8 - 131 * gg - 3.6 * gg ** 2
    tpr = (T_f + 459.67) / tpc; ppr = p / ppc
    a1, a2, a3 = 0.3265, -1.07, -0.5339; a4, a5, a6 = 0.01569, -0.05165, 0.5475
    a7, a8, a9 = -0.7361, 0.1844, 0.1056; a10, a11 = 0.6134, 0.7210
    c1 = a1 + a2 / tpr + a3 / tpr ** 3 + a4 / tpr ** 4 + a5 / tpr ** 5; c2 = a6 + a7 / tpr + a8 / tpr ** 2
    c3 = -a9 * (a7 / tpr + a8 / tpr ** 2); c4 = a10 / tpr ** 3
    target = 0.27 * ppr / tpr; rho = np.maximum(target, 1e-10)
    for _ in range(100):
        e = np.exp(-a11 * rho ** 2)
        f = rho + c1 * rho ** 2 + c2 * rho ** 3 + c3 * rho ** 6 + c4 * rho ** 3 * (1 + a11 * rho ** 2) * e - target
        df = 1 + 2 * c1 * rho + 3 * c2 * rho ** 2 + 6 * c3 * rho ** 5 + c4 * rho ** 2 * e * (3 + 3 * a11 * rho ** 2 - 2 * a11 ** 2 * rho ** 4)
        df = np.where(np.abs(df) > 1e-14, df, np.where(df >= 0, 1e-14, -1e-14))
        nxt = np.maximum(rho - f / df, 1e-10)
        if np.max(np.abs(nxt - rho)) < 1e-12: rho = nxt; break
        rho = nxt
    return 0.27 * ppr / (rho * tpr)

# --------------------------------------------------------------------------- #
#  Spline coefficients
# --------------------------------------------------------------------------- #
def _pchip_coeffs(knots, values):
    """Unmodified Fritsch-Carlson PCHIP -> cubic coeffs (descending powers of dx)."""
    knots = np.asarray(knots, float); values = np.asarray(values, float)
    if len(knots) < 2:
        return np.empty((0, 4))
    slopes = PchipInterpolator(knots, values, extrapolate=False).derivative()(knots)
    h = np.diff(knots); y0 = values[:-1]; y1 = values[1:]; m0 = slopes[:-1]; m1 = slopes[1:]
    out = np.empty((len(knots) - 1, 4))
    out[:, 0] = (2 * y0 - 2 * y1 + h * (m0 + m1)) / h ** 3
    out[:, 1] = (-3 * y0 + 3 * y1 - 2 * h * m0 - h * m1) / h ** 2
    out[:, 2] = m0
    out[:, 3] = y0
    return out

def _cubic_spline_coeffs(knots, values):
    """C2 not-a-knot cubic spline coeffs (descending powers of dx). For Eg=1/Bg."""
    cs = CubicSpline(knots, values, bc_type="not-a-knot")
    return cs.c.T.copy()  # (n-1, 4)

def _eval_np(p, knots, coeffs, idx=None):
    p = np.clip(np.asarray(p, dtype=float), knots[0], knots[-1])
    if idx is None:
        idx = np.clip(np.searchsorted(knots, p, side="right") - 1, 0, len(coeffs) - 1)
    dx = p - knots[idx]; c = coeffs[idx]
    return ((c[..., 0] * dx + c[..., 1]) * dx + c[..., 2]) * dx + c[..., 3], (3 * c[..., 0] * dx + 2 * c[..., 1]) * dx + c[..., 2]

def _eval_pt_general(p, knots, coeffs, idx=None):
    """Cubic-coeff eval in PyTensor (scalar/array). Pass a shared idx to avoid
    repeating searchsorted when several splines share the same knots."""
    shape = p.shape
    pf = pt.reshape(pt.clip(p, knots[0], knots[-1]), (-1,))
    if idx is None:
        try:
            idx = pt.searchsorted(knots, pf, side="right") - 1
        except Exception:
            idx = pt.sum(pt.ge(pt.expand_dims(pf, 1), knots[:-1]), axis=1, dtype="int64") - 1
        idx = pt.clip(idx, 0, coeffs.shape[0] - 1)
    dx = pf - knots[idx]; c = coeffs[idx]
    vals = ((c[:, 0] * dx + c[:, 1]) * dx + c[:, 2]) * dx + c[:, 3]
    grads = (3 * c[:, 0] * dx + 2 * c[:, 1]) * dx + c[:, 2]
    return pt.reshape(vals, shape), pt.reshape(grads, shape), idx

# --------------------------------------------------------------------------- #
#  Smooth regime transition (pressure space)
# --------------------------------------------------------------------------- #
def _softplus_np(x): return np.logaddexp(0.0, x)
def _sigmoid_np(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

def _smooth_split_np(p, pb, delta):
    if delta > 0.0:
        u = (pb - p) / delta
        sp = _softplus_np(u)  # softplus(-u) = softplus(u) - u
        sig = _sigmoid_np(u)  # sigmoid(-u) = 1 - sigmoid(u)
        return pb - delta * sp, delta * (sp - u), sig, 1.0 - sig
    return np.minimum(p, pb), np.maximum(p - pb, 0.0), np.where(p <= pb, 1.0, 0.0), np.where(p > pb, 1.0, 0.0)

def _smooth_split_pt(p, pb, delta):
    if delta > 0.0:
        u = (pb - p) / delta
        sp = pt.softplus(u)   # softplus(-u) = softplus(u) - u
        sig = pt.sigmoid(u)   # sigmoid(-u) = 1 - sigmoid(u)
        return pb - delta * sp, delta * (sp - u), sig, 1.0 - sig
    return pt.minimum(p, pb), pt.maximum(p - pb, 0.0), pt.switch(p <= pb, 1.0, 0.0), pt.switch(p > pb, 1.0, 0.0)

# Degree-20 Chebyshev (converted to power basis in scaled x) for Eg=1/Bg:
# max rel. error on Bg ~1e-8 over [p_min, p_max] (validated at engine build;
# falls back to the cubic spline if validation fails for exotic params).
def _eg_poly_coeffs(params, deg=20):
    lo, hi = float(params.pressure_min), float(params.pressure_max)
    ctr, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    xs = np.linspace(lo, hi, 1024)
    eg = 1.0 / _bg_rb_scf(params, xs)
    cheb = np.polynomial.chebyshev.Chebyshev.fit((xs - ctr) / half, eg, deg)
    power = np.polynomial.chebyshev.cheb2poly(cheb.coef)  # ascending powers of scaled x
    # validate on an independent dense grid
    xt = np.linspace(lo, hi, 512); egt = 1.0 / _bg_rb_scf(params, xt)
    approx = np.polynomial.polynomial.polyval((xt - ctr) / half, power)
    if np.max(np.abs(approx - egt) / np.maximum(np.abs(egt), 1e-300)) > 1e-6:
        return np.empty(0), ctr, half
    return power, ctr, half

def _eg_poly_eval_np(p, coeffs, ctr, half):
    x = (np.clip(np.asarray(p, float), ctr - half, ctr + half) - ctr) / half
    eg = np.polynomial.polynomial.polyval(x, coeffs)
    deg = np.polynomial.polynomial.polyval(x, np.polynomial.polynomial.polyder(coeffs)) / half
    return eg, deg

def _eg_poly_eval_pt(p, coeffs, ctr, half):
    """Horner eval of Eg polynomial (numpy ascending coeffs baked in as constants)."""
    coeffs = np.asarray(coeffs, float)
    lo, hi = ctr - half, ctr + half
    x = (pt.clip(p, lo, hi) - ctr) / half
    def horner(c):
        out = pt.full(x.shape, float(c[-1]), dtype=x.dtype) if hasattr(x, 'shape') and x.ndim else pt.as_tensor_variable(float(c[-1]))
        for a in c[::-1][1:]:
            out = out * x + float(a)
        return out
    eg = horner(coeffs)
    dcoeffs = coeffs[1:] * np.arange(1, len(coeffs))
    deg = horner(dcoeffs) / half if len(dcoeffs) else pt.zeros_like(eg)
    return eg, deg

# --------------------------------------------------------------------------- #
#  Tabulated lab PVT
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class TabulatedPVT:
    pressure: FloatArray; Bo: FloatArray; Bg: FloatArray; Rs: FloatArray
    initial_pressure: float | None = None
    bubble_point: float | None = None
    smooth_transition_psi: float = 20.0
    def to_engine(self):
        self.__post_init__()
        p = np.asarray(self.pressure, float); bo = np.asarray(self.Bo, float)
        bg = np.asarray(self.Bg, float); rs = np.asarray(self.Rs, float)
        pi = float(self.initial_pressure) if self.initial_pressure is not None else float(p[-1])
        if self.bubble_point is not None:
            pb = float(self.bubble_point)
        else:
            pb = float(p[int(np.argmax(bo))])  # Bo peaks at pb
        params = MaterialBalancePVT(initial_pressure=pi, bubble_point=pb,
                                    smooth_transition_psi=float(self.smooth_transition_psi))
        return PVTEngine.from_arrays(p, bo, bg, rs, params=params)
    def __post_init__(self):
        p = np.asarray(self.pressure, float)
        if not (len(p) == len(self.Bo) == len(self.Bg) == len(self.Rs)): raise ValueError("table lengths")
        if len(p) < 2: raise ValueError("table >=2 rows")
        if np.any(np.diff(p) <= 0): raise ValueError("pressure increasing")
        if np.any(np.asarray(self.Bg, float) <= 0): raise ValueError("Bg>0")
        if np.any(np.asarray(self.Bo, float) <= 0): raise ValueError("Bo>0")
        if np.any(np.asarray(self.Rs, float) < 0): raise ValueError("Rs>=0")
        if self.smooth_transition_psi < 0: raise ValueError("delta_p>=0")

# --------------------------------------------------------------------------- #
#  PVTEngine
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class PVTEngine:
    params: MaterialBalancePVT
    knots: FloatArray
    oil_coefficients: FloatArray     # tabulated: Bo_sat PCHIP on p<=pb; analytical: empty
    gas_coefficients: FloatArray     # Eg=1/Bg C2 spline coeffs on `knots`
    rs_coefficients: FloatArray      # tabulated: Rs_sat PCHIP on p<=pb; analytical: empty
    _mode: str = field(default="tabulated", repr=False)
    _sat_knots: FloatArray = field(default=None, repr=False)
    _co_above: float = field(default=0.0, repr=False)
    _delta_p: float = field(default=0.0, repr=False)
    _rs_cal: float = field(default=1.0, repr=False)
    _rs_scale: float = field(default=1.0, repr=False)
    _eg_coeffs: FloatArray = field(default=None, repr=False)  # ascending power coeffs (analytic only)
    _eg_center: float = field(default=0.0, repr=False)
    _eg_halfwidth: float = field(default=1.0, repr=False)
    _rs_prefactor: float = field(default=0.0, repr=False)  # cal*gg*scale**1.2048
    _sqrt_gg_go: float = field(default=0.0, repr=False)
    _125_T: float = field(default=0.0, repr=False)
    _knots_tensor: object = field(init=False, repr=False, default=None)
    _bo_tensor: object = field(init=False, repr=False, default=None)
    _bg_tensor: object = field(init=False, repr=False, default=None)
    _rs_tensor: object = field(init=False, repr=False, default=None)
    _sat_knots_tensor: object = field(init=False, repr=False, default=None)
    def __post_init__(self):
        for n, v in [("_knots_tensor", self.knots), ("_bg_tensor", self.gas_coefficients)]:
            object.__setattr__(self, n, pt.as_tensor_variable(np.asarray(v, dtype=pt_config.floatX)))
        for n, v in [("_bo_tensor", self.oil_coefficients), ("_rs_tensor", self.rs_coefficients)]:
            arr = np.asarray(v, dtype=pt_config.floatX)
            object.__setattr__(self, n, pt.as_tensor_variable(arr if arr.size else np.zeros((0, 4), dtype=pt_config.floatX)))
        sat = self.knots if self._sat_knots is None else np.asarray(self._sat_knots, float)
        object.__setattr__(self, "_sat_knots_tensor", pt.as_tensor_variable(sat.astype(pt_config.floatX)))
        # Precompute Standing constants once: rs = prefactor * p_eff**1.2048 (one pow, derivative free)
        pr = self.params
        object.__setattr__(self, "_sqrt_gg_go", float(np.sqrt(pr.gas_specific_gravity / _gamma_o(pr.api_gravity))))
        object.__setattr__(self, "_125_T", float(1.25 * pr.reservoir_temperature_f))
        # _rs_cal/_rs_scale may be unset for manually-constructed engines; derive then
        cal = float(self._rs_cal) if self._rs_cal else float(_rs_cal(pr))
        scale = float(self._rs_scale) if self._rs_scale else float(_rs_scale(pr))
        object.__setattr__(self, "_rs_cal", cal); object.__setattr__(self, "_rs_scale", scale)
        object.__setattr__(self, "_rs_prefactor", float(cal * pr.gas_specific_gravity * scale ** 1.2048))

    @classmethod
    def analytic(cls, params, eg_knots, eg_coefficients):
        eg_coeffs, eg_ctr, eg_half = _eg_poly_coeffs(params)
        return cls(params=params, knots=np.asarray(eg_knots, float),
                   oil_coefficients=np.empty((0, 4)), gas_coefficients=np.asarray(eg_coefficients, float),
                   rs_coefficients=np.empty((0, 4)), _mode="analytical",
                   _sat_knots=np.asarray(eg_knots, float),
                   _co_above=float(params.oil_compress_above_pb), _delta_p=float(params.delta_p),
                   _rs_cal=float(_rs_cal(params)), _rs_scale=float(_rs_scale(params)),
                   _eg_coeffs=eg_coeffs, _eg_center=float(eg_ctr), _eg_halfwidth=float(eg_half))

    @classmethod
    def from_arrays(cls, knots, bo, bg, rs, params=None):
        """Tabulated engine: unmodified PCHIP split at pb + C2 spline on Eg=1/Bg."""
        knots = np.asarray(knots, float); order = np.argsort(knots); knots = knots[order]
        bo = np.asarray(bo, float)[order]; bg = np.asarray(bg, float)[order]; rs = np.asarray(rs, float)[order]
        if params is None:
            params = MaterialBalancePVT(initial_pressure=float(knots[-1]), bubble_point=float(knots[-1]))
        pb = float(params.bubble_point); pi = float(params.initial_pressure)
        # saturated-branch knots: p <= pb, with pb inserted (linear interp) if needed
        sat_mask = knots <= pb
        sat_knots = list(knots[sat_mask]); sat_bo = list(bo[sat_mask]); sat_rs = list(rs[sat_mask])
        if knots[0] <= pb < knots[-1] and not np.any(knots == pb):
            sat_knots.append(pb)
            sat_bo.append(float(PchipInterpolator(knots, bo)(pb))); sat_rs.append(float(PchipInterpolator(knots, rs)(pb)))
        if not sat_knots:  # pb below table: degenerate constant saturated branch at table low end
            sat_knots = [float(knots[0])]; sat_bo = [float(bo[0])]; sat_rs = [float(rs[0])]
        sat_knots = np.asarray(sat_knots, float); sat_bo = np.asarray(sat_bo, float); sat_rs = np.asarray(sat_rs, float)
        # undersaturated oil compressibility: LS fit of -log(Bo/Bo_pb) vs (p-pb) for p>pb
        co = 0.0
        above = knots > pb
        if np.any(above) and len(sat_knots) >= 1:
            bob = float(PchipInterpolator(knots, bo)(pb)) if knots[0] <= pb <= knots[-1] else float(sat_bo[-1])
            x = knots[above] - pb; y = -np.log(np.maximum(bo[above], 1e-12) / bob)
            if np.dot(x, x) > 0: co = max(float(np.dot(x, y) / np.dot(x, x)), 0.0)
        delta = float(params.smooth_transition_psi) if (pi > pb and pb < knots[-1]) else 0.0
        return cls(params=params, knots=knots,
                   oil_coefficients=_pchip_coeffs(sat_knots, sat_bo),
                   gas_coefficients=_cubic_spline_coeffs(knots, 1.0 / bg),
                   rs_coefficients=_pchip_coeffs(sat_knots, sat_rs),
                   _mode="tabulated", _sat_knots=sat_knots, _co_above=co, _delta_p=delta)

    @classmethod
    def from_table(cls, pressure, Bo, Bg, Rs, initial_pressure=None, bubble_point=None, smooth_transition_psi=20.0):
        return TabulatedPVT(pressure=np.asarray(pressure, float), Bo=np.asarray(Bo, float),
                            Bg=np.asarray(Bg, float), Rs=np.asarray(Rs, float),
                            initial_pressure=initial_pressure, bubble_point=bubble_point,
                            smooth_transition_psi=smooth_transition_psi).to_engine()

    # -- reference values --------------------------------------------------- #
    @property
    def oil_at_initial(self): return float(self.oil_fvf_numpy(self.params.initial_pressure)[0])
    @property
    def gas_at_initial(self): return float(self.gas_fvf_numpy(self.params.initial_pressure)[0])
    @property
    def rs_at_initial(self): return float(self.solution_gor_numpy(self.params.initial_pressure)[0])
    @property
    def bo_at_pb(self): return float(self.oil_fvf_numpy(self.params.bubble_point)[0])

    # -- core evaluation (numpy) -------------------------------------------- #
    def _eval_all_np(self, p):
        pr = self.params; pb = float(pr.bubble_point); delta = float(self._delta_p)
        p_arr = np.asarray(p, dtype=float)
        p_clip = np.clip(p_arr, self.knots[0], self.knots[-1])
        if self._mode == "analytical" and self._eg_coeffs is not None and len(np.asarray(self._eg_coeffs)):
            eg, deg = _eg_poly_eval_np(p_clip, self._eg_coeffs, float(self._eg_center), float(self._eg_halfwidth))
        else:
            # Bg from Eg spline: single searchsorted on the full/Eg knots
            eg, deg = _eval_np(p_clip, self.knots, self.gas_coefficients)
        eg_safe = np.where(np.abs(eg) < 1e-12, np.where(eg >= 0, 1e-12, -1e-12), eg)
        bg = 1.0 / eg_safe; dbg = -deg / eg_safe ** 2
        if self._mode == "analytical":
            bo, dbo, rs, drs = self._standing_np(p_arr, pb, delta)
        else:
            # tabulated: smooth-clamp in pressure, saturated PCHIP on p_eff
            p_eff, dp_pos, dpe, dpp = _smooth_split_np(p_clip, pb, delta)
            if len(self._sat_knots) >= 2:
                idx = np.clip(np.searchsorted(self._sat_knots, np.clip(p_eff, self._sat_knots[0], self._sat_knots[-1]), side="right") - 1, 0, len(self._sat_knots) - 2)
                bo_sat, dbo_dpeff = _eval_np(p_eff, self._sat_knots, self.oil_coefficients, idx=idx)
                rs, drs_dpeff = _eval_np(p_eff, self._sat_knots, self.rs_coefficients, idx=idx)
            else:
                bo_sat = np.full_like(p_eff, float(self.oil_coefficients[0, 3]) if len(self.oil_coefficients) else 1.0)
                dbo_dpeff = np.zeros_like(p_eff); rs = np.full_like(p_eff, float(self.rs_coefficients[0, 3]) if len(self.rs_coefficients) else 0.0); drs_dpeff = np.zeros_like(p_eff)
            att = np.exp(-self._co_above * dp_pos)
            bo = bo_sat * att; dbo = dbo_dpeff * dpe * att - self._co_above * bo * dpp
            drs = drs_dpeff * dpe
        return bo, dbo, bg, dbg, rs, drs

    def _standing_np(self, p, pb, delta):
        pr = self.params; gg = pr.gas_specific_gravity; go = _gamma_o(pr.api_gravity); T = pr.reservoir_temperature_f
        p_eff, dp_pos, dpe, dpp = _smooth_split_np(np.asarray(p, float), pb, delta)
        p_safe = np.maximum(p_eff, 1e-9)
        rs = self._rs_prefactor * p_safe ** 1.2048  # one pow
        drs_dpeff = 1.2048 * rs / p_safe           # 0 extra pows (was base**0.2048)
        drs = drs_dpeff * dpe
        f = rs * self._sqrt_gg_go + self._125_T
        bo_term = 0.00012 * f ** 1.2               # one pow
        bo_sat = 0.9759 + bo_term
        dbo_sat_dp = (1.2 * bo_term / f) * self._sqrt_gg_go * drs  # drs includes dp_eff/dp; 0 extra pows
        att = np.exp(-self._co_above * dp_pos)
        bo = bo_sat * att
        dbo = dbo_sat_dp * att - self._co_above * bo * dpp
        return bo, dbo, rs, drs

    # -- core evaluation (pytensor) ----------------------------------------- #
    def _eval_all_pt(self, p):
        pr = self.params; pb = float(pr.bubble_point); delta = float(self._delta_p)
        if self._mode == "analytical" and self._eg_coeffs is not None and len(np.asarray(self._eg_coeffs)):
            eg, deg = _eg_poly_eval_pt(p, self._eg_coeffs, float(self._eg_center), float(self._eg_halfwidth))
        else:
            # one searchsorted on Eg/full knots, shared by Bg
            eg, deg, _idx = _eval_pt_general(p, self._knots_tensor, self._bg_tensor)
        eg_safe = pt.switch(pt.abs(eg) < 1e-12, pt.switch(pt.lt(eg, 0), -1e-12, 1e-12), eg)
        bg = 1.0 / eg_safe; dbg = -deg / eg_safe ** 2
        if self._mode == "analytical":
            bo, dbo, rs, drs = self._standing_pt(p, pb, delta)
        else:
            p_clip = pt.clip(p, self.knots[0], self.knots[-1])
            p_eff, dp_pos, dpe, dpp = _smooth_split_pt(p_clip, pb, delta)
            if len(self._sat_knots) >= 2:
                bo_sat, dbo_dpeff, idx = _eval_pt_general(p_eff, self._sat_knots_tensor, self._bo_tensor)
                rs_sat, drs_dpeff, _ = _eval_pt_general(p_eff, self._sat_knots_tensor, self._rs_tensor, idx=idx)
                rs = rs_sat
            else:
                bo_sat = pt.full(p_eff.shape, float(self.oil_coefficients[0, 3]) if len(self.oil_coefficients) else 1.0, dtype=pt_config.floatX) if p_eff.ndim else pt.as_tensor_variable(float(self.oil_coefficients[0, 3]) if len(self.oil_coefficients) else 1.0)
                dbo_dpeff = pt.zeros_like(bo_sat); rs = pt.zeros_like(bo_sat); drs_dpeff = pt.zeros_like(bo_sat)
            att = pt.exp(-self._co_above * dp_pos)
            bo = bo_sat * att; dbo = dbo_dpeff * dpe * att - self._co_above * bo * dpp
            drs = drs_dpeff * dpe
        return bo, dbo, bg, dbg, rs, drs

    def _standing_pt(self, p, pb, delta):
        pr = self.params; gg = float(pr.gas_specific_gravity); go = float(_gamma_o(pr.api_gravity)); T = float(pr.reservoir_temperature_f)
        p_eff, dp_pos, dpe, dpp = _smooth_split_pt(p, pb, delta)
        p_safe = pt.maximum(p_eff, 1e-9)
        rs = float(self._rs_prefactor) * p_safe ** 1.2048  # one pow
        drs_dpeff = 1.2048 * rs / p_safe                    # 0 extra pows
        drs = drs_dpeff * dpe
        f = rs * float(self._sqrt_gg_go) + float(self._125_T)
        bo_term = 0.00012 * f ** 1.2
        bo_sat = 0.9759 + bo_term
        dbo_sat_dp = (1.2 * bo_term / f) * float(self._sqrt_gg_go) * drs
        att = pt.exp(-float(self._co_above) * dp_pos)
        bo = bo_sat * att
        dbo = dbo_sat_dp * att - float(self._co_above) * bo * dpp
        return bo, dbo, rs, drs

    # -- public API ---------------------------------------------------------- #
    def oil_fvf(self, p): bo, dbo, *_ = self._eval_all_pt(p); return bo, dbo
    def gas_fvf(self, p): *_, bg, dbg, _rs, _drs = self._eval_all_pt(p); return bg, dbg
    def solution_gor(self, p): *_, rs, drs = self._eval_all_pt(p); return rs, drs
    def oil_fvf_numpy(self, p): bo, dbo, *_ = self._eval_all_np(p); return bo, dbo
    def gas_fvf_numpy(self, p): _, _, bg, dbg, *_ = self._eval_all_np(p); return bg, dbg
    def solution_gor_numpy(self, p): *_, rs, drs = self._eval_all_np(p); return rs, drs
    def evaluate_all(self, p):
        """Single Eg searchsorted (+ saturated-branch lookup for tabulated)."""
        return self._eval_all_pt(p)
    def evaluate_all_numpy(self, p):
        return self._eval_all_np(p)

__all__ = ["MaterialBalancePVT", "PVTEngine", "TabulatedPVT", "bg_rb_scf", "z_factor_dak", "bo_bubble"]
