from dataclasses import dataclass, field
import warnings
import numpy as np
from iminuit import Minuit
from iminuit.cost import ExtendedBinnedNLL

import lab_compton.parameters as par
from lab_compton.models import MODELS, ComptonStep, fwhm_from_logpdf

### FIT ###

@dataclass
class FitResult:
    '''Container for the result of a single peak fit.'''
    model:         str
    names:         tuple
    values:        dict
    errors:        dict
    cov:           np.ndarray | None
    valid:         bool
    accurate:      bool
    at_limit:      bool
    above_max_edm: bool
    deviance:      float
    ndof:          int
    window:        tuple
    channels:      np.ndarray
    counts:        np.ndarray
    expected:      np.ndarray
    minos:         dict = field(default_factory=dict)

    def _has_valid_cov(self):
        return (
            self.cov is not None
            and isinstance(self.cov, np.ndarray)
            and self.cov.ndim == 2
            and np.all(np.isfinite(self.cov))
        )
    
    #v = value, e = error
    
    def param(self, name, minos=True):
        '''(value, lower_err, upper_err),  lower<=0<=upper.'''
        if minos and name in self.minos and self.minos[name]["valid"]:
            m = self.minos[name]
            return self.values[name], m["lower"], m["upper"]
        e = self.errors[name]
        return self.values[name], -e, e

    def _mode_and_gradient(self):
        '''
        Physical peak position (mode = mu + sigma * mode_z) and its gradient
        with respect to all fit parameters.
        '''
        g = np.zeros(len(self.names), dtype=float)
        idx_mu = self.names.index("mu")
        g[idx_mu] = 1.0

        sig_cls = MODELS[self.model]().signal
        if sig_cls.params == ("n_sig", "mu", "sigma") or not hasattr(sig_cls, "mode_z"):
            return float(self.values["mu"]), g

        shape_names = [k for k in sig_cls.params if k not in ("n_sig", "mu", "sigma")]
        if not shape_names:
            return float(self.values["mu"]), g

        sigma = float(self.values["sigma"])
        shape_vals = {k: float(self.values[k]) for k in shape_names}

        def _mz(sv):
            return float(sig_cls.mode_z(*[sv[k] for k in shape_names]))

        mz0 = _mz(shape_vals)
        x_mode = float(self.values["mu"]) + sigma * mz0
        g[self.names.index("sigma")] = mz0

        for k in shape_names:
            h = 1e-6 * max(abs(shape_vals[k]), 1.0)
            up = dict(shape_vals)
            up[k] += h
            dn = dict(shape_vals)
            dn[k] -= h
            g[self.names.index(k)] = sigma * (_mz(up) - _mz(dn)) / (2.0 * h)

        return x_mode, g

    def peak_position(self):
        '''Physical peak maximum (mode) in channels and its HESSE error.'''
        x_pk, g_pk = self._mode_and_gradient()
        if not self._has_valid_cov():
            return x_pk, np.nan
        return x_pk, float(np.sqrt(max(g_pk @ self.cov @ g_pk, 0.0)))

    def centroid(self):
        '''
        Fit location parameter `mu` with symmetric HESSE error.
        Note: for EMG, `mu` is the Gaussian core center, not the peak mode;
        use `peak_position()` for the physical peak maximum.            
        '''
        return self.values["mu"], self.errors["mu"]
    
    def _fwhm_and_gradient(self):
        '''
        FWHM and its gradient with respect to the fit parameters.

        Fast path: pure Gaussian (analytical, no solver, no FD).

        General path: works in standardised z = (x - mu) / sigma, so
            FWHM = sigma * width_z(shape params)
        and d FWHM / d sigma = width_z (exact, no FD). Only shape parameters need numerical derivatives.
        '''
        g = np.zeros(len(self.names))
        m_model = MODELS[self.model]()
        sig_cls = m_model.signal

        # ---- Fast path: pure Gaussian ----
        if sig_cls.params == ("n_sig", "mu", "sigma"):
            g[self.names.index("sigma")] = par.FWHM_FACTOR
            return par.FWHM_FACTOR * self.values["sigma"], g

        # ---- General path ----
        sigma = self.values["sigma"]
        shape_names = [k for k in sig_cls.params
                       if k not in ("n_sig", "mu", "sigma")]
        shape_vals = {k: self.values[k] for k in shape_names}

        if not hasattr(sig_cls, "logpdf_z"):
            warnings.warn(
                f"{sig_cls.__name__} has no logpdf_z; using 2.3548*sigma for FWHM",
                stacklevel=2,
            )
            g[self.names.index("sigma")] = par.FWHM_FACTOR
            return par.FWHM_FACTOR * sigma, g

        def _logpdf_for(sv):
            args = [sv[k] for k in shape_names]
            return lambda z: sig_cls.logpdf_z(z, *args)

        def _mode_for(sv):
            '''Mode of the standardised pdf: analytical if available, else None.'''
            if hasattr(sig_cls, "mode_z"):
                return sig_cls.mode_z(*[sv[k] for k in shape_names])
            return None

        # Main width
        try:
            width_z = fwhm_from_logpdf(
                _logpdf_for(shape_vals), mode=_mode_for(shape_vals), step=1.0
            )
        except (RuntimeError, ValueError, OverflowError) as e:
            warnings.warn(
                f"fwhm solver failed ({e}); using 2.3548*sigma", stacklevel=2
            )
            g[self.names.index("sigma")] = par.FWHM_FACTOR
            return par.FWHM_FACTOR * sigma, g

        fw = sigma * width_z
        g[self.names.index("sigma")] = width_z  # exact, no FD

        # Shape parameters by central finite differences.
        for k in shape_names:
            h = 1e-6 * max(abs(shape_vals[k]), 1.0)
            up = dict(shape_vals); up[k] += h
            lo = dict(shape_vals); lo[k] -= h
            try:
                w_up = fwhm_from_logpdf(
                    _logpdf_for(up), mode=_mode_for(up), step=1.0
                )
                w_lo = fwhm_from_logpdf(
                    _logpdf_for(lo), mode=_mode_for(lo), step=1.0
                )
                g[self.names.index(k)] = sigma * (w_up - w_lo) / (2.0 * h)
            except (RuntimeError, ValueError, OverflowError):
                g[self.names.index(k)] = 0.0

        return fw, g
        
    def fwhm(self):
        '''
        FWHM (channels) with a symmetric error from the full covariance matrix.

        Gaussian: 2.3548 * sigma (analytical).
        General: FWHM = sigma * width_z(shape params), computed by
        _fwhm_and_gradient; the error comes from g^T cov g where g is
        the gradient of FWHM w.r.t. all fit parameters.
        '''
        fw, g = self._fwhm_and_gradient()
        if not self._has_valid_cov():
            return fw, np.nan
        return fw, float(np.sqrt(max(g @ self.cov @ g, 0.0)))
	
    def fwhm_asym(self):
        '''
        (value, lower_err, upper_err).

        Pure Gaussian: MINOS on sigma propagated linearly (exact, asymmetric).
        Non-Gaussian (Crystal Ball, EMG, Johnson SU, ...): HESSE symmetric from the gradient. MINOS on a non-linear function of multiple
        correlated parameters would require a profile-likelihood fit.
        '''
        sig_cls = MODELS[self.model]().signal
        if sig_cls.params == ("n_sig", "mu", "sigma"):
            # Pure Gaussian: MINOS on sigma, exact
            v = par.FWHM_FACTOR * self.values["sigma"]
            _, lo, up = self.param("sigma")
            return v, par.FWHM_FACTOR * lo, par.FWHM_FACTOR * up
        # Non-Gaussian: HESSE symmetric
        v, e = self.fwhm()
        return v, -e, e
        
    def n_events(self):       
        return self.values["n_sig"], self.errors["n_sig"]   # HESSE

    def n_events_asym(self):
        v, lo, up = self.param("n_sig")
        return v, lo, up
        
    def peak_resolution(self, zero_channel=0.0, zero_channel_err=0.0):
        '''
        Resolution R = FWHM / (x_peak - zero_channel) and its error,
        where x_peak is the physical peak mode (equals `mu` when mode_z == 0).
        '''
        fw, g_fw = self._fwhm_and_gradient()
        x_pk, g_pk = self._mode_and_gradient()
        m = x_pk - zero_channel
        if m <= 0.0:
            return np.nan, np.nan

        R = fw / m
        if not self._has_valid_cov():
            return float(R), np.nan

        g_R = g_fw / m - (fw / (m * m)) * g_pk
        var_R = float(g_R @ self.cov @ g_R) + (R / m) ** 2 * zero_channel_err ** 2
        return float(R), float(np.sqrt(max(var_R, 0.0)))
        
    def residuals(self):
        return (self.counts - self.expected) / np.sqrt(
            np.maximum(self.expected, 1e-12)
        )
        
    def components(self, n_points=400):
        '''
        Evaluate smooth model curves (in counts/channel) on `n_points` across
        the fit window. Returns a dict with keys:
        'x', 'total', 'signal', 'background', 'step'.
        '''
        m_model = MODELS[self.model]()
        lo_edge = self.window[0] - 0.5
        hi_edge = self.window[1] + 0.5
        x = np.linspace(lo_edge, hi_edge, int(n_points))

        sig_args = [self.values[k] for k in m_model.signal.params]
        y_sig = np.asarray(m_model.signal.pdf(x, *sig_args), dtype=float)

        bkg_args = [self.values[k] for k in m_model.background.params]
        y_bkg = np.asarray(
            m_model.background.pdf(x, *bkg_args, lo_edge, hi_edge), dtype=float
        )

        if m_model.step:
            y_step = np.asarray(
                ComptonStep.pdf(x, self.values["h"], self.values["mu"], self.values["sigma"]),
                dtype=float,
            )
        else:
            y_step = np.zeros_like(x)

        return {
            "x": x,
            "total": y_sig + y_bkg + y_step,
            "signal": y_sig,
            "background": y_bkg,
            "step": y_step,
        }
        
    def reduced_deviance(self):
        return self.deviance / self.ndof if self.ndof > 0 else np.nan

    def warnings(self):
        out = []
        if not self.valid:    out.append("MINIMUM NOT VALID")
        if not self.accurate: out.append("Covariance not accurate")
        if self.at_limit:     out.append("Parameter at boundary")
        if self.above_max_edm: out.append("EDM above max") 
        bad = [k for k, v in self.minos.items() if not v["valid"]]
        if bad:               out.append("MINOS invalid on " + ", ".join(bad))
        return out

    def summary(self):
        lo, hi = self.window
        fw, lo_fw, up_fw = self.fwhm_asym()
        n, n_lo, n_up = self.param("n_sig")
        x_pk, x_pk_err = self.peak_position()
        warn = self.warnings()
        pk_err_s = f"{x_pk_err:.3f}" if np.isfinite(x_pk_err) else "nan"
        s = (f"[{self.model}] win {lo}-{hi} | "
             f"peak = {x_pk:.3f} ± {pk_err_s} | "
             f"FWHM = {fw:.3f} +{up_fw:.3f}/-{abs(lo_fw):.3f} ch | "
             f"N = {n:.0f} +{n_up:.0f}/-{abs(n_lo):.0f} | "
             f"D/ndof = {self.deviance:.1f}/{self.ndof} = "
             f"{self.reduced_deviance():.2f}")
        if warn:
            s += " | " + "; ".join(warn)
        return s
        
def _make_cumulative(model, lo_edge, hi_edge):
    '''
    Wrap CompositeModel.cdf so that ExtendedBinnedNLL can call it as
    f(x, p1, p2, ...). Minuit passes positional args in the order
    given by `name=`; we map them back to keyword arguments.
    '''
    def cumulative(x, *args):
        p = dict(zip(model.params, args))
        return model.cdf(x, lo_edge, hi_edge, **p)
    return cumulative

def fit_peak(channels, counts, window, *,
             model="gauss_exp",
             p0=None,
             strategy=2,
             minos=("n_sig", "mu", "sigma")):
    '''
    Fit a single peak with the chosen composite model.

    Parameters
    ----------
    channels, counts : np.ndarray
        Full spectrum arrays (same length).
    window : (lo, hi)
        Channel window, extrema included.
    model : str
        Key of MODELS. Examples: "gauss_lin", "cb_lin", "gauss_lin_step".
    p0 : dict, optional
        Override initial guess for some parameters.
    strategy : int
        Minuit strategy (0, 1, 2). Default 2.
    minos : tuple, True or None
        Parameters for MINOS errors. True = all. None = none.

    Returns
    -------
    FitResult
    '''
    channels = np.asarray(channels)
    counts = np.asarray(counts)
    lo, hi = window

    sel = (channels >= lo) & (channels <= hi)
    x, y = channels[sel].astype(float), counts[sel].astype(float)
    if len(x) < 12:
        raise ValueError("window too small: at least ~12 channels needed")
    if not np.all(np.diff(x) == 1):
        raise ValueError("window channels must be consecutive")

    # bin edges for ExtendedBinnedNLL: [x0-0.5, x0+0.5, x1+0.5, ...]
    edges = np.concatenate([x - 0.5, [x[-1] + 0.5]])
    lo_edge, hi_edge = edges[0], edges[-1]

    # instantiate model + initial guess
    if model not in MODELS:
        raise ValueError(f"unknown model '{model}', choose from {list(MODELS)}")
    m_model = MODELS[model]()
    start = m_model.initial_guess(x, y, lo_edge, hi_edge)
    if p0:
        start.update(p0)

    # cost function: binned Poisson NLL
    cum = _make_cumulative(m_model, lo_edge, hi_edge)
    cost = ExtendedBinnedNLL(y, edges, cum, name=list(m_model.params))

    # Minuit
    m = Minuit(cost, **{k: start[k] for k in m_model.params})
    for name, lim in m_model.limits(lo_edge, hi_edge).items():
        m.limits[name] = lim
    m.strategy = strategy
    m.migrad()
    m.hesse()

    # MINOS
    minos_out = {}
    if minos and m.valid:
        if minos is True:
            to_run = list(m_model.params)
        elif isinstance(minos, str):
            to_run = [minos] if minos in m_model.params else []
        else:
            to_run = [k for k in minos if k in m_model.params]

        if to_run:
            try:
                m.minos(*to_run)
            except RuntimeError:
                pass
            for k in to_run:
                if k in m.merrors:
                    me = m.merrors[k]
                    minos_out[k] = {
                        "lower": float(me.lower),
                        "upper": float(me.upper),
                        "valid": bool(me.is_valid),
                    }
                else:  
                    minos_out[k] = {"lower": np.nan, "upper": np.nan, "valid": False}

    # reconstruct the expected counts per bin
    vals = {k: float(m.values[k]) for k in m_model.params}
    cum_at_edges = cum(edges, *[vals[k] for k in m_model.params])
    expected = np.diff(cum_at_edges)
    cov = np.array(m.covariance, dtype=float) if m.covariance is not None else None

    return FitResult(
        model=model,
        names=tuple(m_model.params),
        values=vals,
        errors={k: float(m.errors[k]) for k in m_model.params},
        cov=cov,
        valid=bool(m.valid),
        accurate=bool(m.accurate),
        at_limit=bool(m.fmin.has_parameters_at_limit),
        above_max_edm=bool(m.fmin.is_above_max_edm),
        deviance=float(m.fval),
        ndof=len(y) - len(m_model.params),
        window=(int(x[0]), int(x[-1])),
        channels=x.astype(int),
        counts=y,
        expected=expected,
        minos=minos_out,
    )
