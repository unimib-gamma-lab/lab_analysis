import math
import numpy as np
from scipy.optimize import brentq, minimize_scalar, root_scalar
from scipy.special import exprel, log_ndtr, ndtr
from scipy.stats import crystalball, exponnorm, norm
import lab_compton.parameters as par

_LN2 = math.log(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

### SIGNAL MODELS ###

class GaussianSignal:
    '''
    gaussian peak
    '''
    
    params = ("n_sig", "mu", "sigma")
    
    @staticmethod
    def cdf(x, n_sig, mu, sigma):
        return n_sig * ndtr((x - mu) / sigma)

    @staticmethod
    def pdf(x, n_sig, mu, sigma):
        return n_sig * norm.pdf(x, loc=mu, scale=sigma)
    
    @staticmethod
    def logpdf_z(z):
        return -0.5 * z * z

    @staticmethod
    def mode_z(sigma_unused=None):
        return 0.0 

    @staticmethod
    def initial_guess(x, y, lo_edge, hi_edge):
        a0 = float(np.median(y))  # bkg from median
        A0 = max(float(y.max() - a0), 1.0)  
        
        #baricenter
        mask = y > a0 + 0.5 * A0
        weights = np.maximum(y[mask] - a0, 0.0)
        if np.any(mask) and np.sum(weights) > 0:
            mu0 = float(np.sum(x[mask] * weights) / np.sum(weights))
        else:
            mu0 = float(x[np.argmax(y)])

        above = np.count_nonzero(y > a0 + 0.5 * A0)
        sigma0 = max(above / par.FWHM_FACTOR, 0.7)
        return {"n_sig": A0 * sigma0 / INV_SQRT_2PI,
                "mu": mu0, "sigma": sigma0}
    
    @staticmethod
    def limits(lo_edge, hi_edge):
        return {
            "n_sig": (0, None),
            "mu": (lo_edge, hi_edge),
            "sigma": (0.3, (hi_edge - lo_edge) / 2)
        }


class CrystalBallSignal:
    '''
    One sided crystall ball (tail at low energy).
    Parameters: n_sig, mu, sigma, alpha, n
    '''    
    
    params = ("n_sig", "mu", "sigma", "alpha", "n")
    
    @staticmethod
    def cdf(x, n_sig, mu, sigma, alpha, n):
        z = (np.asarray(x, dtype=float) - mu) / sigma
        a = float(alpha)
        pw = float(n)
        exp_a2 = math.exp(-0.5 * a * a)
        A = math.exp(pw * math.log(pw / a) - 0.5 * a * a)
        B = pw / a - a
        C = (pw / a) / (pw - 1.0) * exp_a2
        D = math.sqrt(2.0 * math.pi) * float(ndtr(a))
        norm_fac = 1.0 / (C + D)

        bz = np.maximum(B - z, pw / a)
        tail = A / (pw - 1.0) * np.power(bz, 1.0 - pw)
        core = C + math.sqrt(2.0 * math.pi) * (ndtr(z) - ndtr(-a))
        return n_sig * norm_fac * np.where(z <= -a, tail, core)

    @staticmethod
    def pdf(x, n_sig, mu, sigma, alpha, n):
        return n_sig * crystalball.pdf(x, alpha, n, loc=mu, scale=sigma)
    
    @staticmethod
    def logpdf_z(z, alpha, n):
        log_A = n * math.log(n / alpha) - 0.5 * alpha * alpha
        B = n / alpha - alpha
        if z > -alpha:
            return -0.5 * z * z
        else:
            return log_A - n * math.log(B - z)
    
    @staticmethod
    def mode_z(alpha, n):
        return 0.0
                
    @staticmethod
    def initial_guess(x, y, lo_edge, hi_edge):
        g = GaussianSignal.initial_guess(x, y, lo_edge, hi_edge)
        g["alpha"] = 1.5 #How many sigmas far the tail starts
        g["n"] = 5.0 #How fast the tail decreases
        return g

    @staticmethod
    def limits(lo_edge, hi_edge):
        lim = GaussianSignal.limits(lo_edge, hi_edge)
        lim["alpha"] = (0.1, 20.0)
        lim["n"] = (1.1, 50.0)
        return lim

class AsymGaussianSignal:
    '''
    Two-piece (split) Gaussian, mode at mu:
        sigma_L = sigma * (1 - asym)   (x < mu)
        sigma_R = sigma * (1 + asym)   (x >= mu)
    With this parametrisation FWHM = 2.3548 * sigma for EVERY asym (exact):
    asym moves area between the two sides but does not change the FWHM.
    asym = 0 is the Gaussian, and it is an interior point of the allowed range.
    Parameters: n_sig, mu, sigma, asym
    '''
 
    params = ("n_sig", "mu", "sigma", "asym")
 
    @staticmethod
    def cdf(x, n_sig, mu, sigma, asym):
        s_l, s_r = sigma * (1.0 - asym), sigma * (1.0 + asym)
        d = x - mu
        left = 2.0 * s_l * ndtr(d / s_l)
        right = s_l + 2.0 * s_r * (ndtr(d / s_r) - 0.5)
        return n_sig * np.where(d < 0, left, right) / (s_l + s_r)
 
    @staticmethod
    def pdf(x, n_sig, mu, sigma, asym):
        s_l, s_r = sigma * (1.0 - asym), sigma * (1.0 + asym)
        d = x - mu
        s = np.where(d < 0, s_l, s_r)
        return n_sig * math.sqrt(2.0 / math.pi) / (s_l + s_r) * np.exp(-0.5 * (d / s) ** 2)
 
    @staticmethod
    def logpdf_z(z, asym):
        s = (1.0 - asym) if z < 0 else (1.0 + asym)
        return -0.5 * (z / s) ** 2
 
    @staticmethod
    def mode_z(asym):
        return 0.0
 
    @staticmethod
    def initial_guess(x, y, lo_edge, hi_edge):
        g = GaussianSignal.initial_guess(x, y, lo_edge, hi_edge)
        g["asym"] = 0.0
        return g
 
    @staticmethod
    def limits(lo_edge, hi_edge):
        lim = GaussianSignal.limits(lo_edge, hi_edge)
        lim["asym"] = (-0.9, 0.9)
        return lim
 
 
class EMGSignal:
    '''
    Exponentially modified Gaussian with the tail at LOW energy (scipy's exponnorm has
    the tail on the right, so x is mirrored: z -> -z). Gaussian core N(mu, sigma) convolved
    with an exponential of scale tau = K * sigma.
 
    mu is the centre of the Gaussian COMPONENT, not the peak position: the mode is at
    mu + mode_z(K)*sigma (mode_z < 0), i.e. between 0.05 and 1.5 sigma below mu for K in [0.05, 5].
    K -> 0 is the Gaussian limit, at the BOUNDARY of the parameter space.
    Parameters: n_sig, mu, sigma, K
    '''
 
    params = ("n_sig", "mu", "sigma", "K")
 
    @staticmethod
    def cdf(x, n_sig, mu, sigma, K):
        return n_sig * exponnorm.sf(-(x - mu) / sigma, K)
 
    @staticmethod
    def pdf(x, n_sig, mu, sigma, K):
        return n_sig * exponnorm.pdf(-(x - mu) / sigma, K) / sigma
 
    @staticmethod
    def logpdf_z(z, K):
        # log of exponnorm's pdf at -z, written with log_ndtr (no overflow, no cancellation)
        return -math.log(K) + 0.5 / K ** 2 + z / K + log_ndtr(-z - 1.0 / K)
 
    @staticmethod
    def mode_z(K):
        # d/dz log f = 0  <=>  phi(y)/Phi(y) = 1/K with y = -z - 1/K; monotone in y, so one root.
        # Bracket (-100, 100) is valid for K >= 0.02 (the class limits start at 0.05).
        g = lambda y: -0.5 * y * y - 0.5 * math.log(2.0 * math.pi) - log_ndtr(y) + math.log(K)
        y = brentq(g, -100.0, 100.0, xtol=1e-14, rtol=1e-14)
        return -(y + 1.0 / K)
 
    @staticmethod
    def initial_guess(x, y, lo_edge, hi_edge):
        g = GaussianSignal.initial_guess(x, y, lo_edge, hi_edge)
        g["K"] = 0.5
        return g
 
    @staticmethod
    def limits(lo_edge, hi_edge):
        lim = GaussianSignal.limits(lo_edge, hi_edge)
        lim["K"] = (0.05, 5.0)
        return lim
 
class JohnsonSUSignal:
    '''
    Johnson SU, parametrised by MEAN (mu) and STANDARD DEVIATION (sigma) plus two shape parameters.
    Standard form: U = sinh((N - gamma)/delta) with N ~ N(0,1), i.e. gamma + delta*asinh(U) is standard normal
    (scipy.stats.johnsonsu with loc=0, scale=1).
    Parameters: n_sig, mu, sigma, gamma, delta
    '''
 
    params = ("n_sig", "mu", "sigma", "gamma", "delta")
 
    @staticmethod
    def _moments(gamma, delta):
        e = math.exp(1.0 / delta ** 2)
        m1 = -math.exp(0.5 / delta ** 2) * math.sinh(gamma / delta)
        v1 = 0.5 * (e - 1.0) * (e * math.cosh(2.0 * gamma / delta) + 1.0)
        return m1, math.sqrt(v1)
 
    @staticmethod
    def cdf(x, n_sig, mu, sigma, gamma, delta):
        m1, s1 = JohnsonSUSignal._moments(gamma, delta)
        u = m1 + s1 * (x - mu) / sigma
        return n_sig * ndtr(gamma + delta * np.arcsinh(u))
 
    @staticmethod
    def pdf(x, n_sig, mu, sigma, gamma, delta):
        m1, s1 = JohnsonSUSignal._moments(gamma, delta)
        u = m1 + s1 * (x - mu) / sigma
        w = gamma + delta * np.arcsinh(u)
        return n_sig * (s1 / sigma) * delta / np.sqrt(1.0 + u * u) * INV_SQRT_2PI * np.exp(-0.5 * w * w)
 
    @staticmethod
    def logpdf_z(z, gamma, delta):
        m1, s1 = JohnsonSUSignal._moments(gamma, delta)
        u = m1 + s1 * z
        w = gamma + delta * math.asinh(u)
        return math.log(delta * s1) - 0.5 * math.log1p(u * u) - 0.5 * w * w - 0.5 * math.log(2.0 * math.pi)
 
    @staticmethod
    def mode_z(gamma, delta):
        # d/du log f = 0  <=>  u/sqrt(1+u^2) + delta*(gamma + delta*asinh u) = 0: strictly increasing in u, one root,
        # and |u/sqrt(1+u^2)| < 1 gives the bracket below
        g = lambda u: u / math.sqrt(1.0 + u * u) + delta * (gamma + delta * math.asinh(u))
        lo, hi = math.sinh((-1.0 / delta - gamma) / delta), math.sinh((1.0 / delta - gamma) / delta)
        u = brentq(g, lo, hi, xtol=1e-14, rtol=1e-14)
        m1, s1 = JohnsonSUSignal._moments(gamma, delta)
        return (u - m1) / s1
 
    @staticmethod
    def initial_guess(x, y, lo_edge, hi_edge):
        g = GaussianSignal.initial_guess(x, y, lo_edge, hi_edge)
        g["gamma"] = 0.0
        g["delta"] = 5.0
        return g
 
    @staticmethod
    def limits(lo_edge, hi_edge):
        lim = GaussianSignal.limits(lo_edge, hi_edge)
        lim["gamma"] = (-3.0, 3.0)
        lim["delta"] = (1.5, 15.0)
        return lim
 
 
SIGNALS = {
    "gauss":  GaussianSignal,
    "cb":     CrystalBallSignal,
    "agauss": AsymGaussianSignal,
    "emg":    EMGSignal,
    "jsu":    JohnsonSUSignal,
}
 

### BACKGROUND MODELS

class LinearBackground:
    '''
    Linear bkg outside the window (instead of y = mx + q, I take the line 
    passing through (x1, y1) and (x2, y2) given by lo_edge and high_edge.
    In this form, y(x) = y1 + (y2-y1) frac{x - x1}{x2 - x1}
    
    y(x) = b_left + (b_right - b_left) * frac{x-lo_edge}{hi_edge - lo_edge}
    
    Parameters: b_left, b_right
    '''
    
    params = ("b_left", "b_right")
    
    #w = window
    #t = track from lo_edge
    
    @staticmethod
    def cdf(x, b_left, b_right, lo_edge, hi_edge):
        #just the integral of the pdf
        t = x - lo_edge
        w = hi_edge - lo_edge
        return b_left * t + 0.5 * (b_right - b_left) * t * t / w

    @staticmethod
    def pdf(x, b_left, b_right, lo_edge, hi_edge):
        w = hi_edge - lo_edge
        return b_left + (b_right - b_left) * (x - lo_edge) / w
    
    @staticmethod
    def initial_guess(x, y, lo_edge, hi_edge):
        k = max(1, len(y) // 10) #10% of the window
        return {"b_left": max(float(y[:k].mean()), 1e-3),
                "b_right": max(float(y[-k:].mean()), 1e-3)}

    @staticmethod
    def limits(lo_edge, hi_edge):
        return {"b_left": (0, None), "b_right": (0, None)}

class FlatBackground:
    '''Constant bkg, b(x) = b_flat. Parameters: b_flat'''
 
    params = ("b_flat",)
 
    @staticmethod
    def pdf(x, b_flat, lo_edge, hi_edge):
        return b_flat * np.ones_like(x, dtype=float)
 
    @staticmethod
    def cdf(x, b_flat, lo_edge, hi_edge):
        return b_flat * (x - lo_edge)
 
    @staticmethod
    def initial_guess(x, y, lo_edge, hi_edge):
        k = max(1, len(y) // 10)      # outer 10% on each side, away from the peak
        return {"b_flat": max(float(np.mean(np.concatenate([y[:k], y[-k:]]))), 1e-3)}
 
    @staticmethod
    def limits(lo_edge, hi_edge):
        return {"b_flat": (0, None)}
        
class BernsteinBackground:
    '''
    Polynomial bkg of a given degree in the Bernstein basis on t = (x - lo_edge)/(hi_edge - lo_edge):
        b(t) = sum_i c_i * C(d,i) t^i (1-t)^(d-i),   c_i >= 0   (so b(x) >= 0 everywhere in the window)
    c_0 = b_left and c_d = b_right are the values at the window edges; the interior c_i are control values,
    not values of b. Degree 1 is exactly the linear bkg. Restriction: non-negative coefficients do not span all
    non-negative polynomials (e.g. a parabola that touches 0 inside the window with a negative c_1 is excluded).
    Subclasses set `degree` and `params`.
    '''
 
    degree = None
    params = None
 
    @staticmethod
    def _basis(j, n, t):
        return math.comb(n, j) * t ** j * (1.0 - t) ** (n - j)
 
    @classmethod
    def pdf(cls, x, *args):
        *c, lo_edge, hi_edge = args
        t = (x - lo_edge) / (hi_edge - lo_edge)
        return sum(ci * cls._basis(i, cls.degree, t) for i, ci in enumerate(c))
 
    @classmethod
    def cdf(cls, x, *args):
        # int_0^t B_{i,d} = (1/(d+1)) * sum_{j=i+1}^{d+1} B_{j,d+1}
        *c, lo_edge, hi_edge = args
        w = hi_edge - lo_edge
        t = (x - lo_edge) / w
        n = cls.degree + 1
        return w / n * sum(ci * sum(cls._basis(j, n, t) for j in range(i + 1, n + 1))
                           for i, ci in enumerate(c))
 
    @classmethod
    def initial_guess(cls, x, y, lo_edge, hi_edge):
        g = LinearBackground.initial_guess(x, y, lo_edge, hi_edge)     # start from the straight line
        left, right = g["b_left"], g["b_right"]
        return {name: left + (right - left) * i / cls.degree for i, name in enumerate(cls.params)}
 
    @classmethod
    def limits(cls, lo_edge, hi_edge):
        return {name: (0, None) for name in cls.params}
 
 
class Poly2Background(BernsteinBackground):
    '''Quadratic (Bernstein). Parameters: b_left, b_c1, b_right'''
    degree = 2
    params = ("b_left", "b_c1", "b_right")
 
 
class Poly3Background(BernsteinBackground):
    '''Cubic (Bernstein). Parameters: b_left, b_c1, b_c2, b_right'''
    degree = 3
    params = ("b_left", "b_c1", "b_c2", "b_right")
 
 
class ExpPoly2Background:
    '''
    exp(quadratic): b(t) = exp(p(t)), t = (x - lo_edge)/(hi_edge - lo_edge), with p the parabola through
    (ln b_left, ln b_mid, ln b_right) at t = 0, 1/2, 1. All three parameters are VALUES of b (at the two edges and at the
    centre of the window), always > 0; b_mid = sqrt(b_left * b_right) is the pure exponential.
    No closed-form cdf: the integral from lo_edge to x is a 24-point Gauss-Legendre rule (smooth integrand).
    Parameters: b_left, b_mid, b_right
    '''
 
    params = ("b_left", "b_mid", "b_right")
    _GL_X, _GL_W = np.polynomial.legendre.leggauss(24)
 
    @staticmethod
    def _logb(t, b_left, b_mid, b_right):
        return (2.0 * (t - 0.5) * (t - 1.0) * math.log(b_left)
                - 4.0 * t * (t - 1.0) * math.log(b_mid)
                + 2.0 * t * (t - 0.5) * math.log(b_right))
 
    @staticmethod
    def pdf(x, b_left, b_mid, b_right, lo_edge, hi_edge):
        t = (x - lo_edge) / (hi_edge - lo_edge)
        return np.exp(ExpPoly2Background._logb(t, b_left, b_mid, b_right))
 
    @staticmethod
    def cdf(x, b_left, b_mid, b_right, lo_edge, hi_edge):
        w = hi_edge - lo_edge
        t = np.asarray((x - lo_edge) / w, dtype=float)[..., None]
        nodes = 0.5 * t * (ExpPoly2Background._GL_X + 1.0)             # nodes in [0, t]
        vals = np.exp(ExpPoly2Background._logb(nodes, b_left, b_mid, b_right))
        return w * 0.5 * t[..., 0] * (vals * ExpPoly2Background._GL_W).sum(axis=-1)
 
    @staticmethod
    def initial_guess(x, y, lo_edge, hi_edge):
        g = LinearBackground.initial_guess(x, y, lo_edge, hi_edge)
        return {"b_left": g["b_left"], "b_mid": math.sqrt(g["b_left"] * g["b_right"]), "b_right": g["b_right"]}
 
    @staticmethod
    def limits(lo_edge, hi_edge):
        return {"b_left": (1e-6, None), "b_mid": (1e-6, None), "b_right": (1e-6, None)}
 
class ExpBackground:
    '''
    Exponential bkg parametrised, like the linear one, by its values at the window edges:
        b(x) = b_left * (b_right / b_left) ** t ,   t = (x - lo_edge) / (hi_edge - lo_edge)
    Same parameter names, meaning and initial guess as LinearBackground, so the two are
    directly comparable. Both values must be > 0 (lower limit 1e-6).
    Parameters: b_left, b_right
    '''
 
    params = ("b_left", "b_right")
 
    @staticmethod
    def pdf(x, b_left, b_right, lo_edge, hi_edge):
        t = (x - lo_edge) / (hi_edge - lo_edge)
        return b_left * np.exp(math.log(b_right / b_left) * t)
 
    @staticmethod
    def cdf(x, b_left, b_right, lo_edge, hi_edge):
        # integral of b from lo_edge to x = b_left * w * t * exprel(k t), k = ln(b_right/b_left);
        # exprel(y) = (e^y - 1)/y is exact at y = 0, so b_right == b_left needs no special case
        w = hi_edge - lo_edge
        t = (x - lo_edge) / w
        k = math.log(b_right / b_left)
        return b_left * w * t * exprel(k * t)
 
    @staticmethod
    def initial_guess(x, y, lo_edge, hi_edge):
        return LinearBackground.initial_guess(x, y, lo_edge, hi_edge)
 
    @staticmethod
    def limits(lo_edge, hi_edge):
        return {"b_left": (1e-6, None), "b_right": (1e-6, None)}
 
class ComptonStep:
    '''Step function. Parametri: h.'''
    params = ("h",)
    
    @staticmethod
    def cdf(x, h, mu, sigma):
        z = (x - mu) / sigma
        return h * sigma * (z * ndtr(-z) - INV_SQRT_2PI * np.exp(-0.5 * z * z))

    @staticmethod
    def pdf(x, h, mu, sigma):
        return h * norm.sf((x - mu) / sigma)   # sf = 1 - cdf

    @staticmethod
    def initial_guess(x, y, lo_edge, hi_edge):
        return {"h": 0.05 * max(float(np.median(y)), 1.0) + 0.1}

    @staticmethod
    def limits(lo_edge, hi_edge):
        return {"h": (0, None)}   
 
BACKGROUNDS = {
    "flat":     FlatBackground,
    "lin":      LinearBackground,
    "exp":      ExpBackground,
    "poly2":    Poly2Background,
    "poly3":    Poly3Background,
    "exppoly2": ExpPoly2Background,
}    

class CompositeModel:
    '''
    CDF sum of more components. The shared parameters are used only once

    '''
    def __init__(self, signal_cls, background_cls, *, step=False):
        self.signal = signal_cls
        self.background = background_cls
        self.step = step
        self.params = tuple(signal_cls.params) + tuple(background_cls.params)
        if step:
            self.params += ("h",)

    def cdf(self, x, lo_edge, hi_edge, **p):
        total = np.zeros_like(x, dtype=float)
        # signal: n_sig, mu, sigma [, alpha, n]
        sig_args = [p[k] for k in self.signal.params]
        total += self.signal.cdf(x, *sig_args)
        # bkh: b_left, b_right
        bkg_args = [p[k] for k in self.background.params]
        total += self.background.cdf(x, *bkg_args, lo_edge, hi_edge)
        # gradino: h (usa mu, sigma del segnale)
        if self.step:
            total += ComptonStep.cdf(x , p["h"], p["mu"], p["sigma"])
        return total

    def initial_guess(self, x, y, lo_edge, hi_edge):
        guess = {}
        guess.update(self.signal.initial_guess(x, y, lo_edge, hi_edge))
        guess.update(self.background.initial_guess(x, y, lo_edge, hi_edge))
        if self.step:
            guess.update(ComptonStep.initial_guess(x, y, lo_edge, hi_edge))
        return guess

    def limits(self, lo_edge, hi_edge):
        lim = {}
        lim.update(self.signal.limits(lo_edge, hi_edge))
        lim.update(self.background.limits(lo_edge, hi_edge))
        if self.step:
            lim.update(ComptonStep.limits(lo_edge, hi_edge))
        return lim

MODELS = {}
for _s, _S in SIGNALS.items():
    for _b, _B in BACKGROUNDS.items():
        for _step in (False, True):
            MODELS[f"{_s}_{_b}" + ("_step" if _step else "")] = (
                lambda S=_S, B=_B, st=_step: CompositeModel(S, B, step=st))
 

#Compute FWHM in case of non gaussian  
def _crossing(f, z0, step, method, xtol, rtol, max_doublings):
    '''Root of f on [z0, +inf), with f(z0) > 0 and f eventually < 0.'''
    a, b = z0, z0 + step
    for _ in range(max_doublings):
        if f(b) <= 0.0:
            break
        a, step = b, 2.0 * step
        b = a + step
    else:
        raise RuntimeError(
            "half maximum not bracketed: the pdf does not fall below half maximum"
        )
    return root_scalar(f, bracket=(a, b), method=method,
                       xtol=xtol, rtol=rtol).root


def fwhm_from_logpdf(logpdf, mode=None, step=1.0, *,
                     method="brentq", xtol=1e-13, rtol=1e-13,
                     max_doublings=60, mode_search=(-10.0, 10.0)):
    '''
    FWHM of a unimodal density, in the units of the variable of `logpdf`.

    Works in standardised z = (x - mu)/sigma. Scalar in, scalar out.
    Requires logpdf to be the log of the (unnormalised) shape.
    '''
    if mode is None:
        mode = minimize_scalar(lambda z: -logpdf(z), bounds=mode_search,
                               method="bounded",
                               options={"xatol": 1e-12}).x
    l_max = logpdf(mode)
    f_r = lambda z: logpdf(z) - l_max + _LN2
    f_l = lambda z: logpdf(2 * mode - z) - l_max + _LN2
    z_r = _crossing(f_r, mode, step, method, xtol, rtol, max_doublings)
    z_l = 2 * mode - _crossing(f_l, mode, step, method, xtol, rtol, max_doublings)
    return float(z_r - z_l)
