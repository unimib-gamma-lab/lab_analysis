'''
resolution_scan.py

Resolution vs high voltage and gain across a set of .Spe spectra.

Functions
---------
load_scan      Read .Spe files in a folder, fit the 511 keV peak in each, and
               return a tidy DataFrame.
fit_curve      Fit R(V) ("pmt" or "parabola") to a scan DataFrame
               (used directly for iso-channel scans).
fit_groups     Fit R(V) for every (G, S) group with both models and return
               (results_dict, summary_df).
fit_surface    Fit a 2D surface R(G, V) across an independent (G, V) grid.
best_setting   Extract the optimal setting from a ScanFitResult, group summary
               DataFrame, or raw scan DataFrame.
'''

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from iminuit import Minuit
from iminuit.cost import LeastSquares

import lab_compton.parameters as par
from lab_compton.config import parse_detector, parse_filename
from lab_compton.maestro_reader import read_dir
from lab_compton.peak_finder import find_peak_candidates
from lab_compton.spectrum_fit import fit_peak


def _check_single_detector(df, caller):
    if "D" in df.columns:
        dets = sorted(df["D"].dropna().unique().tolist())
        if len(dets) > 1:
            raise ValueError(
                f"{caller}: DataFrame contains multiple detectors {dets}; "
                f"filter by detector first or pass detector=... to load_scan"
            )


def _fit_lsq(x, y, y_err, model_fn, p0, limits, *, minos=()):
    '''Minuit LeastSquares wrapper returning (values, errors, valid, chi2, ndof, minos).'''
    names = tuple(p0.keys())
    m = Minuit(LeastSquares(x, y, y_err, model_fn), **p0)
    for k, lim in limits.items():
        m.limits[k] = lim
    m.migrad()
    m.hesse()

    ndof = len(y) - len(names)
    valid = bool(m.valid) or (ndof <= 0 and bool(m.fmin.is_valid))

    minos_out = {}
    if minos and m.valid and ndof > 0:
        try:
            m.minos(*minos)
            for k in minos:
                if k in m.merrors:
                    me = m.merrors[k]
                    minos_out[k] = {
                        "lower": float(me.lower),
                        "upper": float(me.upper),
                        "valid": bool(me.is_valid),
                    }
        except RuntimeError:
            minos_out = {}

    return (
        {k: float(m.values[k]) for k in names},
        {k: float(m.errors[k]) for k in names},
        valid,
        float(m.fval),
        ndof,
        minos_out,
        bool(m.fmin.has_parameters_at_limit)
    )


# =========================================================================
# 1. SPECTRUM INGESTION AND 511 keV PEAK FIT
# =========================================================================

def _find_and_fit_511(
    spectrum, *, mu_ref=None, model="gauss_exp", min_channel=30,
    search_half=None, fit_half_fwhm=2.5,
    r_range=(par.R_MIN_511, par.R_MAX_511), max_d_ndof=par.D_NDOF_MAX,
    zero_channel=0.0, zero_channel_err=0.0, window_kw=None, **fit_kw,
):
    candidates = find_peak_candidates(
        spectrum, mu_ref=mu_ref, min_channel=min_channel,
        search_half=search_half, fit_half_fwhm=fit_half_fwhm,
        r_range=r_range, zero_channel=zero_channel, **(window_kw or {}),
    )
    if not candidates:
        raise ValueError("no peak candidate found")

    last_err = "no candidate passed selection"
    for cand in candidates:
        w = cand["window"]
        try:
            fit = fit_peak(spectrum.channels, spectrum.counts, window=w, model=model, **fit_kw)
        except ValueError as e:
            last_err = str(e)
            continue

        if not fit.valid:
            last_err = f"ch {cand['center']}: invalid fit"
            continue

        R, _ = fit.peak_resolution(zero_channel, zero_channel_err)
        if not np.isfinite(R) or (r_range and not (r_range[0] <= R <= r_range[1])):
            last_err = f"ch {cand['center']}: R={R:.3f} outside {r_range}"
            continue

        if max_d_ndof is not None:
            red_dev = fit.reduced_deviance()
            if np.isfinite(red_dev) and red_dev > max_d_ndof:
                last_err = f"ch {cand['center']}: D/ndof={red_dev:.2f} > {max_d_ndof}"
                continue

        return fit, w

    raise ValueError(f"all {len(candidates)} candidates rejected ({last_err})")


def load_scan(
    folder, mu_ref=None, *, detector=None, gain=None, shaping=None,
    model="gauss_exp", zero_channel=0.0, zero_channel_err=0.0,
    search_half=None, fit_half_fwhm=2.5, window_kw=None, fit_kw=None,
    min_channel=30, r_range=(par.R_MIN_511, par.R_MAX_511),
    max_d_ndof=par.D_NDOF_MAX, dead_max=20.0, exclude=(),
    parse=parse_filename, recursive=False, verbose=True,
):
    '''Read .Spe files in `folder`, fit the 511 keV peak in each, and return a DataFrame.'''
    raw = read_dir(folder, pattern="*.Spe", recursive=recursive)
    exclude_set = set(exclude)
    extra_fit_kw = dict(fit_kw or {})

    rows = []
    for name, s in raw.items():
        if name in exclude_set or "bkg" in name.lower():
            if verbose:
                print(f"[skip] excluded/background: {name}")
            continue
            
        try:
            key = parse(name)
            D = parse_detector(name)
        except ValueError as e:
            if verbose:
                print(f"[skip] invalid parameters in '{name}': {e}")
            continue
        if key is None:
            if verbose:
                print(f"[skip] unparseable name: {name}")
            continue
            
        V, G, S = key
        if (detector is not None and D != detector) or (gain is not None and G != gain) or (shaping is not None and S != shaping):
            continue

        total_counts = int(np.asarray(s.counts).sum())
        live = float(s.live) if s.live is not None else np.nan
        real = float(s.real) if s.real is not None else np.nan
        dead_pct = float(100.0 * (1.0 - live / real)) if (np.isfinite(real) and real > 0) else np.nan
        rate_hz = float(total_counts / live) if (np.isfinite(live) and live > 0) else np.nan

        row = {
            "name": name, "D": D, "V": V, "G": G, "S": S,
            "valid": False, "error": "",
            "live": live, "real": real, "dead_pct": dead_pct, "rate_hz": rate_hz,
            "win_lo": np.nan, "win_hi": np.nan,
            "mu": np.nan, "mu_err": np.nan, "fwhm": np.nan, "fwhm_err": np.nan,
            "R": np.nan, "R_err": np.nan, "zero_channel": zero_channel,
            "n_sig": np.nan, "n_lo": np.nan, "n_up": np.nan,
            "deviance": np.nan, "ndof": np.nan, "warnings": "",
        }
        rows.append(row)

        if dead_max is not None and np.isfinite(dead_pct) and dead_pct > dead_max:
            row["error"] = f"dead time {dead_pct:.1f}% > {dead_max}%"
            continue

        try:
            ref = mu_ref(V, G, S) if callable(mu_ref) else mu_ref
            fit, w = _find_and_fit_511(
                s, mu_ref=ref, model=model, min_channel=min_channel,
                search_half=search_half, fit_half_fwhm=fit_half_fwhm,
                r_range=r_range, max_d_ndof=max_d_ndof,
                zero_channel=zero_channel, zero_channel_err=zero_channel_err,
                window_kw=window_kw, **extra_fit_kw,
            )
            mu, mu_err = fit.peak_position()
            fwhm, fwhm_err = fit.fwhm()
            n, n_lo, n_up = fit.n_events_asym()
            R, R_err = fit.peak_resolution(zero_channel, zero_channel_err)
            row.update({
                "win_lo": w[0], "win_hi": w[1], "mu": mu, "mu_err": mu_err,
                "fwhm": fwhm, "fwhm_err": fwhm_err, "R": R, "R_err": R_err,
                "n_sig": n, "n_lo": n_lo, "n_up": n_up,
                "deviance": fit.deviance, "ndof": fit.ndof,
                "valid": True, "warnings": "; ".join(fit.warnings()),
            })
        except ValueError as e:
            row["error"] = str(e)

    if not rows:
        raise ValueError(f"no matching .Spe spectra found in '{folder}'")

    df = pd.DataFrame(rows).sort_values(["D", "G", "S", "V"], na_position="last").reset_index(drop=True)
    if verbose:
        print(f"[ok] {int(df['valid'].sum())}/{len(df)} valid fits")
        for _, r in df[~df["valid"]].iterrows():
            print(f"     [rejected] {r['name']}: {r['error']}")
        for (g, sh), sub in df.groupby(["G", "S"]):
            print(f"     G={g}, S={sh}: {int(sub['valid'].sum())}/{len(sub)} valid, V={sub['V'].min()}-{sub['V'].max()}")
    return df


# =========================================================================
# 2. MODELS, FIT RESULT, AND FITTING FUNCTIONS
# =========================================================================

def _r_pmt(V, R0, V0, c):
    '''Physical PMT model reparametrized at minimum: sqrt(R0^2 + c^2 * (V/V0 - V0/V)^2).'''
    V = np.maximum(np.asarray(V, dtype=float), 1e-6)
    v0 = max(float(V0), 1e-6)
    return np.sqrt(R0**2 + (c * (V / v0 - v0 / V))**2)


def _r_parabola(V, R0, V0, c):
    '''Empirical parabola: R0 + c * (V - V0)^2.'''
    return R0 + c * (np.asarray(V, dtype=float) - V0)**2


@dataclass
class ScanFitResult:
    '''Unified container for 1D R(V) curves and 2D R(G, V) surfaces.'''
    model: str
    values: dict
    errors: dict
    valid: bool
    chi2: float
    ndof: int
    data: dict
    minos: dict = field(default_factory=dict)
    at_limit: bool = False

    @property
    def V_data(self):
        return self.data["V"]

    @property
    def R_data(self):
        return self.data["R"]

    @property
    def R_err(self):
        return self.data["R_err"]

    @property
    def G_data(self):
        return self.data.get("G")

    def eval(self, *args):
        if self.model in ("pmt", "parabola"):
            fn = _r_pmt if self.model == "pmt" else _r_parabola
            return fn(args[0], self.values["R0"], self.values["V0"], self.values["c"])
        G_arr, V_arr = np.asarray(args[0], dtype=float), np.asarray(args[1], dtype=float)
        if np.any(G_arr <= 0.0):
            raise ValueError("G must be positive for log10(G)")
        lg = np.log10(G_arr)
        v0, lg0 = self.values["V0"], self.values["logG0"]
        out = self.values["R_min"] + self.values["c_V"] * (V_arr - v0)**2 + self.values["c_G"] * (lg - lg0)**2
        if "c_GV" in self.values:
            out = out + self.values["c_GV"] * (V_arr - v0) * (lg - lg0)
        return out

    def minimum(self):
        '''Return standardized dict of the fitted minimum and its uncertainties.'''
        V_arr = self.data["V"]
        if self.model in ("pmt", "parabola"):
            v_opt, r_opt = float(self.values["V0"]), float(self.values["R0"])
            r_err = float(self.errors.get("R0", np.nan))
            if "V0" in self.minos and self.minos["V0"].get("valid"):
                v_lo, v_hi = float(self.minos["V0"]["lower"]), float(self.minos["V0"]["upper"])
            else:
                e = float(self.errors.get("V0", np.nan))
                v_lo, v_hi = -e, e
	
            in_range = bool(np.isfinite(v_opt) and len(V_arr) > 0 and (V_arr.min() <= v_opt <= V_arr.max()))
            R_arr = self.data["R"]
            R_err = self.data["R_err"]
            w = 1.0 / np.maximum(R_err, 1e-12) ** 2
            r_bar = float(np.sum(w * R_arr) / np.sum(w))
            chi2_flat = float(np.sum(w * (R_arr - r_bar) ** 2))
            delta_chi2 = max(0.0, chi2_flat - float(self.chi2))

            c_val = float(self.values.get("c", 1.0))
            c_zero = (c_val <= 1e-4) if self.model == "pmt" else (c_val <= 1e-11)
            flat_plateau = bool(c_zero or (delta_chi2 < 4.0))
            return {
                "method": self.model, "valid": self.valid,
                "V_opt": v_opt, "V_err_lo": v_lo, "V_err_hi": v_hi,
                "R_opt": r_opt, "R_opt_err": r_err,
                "in_range": in_range, "flat_plateau": flat_plateau,
                "chi2": self.chi2, "ndof": self.ndof, "n_points": len(V_arr),
            }

        c_v, c_g, c_gv = self.values["c_V"], self.values["c_G"], self.values.get("c_GV", 0.0)
        if c_v <= 0.0 or c_g <= 0.0 or (4.0 * c_v * c_g <= c_gv**2):
            g_opt = v_opt = r_opt = g_err = v_err = r_err = np.nan
            in_range = False
        else:
            v_opt = float(self.values["V0"])
            g_opt = float(10.0 ** self.values["logG0"])
            r_opt = float(self.values["R_min"])
            v_err = float(self.errors.get("V0", np.nan))
            lg_err = float(self.errors.get("logG0", np.nan))
            g_err = float(np.log(10.0) * g_opt * lg_err) if np.isfinite(lg_err) else np.nan
            r_err = float(self.errors.get("R_min", np.nan))
            G_arr = self.data["G"]
            in_range = bool(
                np.isfinite(g_opt) and np.isfinite(v_opt)
                and (G_arr.min() <= g_opt <= G_arr.max()) and (V_arr.min() <= v_opt <= V_arr.max())
            )
        return {
            "method": "gv_surface", "valid": self.valid,
            "G_opt": g_opt, "G_err": g_err,
            "V_opt": v_opt, "V_err": v_err, "V_err_lo": -v_err, "V_err_hi": v_err,
            "R_opt": r_opt, "R_opt_err": r_err,
            "in_range": in_range, "chi2": self.chi2, "ndof": self.ndof, "n_points": len(V_arr),
        }


def _fit_curve_arrays(V, R, R_err, model="pmt"):
    if model not in ("pmt", "parabola"):
        raise ValueError("model must be 'pmt' or 'parabola'")
    i_best = int(np.argmin(R))
    r0 = float(np.clip(R[i_best], 1e-4, 0.45))
    v0 = float(V[i_best])
    c0 = 0.05 if model == "pmt" else 1e-7
    fn = _r_pmt if model == "pmt" else _r_parabola
    limits = {"R0": (1e-4, 0.5), "V0": (0.2 * float(V.min()), 2.0 * float(V.max())), "c": (0.0, None)}
    vals, errs, valid, chi2, ndof, minos, at_limit = _fit_lsq(
        V, R, R_err, fn, {"R0": r0, "V0": v0, "c": c0}, limits, minos=("V0", "R0"),
    )
    return ScanFitResult(model, vals, errs, valid, chi2, ndof, {"V": V, "R": R, "R_err": R_err}, minos, at_limit)


def fit_curve(df, model="pmt", *, min_points=None):
    '''Fit R(V) ("pmt" or "parabola") across all valid rows in `df` (e.g. iso-channel scan).'''
    if df is None or df.empty or "valid" not in df.columns:
        raise ValueError("no scan DataFrame provided")
    _check_single_detector(df, "fit_curve")
    min_req = (4 if model == "pmt" else 3) if min_points is None else int(min_points)
    ok = df[df["valid"]].dropna(subset=["V", "R", "R_err"])
    ok = ok[np.isfinite(ok["V"]) & np.isfinite(ok["R"]) & (ok["R_err"] > 0.0)].sort_values("V")
    if len(ok) < min_req:
        raise ValueError(f"need at least {min_req} valid points for '{model}' fit, got {len(ok)}")
    return _fit_curve_arrays(ok["V"].to_numpy(float), ok["R"].to_numpy(float), ok["R_err"].to_numpy(float), model=model)


def fit_groups(df, min_points=4):
    '''Fit R(V) for every (G, S) group with enough valid points; return `(results, summary_df)`.'''
    if df is None or df.empty:
        raise ValueError("no scan DataFrame provided")
    _check_single_detector(df, "fit_groups")

    results, rows = {}, []
    for (G, S), sub in df.groupby(["G", "S"], sort=True):
        ok = sub[sub["valid"]].sort_values("V")
        row = {
            "G": G, "S": S, "n_total": len(sub), "n_valid": len(ok),
            "V_min": sub["V"].min(), "V_max": sub["V"].max(),
            "V_best_data": np.nan, "R_best_data": np.nan, "R_best_data_err": np.nan,
        }
        if len(ok) > 0:
            ib = int(ok["R"].idxmin())
            row.update({"V_best_data": float(ok.loc[ib, "V"]), "R_best_data": float(ok.loc[ib, "R"]), "R_best_data_err": float(ok.loc[ib, "R_err"])})
        if len(ok) >= min_points:
            V, R, R_err = ok["V"].to_numpy(float), ok["R"].to_numpy(float), ok["R_err"].to_numpy(float)
            pmt, par_fit = _fit_curve_arrays(V, R, R_err, "pmt"), _fit_curve_arrays(V, R, R_err, "parabola")
            results[(G, S)] = {"pmt": pmt, "parabola": par_fit}
            for tag, cf in (("pmt", pmt), ("par", par_fit)):
                m = cf.minimum()
                row.update({
                    f"{tag}_{k}": m[k]
                    for k in ("valid", "V_opt", "V_err_lo", "V_err_hi", "R_opt", "R_opt_err", "chi2", "ndof", "in_range", "flat_plateau")
                })
        rows.append(row)
        
    return results, pd.DataFrame(rows)


def fit_surface(df, min_points=5, include_cross=False):
    '''Fit a 2D surface R(G, V) across an independent (G, V) grid.'''
    if df is None or df.empty or "valid" not in df.columns:
        raise ValueError("no scan DataFrame provided")
    _check_single_detector(df, "fit_surface")

    ok = df[df["valid"]].dropna(subset=["G", "V", "R", "R_err"])
    ok = ok[np.isfinite(ok["G"]) & np.isfinite(ok["V"]) & np.isfinite(ok["R"]) & (ok["G"] > 0.0) & (ok["R_err"] > 0.0)]
    min_req = max(int(min_points), 6 if include_cross else 5)
    if len(ok) < min_req:
        raise ValueError(f"need at least {min_req} valid points for R(G, V) fit, got {len(ok)}")
    if ok["G"].nunique() < 2 or ok["V"].nunique() < 2:
        raise ValueError("R(G, V) fit requires at least 2 distinct G values and 2 distinct V values")

    G, V, R, R_err = ok["G"].to_numpy(float), ok["V"].to_numpy(float), ok["R"].to_numpy(float), ok["R_err"].to_numpy(float)
    lg = np.log10(G)
    if abs(float(np.corrcoef(V, lg)[0, 1])) > 0.985:
        raise ValueError("V and log10(G) are nearly collinear; use fit_curve() for an iso-channel scan")

    ib = int(np.argmin(R))
    v_span, lg_span = max(float(V.max() - V.min()), 1.0), max(float(lg.max() - lg.min()), 0.1)
    p0 = {
        "R_min": float(np.clip(R[ib], 1e-4, 0.45)), "V0": float(V[ib]), "logG0": float(lg[ib]),
        "c_V": max(0.01 / v_span**2, 1e-8), "c_G": max(0.01 / lg_span**2, 1e-4),
    }
    if include_cross:
        p0["c_GV"] = 0.0
    limits = {
        "R_min": (1e-4, 0.5),
        "V0": (float(V.min()) - 0.5 * v_span, float(V.max()) + 0.5 * v_span),
        "logG0": (float(lg.min()) - 0.5 * lg_span, float(lg.max()) + 0.5 * lg_span),
        "c_V": (0.0, None), "c_G": (0.0, None),
    }
    if include_cross:
        def model_fn(xy, R_min, V0, logG0, c_V, c_G, c_GV):
            v_arr, lg_arr = xy
            return (
                R_min
                + c_V * (v_arr - V0) ** 2
                + c_G * (lg_arr - logG0) ** 2
                + c_GV * (v_arr - V0) * (lg_arr - logG0)
            )
    else:
        def model_fn(xy, R_min, V0, logG0, c_V, c_G):
            v_arr, lg_arr = xy
            return R_min + c_V * (v_arr - V0) ** 2 + c_G * (lg_arr - logG0) ** 2

    vals, errs, valid, chi2, ndof, _, at_limit = _fit_lsq((V, lg), R, R_err, model_fn, p0, limits)
    return ScanFitResult("gv_surface", vals, errs, valid, chi2, ndof, {"G": G, "V": V, "R": R, "R_err": R_err}, at_limit=at_limit)


# =========================================================================
# 3. OPTIMAL SETTING SELECTION
# =========================================================================

def best_setting(target, method="pmt", *, require_in_range=True, verbose=True):
    '''Select optimal setting from a ScanFitResult, group summary DataFrame, or raw scan DataFrame.'''
    if isinstance(target, ScanFitResult):
        m = target.minimum()
        if not m["valid"] or not np.isfinite(m["V_opt"]) or not np.isfinite(m["R_opt"]):
            raise ValueError(f"{m['method']} fit has no valid finite minimum")
        if require_in_range and not m["in_range"]:
            raise ValueError(f"{m['method']} minimum is outside the scanned range")
        out = {
            "method": m["method"], "V": m["V_opt"], "R": m["R_opt"], "R_err": m["R_opt_err"],
            "V_err_lo": m["V_err_lo"], "V_err_hi": m["V_err_hi"],
            "in_range": m.get("in_range", True), "flat_plateau": m.get("flat_plateau", False),
        }
        if "G_opt" in m:
            out.update({"G": m["G_opt"], "G_err": m["G_err"], "V_err": m["V_err"]})
    elif isinstance(target, pd.DataFrame) and not target.empty:
        tag = "par" if method == "parabola" else method
        if tag == "data":
            col_r, col_v, col_e = ("R_best_data", "V_best_data", "R_best_data_err") if "R_best_data" in target.columns else ("R", "V", "R_err")
            sub = target if "R_best_data" in target.columns else target[target["valid"]]
            ok = sub.dropna(subset=[col_r])
            if ok.empty:
                raise ValueError("no valid points in DataFrame")
            r = ok.loc[ok[col_r].idxmin()]
            out = {"method": "data", "G": r["G"], "S": r["S"], "V": float(r[col_v]), "R": float(r[col_r]), "R_err": float(r[col_e]), "V_err_lo": np.nan, "V_err_hi": np.nan}
        elif tag in ("pmt", "par"):
            col = f"{tag}_R_opt"
            if col not in target.columns:
                raise ValueError(f"no '{method}' fit results in summary; use method='data'")
            ok = target[target[f"{tag}_valid"].fillna(False) & np.isfinite(target[col])]
            if require_in_range:
                ok = ok[ok[f"{tag}_in_range"].fillna(False)]
            if ok.empty:
                raise ValueError(f"no '{method}' fit minimum inside scanned V range")
            r = ok.loc[ok[col].idxmin()]
            out = {
                "method": method, "G": r["G"], "S": r["S"], "V": float(r[f"{tag}_V_opt"]),
                "R": float(r[col]), "R_err": float(r[f"{tag}_R_opt_err"]),
                "V_err_lo": float(r[f"{tag}_V_err_lo"]), "V_err_hi": float(r[f"{tag}_V_err_hi"]),
                "in_range": bool(r.get(f"{tag}_in_range", True)),
                "flat_plateau": bool(r.get(f"{tag}_flat_plateau", False)),
            }
        else:
            raise ValueError("method must be 'pmt', 'parabola' ('par'), or 'data'")
    else:
        raise ValueError("target must be a ScanFitResult or non-empty DataFrame")
        
    


    if verbose:
        g_s = f"G={out['G']:.1f} ± {out['G_err']:.1f}, " if np.isfinite(out.get("G_err", np.nan)) else (f"G={out['G']:g}, " if "G" in out else "")
        s_s = f"S={out['S']:g}, " if "S" in out else ""
        v_s = f"{out['V']:.1f} +{out['V_err_hi']:.1f}/-{abs(out['V_err_lo']):.1f} V" if np.isfinite(out["V_err_lo"]) else f"{out['V']:.1f} V"
        flags = []
        if not out.get("in_range", True):
            flags.append("outside range")
        if out.get("flat_plateau", False):
            flags.append("flat plateau: V_opt unconstrained")
        flag_s = f"  [{'; '.join(flags)}]" if flags else ""
        print(f"[best ({out['method']})] {g_s}{s_s}V={v_s}  ->  R = {100*out['R']:.3f} ± {100*out['R_err']:.3f} %{flag_s}")
    return out
