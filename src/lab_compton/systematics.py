'''
systematics.py

Systematic uncertainties for the HV/gain/shaping scan:
  - window_systematics : vary `fit_half_fwhm` and measure per-file spread (reads .Spe once).
  - model_systematics  : vary peak lineshape model (reads .Spe and finds peak candidates once).
  - combine_systematics: combine window and model systematics in quadrature.
  - attach_systematics : merge systematics onto a scan DataFrame and add total errors.
  - curve_systematics  : propagate window/model variants to R(V) curve minima (V_opt, R_opt).
'''

import numpy as np
import pandas as pd

import lab_compton.parameters as par
from lab_compton.config import parse_detector, parse_filename
from lab_compton.maestro_reader import read_dir
from lab_compton.models import MODELS
from lab_compton.peak_finder import find_peak_candidates
from lab_compton.resolution_scan import _check_single_detector, fit_curve
from lab_compton.spectrum_fit import fit_peak


_DEFAULT_MODELS = (
    "gauss_flat",
    "gauss_lin",
    "gauss_exp",
    "cb_lin",
    "agauss_lin",
    "emg_lin",
)


# =========================================================================
# Single-pass spectrum loading and cached-candidate fitting
# =========================================================================

def _load_filtered_spectra(
    folder,
    *,
    detector=None,
    gain=None,
    shaping=None,
    dead_max=20.0,
    exclude=(),
    parse=parse_filename,
    recursive=False,
):
    raw = read_dir(folder, pattern="*.Spe", recursive=recursive)
    exclude_set = set(exclude)
    entries = []

    for name, s in raw.items():
        if name in exclude_set or "bkg" in name.lower():
            continue
        try:
            key = parse(name)
            D = parse_detector(name)
        except ValueError:
            continue
        if key is None:
            continue

        V, G, S = key
        if (
            (detector is not None and D != detector)
            or (gain is not None and G != gain)
            or (shaping is not None and S != shaping)
        ):
            continue

        total_counts = int(np.asarray(s.counts).sum())
        live = float(s.live) if s.live is not None else np.nan
        real = float(s.real) if s.real is not None else np.nan
        dead_pct = float(100.0 * (1.0 - live / real)) if (np.isfinite(real) and real > 0) else np.nan
        rate_hz = float(total_counts / live) if (np.isfinite(live) and live > 0) else np.nan
        dead_ok = not (dead_max is not None and np.isfinite(dead_pct) and dead_pct > dead_max)

        entries.append({
            "name": name, "D": D, "V": V, "G": G, "S": S,
            "live": live, "real": real, "dead_pct": dead_pct, "rate_hz": rate_hz,
            "dead_ok": dead_ok, "spectrum": s,
        })

    if not entries:
        raise ValueError(f"no matching .Spe spectra found in '{folder}'")
    return entries


def _fit_entries(
    entries,
    *,
    mu_ref=None,
    model="gauss_exp",
    zero_channel=0.0,
    zero_channel_err=0.0,
    search_half=None,
    fit_half_fwhm=2.5,
    window_kw=None,
    fit_kw=None,
    min_channel=30,
    r_range=(par.R_MIN_511, par.R_MAX_511),
    max_d_ndof=par.D_NDOF_MAX,
    cached_candidates=None,
):
    extra_fit_kw = dict(fit_kw or {})
    extra_win_kw = dict(window_kw or {})
    rows = []

    for ent in entries:
        name, V, G, S = ent["name"], ent["V"], ent["G"], ent["S"]
        row = {
            "name": name, "D": ent["D"], "V": V, "G": G, "S": S,
            "valid": False, "error": "",
            "live": ent["live"], "real": ent["real"],
            "dead_pct": ent["dead_pct"], "rate_hz": ent["rate_hz"],
            "win_lo": np.nan, "win_hi": np.nan,
            "mu": np.nan, "mu_err": np.nan, "fwhm": np.nan, "fwhm_err": np.nan,
            "R": np.nan, "R_err": np.nan, "zero_channel": zero_channel,
            "deviance": np.nan, "ndof": np.nan,
        }
        rows.append(row)

        if not ent["dead_ok"]:
            row["error"] = "dead time above threshold"
            continue

        s = ent["spectrum"]
        if cached_candidates is not None:
            cands = cached_candidates.get(name, [])
        else:
            ref = mu_ref(V, G, S) if callable(mu_ref) else mu_ref
            cands = find_peak_candidates(
                s, mu_ref=ref, min_channel=min_channel,
                search_half=search_half, fit_half_fwhm=fit_half_fwhm,
                r_range=r_range, zero_channel=zero_channel, **extra_win_kw,
            )

        if not cands:
            row["error"] = "no peak candidate found"
            continue

        for cand in cands:
            w = cand["window"]
            try:
                fit = fit_peak(s.channels, s.counts, window=w, model=model, **extra_fit_kw)
            except ValueError:
                continue
            if not fit.valid:
                continue

            R, R_err = fit.peak_resolution(zero_channel, zero_channel_err)
            if not np.isfinite(R) or (r_range and not (r_range[0] <= R <= r_range[1])):
                continue

            if max_d_ndof is not None:
                red_dev = fit.reduced_deviance()
                if np.isfinite(red_dev) and red_dev > max_d_ndof:
                    continue

            mu, mu_err = fit.peak_position()
            fwhm, fwhm_err = fit.fwhm()
            row.update({
                "win_lo": w[0], "win_hi": w[1],
                "mu": mu, "mu_err": mu_err,
                "fwhm": fwhm, "fwhm_err": fwhm_err,
                "R": R, "R_err": R_err,
                "deviance": fit.deviance, "ndof": fit.ndof,
                "valid": True,
            })
            break

    return pd.DataFrame(rows).sort_values(["D", "G", "S", "V"], na_position="last").reset_index(drop=True)


# =========================================================================
# Per-file spread helper (semi-dispersion + robust IQR/2)
# =========================================================================

def _iqr_half(arr):
    if len(arr) < 2:
        return np.nan
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    return float((q75 - q25) / 2.0)


def _per_file_spread(df_all, *, key_cols=("name",)):
    '''
    Compute per-file mean, semi-dispersion (max - min) / 2, and robust IQR / 2
    for `R` and `mu` across valid variants. Files with < 2 valid variants get NaN.
    '''
    cols = list(key_cols) + [
        "D", "V", "G", "S",
        "R_mean", "R_spread", "R_iqr2",
        "mu_mean", "mu_spread", "mu_iqr2",
        "n_variants",
    ]
    ok = df_all[df_all["valid"]].dropna(subset=["R", "R_err"])
    if ok.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    for key, grp in ok.groupby(list(key_cols), sort=False):
        r = grp["R"].to_numpy(float)
        mu = grp["mu"].to_numpy(float) if "mu" in grp.columns else np.array([np.nan])
        mu_fin = mu[np.isfinite(mu)]
        n_var = int(len(r))

        rows.append({
            **dict(zip(key_cols, key if isinstance(key, tuple) else (key,))),
            "D":          grp["D"].iloc[0] if "D" in grp.columns else np.nan,
            "V":          float(grp["V"].iloc[0]),
            "G":          float(grp["G"].iloc[0]),
            "S":          float(grp["S"].iloc[0]),
            "R_mean":     float(np.mean(r)),
            "R_spread":   float((r.max() - r.min()) / 2.0) if n_var > 1 else np.nan,
            "R_iqr2":     _iqr_half(r),
            "mu_mean":    float(np.mean(mu_fin)) if len(mu_fin) > 0 else np.nan,
            "mu_spread":  float((mu_fin.max() - mu_fin.min()) / 2.0) if len(mu_fin) > 1 else np.nan,
            "mu_iqr2":    _iqr_half(mu_fin),
            "n_variants": n_var,
        })
    return pd.DataFrame(rows, columns=cols)


def _split_load_kw(load_kw):
    io_keys = ("detector", "gain", "shaping", "dead_max", "exclude", "parse", "recursive")
    io_kw = {k: load_kw[k] for k in io_keys if k in load_kw}
    fit_kw = {k: v for k, v in load_kw.items() if k not in io_keys}
    return io_kw, fit_kw


# =========================================================================
# Window & model systematics
# =========================================================================

def window_systematics(
    folder,
    *,
    variants=(1.5, 2.0, 2.5, 3.0, 4.0),
    verbose=True,
    **load_kw,
):
    '''
    Re-fit the scan across `variants` of `fit_half_fwhm` (reading .Spe files once).
    Returns `(df_all, df_spread)`.
    '''
    io_kw, fit_kw = _split_load_kw(load_kw)
    entries = _load_filtered_spectra(folder, **io_kw)

    frames = []
    for fh in variants:
        if verbose:
            print(f"[window] fit_half_fwhm = {fh}")
        df = _fit_entries(entries, fit_half_fwhm=fh, **fit_kw)
        df["fit_half_fwhm"] = fh
        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True)
    return df_all, _per_file_spread(df_all)


def model_systematics(
    folder,
    *,
    models=None,
    exclude_models=(),
    verbose=True,
    **load_kw,
):
    '''
    Re-fit the scan across multiple peak models, caching .Spe spectra and peak
    candidates once. `exclude_models` skips model keys; `exclude` in `**load_kw`
    skips specific .Spe filenames. Returns `(df_all, df_spread)`.
    '''
    if models is None:
        base_models = [m for m in _DEFAULT_MODELS if m in MODELS]
    else:
        base_models = list(models)
        unknown = [m for m in base_models if m not in MODELS]
        if unknown:
            raise ValueError(f"unknown model(s): {unknown}")

    skip = set(exclude_models)
    chosen = [m for m in base_models if m not in skip]
    if not chosen:
        raise ValueError(f"no model left after excluding {exclude_models}")

    io_kw, fit_kw = _split_load_kw(load_kw)
    entries = _load_filtered_spectra(folder, **io_kw)

    # Pre-compute peak candidates once (independent of lineshape model)
    mu_ref = fit_kw.get("mu_ref")
    min_channel = fit_kw.get("min_channel", 30)
    search_half = fit_kw.get("search_half")
    fit_half_fwhm = fit_kw.get("fit_half_fwhm", 2.5)
    r_range = fit_kw.get("r_range", (par.R_MIN_511, par.R_MAX_511))
    zero_channel = fit_kw.get("zero_channel", 0.0)
    extra_win_kw = dict(fit_kw.get("window_kw") or {})

    cached = {}
    for ent in entries:
        if not ent["dead_ok"]:
            continue
        ref = mu_ref(ent["V"], ent["G"], ent["S"]) if callable(mu_ref) else mu_ref
        cached[ent["name"]] = find_peak_candidates(
            ent["spectrum"], mu_ref=ref, min_channel=min_channel,
            search_half=search_half, fit_half_fwhm=fit_half_fwhm,
            r_range=r_range, zero_channel=zero_channel, **extra_win_kw,
        )

    frames = []
    for model in chosen:
        if verbose:
            print(f"[model] model = {model}")
        df = _fit_entries(entries, model=model, cached_candidates=cached, **fit_kw)
        df["model"] = model
        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True)
    return df_all, _per_file_spread(df_all)


# =========================================================================
# Combine, attach & propagate to R(V) curve fits
# =========================================================================

def combine_systematics(spread_window, spread_model):
    '''Combine window and model systematics in quadrature per file.'''
    def _prep(df, tag):
        if df is None or df.empty:
            return pd.DataFrame(columns=[
                "name", "D", "V", "G", "S",
                f"R_mean_{tag}", f"R_spread_{tag}", f"R_iqr2_{tag}",
                f"mu_mean_{tag}", f"mu_spread_{tag}", f"mu_iqr2_{tag}", f"n_var_{tag}",
            ])
        return df.rename(columns={
            "R_mean":     f"R_mean_{tag}",
            "R_spread":   f"R_spread_{tag}",
            "R_iqr2":     f"R_iqr2_{tag}",
            "mu_mean":    f"mu_mean_{tag}",
            "mu_spread":  f"mu_spread_{tag}",
            "mu_iqr2":    f"mu_iqr2_{tag}",
            "n_variants": f"n_var_{tag}",
        })

    w = _prep(spread_window, "w")
    m = _prep(spread_model, "m")
    merged = pd.merge(w, m, on="name", how="outer", suffixes=("", "_m"))

    def _first(base):
        cols = [c for c in merged.columns if c == base or c.startswith(base + "_")]
        return merged[cols].bfill(axis=1).iloc[:, 0] if cols else np.nan

    def _quad(col_w, col_m):
        a, b = merged[col_w], merged[col_m]
        both_nan = a.isna() & b.isna()
        return np.sqrt(a.fillna(0.0) ** 2 + b.fillna(0.0) ** 2).where(~both_nan, np.nan)

    return pd.DataFrame({
        "name":        merged["name"],
        "D":           _first("D"),
        "V":           _first("V"),
        "G":           _first("G"),
        "S":           _first("S"),
        "R_mean":      merged[["R_mean_w", "R_mean_m"]].mean(axis=1),
        "syst_window": merged["R_spread_w"],
        "syst_model":  merged["R_spread_m"],
        "syst_tot":    _quad("R_spread_w", "R_spread_m"),
        "syst_iqr2":   _quad("R_iqr2_w", "R_iqr2_m"),
        "mu_mean":     merged[["mu_mean_w", "mu_mean_m"]].mean(axis=1),
        "mu_syst_tot": _quad("mu_spread_w", "mu_spread_m"),
    })


def attach_systematics(df, syst_df):
    '''
    Merge a combined systematics DataFrame onto a scan DataFrame `df`
    and compute total uncertainties `R_tot_err` and `mu_tot_err` in quadrature.
    '''
    keep = [c for c in ("name", "syst_window", "syst_model", "syst_tot", "syst_iqr2", "mu_syst_tot") if c in syst_df.columns]
    out = df.merge(syst_df[keep], on="name", how="left")
    if "syst_tot" in out.columns and "R_err" in out.columns:
        out["R_tot_err"] = np.hypot(out["R_err"], out["syst_tot"].fillna(0.0))
        out["R_tot_err"] = out["R_tot_err"].where(out["R_err"].notna(), np.nan)
    if "mu_syst_tot" in out.columns and "mu_err" in out.columns:
        out["mu_tot_err"] = np.hypot(out["mu_err"], out["mu_syst_tot"].fillna(0.0))
        out["mu_tot_err"] = out["mu_tot_err"].where(out["mu_err"].notna(), np.nan)
    return out


def _check_single_curve_group(df, caller):
    ok = df[df["valid"]] if "valid" in df.columns else df
    if ok.empty:
        return
    if "S" in ok.columns and ok["S"].dropna().nunique() > 1:
        sh = sorted(ok["S"].dropna().unique().tolist())
        raise ValueError(f"{caller}: multiple shaping times {sh} found; pass shaping=...")
    if "G" in ok.columns and ok["G"].dropna().nunique() > 1:
        gains = sorted(ok["G"].dropna().unique().tolist())
        g_per_v = ok.groupby("V")["G"].nunique().max() if "V" in ok.columns else 2
        is_iso = (
            g_per_v == 1
            and len(ok) >= 3
            and np.all(ok["G"] > 0)
            and abs(float(np.corrcoef(ok["V"], np.log10(ok["G"]))[0, 1])) > 0.95
        )
        if not is_iso:
            raise ValueError(
                f"{caller}: multiple gains {gains} found; pass gain=... to select one (G, S) group"
            )


def curve_systematics(
    df_all,
    variant_col,
    *,
    detector=None,
    gain=None,
    shaping=None,
    model="pmt",
    min_points=None,
):
    '''
    Refit `fit_curve(..., model=model)` for each variant in `df_all[variant_col]`
    to propagate correlated systematics onto fitted curve optima (V_opt, R_opt).
    Filters by `detector`, `gain`, `shaping` if given and rejects mixed (G, S)
    grid scans unless they form a single iso-channel curve.
    Returns `(per_variant_df, summary_dict)`.
    '''
    if df_all is None or df_all.empty or variant_col not in df_all.columns:
        raise ValueError(f"no valid DataFrame with column '{variant_col}' provided")

    df = df_all
    if detector is not None and "D" in df.columns:
        df = df[df["D"] == detector]
    if gain is not None and "G" in df.columns:
        df = df[df["G"] == gain]
    if shaping is not None and "S" in df.columns:
        df = df[df["S"] == shaping]
    if df.empty:
        raise ValueError("curve_systematics: no matching rows after filtering")

    _check_single_detector(df, "curve_systematics")

    rows = []
    for var_val, sub in df.groupby(variant_col, sort=False):
        _check_single_curve_group(sub, "curve_systematics")
        try:
            cf = fit_curve(sub, model=model, min_points=min_points)
            m = cf.minimum()
            rows.append({variant_col: var_val, **m})
        except ValueError:
            rows.append({variant_col: var_val, "method": model, "valid": False, "V_opt": np.nan, "R_opt": np.nan})

    var_df = pd.DataFrame(rows)
    ok = var_df[var_df["valid"].fillna(False)].dropna(subset=["V_opt", "R_opt"])
    v_arr = ok["V_opt"].to_numpy(float)
    r_arr = ok["R_opt"].to_numpy(float)

    summary = {
        "variant_col": variant_col,
        "model": model,
        "n_valid_variants": int(len(ok)),
        "V_opt_mean":   float(np.mean(v_arr)) if len(v_arr) > 0 else np.nan,
        "V_opt_spread": float((v_arr.max() - v_arr.min()) / 2.0) if len(v_arr) > 1 else np.nan,
        "R_opt_mean":   float(np.mean(r_arr)) if len(r_arr) > 0 else np.nan,
        "R_opt_spread": float((r_arr.max() - r_arr.min()) / 2.0) if len(r_arr) > 1 else np.nan,
        "R_opt_iqr2":   _iqr_half(r_arr),
    }
    return var_df, summary


# =========================================================================
# Summary printer
# =========================================================================

def print_systematics(spread, label="systematic"):
    '''Print a compact summary for single-source or combined systematics.'''
    if spread is None or spread.empty:
        print(f"\n[{label}] no rows (empty or all invalid).")
        return

    val_col = "syst_tot" if "syst_tot" in spread.columns else "R_spread"
    ok = spread.dropna(subset=[val_col]).copy()
    if "n_variants" in ok.columns:
        ok = ok[ok["n_variants"] >= 2]
    if ok.empty:
        print(f"\n[{label}] no file with valid systematic estimate.")
        return

    med = float(np.median(ok[val_col]))
    r_med = float(np.median(ok["R_mean"])) if "R_mean" in ok.columns else np.nan
    rel_str = f"  (relative: {100 * med / r_med:.3f}%)" if (np.isfinite(r_med) and r_med > 0) else ""
    i_max = ok[val_col].idxmax()

    print(f"\n=== {label} ===")
    print(f"  files evaluated:  {len(ok)} / {len(spread)}")
    print(f"  median {val_col}:  {100 * med:.4f}%{rel_str}")
    print(f"  max {val_col}:     {100 * float(ok.loc[i_max, val_col]):.4f}%  (file: {ok.loc[i_max, 'name']})")

    if val_col == "syst_tot":
        disp = pd.DataFrame({
            "name": ok["name"],
            "V": ok["V"],
            "G": ok["G"],
            "R_mean (%)": 100.0 * ok["R_mean"],
            "win (%)": 100.0 * ok["syst_window"],
            "mod (%)": 100.0 * ok["syst_model"],
            "tot (%)": 100.0 * ok["syst_tot"],
            "iqr/2 (%)": 100.0 * ok["syst_iqr2"],
            "mu_tot (ch)": ok["mu_syst_tot"],
        }).sort_values("tot (%)", ascending=False)
    else:
        disp = pd.DataFrame({
            "name": ok["name"],
            "V": ok["V"],
            "G": ok["G"],
            "R_mean (%)": 100.0 * ok["R_mean"],
            "R_spread (%)": 100.0 * ok["R_spread"],
            "R_iqr2 (%)": 100.0 * ok["R_iqr2"],
            "mu_spread (ch)": ok["mu_spread"],
            "n_var": ok["n_variants"],
        }).sort_values("R_spread (%)", ascending=False)

    print(disp.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
