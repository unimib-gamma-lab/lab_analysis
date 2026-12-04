'''
systematics.py

Systematic uncertainties for the HV/gain/shaping scan:
  - window_systematics : vary `fit_half_fwhm` and measure per-file semi-dispersion.
  - model_systematics  : vary peak lineshape model and measure per-file semi-dispersion.
  - combine_systematics: combine window and model systematics in quadrature.
  - attach_systematics : merge systematics onto a scan DataFrame and add total errors.
'''

import numpy as np
import pandas as pd

from lab_compton.models import MODELS
from lab_compton.resolution_scan import load_scan


_DEFAULT_MODELS = (
    "gauss_flat",
    "gauss_lin",
    "gauss_exp",
    "cb_lin",
    "agauss_lin",
    "emg_lin",
)


# =========================================================================
# Per-file spread helper
# =========================================================================

def _per_file_spread(df_all, *, key_cols=("name",)):
    '''
    Compute per-file mean and semi-dispersion (max - min) / 2 for `R` and `mu`
    across valid variants. Files with < 2 valid variants get NaN spread.
    '''
    cols = list(key_cols) + [
        "D", "V", "G", "S",
        "R_mean", "R_spread", "mu_mean", "mu_spread", "n_variants",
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
            "mu_mean":    float(np.mean(mu_fin)) if len(mu_fin) > 0 else np.nan,
            "mu_spread":  float((mu_fin.max() - mu_fin.min()) / 2.0) if len(mu_fin) > 1 else np.nan,
            "n_variants": n_var,
        })
    return pd.DataFrame(rows, columns=cols)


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
    Re-fit the scan across `variants` of `fit_half_fwhm`.
    Returns `(df_all, df_spread)`.
    '''
    frames = []
    for fh in variants:
        if verbose:
            print(f"[window] fit_half_fwhm = {fh}")
        df = load_scan(folder, fit_half_fwhm=fh, verbose=False, **load_kw)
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
    Re-fit the scan across multiple peak models.
    `exclude_models` skips specific model keys; `exclude` in `**load_kw`
    is forwarded to `load_scan` to skip specific .Spe filenames.
    Returns `(df_all, df_spread)`.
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

    frames = []
    for model in chosen:
        if verbose:
            print(f"[model] model = {model}")
        df = load_scan(folder, model=model, verbose=False, **load_kw)
        df["model"] = model
        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True)
    return df_all, _per_file_spread(df_all)


# =========================================================================
# Combine & attach systematics
# =========================================================================

def combine_systematics(spread_window, spread_model):
    '''
    Combine window and model systematics in quadrature per file.
    '''
    def _prep(df, tag):
        if df is None or df.empty:
            return pd.DataFrame(columns=[
                "name", "D", "V", "G", "S",
                f"R_mean_{tag}", f"R_spread_{tag}",
                f"mu_mean_{tag}", f"mu_spread_{tag}", f"n_var_{tag}",
            ])
        return df.rename(columns={
            "R_mean":     f"R_mean_{tag}",
            "R_spread":   f"R_spread_{tag}",
            "mu_mean":    f"mu_mean_{tag}",
            "mu_spread":  f"mu_spread_{tag}",
            "n_variants": f"n_var_{tag}",
        })

    w = _prep(spread_window, "w")
    m = _prep(spread_model, "m")
    merged = pd.merge(w, m, on="name", how="outer", suffixes=("", "_m"))

    def _first(base):
        cols = [c for c in merged.columns if c == base or c.startswith(base + "_")]
        return merged[cols].bfill(axis=1).iloc[:, 0] if cols else np.nan

    sw = merged["R_spread_w"]
    sm = merged["R_spread_m"]
    both_nan_r = sw.isna() & sm.isna()
    syst_tot = np.sqrt(sw.fillna(0.0) ** 2 + sm.fillna(0.0) ** 2)
    syst_tot = syst_tot.where(~both_nan_r, np.nan)

    mw = merged["mu_spread_w"]
    mm = merged["mu_spread_m"]
    both_nan_mu = mw.isna() & mm.isna()
    mu_syst_tot = np.sqrt(mw.fillna(0.0) ** 2 + mm.fillna(0.0) ** 2)
    mu_syst_tot = mu_syst_tot.where(~both_nan_mu, np.nan)

    return pd.DataFrame({
        "name":        merged["name"],
        "D":           _first("D"),
        "V":           _first("V"),
        "G":           _first("G"),
        "S":           _first("S"),
        "R_mean":      merged[["R_mean_w", "R_mean_m"]].mean(axis=1),
        "syst_window": sw,
        "syst_model":  sm,
        "syst_tot":    syst_tot,
        "mu_mean":     merged[["mu_mean_w", "mu_mean_m"]].mean(axis=1),
        "mu_syst_tot": mu_syst_tot,
    })


def attach_systematics(df, syst_df):
    '''
    Merge a combined systematics DataFrame onto a scan DataFrame `df`
    and compute total uncertainties `R_tot_err` and `mu_tot_err` in quadrature.
    '''
    keep = [c for c in ("name", "syst_window", "syst_model", "syst_tot", "mu_syst_tot") if c in syst_df.columns]
    out = df.merge(syst_df[keep], on="name", how="left")
    if "syst_tot" in out.columns and "R_err" in out.columns:
        out["R_tot_err"] = np.hypot(out["R_err"], out["syst_tot"].fillna(0.0))
        out["R_tot_err"] = out["R_tot_err"].where(out["R_err"].notna(), np.nan)
    if "mu_syst_tot" in out.columns and "mu_err" in out.columns:
        out["mu_tot_err"] = np.hypot(out["mu_err"], out["mu_syst_tot"].fillna(0.0))
        out["mu_tot_err"] = out["mu_tot_err"].where(out["mu_err"].notna(), np.nan)
    return out


# =========================================================================
# Summary printer
# =========================================================================

def print_systematics(spread, label="systematic"):
    '''
    Print a compact summary for either a single-source spread DataFrame
    (column `R_spread`) or a combined DataFrame (`syst_tot`).
    '''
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
            "mu_tot (ch)": ok["mu_syst_tot"],
        }).sort_values("tot (%)", ascending=False)
    else:
        disp = pd.DataFrame({
            "name": ok["name"],
            "V": ok["V"],
            "G": ok["G"],
            "R_mean (%)": 100.0 * ok["R_mean"],
            "R_spread (%)": 100.0 * ok["R_spread"],
            "mu_spread (ch)": ok["mu_spread"],
            "n_var": ok["n_variants"],
        }).sort_values("R_spread (%)", ascending=False)

    print(disp.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
