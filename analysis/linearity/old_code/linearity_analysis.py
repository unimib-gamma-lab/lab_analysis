"""
Unified linearity analysis for MCA, amplifiers, preamplifiers, and pulser chains.

Primary linearity criterion:
  - INL (% full scale) compared against the 95th percentile of the Monte Carlo
    null distribution (`null95`), which propagates both point-by-point ADC
    quantization and shared oscilloscope vertical-scale uncertainties (+/-3%
    for >= 2 mV/div, +/-5% at 1 mV/div).

Secondary scatter diagnostic:
  - Reduced chi2 (`chi2/ndof`) checks whether point-to-point scatter matches
    pure ADC quantization. When `verdict == "scatter > model"`, the recommended
    slope `m_rec` falls back to `m_OLS` so scale nuisance parameters do not
    absorb random reading scatter.

Automatic polynomial EIV follow-up:
  - Whenever `verdict == "excess INL"` (or when `--poly` is passed), fits
    errors-in-variables polynomials of degree 1, 2, 3 with sequential Delta-chi2
    tests to distinguish smooth compression from range-step artifacts.

Outputs (saved to `results/Linearity/`):
  - `linearity_summary.csv`
  - `linearity_range_scales.csv`
  - `linearity_poly_eiv.csv` (when EIV polynomial checks run)
  - `linearity_<test>.png`
  - `poly_eiv_<test>.png` (when EIV polynomial checks run)
  - `linearity_overview.png`

Usage:
  python analysis/linearity/linearity_analysis.py
  python analysis/linearity/linearity_analysis.py --model indep
  python analysis/linearity/linearity_analysis.py --include-dial --poly
"""

import argparse
import re
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from iminuit import Minuit
from numpy.polynomial.polynomial import Polynomial, polyfit, polyval
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "Linearity"
SAVE_DIR = PROJECT_ROOT / "results" / "Linearity"

# RS PRO IDS2204E: 8-bit ADC mapped at 25 codes/div (LSB = 0.04 div; 200 codes
# across 8 visible vertical divisions + 56 headroom codes).
LEVELS_PER_DIV = 25

# Vertical DC gain accuracy from IDS2204E datasheet: +/-3% (>= 2 mV/div),
# +/-5% (1 mV/div).
SCALE_BOUND_DEFAULT = 0.03
SCALE_BOUND_1MV = 0.05

# Optional extra reading jitter in divisions (kept at 0.0; empirical value from
# double readings is printed at startup as a diagnostic only).
SIGMA_READ_DIV = 0.0

CH_FLOOR = 1.0 / np.sqrt(12.0)  # irreducible 1-channel MCA quantization floor
P_CHI2_FLAG = 0.01              # threshold for flagging scatter > quantization model
N_TOYS = 5000
SEED = 12345
ERROR_MODEL = "range"           # "range" (shared V/div scale factors) or "indep"

# Suspected transcription / reading anomalies (0-based CSV row index).
# Datasets containing flagged rows are analyzed both with and without them.
EXCLUDE = {
    ("TISCA_PULSER_LINEARITY.csv", 2): (
        "in",
        "v_nom = 304/308 mV is inconsistent with pulse_height (~373 mV expected); "
        "V_out and ch agree with each other.",
    ),
    ("PREAMP_CAEN_linearity.csv", 4): (
        "out",
        "v_gain = 3078/3080 mV gives V_out/V_in = 7.74 vs ~7.05 elsewhere while "
        "ch/V_in is normal: V_out misread.",
    ),
}

DATASETS = [
    dict(device="MCA", file="MCA_linearity.csv", kind="mca"),
    dict(device="CAEN (square)", file="CAEN_linearity.csv", kind="amp"),
    dict(device="TISCA (square)", file="TISCA_linearity.csv", kind="amp"),
    dict(device="CAEN (pulser)", file="CAEN_PULSER_LINEARITY.csv", kind="pulser"),
    dict(device="TISCA (pulser)", file="TISCA_PULSER_LINEARITY.csv", kind="pulser"),
    dict(device="PREAMP_CAEN", file="PREAMP_CAEN_linearity.csv", kind="pulser"),
    dict(device="PREAMP_SILENA", file="PREAMP_SILENA_linearity.csv", kind="pulser"),
]

_IN_NOM = ("v_nom1 [mV]", "v_nom2 [mV]", "div_nom_v [mV]")
_OUT = ("v_gain1 [mV]", "v_gain2 [mV]", "div_gain_v [mV]")

COLS = {
    "mca": {
        "in": ("v1[mV]", "v2[mV]", "div_v[mV]"),
        "ch": ("ch1", "counts_ch1", "counts_ch2"),
    },
    "amp": {
        "in": _IN_NOM,
        "out": _OUT,
    },
    "pulser": {
        "in": _IN_NOM,
        "out": _OUT,
        "ch": ("ch1", "ch1_counts", "ch2_counts"),
        "dial": ("pulse_height",),
    },
}

BASE_TESTS = {
    "mca": [("in", "ch")],
    "amp": [("in", "out")],
    "pulser": [("in", "out"), ("in", "ch"), ("out", "ch")],
}

DIAL_TESTS = {
    "pulser": [("dial", "in"), ("dial", "out"), ("dial", "ch")],
}

LABELS = {
    "in": ("V_in [mV]", "mV"),
    "out": ("V_out [mV]", "mV"),
    "ch": ("MCA channel", "ch"),
    "dial": ("Pulser dial [a.u.]", "a.u."),
}


# ---------------------------------------------------------------------------
# Scale accuracy & data diagnostics
# ---------------------------------------------------------------------------
def scale_bound(range_key):
    """Return datasheet vertical gain bound (+/-5% at 1 mV/div, +/-3% otherwise)."""
    try:
        div_mv = int(str(range_key).split("@", 1)[1])
        if div_mv <= 1:
            return SCALE_BOUND_1MV
    except (IndexError, ValueError):
        pass
    return SCALE_BOUND_DEFAULT


def run_data_diagnostics():
    """Verify CSV channel adjacency and print empirical scope repeatability."""
    sq_diffs_div = []
    warnings = []

    for spec in DATASETS:
        path = DATA_DIR / spec["file"]
        if not path.exists():
            warnings.append(f"Missing file: {path}")
            continue
        df = pd.read_csv(path)
        cols_spec = COLS[spec["kind"]]

        # 1. Check ch2 - ch1 == 1 whenever ch2 is populated
        if "ch" in cols_spec:
            c1_col, n1_col, n2_col = cols_spec["ch"]
            if "ch2" in df.columns:
                has_n2 = df[n2_col].fillna(0.0) > 0
                bad_ch = df[has_n2 & ((df["ch2"] - df[c1_col]).abs() != 1)]
                for idx, r in bad_ch.iterrows():
                    warnings.append(
                        f"{spec['file']} row {idx}: ch1={r[c1_col]}, ch2={r['ch2']} "
                        f"(expected ch2 = ch1 + 1)"
                    )

        # 2. Collect double-reading differences (excluding flagged anomalies)
        for key, cols in cols_spec.items():
            if key in ("ch", "dial"):
                continue
            c1, c2, dcol = cols
            for idx, r in df.iterrows():
                ex = EXCLUDE.get((spec["file"], int(idx)))
                if ex and ex[0] == key:
                    continue
                if pd.notna(r[c1]) and pd.notna(r[c2]):
                    d_div = (float(r[c1]) - float(r[c2])) / float(r[dcol])
                    sq_diffs_div.append(d_div ** 2)

    if sq_diffs_div:
        # For two readings x1, x2 with variance sigma^2, E[(x1 - x2)^2] = 2 * sigma^2
        emp_sigma_div = np.sqrt(0.5 * np.mean(sq_diffs_div))
        lsb_sigma_div = (1.0 / LEVELS_PER_DIV) / np.sqrt(12.0)
        print(
            f"[Diagnostic] Scope double-reading repeatability: "
            f"sigma_read_emp = {emp_sigma_div:.4f} div "
            f"(ideal LSB/sqrt(12) = {lsb_sigma_div:.4f} div for {LEVELS_PER_DIV} levels/div)"
        )
    for w in warnings:
        print(f"[WARNING] {w}")


# ---------------------------------------------------------------------------
# Measurement extraction
# ---------------------------------------------------------------------------
def scope_quantity(df, c1, c2, div_col, label):
    """Oscilloscope peak measurement: value, point-to-point uncertainty, and V/div tag."""
    n = df[[c1, c2]].notna().sum(axis=1).to_numpy()
    val = df[[c1, c2]].mean(axis=1).to_numpy(copy=True)
    div = df[div_col].to_numpy(float)
    lsb = div / LEVELS_PER_DIV
    sig = np.sqrt((lsb ** 2 / 12.0 + (SIGMA_READ_DIV * div) ** 2) / np.maximum(n, 1))
    rng = np.array([f"{label}@{int(d)}" for d in div])
    return SimpleNamespace(val=val, sig=sig, rng=rng)


def ch_quantity(df, ch1, n1, n2):
    """MCA centroid from two adjacent channels plus irreducible 1-ch quantization floor."""
    a = df[n1].to_numpy(float)
    b = df[n2].fillna(0.0).to_numpy(float)
    p = b / (a + b)
    val = df[ch1].to_numpy(float) + p
    sig_bin = np.sqrt(np.maximum(p * (1.0 - p), 0.0) / (a + b))
    sig = sig_bin if ERROR_MODEL == "indep" else np.sqrt(sig_bin ** 2 + CH_FLOOR ** 2)
    return SimpleNamespace(val=val, sig=sig, rng=None)


def dial_quantity(df, col):
    """Uncalibrated pulser dial setting (treated as exact nominal step)."""
    val = df[col].to_numpy(float)
    sig = np.zeros_like(val)
    return SimpleNamespace(val=val, sig=sig, rng=None)


def build_quantities(sub, spec, apply_exclusions):
    q = {}
    for key, cols in COLS[spec["kind"]].items():
        if key == "ch":
            q[key] = ch_quantity(sub, *cols)
        elif key == "dial":
            q[key] = dial_quantity(sub, *cols)
        else:
            q[key] = scope_quantity(sub, *cols, key)

    if apply_exclusions:
        for i, row in enumerate(sub["_row"]):
            ex = EXCLUDE.get((spec["file"], int(row)))
            if ex and ex[0] in q:
                q[ex[0]].val[i] = np.nan
    return q


def groups(spec):
    df = pd.read_csv(DATA_DIR / spec["file"])
    df["_row"] = np.arange(len(df))
    df["gain"] = df["gain"].ffill() if "gain" in df else "-"
    for g, sub in df.groupby("gain", sort=False):
        yield g, sub.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Linear Fits ("range" GLS model and "indep" WLS model)
# ---------------------------------------------------------------------------
def range_fit(x, sx, rx, y, sy, ry):
    """GLS linear fit with one shared gain-error nuisance parameter per V/div range."""
    kx = sorted(set(rx)) if rx is not None else []
    ky = sorted(set(ry)) if ry is not None else []
    ix = np.array([kx.index(r) for r in rx]) if kx else None
    iy = np.array([ky.index(r) for r in ry]) if ky else None

    names = ["m", "q"] + [f"a{i}" for i in range(len(kx))] + [f"b{i}" for i in range(len(ky))]
    n_nuis = len(kx) + len(ky)

    m_fix, q_fix = np.polyfit(x, y, 1)
    for _ in range(12):
        var = sy ** 2 + m_fix ** 2 * sx ** 2
        if np.any(var <= 0):
            var = np.maximum(var, 1e-12)

        def cost(*p):
            m, q = p[0], p[1]
            a = np.asarray(p[2 : 2 + len(kx)])
            b = np.asarray(p[2 + len(kx) :])
            tx = m * x * a[ix] if kx else 0.0
            ty = y * b[iy] if ky else 0.0
            res = y - m * x - q + tx - ty
            prior = sum((v / (scale_bound(r) / np.sqrt(3.0))) ** 2 for r, v in zip(kx + ky, p[2:]))
            return float(np.sum(res ** 2 / var) + prior)

        cost.errordef = Minuit.LEAST_SQUARES
        minuit = Minuit(cost, float(m_fix), float(q_fix), *([0.0] * n_nuis), name=names)
        for nm in names[2:]:
            minuit.limits[nm] = (-0.5, 0.5)
        minuit.migrad()
        minuit.hesse()
        done = abs(minuit.values["m"] - m_fix) < 1e-8 * max(abs(m_fix), 1e-12)
        m_fix, q_fix = float(minuit.values["m"]), float(minuit.values["q"])
        if done:
            break

    ndof = len(x) - 2
    nuis = {r: float(minuit.values[f"a{i}"]) for i, r in enumerate(kx)}
    nuis.update({r: float(minuit.values[f"b{i}"]) for i, r in enumerate(ky)})
    return dict(
        m=float(minuit.values["m"]),
        em=float(minuit.errors["m"]),
        q=float(minuit.values["q"]),
        eq=float(minuit.errors["q"]),
        chi2=float(minuit.fval),
        ndof=ndof,
        p=float(chi2_dist.sf(minuit.fval, ndof)),
        valid=bool(minuit.valid),
        nuis=nuis,
    )

def indep_fit(x, sx, y, sy):
    """Iterative WLS linear fit treating all uncertainties as independent per point."""
    X = np.vstack([x, np.ones_like(x)]).T

    def wls(sig):
        sig_safe = np.maximum(sig, 1e-12)
        w = 1.0 / sig_safe ** 2
        cov = np.linalg.inv(X.T @ (X * w[:, None]))
        p = cov @ (X.T @ (w * y))
        return p, cov, float(np.sum(w * (y - X @ p) ** 2))

    p1, _, _ = wls(sy)
    p, cov, chi = wls(np.sqrt(sy ** 2 + (p1[0] * sx) ** 2))
    ndof = len(x) - 2
    return dict(
        m=float(p[0]),
        em=float(np.sqrt(cov[0, 0])),
        q=float(p[1]),
        eq=float(np.sqrt(cov[1, 1])),
        chi2=chi,
        ndof=ndof,
        p=float(chi2_dist.sf(chi, ndof)),
        valid=True,
        nuis={},
    )


# ---------------------------------------------------------------------------
# INL & Monte Carlo Null Distribution
# ---------------------------------------------------------------------------
def inl_stat(x, y):
    """Max and RMS residual from an unweighted straight line, normalized to full scale."""
    n = x.shape[-1]
    xm, ym = x.mean(-1, keepdims=True), y.mean(-1, keepdims=True)
    slope = ((x - xm) * (y - ym)).sum(-1, keepdims=True) / ((x - xm) ** 2).sum(-1, keepdims=True)
    res = (y - ym) - slope * (x - xm)
    fs = y.max(-1) - y.min(-1)
    return (np.abs(res).max(-1) / fs, np.sqrt((res ** 2).sum(-1) / (n - 2)) / fs)


def null_inl(x, sx, rx, sy, ry, m, q, rng, n_toys):
    """Null INL distribution for an ideal linear device read with scope range tolerances."""
    n = len(x)
    xt = np.tile(x, (n_toys, 1))
    yt = m * xt + q

    def draw(keys):
        out = {
            r: rng.uniform(-scale_bound(r), scale_bound(r), n_toys)
            for r in set(keys)
        }
        return np.stack([out[r] for r in keys], axis=1)

    xo = xt * (1.0 + draw(rx)) if rx is not None else xt.copy()
    xo = xo + rng.normal(0.0, 1.0, (n_toys, n)) * sx

    yo = yt * (1.0 + draw(ry)) if ry is not None else yt.copy()
    yo = yo + rng.normal(0.0, 1.0, (n_toys, n)) * sy
    return inl_stat(xo, yo)[0]


def null_inl_indep(x, sx, sy, m, q, rng, n_toys):
    """Null INL distribution under independent per-point errors."""
    xt = np.tile(x, (n_toys, 1))
    xo = xt + rng.normal(size=xt.shape) * sx
    yo = m * xt + q + rng.normal(size=xt.shape) * sy
    return inl_stat(xo, yo)[0]


# ---------------------------------------------------------------------------
# EIV Polynomial Comparison (deg = 1, 2, 3) for non-linearity diagnosis
# ---------------------------------------------------------------------------
def fit_eiv_poly(deg, x_data, y_data, sx_data, sy_data):
    """Fit polynomial of degree `deg` with exact Errors-in-Variables (or WLS if sx==0)."""
    idx = np.argsort(x_data)
    x_s, y_s, sx_s, sy_s = x_data[idx], y_data[idx], sx_data[idx], sy_data[idx]
    n_pts = len(x_s)
    ndof_eiv = n_pts - (deg + 1)
    if ndof_eiv < 1:
        return None

    x_mid = 0.5 * (np.max(x_s) + np.min(x_s))
    x_scale = max(0.5 * (np.max(x_s) - np.min(x_s)), 1e-12)
    u_meas = (x_s - x_mid) / x_scale
    su_data = sx_s / x_scale
    has_x_err = np.any(su_data > 0)

    slope_u = (y_s[-1] - y_s[0]) / max(u_meas[-1] - u_meas[0], 1e-6)
    yerr_init = np.maximum(np.sqrt(sy_s ** 2 + (slope_u * su_data) ** 2), 1e-12)
    c0_u = polyfit(u_meas, y_s, deg, w=1.0 / yerr_init)

    if has_x_err:
        p0 = np.concatenate([c0_u, u_meas])

        def residuals_eiv(params):
            c_u = params[: deg + 1]
            u_true = params[deg + 1 :]
            ry = (y_s - polyval(u_true, c_u)) / np.maximum(sy_s, 1e-12)
            ru = (u_meas - u_true) / np.where(su_data > 0, su_data, 1.0)
            return np.concatenate([ry, ru[su_data > 0]])
    else:
        p0 = c0_u

        def residuals_eiv(params):
            return (y_s - polyval(u_meas, params)) / np.maximum(sy_s, 1e-12)

    sol = least_squares(residuals_eiv, p0, method="lm", ftol=1e-13, xtol=1e-13, gtol=1e-13)
    chi2_val = float(np.sum(sol.fun ** 2))
    J_res = sol.jac
    cov_all = np.linalg.inv(J_res.T @ J_res)
    cov_u = cov_all[: deg + 1, : deg + 1]

    c_u_fit = sol.x[: deg + 1]
    u_to_x = Polynomial([-x_mid / x_scale, 1.0 / x_scale])
    coeffs_x = Polynomial(c_u_fit)(u_to_x).coef

    J_tr = np.zeros((deg + 1, deg + 1))
    for k in range(deg + 1):
        ek = np.zeros(deg + 1)
        ek[k] = 1.0
        col = Polynomial(ek)(u_to_x).coef
        J_tr[: len(col), k] = col

    cov_x = J_tr @ cov_u @ J_tr.T
    errs_x = np.sqrt(np.diag(cov_x))
    return dict(
        deg=deg,
        coeffs=coeffs_x,
        errors=errs_x,
        chi2=chi2_val,
        ndof=ndof_eiv,
        p_value=float(chi2_dist.sf(chi2_val, ndof_eiv)),
        valid=bool(sol.success),
    )


def run_poly_check(r, xk, yk, title, tag):
    """Run deg 1, 2, 3 EIV polynomial comparison and plot residuals."""
    x, sx, rx = r["x"], r["sx"], r["rx"]
    y, sy, ry = r["y"], r["sy"], r["ry"]

    sx_tot = sx.copy()
    if rx is not None:
        sb_x = np.array([scale_bound(k) / np.sqrt(3.0) for k in rx])
        sx_tot = np.hypot(sx_tot, sb_x * np.abs(x))

    sy_tot = sy.copy()
    if ry is not None:
        sb_y = np.array([scale_bound(k) / np.sqrt(3.0) for k in ry])
        sy_tot = np.hypot(sy_tot, sb_y * np.abs(y))

    fits = {}
    for deg in (1, 2, 3):
        res = fit_eiv_poly(deg, x, y, sx_tot, sy_tot)
        if res is not None:
            fits[deg] = res

    print(f"\n  [EIV Polynomial Check] {title}")
    poly_rows = []
    for deg, f in sorted(fits.items()):
        c_str = ", ".join(f"c{k}={f['coeffs'][k]:.4g}+/-{f['errors'][k]:.2g}" for k in range(deg + 1))
        print(
            f"    deg {deg}: chi2/ndof = {f['chi2']:.2f}/{f['ndof']} "
            f"(p={f['p_value']:.4f}) | {c_str}"
        )
        dchi2 = np.nan
        p_step = np.nan
        if (deg - 1) in fits:
            dchi2 = max(fits[deg - 1]["chi2"] - f["chi2"], 0.0)
            p_step = float(chi2_dist.sf(dchi2, 1))
            print(f"      -> step deg {deg - 1} -> {deg}: Delta_chi2 = {dchi2:.2f} (p = {p_step:.4f})")

        poly_rows.append(
            dict(
                test_name=title,
                deg=deg,
                chi2=f["chi2"],
                ndof=f["ndof"],
                chi2_ndof=f["chi2"] / f["ndof"],
                p_value=f["p_value"],
                delta_chi2_prev=dchi2,
                p_step_prev=p_step,
                c0=f["coeffs"][0],
                err_c0=f["errors"][0],
                c1=f["coeffs"][1],
                err_c1=f["errors"][1],
                c2=f["coeffs"][2] if deg >= 2 else np.nan,
                err_c2=f["errors"][2] if deg >= 2 else np.nan,
                c3=f["coeffs"][3] if deg >= 3 else np.nan,
                err_c3=f["errors"][3] if deg >= 3 else np.nan,
            )
        )

    # Save diagnostic figure comparing deg 1, 2, 3 residuals
    xlab, _ = LABELS[xk]
    ylab, yunit = LABELS[yk]
    xg = np.linspace(x.min(), x.max(), 300)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.2, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[2.1, 1.3])
    )
    ax1.errorbar(x, y, xerr=sx_tot, yerr=sy_tot, fmt="o", color="black", ms=5, lw=1, label="Data (tot err)")
    colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}
    styles = {1: "--", 2: "-", 3: "-."}
    for deg, f in sorted(fits.items()):
        ax1.plot(
            xg,
            polyval(xg, f["coeffs"]),
            ls=styles[deg],
            color=colors[deg],
            lw=1.7,
            label=f"Deg {deg} (chi2/ndof={f['chi2']:.1f}/{f['ndof']})",
        )
        res_y = y - polyval(x, f["coeffs"])
        ax2.plot(x, res_y, marker="o", ms=4, ls=styles[deg], color=colors[deg], lw=1.2, label=f"Deg {deg}")

    ax1.set_ylabel(ylab)
    ax1.set_title(f"{title} — EIV Polynomial Comparison", fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="best", fontsize=8.5)

    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xlabel(xlab)
    ax2.set_ylabel(f"Residual [{yunit}]")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(SAVE_DIR / f"poly_eiv_{tag}.png", dpi=180)
    plt.close(fig)

    return poly_rows


# ---------------------------------------------------------------------------
# Single-test runner & plotting
# ---------------------------------------------------------------------------
def run_test(qx, qy, xk, yk, rng, n_toys):
    ok = np.isfinite(qx.val) & np.isfinite(qy.val)
    if ok.sum() < 3:
        return None
    x, sx = qx.val[ok], qx.sig[ok]
    rx = qx.rng[ok] if qx.rng is not None else None
    y, sy = qy.val[ok], qy.sig[ok]
    ry = qy.rng[ok] if qy.rng is not None else None

    if ERROR_MODEL == "indep":
        if rx is not None:
            sb_x = np.array([scale_bound(k) / np.sqrt(3.0) for k in rx])
            sx = np.hypot(sx, sb_x * np.abs(x))
        if ry is not None:
            sb_y = np.array([scale_bound(k) / np.sqrt(3.0) for k in ry])
            sy = np.hypot(sy, sb_y * np.abs(y))
        fit = indep_fit(x, sx, y, sy)
        inl, rms = inl_stat(x, y)
        null = null_inl_indep(x, sx, sy, fit["m"], fit["q"], rng, n_toys)
    else:
        fit = range_fit(x, sx, rx, y, sy, ry)
        inl, rms = inl_stat(x, y)
        null = null_inl(x, sx, rx, sy, ry, fit["m"], fit["q"], rng, n_toys)

    m_ols, q_ols = np.polyfit(x, y, 1)
    return dict(
        x=x,
        sx=sx,
        rx=rx,
        y=y,
        sy=sy,
        ry=ry,
        n=int(ok.sum()),
        fit=fit,
        m_ols=float(m_ols),
        q_ols=float(q_ols),
        inl=100 * inl,
        rms=100 * rms,
        null95=100 * float(np.quantile(null, 0.95)),
        p_inl=float(np.mean(null >= inl)),
    )


def plot_test(r, xk, yk, title, tag):
    x, sx, rx, y, sy, ry, f = r["x"], r["sx"], r["rx"], r["y"], r["sy"], r["ry"], r["fit"]
    xlab, _ = LABELS[xk]
    ylab, yunit = LABELS[yk]
    fs = y.max() - y.min()
    nuis = f["nuis"]

    xa = x * (1.0 - np.array([nuis[k] for k in rx])) if (nuis and rx is not None) else x
    ya = y * (1.0 - np.array([nuis[k] for k in ry])) if (nuis and ry is not None) else y
    xg = np.linspace(x.min(), x.max(), 200)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.2, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[2.1, 1.2])
    )
    if nuis:
        ax1.plot(x, y, "o", mfc="none", mec="gray", ms=7, label="Raw data")
    ax1.errorbar(xa, ya, xerr=sx, yerr=sy, fmt="o", color="tab:blue", ms=5, lw=1,
                 label="Range-adjusted" if nuis else "Data")
    ax1.plot(xg, f["m"] * xg + f["q"], "r-", lw=1.6,
             label=f"Fit: m = {f['m']:.4g} +/- {f['em']:.2g} {yunit}/{LABELS[xk][1]}")
    ax1.set_ylabel(ylab)
    ax1.set_title(title, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="best", fontsize=8.5)

    res_raw = 100 * (y - (r["m_ols"] * x + r["q_ols"])) / fs
    res_adj = 100 * (ya - (f["m"] * xa + f["q"])) / fs
    if nuis:
        ax2.plot(x, res_raw, "o--", mfc="none", color="gray", lw=0.8, ms=6,
                 label=f"Raw OLS (INL = {r['inl']:.2f}%)")
    ax2.errorbar(xa, res_adj, yerr=100 * np.hypot(sy, f["m"] * sx) / fs, fmt="o",
                 color="tab:blue", ms=5, lw=1,
                 label=f"Model residuals (chi2/ndof = {f['chi2']:.1f}/{f['ndof']})")
    ax2.axhline(0, color="k", lw=0.8)
    for sgn, lbl in [(1, f"95% null INL ({r['null95']:.2f}%)"), (-1, None)]:
        ax2.axhline(sgn * r["null95"], color="tab:orange", ls=":", lw=1.2, label=lbl)
    ax2.set_xlabel(xlab)
    ax2.set_ylabel("Residual [% FS]")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(SAVE_DIR / f"linearity_{tag}.png", dpi=180)
    plt.close(fig)


def plot_overview(df):
    fig, ax = plt.subplots(figsize=(9.5, max(4.5, 0.36 * len(df))))
    labels = [f"{r.device} [{r.gain}] {r.test}" + (" (clean)" if r.excl == "yes" else "")
              for r in df.itertuples()]
    y = np.arange(len(df))
    colors = [
        "tab:red" if v == "excess INL" else ("tab:orange" if v == "scatter > model" else "tab:green")
        for v in df["verdict"]
    ]
    ax.barh(y, df["INL_pct"], color=colors, alpha=0.85, height=0.62, label="Observed INL")
    ax.plot(df["null95_pct"], y, "k|", ms=13, mew=2, label="95% null limit (with V/div tol.)")
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Integral Non-Linearity [% full scale]")
    ax.set_title("Linearity Summary Across Devices", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(SAVE_DIR / "linearity_overview.png", dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main():
    global ERROR_MODEL

    parser = argparse.ArgumentParser(description="Linearity analysis with scope-range error model.")
    parser.add_argument("--model", choices=["range", "indep"], default=ERROR_MODEL)
    parser.add_argument("--toys", type=int, default=N_TOYS)
    parser.add_argument("--include-dial", action="store_true",
                        help="Also run diagnostic fits against pulser dial (pulse_height).")
    parser.add_argument("--poly", action="store_true",
                        help="Force EIV polynomial check (deg 1..3) on all tests, not only excess INL.")
    args = parser.parse_args()
    ERROR_MODEL = args.model

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    run_data_diagnostics()

    rng = np.random.default_rng(SEED)
    rows, scales, poly_all = [], [], []

    for spec in DATASETS:
        path = DATA_DIR / spec["file"]
        if not path.exists():
            continue

        has_bad = any(f == spec["file"] for (f, _) in EXCLUDE)
        test_list = list(BASE_TESTS[spec["kind"]])
        if args.include_dial and spec["kind"] in DIAL_TESTS:
            test_list.extend(DIAL_TESTS[spec["kind"]])

        for apply_ex in ([True, False] if has_bad else [False]):
            for gain, sub in groups(spec):
                q = build_quantities(sub, spec, apply_ex)
                for xk, yk in test_list:
                    r = run_test(q[xk], q[yk], xk, yk, rng, args.toys)
                    if r is None:
                        continue
                    f = r["fit"]
                    verdict = (
                        "excess INL" if r["inl"] > r["null95"]
                        else "scatter > model" if f["p"] < P_CHI2_FLAG
                        else "within model"
                    )
                    # Recommended slope: fall back to m_OLS when unmodeled reading scatter
                    # pulls the range scale nuisance parameters.
                    m_rec = r["m_ols"] if verdict == "scatter > model" else f["m"]

                    ex_tag = "_clean" if apply_ex else ("_raw" if has_bad else "")
                    tag = re.sub(r"[^A-Za-z0-9]+", "_", f"{spec['device']}_{gain}_{yk}_vs_{xk}{ex_tag}").strip("_")
                    title = f"{spec['device']} (gain {gain}) — {yk} vs {xk}" + (" [anomaly excluded]" if apply_ex else "")
                    plot_test(r, xk, yk, title, tag)

                    if verdict == "excess INL" or args.poly:
                        poly_all.extend(run_poly_check(r, xk, yk, title, tag))

                    max_sc = 100 * max(abs(v) for v in f["nuis"].values()) if f["nuis"] else np.nan
                    rows.append(dict(
                        device=spec["device"],
                        gain=gain,
                        test=f"{yk} vs {xk}",
                        excl="yes" if apply_ex else ("no" if has_bad else "-"),
                        n=r["n"],
                        m=f["m"],
                        err_m=f["em"],
                        q=f["q"],
                        err_q=f["eq"],
                        m_OLS=r["m_ols"],
                        m_rec=m_rec,
                        max_scale_pct=max_sc,
                        chi2=f["chi2"],
                        ndof=f["ndof"],
                        chi2_ndof=f["chi2"] / f["ndof"],
                        p_chi2=f["p"],
                        INL_pct=r["inl"],
                        RMS_pct=r["rms"],
                        null95_pct=r["null95"],
                        p_INL=r["p_inl"],
                        verdict=verdict,
                    ))
                    for rng_key, val in f["nuis"].items():
                        scales.append(dict(
                            device=spec["device"],
                            gain=gain,
                            test=f"{yk} vs {xk}",
                            excl="yes" if apply_ex else ("no" if has_bad else "-"),
                            range=rng_key,
                            bound_pct=100 * scale_bound(rng_key),
                            delta_pct=100 * val,
                        ))

    df = pd.DataFrame(rows)
    df.to_csv(SAVE_DIR / "linearity_summary.csv", index=False)
    if scales:
        pd.DataFrame(scales).to_csv(SAVE_DIR / "linearity_range_scales.csv", index=False)
    if poly_all:
        pd.DataFrame(poly_all).to_csv(SAVE_DIR / "linearity_poly_eiv.csv", index=False)

    plot_overview(df[df["excl"] != "no"])

    pd.set_option("display.width", 240, "display.max_columns", 30)
    print(f"\nError model: {ERROR_MODEL} | LEVELS_PER_DIV: {LEVELS_PER_DIV} | Toys: {args.toys}")
    print(df.round(4).to_string(index=False))

    print("\nFlagged single-point anomalies:")
    for (fn, row), (col, reason) in EXCLUDE.items():
        print(f"  - {fn} row {row} ({col}): {reason}")


if __name__ == "__main__":
    main()
