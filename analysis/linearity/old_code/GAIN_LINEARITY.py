"""
Unified coarse-gain and fine-gain linearity analysis for nuclear spectroscopy
amplifiers (CAEN and TISCA) using pulser + MCA data.

Conventions aligned with `linearity_analysis.py`:
  - MCA centroid uncertainty: `sigma_ch = sqrt(sigma_bin^2 + 1/12)`.
  - Coarse gain (`gain`) treated as exact (discrete rotary switch).
  - Fine gain potentiometer uncertainty (`SIGMA_FG`, default 0.01 dial units)
    propagated via two-step iterative WLS (`sigma_eff = sqrt(sigma_ch^2 + (m * sigma_fg)^2)`).
  - Reports both chi2/ndof (scatter vs model) and INL / RMS residuals (% full scale).
  - Checks multiplicative gain scaling (`m_FG / G` and fractional gain step per FG unit).

Expected input files in `data/Linearity/`:
  - `CAEN_PULSER_GAIN_LINEARITY.csv` & `CAEN_PULSER_FINE_GAIN_LINEARITY.csv`
  - `TISCA_PULSER_GAIN_LINEARITY.csv` & `TISCA_PULSER_FINE_GAIN_LINEARITY.csv`
  (Missing files are skipped cleanly so CAEN can run before TISCA data is added.)

Outputs in `results/Linearity/`:
  - `gain_coarse_summary.csv`, `gain_fine_summary.csv`
  - `<device>_coarse_gain_points.csv`, `<device>_fine_gain_points.csv`
  - `<device>_coarse_gain_linearity.png`
  - `<device>_fine_gain_G<gain>.png`
  - `<device>_fine_gain_slope_scaling.png`

Usage:
  python analysis/linearity/gain_linearity.py
  python analysis/linearity/gain_linearity.py --device CAEN
  python analysis/linearity/gain_linearity.py --device TISCA --sigma-fg 0.01
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from iminuit import Minuit
from iminuit.cost import LeastSquares
from scipy.stats import chi2 as chi2_dist


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "Linearity"
SAVE_DIR = PROJECT_ROOT / "results" / "Linearity"

CH_FLOOR = 1.0 / np.sqrt(12.0)   # irreducible 1-channel MCA quantization floor [ch]
SIGMA_COARSE_GAIN = 0.0          # discrete rotary selector switch
SIGMA_FG_DEFAULT = 0.01          # fine-gain potentiometer setting uncertainty [dial units]
NONLINEAR_PVAL_THRESHOLD = 0.01  # p-value threshold to trigger deg 2 & 3 polynomial check

DEVICES = [
    dict(
        name="CAEN",
        coarse_file="CAEN_PULSER_GAIN_LINEARITY.csv",
        fine_file="CAEN_PULSER_FINE_GAIN_LINEARITY.csv",
    ),
    dict(
        name="TISCA",
        coarse_file="TISCA_PULSER_GAIN_LINEARITY.csv",
        fine_file="TISCA_PULSER_FINE_GAIN_LINEARITY.csv",
    ),
]


# ---------------------------------------------------------------------------
# Channel Extraction & Diagnostics
# ---------------------------------------------------------------------------
def compute_mca_channel_and_sigma(df: pd.DataFrame, source_label: str) -> pd.DataFrame:
    """Compute MCA centroid and uncertainty `sqrt(sigma_bin^2 + 1/12)`."""
    out = df.copy()
    n1 = out["ch1_counts"].to_numpy(dtype=float)
    has_ch2 = (
        out["ch2"].notna()
        & out["ch2_counts"].notna()
        & (out["ch2_counts"].fillna(0.0) > 0.0)
    )
    n2 = np.where(has_ch2, out["ch2_counts"].fillna(0.0).to_numpy(dtype=float), 0.0)
    n_tot = n1 + n2

    if np.any(n_tot <= 0.0):
        raise ValueError(f"[{source_label}] Found rows with non-positive total counts.")

    ch1 = out["ch1"].to_numpy(dtype=float)
    ch2 = out["ch2"].fillna(pd.Series(ch1 + 1.0, index=out.index)).to_numpy(dtype=float)

    # Check channel adjacency when ch2 is populated
    bad_adj = out[has_ch2 & (np.abs(ch2 - ch1) != 1.0)]
    for idx, r in bad_adj.iterrows():
        print(
            f"[WARNING] {source_label} row {idx}: ch1={r['ch1']}, ch2={r['ch2']} "
            f"(expected ch2 = ch1 + 1)"
        )

    p_hat = n2 / n_tot
    ch_mean = np.where(has_ch2, ch1 + p_hat * (ch2 - ch1), ch1)
    sigma_bin = np.sqrt(np.maximum(p_hat * (1.0 - p_hat), 0.0) / n_tot)
    sigma_ch = np.sqrt(sigma_bin ** 2 + CH_FLOOR ** 2)

    out["n_tot"] = n_tot
    out["p_hat"] = p_hat
    out["ch_mean"] = ch_mean
    out["sigma_bin"] = sigma_bin
    out["sigma_ch"] = sigma_ch
    return out


def inl_metrics(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return (INL_pct, RMS_pct) relative to unweighted linear fit and full scale."""
    m_ols, q_ols = np.polyfit(x, y, 1)
    res = y - (m_ols * x + q_ols)
    fs = float(np.max(y) - np.min(y))
    inl_pct = 100.0 * float(np.max(np.abs(res))) / fs
    rms_pct = 100.0 * float(np.sqrt(np.sum(res ** 2) / (len(x) - 2))) / fs
    return inl_pct, rms_pct


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------
def fit_linear_eiv(
    x: np.ndarray,
    y: np.ndarray,
    sy: np.ndarray,
    sx: np.ndarray | float = 0.0,
) -> dict:
    """Fit `y = m * x + q` via two-step iterative LeastSquares + Minuit."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sy = np.asarray(sy, dtype=float)
    sx_arr = (
        np.full_like(x, float(sx), dtype=float)
        if np.ndim(sx) == 0
        else np.asarray(sx, dtype=float)
    )

    if len(x) < 3:
        raise ValueError(f"Need at least 3 points for linear fit (ndof >= 1), got {len(x)}.")

    def linear_model(x_val, m, q):
        return m * x_val + q

    m_init, q_init = np.polyfit(x, y, 1)

    # Step 1: initial fit with y uncertainties only
    lsq_init = LeastSquares(x, y, sy, linear_model)
    mi_init = Minuit(lsq_init, m=float(m_init), q=float(q_init))
    mi_init.migrad()

    # Step 2: propagate x uncertainties into effective y uncertainties
    sigma_eff = np.sqrt(sy ** 2 + (float(mi_init.values["m"]) * sx_arr) ** 2)
    lsq = LeastSquares(x, y, sigma_eff, linear_model)
    mi = Minuit(lsq, m=float(mi_init.values["m"]), q=float(mi_init.values["q"]))
    mi.migrad()
    mi.hesse()

    chi2_val = float(mi.fval)
    ndof = len(x) - 2
    p_val = float(chi2_dist.sf(chi2_val, ndof))
    y_pred = linear_model(x, float(mi.values["m"]), float(mi.values["q"]))
    pull = (y - y_pred) / sigma_eff
    inl_pct, rms_pct = inl_metrics(x, y)

    return dict(
        m=float(mi.values["m"]),
        m_err=float(mi.errors["m"]),
        q=float(mi.values["q"]),
        q_err=float(mi.errors["q"]),
        sigma_eff=sigma_eff,
        chi2=chi2_val,
        ndof=ndof,
        chi2_red=chi2_val / ndof,
        p_value=p_val,
        inl_pct=inl_pct,
        rms_pct=rms_pct,
        valid=bool(mi.valid),
        pull=pull,
    )


def fit_polynomial_deg(x: np.ndarray, y: np.ndarray, sy: np.ndarray, deg: int) -> dict:
    """Fit polynomial of degree `deg` with errorless `x` and uncertainties `sy`."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sy = np.asarray(sy, dtype=float)

    ndof = len(x) - (deg + 1)
    if ndof < 1:
        raise ValueError(f"Degree {deg} leaves ndof={ndof} < 1 for {len(x)} points.")

    x_scale = max(float(np.max(np.abs(x))), 1.0)
    u = x / x_scale
    c0 = np.polyfit(u, y, deg, w=1.0 / sy)

    def poly_u(u_val, *coeffs):
        out = np.zeros_like(u_val, dtype=float)
        for c in coeffs:
            out = out * u_val + c
        return out

    lsq = LeastSquares(u, y, sy, poly_u)
    m_poly = Minuit(lsq, *c0)
    m_poly.migrad()
    m_poly.hesse()

    coeffs_u = np.array([m_poly.values[f"x{i}"] for i in range(deg + 1)], dtype=float)
    errs_u = np.array([m_poly.errors[f"x{i}"] for i in range(deg + 1)], dtype=float)

    powers = np.arange(deg, -1, -1, dtype=float)
    scale_factors = x_scale ** (-powers)
    coeffs_x = coeffs_u * scale_factors
    errs_x = errs_u * scale_factors

    chi2_val = float(m_poly.fval)
    return dict(
        deg=deg,
        coeffs_desc=coeffs_x,
        errors_desc=errs_x,
        chi2=chi2_val,
        ndof=ndof,
        chi2_red=chi2_val / ndof,
        p_value=float(chi2_dist.sf(chi2_val, ndof)),
        valid=bool(m_poly.valid),
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_coarse_gain(
    device: str, df_g: pd.DataFrame, fit_res: dict, poly_fits: dict, out_path: Path
) -> None:
    x = df_g["gain"].to_numpy(dtype=float)
    y = df_g["ch_mean"].to_numpy(dtype=float)
    sy = df_g["sigma_ch"].to_numpy(dtype=float)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.5, 6.5), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.08},
    )

    ax1.errorbar(
        x, y, yerr=sy,
        fmt="o", color="#1f77b4", ecolor="#1f77b4",
        elinewidth=1.2, capsize=3, markersize=5, label="Data (fine_gain = 0)",
    )
    x_grid = np.linspace(0.0, float(np.max(x)) * 1.05, 300)
    ax1.plot(
        x_grid, fit_res["m"] * x_grid + fit_res["q"],
        "-", color="#d62728", linewidth=1.6, label="Linear fit: $c = m G + q$",
    )
    for deg, pf in sorted(poly_fits.items()):
        if deg > 1:
            ax1.plot(
                x_grid, np.polyval(pf["coeffs_desc"], x_grid),
                "--", linewidth=1.3, label=f"Poly deg {deg}",
            )

    info_text = (
        f"$m = ({fit_res['m']:.6f} \\pm {fit_res['m_err']:.6f})\\ \\mathrm{{ch/gain}}$\n"
        f"$q = ({fit_res['q']:.3f} \\pm {fit_res['q_err']:.3f})\\ \\mathrm{{ch}}$\n"
        f"$\\chi^2 / \\mathrm{{ndof}} = {fit_res['chi2']:.2f} / {fit_res['ndof']}$ "
        f"($p = {fit_res['p_value']:.3f}$)\n"
        f"$\\mathrm{{INL}} = {fit_res['inl_pct']:.3f}\\%\\ \\mathrm{{FS}}$"
    )
    ax1.text(
        0.04, 0.94, info_text, transform=ax1.transAxes,
        fontsize=9.5, verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax1.set_ylabel("MCA Channel", fontsize=11)
    ax1.set_title(f"{device} Amplifier Coarse Gain Linearity", fontsize=13, pad=10)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, fontsize=9)

    ax2.axhline(0.0, color="#d62728", linestyle="-", linewidth=1.2)
    ax2.axhspan(-1.0, 1.0, color="#2ca02c", alpha=0.12, label="$\\pm 1\\sigma$")
    ax2.axhspan(-2.0, 2.0, color="#2ca02c", alpha=0.06, label="$\\pm 2\\sigma$")
    ax2.errorbar(
        x, fit_res["pull"], yerr=np.ones_like(x),
        fmt="o", color="#1f77b4", ecolor="#1f77b4",
        elinewidth=1.2, capsize=3, markersize=5,
    )
    ax2.set_xlabel("Coarse Gain", fontsize=11)
    ax2.set_ylabel("Pull\n$(c - c_{\\mathrm{fit}})/\\sigma_c$", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", ncol=2, frameon=True, fontsize=8.5)

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_fine_gain_individual(
    device: str, df_fg: pd.DataFrame, fg_summary_df: pd.DataFrame, out_dir: Path
) -> list[Path]:
    """Save an individual fit + pull plot for each fixed coarse gain."""
    dev_tag = device.lower()
    summary_by_gain = {int(r["gain"]): r for _, r in fg_summary_df.iterrows()}
    saved_paths = []

    for g_val in sorted(df_fg["gain"].unique()):
        sub = df_fg[df_fg["gain"] == g_val].sort_values("fine_gain")
        fx = sub["fine_gain"].to_numpy(dtype=float)
        fy = sub["ch_mean"].to_numpy(dtype=float)
        fsy = sub["sigma_ch"].to_numpy(dtype=float)
        fsx = sub["sigma_fg"].to_numpy(dtype=float)
        feff = sub["sigma_eff"].to_numpy(dtype=float)
        row = summary_by_gain[int(g_val)]

        y_fit = row["m"] * fx + row["q"]
        pull = (fy - y_fit) / feff

        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(7.2, 5.5), sharex=True,
            gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.08},
        )

        ax1.errorbar(
            fx, fy, xerr=fsx, yerr=fsy,
            fmt="o", color="#1f77b4", ecolor="#1f77b4",
            elinewidth=1.2, capsize=3, markersize=5, label="Data",
        )
        fg_grid = np.linspace(float(fx.min()) - 0.35, float(fx.max()) + 0.35, 200)
        ax1.plot(
            fg_grid, row["m"] * fg_grid + row["q"],
            "-", color="#d62728", linewidth=1.6,
            label="Linear fit: $c = m\\,\\mathrm{FG} + q$",
        )

        info_text = (
            f"$m = ({row['m']:.4f} \\pm {row['m_err']:.4f})\\ \\mathrm{{ch/step}}$\n"
            f"$q = ({row['q']:.2f} \\pm {row['q_err']:.2f})\\ \\mathrm{{ch}}$\n"
            f"$\\sigma_{{\\mathrm{{FG}}}} = {row['sigma_fg']:.2f}$, "
            f"$\\sigma_{{\\mathrm{{eff}}}} \\approx {row['sigma_eff_mean']:.3f}\\ \\mathrm{{ch}}$\n"
            f"$\\chi^2 / \\mathrm{{ndof}} = {row['chi2']:.2f} / {int(row['ndof'])}$ "
            f"($p = {row['p_value']:.2f}$), $\\mathrm{{INL}} = {row['INL_pct']:.2f}\\%$"
        )
        ax1.text(
            0.04, 0.94, info_text, transform=ax1.transAxes,
            fontsize=8.8, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )
        ax1.set_ylabel("MCA Channel", fontsize=10.5)
        ax1.set_title(f"{device} Fine Gain Linearity — Gain = {int(g_val)}", fontsize=12, pad=8)
        ax1.grid(True, linestyle="--", alpha=0.45)
        ax1.legend(loc="lower right", frameon=True, fontsize=8.5)

        ax2.axhline(0.0, color="#d62728", linestyle="-", linewidth=1.1)
        ax2.axhspan(-1.0, 1.0, color="#2ca02c", alpha=0.12, label="$\\pm 1\\sigma_{\\mathrm{eff}}$")
        ax2.axhspan(-2.0, 2.0, color="#2ca02c", alpha=0.06, label="$\\pm 2\\sigma_{\\mathrm{eff}}$")
        ax2.errorbar(
            fx, pull, yerr=np.ones_like(fx),
            fmt="o", color="#1f77b4", ecolor="#1f77b4",
            elinewidth=1.2, capsize=3, markersize=4.5,
        )
        ax2.set_xlabel("Fine Gain", fontsize=10.5)
        ax2.set_ylabel("Pull\n$(c - c_{\\mathrm{fit}})/\\sigma_{\\mathrm{eff}}$", fontsize=9.5)
        ax2.set_xticks(fx.astype(int))
        ax2.grid(True, linestyle="--", alpha=0.45)
        ax2.legend(loc="upper right", ncol=2, frameon=True, fontsize=8)

        out_path = out_dir / f"{dev_tag}_fine_gain_G{int(g_val)}.png"
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)

    return saved_paths


def plot_fine_gain_slope_scaling(
    device: str, fg_summary_df: pd.DataFrame, m_coarse: float | None, out_path: Path
) -> None:
    """Verify that fine-gain slope m_FG scales linearly with coarse gain G."""
    if len(fg_summary_df) < 2:
        return

    g = fg_summary_df["gain"].to_numpy(dtype=float)
    m = fg_summary_df["m"].to_numpy(dtype=float)
    em = fg_summary_df["m_err"].to_numpy(dtype=float)
    ratio = m / g
    eratio = em / g

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.6, 5.6), sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.1], "hspace": 0.08},
    )

    ax1.errorbar(g, m, yerr=em, fmt="o", color="#1f77b4", capsize=3, label="Measured $m_{\\mathrm{FG}}(G)$")
    w = 1.0 / eratio ** 2
    k_mean = float(np.sum(w * ratio) / np.sum(w))
    g_grid = np.linspace(0.0, float(g.max()) * 1.06, 200)
    ax1.plot(g_grid, k_mean * g_grid, "--", color="#d62728", label=f"Proportional fit: $m_{{\\mathrm{{FG}}}} = {k_mean:.4f}\\,G$")
    ax1.set_ylabel("Fine-gain slope $m_{\\mathrm{FG}}$ [ch/step]", fontsize=10.5)
    ax1.set_title(f"{device} Fine-Gain Slope Scaling vs Coarse Gain", fontsize=12, pad=8)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=8.8)

    ax2.errorbar(g, ratio, yerr=eratio, fmt="o", color="#1f77b4", capsize=3)
    ax2.axhline(k_mean, color="#d62728", ls="--", lw=1.2)
    if m_coarse is not None and m_coarse > 0:
        ax2_r = ax2.twinx()
        ymin, ymax = ax2.get_ylim()
        ax2_r.set_ylim(100.0 * ymin / m_coarse, 100.0 * ymax / m_coarse)
        ax2_r.set_ylabel("$\\Delta G / G$ per FG step [%]", fontsize=9.5)
    ax2.set_xlabel("Coarse Gain $G$", fontsize=10.5)
    ax2.set_ylabel("$m_{\\mathrm{FG}} / G$\n[ch/(step$\\cdot$gain)]", fontsize=9.5)
    ax2.grid(True, linestyle="--", alpha=0.45)

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Device Runner
# ---------------------------------------------------------------------------
def analyze_device(spec: dict, sigma_fg: float) -> tuple[dict | None, list[dict]]:
    dev = spec["name"]
    dev_tag = dev.lower()
    coarse_path = DATA_DIR / spec["coarse_file"]
    fine_path = DATA_DIR / spec["fine_file"]

    coarse_row = None
    m_coarse_val = None

    # 1. Coarse gain scan
    if coarse_path.exists():
        df_g_raw = pd.read_csv(coarse_path)
        df_g = (
            compute_mca_channel_and_sigma(df_g_raw, spec["coarse_file"])
            .sort_values("gain")
            .reset_index(drop=True)
        )
        gx = df_g["gain"].to_numpy(dtype=float)
        gy = df_g["ch_mean"].to_numpy(dtype=float)
        gsy = df_g["sigma_ch"].to_numpy(dtype=float)

        g_lin = fit_linear_eiv(gx, gy, gsy, sx=SIGMA_COARSE_GAIN)
        m_coarse_val = g_lin["m"]

        print(f"\n=== [{dev}] COARSE GAIN LINEAR FIT (ch_mean vs gain, fine_gain=0) ===")
        print(
            f"  m = {g_lin['m']:.6f} +/- {g_lin['m_err']:.6f} ch/gain, "
            f"q = {g_lin['q']:.4f} +/- {g_lin['q_err']:.4f} ch\n"
            f"  chi2/ndof = {g_lin['chi2']:.2f}/{g_lin['ndof']} (p = {g_lin['p_value']:.4f}) | "
            f"INL = {g_lin['inl_pct']:.3f}% FS, RMS = {g_lin['rms_pct']:.3f}% FS"
        )

        poly_fits = {1: g_lin}
        if g_lin["p_value"] < NONLINEAR_PVAL_THRESHOLD and len(gx) > 3:
            print(f"  [{dev} coarse] Significant scatter/non-linearity; testing deg 2 & 3:")
            for deg in (2, 3):
                if len(gx) > deg + 1:
                    pf = fit_polynomial_deg(gx, gy, gsy, deg)
                    poly_fits[deg] = pf
                    print(
                        f"    Poly deg {deg}: chi2/ndof = {pf['chi2']:.2f}/{pf['ndof']} "
                        f"(p = {pf['p_value']:.4f})"
                    )

        df_g.to_csv(SAVE_DIR / f"{dev_tag}_coarse_gain_points.csv", index=False)
        plot_coarse_gain(dev, df_g, g_lin, poly_fits, SAVE_DIR / f"{dev_tag}_coarse_gain_linearity.png")

        coarse_row = dict(
            device=dev,
            n_points=len(df_g),
            m=g_lin["m"],
            m_err=g_lin["m_err"],
            q=g_lin["q"],
            q_err=g_lin["q_err"],
            chi2=g_lin["chi2"],
            ndof=g_lin["ndof"],
            chi2_red=g_lin["chi2_red"],
            p_value=g_lin["p_value"],
            INL_pct=g_lin["inl_pct"],
            RMS_pct=g_lin["rms_pct"],
        )
    else:
        print(f"\n[Info] [{dev}] Coarse gain file not found ({coarse_path.name}); skipping.")

    # 2. Fine gain scan
    fine_rows = []
    if fine_path.exists():
        df_fg_raw = pd.read_csv(fine_path)
        df_fg = (
            compute_mca_channel_and_sigma(df_fg_raw, spec["fine_file"])
            .sort_values(["gain", "fine_gain"])
            .reset_index(drop=True)
        )
        df_fg["sigma_fg"] = sigma_fg
        df_fg["sigma_eff"] = np.nan

        print(f"\n=== [{dev}] FINE GAIN LINEAR FITS PER FIXED GAIN (sigma_FG = {sigma_fg}) ===")
        for g_val, sub in df_fg.groupby("gain", sort=True):
            idx = sub.index
            fx = sub["fine_gain"].to_numpy(dtype=float)
            fy = sub["ch_mean"].to_numpy(dtype=float)
            fsy = sub["sigma_ch"].to_numpy(dtype=float)

            f_lin = fit_linear_eiv(fx, fy, fsy, sx=sigma_fg)
            df_fg.loc[idx, "sigma_eff"] = f_lin["sigma_eff"]

            m_over_g = f_lin["m"] / float(g_val)
            frac_step_pct = (
                100.0 * m_over_g / m_coarse_val if (m_coarse_val and m_coarse_val > 0) else np.nan
            )

            row = dict(
                device=dev,
                gain=int(g_val),
                n_points=len(sub),
                sigma_fg=sigma_fg,
                sigma_eff_mean=float(np.mean(f_lin["sigma_eff"])),
                m=f_lin["m"],
                m_err=f_lin["m_err"],
                q=f_lin["q"],
                q_err=f_lin["q_err"],
                m_over_G=m_over_g,
                frac_step_pct=frac_step_pct,
                chi2=f_lin["chi2"],
                ndof=f_lin["ndof"],
                chi2_red=f_lin["chi2_red"],
                p_value=f_lin["p_value"],
                INL_pct=f_lin["inl_pct"],
                RMS_pct=f_lin["rms_pct"],
            )
            fine_rows.append(row)
            print(
                f"  Gain={int(g_val):4d}: m = {row['m']:.4f} +/- {row['m_err']:.4f} ch/step, "
                f"q = {row['q']:.2f} +/- {row['q_err']:.2f} ch, "
                f"m/G = {m_over_g:.4f} ({frac_step_pct:.2f}%/step) | "
                f"chi2/ndof = {row['chi2']:.2f}/{int(row['ndof'])} (p = {row['p_value']:.3f}), "
                f"INL = {row['INL_pct']:.2f}%"
            )

        fg_summary_df = pd.DataFrame(fine_rows)
        df_fg.to_csv(SAVE_DIR / f"{dev_tag}_fine_gain_points.csv", index=False)
        plot_fine_gain_individual(dev, df_fg, fg_summary_df, SAVE_DIR)
        plot_fine_gain_slope_scaling(
            dev, fg_summary_df, m_coarse_val, SAVE_DIR / f"{dev_tag}_fine_gain_slope_scaling.png"
        )
    else:
        print(f"[Info] [{dev}] Fine gain file not found ({fine_path.name}); skipping.")

    return coarse_row, fine_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Coarse and fine gain linearity analysis.")
    parser.add_argument(
        "--device",
        choices=["all", "CAEN", "TISCA"],
        default="all",
        help="Amplifier device to analyze (default: all available).",
    )
    parser.add_argument(
        "--sigma-fg",
        type=float,
        default=SIGMA_FG_DEFAULT,
        help=f"Fine-gain knob uncertainty in dial units (default: {SIGMA_FG_DEFAULT}).",
    )
    args = parser.parse_args()

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    coarse_all, fine_all = [], []

    for spec in DEVICES:
        if args.device != "all" and spec["name"] != args.device:
            continue
        c_row, f_rows = analyze_device(spec, args.sigma_fg)
        if c_row is not None:
            coarse_all.append(c_row)
        fine_all.extend(f_rows)

    if coarse_all:
        pd.DataFrame(coarse_all).to_csv(SAVE_DIR / "gain_coarse_summary.csv", index=False)
    if fine_all:
        pd.DataFrame(fine_all).to_csv(SAVE_DIR / "gain_fine_summary.csv", index=False)

    print(f"\nSaved gain linearity summaries and plots to: {SAVE_DIR}")


if __name__ == "__main__":
    main()
