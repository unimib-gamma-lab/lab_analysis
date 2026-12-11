"""
Unified coarse-gain and fine-gain linearity analysis for nuclear spectroscopy
amplifiers (CAEN and SILENA) using pulser + MCA data.

Conventions aligned with `lab_compton.linearity_core` and `linearity_analysis.py`:
  - MCA centroid uncertainty: `sigma_ch = sqrt(sigma_bin^2 + 1/12)`.
  - Coarse gain (`gain`) treated as exact (discrete rotary switch).
  - Fine gain potentiometer uncertainty (`SIGMA_FG`, default 0.01 dial units)
    propagated via iterative `Minuit(LeastSquares)` (`sigma_eff = sqrt(sigma_ch^2 + (m*sigma_fg)^2)`).
  - Primary linearity verdict compares observed `INL (% FS)` against the 95th
    percentile of the Monte Carlo null distribution (`null95`), simulating pulser + MCA
    uncertainties without oscilloscope range factors.
  - Polynomial comparison (`deg = 1, 2, 3`) runs automatically whenever
    `verdict == "excess INL"` (or `--poly`).

Outputs:
  - Global summaries in `results/tables/linearity/` and `results/figures/linearity/gain_linearity_overview.pdf`
  - Per-module tables and figures in `results/tables/linearity/<module>/` and `results/figures/linearity/<module>/`

Usage:
  python analysis/linearity/gain_linearity.py
  python analysis/linearity/gain_linearity.py --device CAEN --minos --png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.polynomial.polynomial import polyval
from scipy.stats import chi2 as chi2_dist

from lab_compton.linearity_core import (
    fit_linear_minuit,
    fit_poly_gls,
    inl_metrics,
    mca_centroid,
    plot_fit_with_pulls,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "Linearity"
TAB_DIR = PROJECT_ROOT / "results" / "tables" / "linearity"
FIG_DIR = PROJECT_ROOT / "results" / "figures" / "linearity"

SIGMA_COARSE_GAIN = 0.0          # discrete rotary selector switch
SIGMA_FG_DEFAULT = 0.01          # fine-gain potentiometer setting uncertainty [dial units]
P_CHI2_FLAG = 0.01               # threshold for flagging scatter > model
N_TOYS = 5000
SEED = 12345

DEVICES = [
    dict(
        name="CAEN",
        module="caen",
        coarse_file="CAEN_PULSER_GAIN_LINEARITY.csv",
        fine_file="CAEN_PULSER_FINE_GAIN_LINEARITY.csv",
    ),
    dict(
        name="SILENA",
        module="silena",
        coarse_file="SILENA_PULSER_GAIN_LINEARITY.csv",
        fine_file="SILENA_PULSER_FINE_GAIN_LINEARITY.csv",
    ),
]


def load_gain_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    ch_mean, sigma_ch, sigma_bin = mca_centroid(df, source_label=path.name)
    df["ch_mean"] = ch_mean
    df["sigma_bin"] = sigma_bin
    df["sigma_ch"] = sigma_ch
    return df


# ---------------------------------------------------------------------------
# Monte Carlo Null INL Distribution (Pulser + Amplifier + MCA, no scope)
# ---------------------------------------------------------------------------
def null_inl_pulser(
    x: np.ndarray,
    sx: np.ndarray | float,
    sy: np.ndarray,
    m: float,
    q: float,
    rng: np.random.Generator,
    n_toys: int,
) -> np.ndarray:
    """Simulate ideal linear gain response with dial/setting and MCA uncertainties."""
    n = len(x)
    xt = np.tile(x, (n_toys, 1))
    yt = m * xt + q

    sx_arr = (
        np.full(n, float(sx), dtype=float)
        if np.ndim(sx) == 0
        else np.asarray(sx, dtype=float)
    )
    xo = xt + rng.normal(0.0, 1.0, (n_toys, n)) * sx_arr
    yo = yt + rng.normal(0.0, 1.0, (n_toys, n)) * sy
    return inl_metrics(xo, yo)[0]


# ---------------------------------------------------------------------------
# Polynomial Check (deg = 1, 2, 3)
# ---------------------------------------------------------------------------
def run_poly_check_gain(
    x: np.ndarray,
    y: np.ndarray,
    sy: np.ndarray,
    sx: np.ndarray | float,
    *,
    xlabel: str,
    title: str,
    tag: str,
    fig_dir: Path,
    save_png: bool,
) -> tuple[list[dict], list[tuple[np.ndarray, np.ndarray, str, str]]]:
    """Compare degree 1, 2, 3 polynomials when excess INL is detected (or --poly)."""
    fits = {}
    for deg in (1, 2, 3):
        res = fit_poly_gls(deg, x, y, sy, sx=sx)
        if res is not None:
            fits[deg] = res

    print(f"\n  [Polynomial Check] {title}")
    poly_rows = []
    extra_curves = []
    xg = np.linspace(float(x.min()), float(x.max()), 300)

    for deg, f in sorted(fits.items()):
        c_str = ", ".join(f"c{k}={f['coeffs'][k]:.4g}+/-{f['errors'][k]:.2g}" for k in range(deg + 1))
        print(
            f"    deg {deg}: chi2/ndof = {f['chi2']:.2f}/{f['ndof']} "
            f"(p={f['p_value']:.4f}) | {c_str}"
        )
        dchi2, p_step = np.nan, np.nan
        if (deg - 1) in fits:
            dchi2 = max(fits[deg - 1]["chi2"] - f["chi2"], 0.0)
            p_step = float(chi2_dist.sf(dchi2, 1))
            print(f"      -> step deg {deg - 1} -> {deg}: Delta_chi2 = {dchi2:.2f} (p = {p_step:.4f})")

        if deg >= 2:
            extra_curves.append((xg, polyval(xg, f["coeffs"]), f"Poly deg {deg}", "--"))

        poly_rows.append(
            dict(
                test_name=title,
                deg=deg,
                chi2=f["chi2"],
                ndof=f["ndof"],
                chi2_ndof=f["chi2_red"],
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

    # Diagnostic two-panel comparison plot (deg 1, 2, 3)
    sx_plot = (
        np.full_like(x, float(sx), dtype=float)
        if (np.ndim(sx) == 0 and float(sx) > 0.0)
        else (sx if np.ndim(sx) > 0 else None)
    )
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.0, 5.8), sharex=True, gridspec_kw={"height_ratios": [2.1, 1.1], "hspace": 0.08}
    )
    ax1.errorbar(x, y, xerr=sx_plot, yerr=sy, fmt="o", color="black", ms=5, lw=1, label="Data")
    colors = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c"}
    styles = {1: "--", 2: "-", 3: "-."}
    for deg, f in sorted(fits.items()):
        ax1.plot(
            xg,
            polyval(xg, f["coeffs"]),
            ls=styles[deg],
            color=colors[deg],
            lw=1.6,
            label=f"Deg {deg} ($\\chi^2/\\mathrm{{ndof}}={f['chi2']:.1f}/{f['ndof']}$)",
        )
        ax2.plot(
            x,
            y - polyval(x, f["coeffs"]),
            marker="o",
            ms=4,
            ls=styles[deg],
            color=colors[deg],
            lw=1.2,
            label=f"Deg {deg}",
        )

    ax1.set_ylabel("MCA Channel")
    ax1.set_title(f"{title} — Polynomial Comparison", fontweight="bold")
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.legend(loc="best", fontsize=8.5)

    ax2.axhline(0.0, color="k", lw=0.8)
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel("Residual [ch]")
    ax2.grid(alpha=0.3, linestyle="--")
    ax2.legend(loc="best", fontsize=8)

    paths = [fig_dir / f"poly_gls_{tag}.pdf"]
    if save_png:
        paths.append(fig_dir / f"poly_gls_{tag}.png")
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return poly_rows, extra_curves


# ---------------------------------------------------------------------------
# Plotting Helpers
# ---------------------------------------------------------------------------
def plot_fine_gain_slope_scaling(
    device: str,
    fg_summary_df: pd.DataFrame,
    m_coarse: float | None,
    out_paths: list[Path],
) -> None:
    """Verify that fine-gain slope `m_FG` scales linearly with coarse gain `G`."""
    if len(fg_summary_df) < 2:
        return

    g = fg_summary_df["gain"].to_numpy(dtype=float)
    m = fg_summary_df["m"].to_numpy(dtype=float)
    em = fg_summary_df["m_err"].to_numpy(dtype=float)
    ratio = m / g
    eratio = em / g

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.6, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.0, 1.1], "hspace": 0.08}
    )

    ax1.errorbar(g, m, yerr=em, fmt="o", color="#1f77b4", capsize=3, label="Measured $m_{\\mathrm{FG}}(G)$")
    w = 1.0 / eratio ** 2
    k_mean = float(np.sum(w * ratio) / np.sum(w))
    g_grid = np.linspace(0.0, float(g.max()) * 1.06, 200)
    ax1.plot(
        g_grid,
        k_mean * g_grid,
        "--",
        color="#d62728",
        label=f"Proportional fit: $m_{{\\mathrm{{FG}}}} = {k_mean:.4f}\\,G$",
    )
    ax1.set_ylabel("Fine-gain slope $m_{\\mathrm{FG}}$ [ch/step]", fontsize=10.5)
    ax1.set_title(f"{device} Fine-Gain Slope Scaling vs Coarse Gain", fontsize=12, fontweight="bold", pad=8)
    ax1.grid(True, linestyle="--", alpha=0.4)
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
    ax2.grid(True, linestyle="--", alpha=0.4)

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_gain_overview(overview_df: pd.DataFrame, save_png: bool) -> None:
    """Horizontal bar chart comparing observed INL vs 95% MC null limit across all gain scans."""
    if overview_df.empty:
        return

    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.38 * len(overview_df))))
    y = np.arange(len(overview_df))
    colors = [
        "#d62728" if v == "excess INL" else ("#ff7f0e" if v == "scatter > model" else "#2ca02c")
        for v in overview_df["verdict"]
    ]
    ax.barh(y, overview_df["INL_pct"], color=colors, alpha=0.85, height=0.62, label="Observed INL")
    ax.plot(overview_df["null95_pct"], y, "k|", ms=13, mew=2, label="95% null limit (pulser + MCA MC)")
    ax.set_yticks(y, overview_df["label"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Integral Non-Linearity [% full scale]")
    ax.set_title("Coarse & Fine Gain Linearity Summary Across Amplifiers", fontweight="bold")
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    ax.legend(loc="lower right")

    paths = [FIG_DIR / "gain_linearity_overview.pdf"]
    if save_png:
        paths.append(FIG_DIR / "gain_linearity_overview.png")
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-Device Analysis
# ---------------------------------------------------------------------------
def analyze_device(
    spec: dict,
    sigma_fg: float,
    rng: np.random.Generator,
    n_toys: int,
    force_poly: bool,
    use_minos: bool,
    save_png: bool,
) -> tuple[dict | None, list[dict], list[dict]]:
    dev = spec["name"]
    mod_dir = spec["module"]
    dev_tab_dir = TAB_DIR / mod_dir
    dev_fig_dir = FIG_DIR / mod_dir
    dev_tab_dir.mkdir(parents=True, exist_ok=True)
    dev_fig_dir.mkdir(parents=True, exist_ok=True)

    coarse_path = DATA_DIR / spec["coarse_file"]
    fine_path = DATA_DIR / spec["fine_file"]

    coarse_row = None
    m_coarse_val = None
    q_coarse_val = None
    dev_poly_rows: list[dict] = []

    # 1. Coarse gain scan
    if coarse_path.exists():
        df_g = load_gain_table(coarse_path).sort_values("gain").reset_index(drop=True)
        if len(df_g) >= 3:
            gx = df_g["gain"].to_numpy(dtype=float)
            gy = df_g["ch_mean"].to_numpy(dtype=float)
            gsy = df_g["sigma_ch"].to_numpy(dtype=float)

            g_lin = fit_linear_minuit(gx, gy, gsy, sx=SIGMA_COARSE_GAIN, use_minos=use_minos)
            m_coarse_val = g_lin["m"]
            q_coarse_val = g_lin["q"]

            null_pct = null_inl_pulser(gx, SIGMA_COARSE_GAIN, gsy, g_lin["m"], g_lin["q"], rng, n_toys)
            null95 = float(np.quantile(null_pct, 0.95))
            p_inl = float(np.mean(null_pct >= g_lin["inl_pct"]))
            verdict = (
                "excess INL"
                if g_lin["inl_pct"] > null95
                else "scatter > model"
                if g_lin["p_value"] < P_CHI2_FLAG
                else "within model"
            )
            birge_factor = np.sqrt(max(g_lin["chi2_red"], 1.0))
            err_m_birge = g_lin["m_err"] * birge_factor if verdict == "scatter > model" else np.nan

            print(f"\n=== [{dev}] COARSE GAIN LINEAR FIT (ch_mean vs gain, fine_gain=0) ===")
            print(
                f"  m = {g_lin['m']:.6f} +/- {g_lin['m_err']:.6f} ch/gain, "
                f"q = {g_lin['q']:.4f} +/- {g_lin['q_err']:.4f} ch\n"
                f"  chi2/ndof = {g_lin['chi2']:.2f}/{g_lin['ndof']} (p = {g_lin['p_value']:.4f}) | "
                f"INL = {g_lin['inl_pct']:.3f}% FS (95% null: {null95:.3f}%, p_INL = {p_inl:.3f}) -> {verdict}"
            )

            extra_curves = []
            if (verdict == "excess INL" or force_poly) and len(gx) > 3:
                p_rows, extra_curves = run_poly_check_gain(
                    gx,
                    gy,
                    gsy,
                    SIGMA_COARSE_GAIN,
                    xlabel="Coarse Gain $G$",
                    title=f"{dev} Coarse Gain Linearity",
                    tag=f"{mod_dir}_coarse_gain",
                    fig_dir=dev_fig_dir,
                    save_png=save_png,
                )
                dev_poly_rows.extend(p_rows)

            df_g.to_csv(dev_tab_dir / f"{mod_dir}_coarse_gain_points.csv", index=False)

            info_text = (
                f"$m = ({g_lin['m']:.6f} \\pm {g_lin['m_err']:.6f})\\ \\mathrm{{ch/gain}}$\n"
                f"$q = ({g_lin['q']:.3f} \\pm {g_lin['q_err']:.3f})\\ \\mathrm{{ch}}$\n"
                f"$\\chi^2/\\mathrm{{ndof}} = {g_lin['chi2']:.2f}/{g_lin['ndof']}$ ($p = {g_lin['p_value']:.3f}$)\n"
                f"$\\mathrm{{INL}} = {g_lin['inl_pct']:.2f}\\%$ (95% null: ${null95:.2f}\\%$)"
            )
            fig_paths = [dev_fig_dir / f"{mod_dir}_coarse_gain_linearity.pdf"]
            if save_png:
                fig_paths.append(dev_fig_dir / f"{mod_dir}_coarse_gain_linearity.png")

            plot_fit_with_pulls(
                gx,
                gy,
                None,
                gsy,
                g_lin["m"],
                g_lin["q"],
                g_lin["pull"],
                xlabel="Coarse Gain $G$",
                ylabel="MCA Channel",
                title=f"{dev} Amplifier Coarse Gain Linearity",
                info_text=info_text,
                out_paths=fig_paths,
                extra_curves=extra_curves,
                pull_ylabel="Pull\n$(c - c_{\\mathrm{fit}})/\\sigma_c$",
            )

            coarse_row = dict(
                device=dev,
                module=mod_dir,
                n_points=len(df_g),
                m=g_lin["m"],
                m_err=g_lin["m_err"],
                err_m_birge=err_m_birge,
                q=g_lin["q"],
                q_err=g_lin["q_err"],
                chi2=g_lin["chi2"],
                ndof=g_lin["ndof"],
                chi2_red=g_lin["chi2_red"],
                p_value=g_lin["p_value"],
                INL_pct=g_lin["inl_pct"],
                RMS_pct=g_lin["rms_pct"],
                null95_pct=null95,
                p_INL=p_inl,
                verdict=verdict,
            )
            if use_minos:
                coarse_row["m_minos_lo"] = g_lin["m_minos_lo"]
                coarse_row["m_minos_hi"] = g_lin["m_minos_hi"]

            pd.DataFrame([coarse_row]).to_csv(dev_tab_dir / f"{mod_dir}_gain_coarse_summary.csv", index=False)
    else:
        print(f"\n[Info] [{dev}] Coarse gain file not found ({coarse_path.name}); skipping.")

    # 2. Fine gain scan
    fine_rows = []
    if fine_path.exists():
        df_fg = load_gain_table(fine_path).sort_values(["gain", "fine_gain"]).reset_index(drop=True)
        df_fg["sigma_fg"] = sigma_fg
        df_fg["sigma_eff"] = np.nan

        print(f"\n=== [{dev}] FINE GAIN LINEAR FITS PER FIXED GAIN (sigma_FG = {sigma_fg}) ===")
        for g_val, sub in df_fg.groupby("gain", sort=True):
            if len(sub) < 3:
                continue
            idx = sub.index
            fx = sub["fine_gain"].to_numpy(dtype=float)
            fy = sub["ch_mean"].to_numpy(dtype=float)
            fsy = sub["sigma_ch"].to_numpy(dtype=float)

            f_lin = fit_linear_minuit(fx, fy, fsy, sx=sigma_fg, use_minos=use_minos)
            df_fg.loc[idx, "sigma_eff"] = f_lin["sigma_eff"]

            null_pct = null_inl_pulser(fx, sigma_fg, fsy, f_lin["m"], f_lin["q"], rng, n_toys)
            null95 = float(np.quantile(null_pct, 0.95))
            p_inl = float(np.mean(null_pct >= f_lin["inl_pct"]))
            verdict = (
                "excess INL"
                if f_lin["inl_pct"] > null95
                else "scatter > model"
                if f_lin["p_value"] < P_CHI2_FLAG
                else "within model"
            )
            birge_factor = np.sqrt(max(f_lin["chi2_red"], 1.0))
            err_m_birge = f_lin["m_err"] * birge_factor if verdict == "scatter > model" else np.nan

            m_over_g = f_lin["m"] / float(g_val)
            frac_step_pct = (
                100.0 * m_over_g / m_coarse_val if (m_coarse_val and m_coarse_val > 0) else np.nan
            )
            q_coarse_pred = (
                m_coarse_val * float(g_val) + q_coarse_val if m_coarse_val is not None else np.nan
            )
            q_rel_diff_pct = (
                100.0 * (f_lin["q"] - q_coarse_pred) / q_coarse_pred
                if np.isfinite(q_coarse_pred) and q_coarse_pred != 0
                else np.nan
            )

            row = dict(
                device=dev,
                module=mod_dir,
                gain=int(g_val),
                n_points=len(sub),
                sigma_fg=sigma_fg,
                sigma_eff_mean=float(np.mean(f_lin["sigma_eff"])),
                m=f_lin["m"],
                m_err=f_lin["m_err"],
                err_m_birge=err_m_birge,
                q=f_lin["q"],
                q_err=f_lin["q_err"],
                q_coarse_pred=q_coarse_pred,
                q_rel_diff_pct=q_rel_diff_pct,
                m_over_G=m_over_g,
                frac_step_pct=frac_step_pct,
                chi2=f_lin["chi2"],
                ndof=f_lin["ndof"],
                chi2_red=f_lin["chi2_red"],
                p_value=f_lin["p_value"],
                INL_pct=f_lin["inl_pct"],
                RMS_pct=f_lin["rms_pct"],
                null95_pct=null95,
                p_INL=p_inl,
                verdict=verdict,
            )
            if use_minos:
                row["m_minos_lo"] = f_lin["m_minos_lo"]
                row["m_minos_hi"] = f_lin["m_minos_hi"]
            fine_rows.append(row)

            print(
                f"  Gain={int(g_val):4d}: m = {row['m']:.4f} +/- {row['m_err']:.4f} ch/step, "
                f"q = {row['q']:.2f} +/- {row['q_err']:.2f} ch (vs coarse: {q_rel_diff_pct:+.2f}%), "
                f"m/G = {m_over_g:.4f} ({frac_step_pct:.2f}%/step) | "
                f"chi2/ndof = {row['chi2']:.2f}/{int(row['ndof'])} (p = {row['p_value']:.3f}), "
                f"INL = {row['INL_pct']:.2f}% (95% null: {null95:.2f}%, p_INL = {p_inl:.3f}) -> {verdict}"
            )

            extra_curves = []
            if (verdict == "excess INL" or force_poly) and len(fx) > 3:
                p_rows, extra_curves = run_poly_check_gain(
                    fx,
                    fy,
                    fsy,
                    sigma_fg,
                    xlabel="Fine Gain",
                    title=f"{dev} Fine Gain Linearity (Gain = {int(g_val)})",
                    tag=f"{mod_dir}_fine_gain_G{int(g_val)}",
                    fig_dir=dev_fig_dir,
                    save_png=save_png,
                )
                dev_poly_rows.extend(p_rows)

            info_text = (
                f"$m = ({row['m']:.4f} \\pm {row['m_err']:.4f})\\ \\mathrm{{ch/step}}$\n"
                f"$q = ({row['q']:.2f} \\pm {row['q_err']:.2f})\\ \\mathrm{{ch}}$\n"
                f"$\\chi^2/\\mathrm{{ndof}} = {row['chi2']:.2f}/{int(row['ndof'])}$ ($p = {row['p_value']:.2f}$)\n"
                f"$\\mathrm{{INL}} = {row['INL_pct']:.2f}\\%$ (95% null: ${null95:.2f}\\%$)"
            )
            fg_paths = [dev_fig_dir / f"{mod_dir}_fine_gain_G{int(g_val)}.pdf"]
            if save_png:
                fg_paths.append(dev_fig_dir / f"{mod_dir}_fine_gain_G{int(g_val)}.png")

            plot_fit_with_pulls(
                fx,
                fy,
                np.full_like(fx, sigma_fg),
                fsy,
                row["m"],
                row["q"],
                f_lin["pull"],
                xlabel="Fine Gain",
                ylabel="MCA Channel",
                title=f"{dev} Fine Gain Linearity — Gain = {int(g_val)}",
                info_text=info_text,
                out_paths=fg_paths,
                extra_curves=extra_curves,
                pull_ylabel="Pull\n$(c - c_{\\mathrm{fit}})/\\sigma_{\\mathrm{eff}}$",
                xticks=fx.astype(int),
            )

        fg_summary_df = pd.DataFrame(fine_rows)
        df_fg.to_csv(dev_tab_dir / f"{mod_dir}_fine_gain_points.csv", index=False)
        if not fg_summary_df.empty:
            fg_summary_df.to_csv(dev_tab_dir / f"{mod_dir}_gain_fine_summary.csv", index=False)

        scale_paths = [dev_fig_dir / f"{mod_dir}_fine_gain_slope_scaling.pdf"]
        if save_png:
            scale_paths.append(dev_fig_dir / f"{mod_dir}_fine_gain_slope_scaling.png")
        plot_fine_gain_slope_scaling(dev, fg_summary_df, m_coarse_val, scale_paths)
    else:
        print(f"[Info] [{dev}] Fine gain file not found ({fine_path.name}); skipping.")

    if dev_poly_rows:
        pd.DataFrame(dev_poly_rows).to_csv(dev_tab_dir / f"{mod_dir}_gain_poly_gls.csv", index=False)

    return coarse_row, fine_rows, dev_poly_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Coarse and fine gain linearity analysis.")
    parser.add_argument("--device", choices=["all", "CAEN", "SILENA"], default="all")
    parser.add_argument("--sigma-fg", type=float, default=SIGMA_FG_DEFAULT)
    parser.add_argument("--toys", type=int, default=N_TOYS, help="Number of Monte Carlo toys for INL null.")
    parser.add_argument("--poly", action="store_true", help="Force deg 1, 2, 3 polynomial check on all fits.")
    parser.add_argument("--minos", action="store_true", help="Compute asymmetric Minos errors.")
    parser.add_argument("--png", action="store_true", help="Also save PNG copies alongside PDFs.")
    args = parser.parse_args()

    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    coarse_all, fine_all, poly_all, overview_rows = [], [], [], []
    for spec in DEVICES:
        if args.device != "all" and spec["name"] != args.device:
            continue
        c_row, f_rows, p_rows = analyze_device(
            spec,
            args.sigma_fg,
            rng,
            args.toys,
            args.poly,
            args.minos,
            args.png,
        )
        if c_row is not None:
            coarse_all.append(c_row)
            overview_rows.append(
                dict(
                    label=f"{c_row['device']} Coarse Gain",
                    INL_pct=c_row["INL_pct"],
                    null95_pct=c_row["null95_pct"],
                    verdict=c_row["verdict"],
                )
            )
        fine_all.extend(f_rows)
        for fr in f_rows:
            overview_rows.append(
                dict(
                    label=f"{fr['device']} Fine Gain [G={fr['gain']}]",
                    INL_pct=fr["INL_pct"],
                    null95_pct=fr["null95_pct"],
                    verdict=fr["verdict"],
                )
            )
        poly_all.extend(p_rows)

    if coarse_all:
        pd.DataFrame(coarse_all).to_csv(TAB_DIR / "gain_coarse_summary.csv", index=False)
    if fine_all:
        pd.DataFrame(fine_all).to_csv(TAB_DIR / "gain_fine_summary.csv", index=False)
    if poly_all:
        pd.DataFrame(poly_all).to_csv(TAB_DIR / "gain_poly_gls.csv", index=False)
    if overview_rows:
        plot_gain_overview(pd.DataFrame(overview_rows), args.png)

    print(f"\nSaved global gain linearity tables to: {TAB_DIR}")
    print(f"Saved per-module tables and figures under: {TAB_DIR}/<module>/ and {FIG_DIR}/<module>/")


if __name__ == "__main__":
    main()
