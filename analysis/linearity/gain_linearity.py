"""
Unified coarse-gain and fine-gain linearity analysis for nuclear spectroscopy
amplifiers (CAEN and TISCA) using pulser + MCA data.

Conventions aligned with `lab_compton.linearity_core`:
  - MCA centroid uncertainty: `sigma_ch = sqrt(sigma_bin^2 + 1/12)`.
  - Coarse gain (`gain`) treated as exact (discrete rotary switch).
  - Fine gain potentiometer uncertainty (`SIGMA_FG`, default 0.01 dial units)
    propagated via iterative `Minuit(LeastSquares)` (`sigma_eff = sqrt(sigma_ch^2 + (m*sigma_fg)^2)`).
  - Checks multiplicative gain scaling (`m_FG / G`, fractional gain step per FG unit)
    and intercept consistency `q_FG(G)` vs coarse-gain curve (Super Fine Gain trim +/-2.5%).

Outputs:
  - `results/tables/linearity/gain_coarse_summary.csv`
  - `results/tables/linearity/gain_fine_summary.csv`
  - `results/tables/linearity/<device>_coarse_gain_points.csv`
  - `results/tables/linearity/<device>_fine_gain_points.csv`
  - `results/figures/linearity/<device>_coarse_gain_linearity.pdf`
  - `results/figures/linearity/<device>_fine_gain_G<gain>.pdf`
  - `results/figures/linearity/<device>_fine_gain_slope_scaling.pdf`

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

from lab_compton.linearity_core import (
    fit_linear_minuit,
    fit_poly_gls,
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
NONLINEAR_PVAL_THRESHOLD = 0.01  # trigger deg 2 & 3 polynomial check if p < threshold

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


def load_gain_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    ch_mean, sigma_ch, sigma_bin = mca_centroid(df, source_label=path.name)
    df["ch_mean"] = ch_mean
    df["sigma_bin"] = sigma_bin
    df["sigma_ch"] = sigma_ch
    return df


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


def analyze_device(spec: dict, sigma_fg: float, use_minos: bool, save_png: bool) -> tuple[dict | None, list[dict]]:
    dev = spec["name"]
    dev_tag = dev.lower()
    coarse_path = DATA_DIR / spec["coarse_file"]
    fine_path = DATA_DIR / spec["fine_file"]

    coarse_row = None
    m_coarse_val = None
    q_coarse_val = None

    # 1. Coarse gain scan
    if coarse_path.exists():
        df_g = load_gain_table(coarse_path).sort_values("gain").reset_index(drop=True)
        gx = df_g["gain"].to_numpy(dtype=float)
        gy = df_g["ch_mean"].to_numpy(dtype=float)
        gsy = df_g["sigma_ch"].to_numpy(dtype=float)

        g_lin = fit_linear_minuit(gx, gy, gsy, sx=SIGMA_COARSE_GAIN, use_minos=use_minos)
        m_coarse_val = g_lin["m"]
        q_coarse_val = g_lin["q"]

        print(f"\n=== [{dev}] COARSE GAIN LINEAR FIT (ch_mean vs gain, fine_gain=0) ===")
        print(
            f"  m = {g_lin['m']:.6f} +/- {g_lin['m_err']:.6f} ch/gain, "
            f"q = {g_lin['q']:.4f} +/- {g_lin['q_err']:.4f} ch\n"
            f"  chi2/ndof = {g_lin['chi2']:.2f}/{g_lin['ndof']} (p = {g_lin['p_value']:.4f}) | "
            f"INL = {g_lin['inl_pct']:.3f}% FS, RMS = {g_lin['rms_pct']:.3f}% FS"
        )

        extra_curves = []
        if g_lin["p_value"] < NONLINEAR_PVAL_THRESHOLD and len(gx) > 3:
            print(f"  [{dev} coarse] Significant scatter/non-linearity; testing deg 2 & 3:")
            xg = np.linspace(0.0, float(np.max(gx)) * 1.05, 250)
            for deg in (2, 3):
                pf = fit_poly_gls(deg, gx, gy, gsy, sx=SIGMA_COARSE_GAIN)
                if pf is not None:
                    print(
                        f"    Poly deg {deg}: chi2/ndof = {pf['chi2']:.2f}/{pf['ndof']} "
                        f"(p = {pf['p_value']:.4f})"
                    )
                    extra_curves.append((xg, polyval(xg, pf["coeffs"]), f"Poly deg {deg}", "--"))

        df_g.to_csv(TAB_DIR / f"{dev_tag}_coarse_gain_points.csv", index=False)

        info_text = (
            f"$m = ({g_lin['m']:.6f} \\pm {g_lin['m_err']:.6f})\\ \\mathrm{{ch/gain}}$\n"
            f"$q = ({g_lin['q']:.3f} \\pm {g_lin['q_err']:.3f})\\ \\mathrm{{ch}}$\n"
            f"$\\chi^2/\\mathrm{{ndof}} = {g_lin['chi2']:.2f}/{g_lin['ndof']}$ ($p = {g_lin['p_value']:.3f}$)\n"
            f"$\\mathrm{{INL}} = {g_lin['inl_pct']:.3f}\\%\\ \\mathrm{{FS}}$"
        )
        fig_paths = [FIG_DIR / f"{dev_tag}_coarse_gain_linearity.pdf"]
        if save_png:
            fig_paths.append(FIG_DIR / f"{dev_tag}_coarse_gain_linearity.png")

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
        if use_minos:
            coarse_row["m_minos_lo"] = g_lin["m_minos_lo"]
            coarse_row["m_minos_hi"] = g_lin["m_minos_hi"]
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
            idx = sub.index
            fx = sub["fine_gain"].to_numpy(dtype=float)
            fy = sub["ch_mean"].to_numpy(dtype=float)
            fsy = sub["sigma_ch"].to_numpy(dtype=float)

            f_lin = fit_linear_minuit(fx, fy, fsy, sx=sigma_fg, use_minos=use_minos)
            df_fg.loc[idx, "sigma_eff"] = f_lin["sigma_eff"]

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
                gain=int(g_val),
                n_points=len(sub),
                sigma_fg=sigma_fg,
                sigma_eff_mean=float(np.mean(f_lin["sigma_eff"])),
                m=f_lin["m"],
                m_err=f_lin["m_err"],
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
                f"INL = {row['INL_pct']:.2f}%"
            )

            info_text = (
                f"$m = ({row['m']:.4f} \\pm {row['m_err']:.4f})\\ \\mathrm{{ch/step}}$\n"
                f"$q = ({row['q']:.2f} \\pm {row['q_err']:.2f})\\ \\mathrm{{ch}}$\n"
                f"$\\sigma_{{\\mathrm{{FG}}}} = {sigma_fg:.2f}$, "
                f"$\\sigma_{{\\mathrm{{eff}}}} \\approx {row['sigma_eff_mean']:.3f}\\ \\mathrm{{ch}}$\n"
                f"$\\chi^2/\\mathrm{{ndof}} = {row['chi2']:.2f}/{int(row['ndof'])}$ "
                f"($p = {row['p_value']:.2f}$), $\\mathrm{{INL}} = {row['INL_pct']:.2f}\\%$"
            )
            fg_paths = [FIG_DIR / f"{dev_tag}_fine_gain_G{int(g_val)}.pdf"]
            if save_png:
                fg_paths.append(FIG_DIR / f"{dev_tag}_fine_gain_G{int(g_val)}.png")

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
                pull_ylabel="Pull\n$(c - c_{\\mathrm{fit}})/\\sigma_{\\mathrm{eff}}$",
                xticks=fx.astype(int),
            )

        fg_summary_df = pd.DataFrame(fine_rows)
        df_fg.to_csv(TAB_DIR / f"{dev_tag}_fine_gain_points.csv", index=False)

        scale_paths = [FIG_DIR / f"{dev_tag}_fine_gain_slope_scaling.pdf"]
        if save_png:
            scale_paths.append(FIG_DIR / f"{dev_tag}_fine_gain_slope_scaling.png")
        plot_fine_gain_slope_scaling(dev, fg_summary_df, m_coarse_val, scale_paths)
    else:
        print(f"[Info] [{dev}] Fine gain file not found ({fine_path.name}); skipping.")

    return coarse_row, fine_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Coarse and fine gain linearity analysis.")
    parser.add_argument("--device", choices=["all", "CAEN", "TISCA"], default="all")
    parser.add_argument("--sigma-fg", type=float, default=SIGMA_FG_DEFAULT)
    parser.add_argument("--minos", action="store_true", help="Compute asymmetric Minos errors.")
    parser.add_argument("--png", action="store_true", help="Also save PNG copies alongside PDFs.")
    args = parser.parse_args()

    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    coarse_all, fine_all = [], []
    for spec in DEVICES:
        if args.device != "all" and spec["name"] != args.device:
            continue
        c_row, f_rows = analyze_device(spec, args.sigma_fg, args.minos, args.png)
        if c_row is not None:
            coarse_all.append(c_row)
        fine_all.extend(f_rows)

    if coarse_all:
        pd.DataFrame(coarse_all).to_csv(TAB_DIR / "gain_coarse_summary.csv", index=False)
    if fine_all:
        pd.DataFrame(fine_all).to_csv(TAB_DIR / "gain_fine_summary.csv", index=False)

    print(f"\nSaved gain linearity tables to: {TAB_DIR}")
    print(f"Saved gain linearity figures to: {FIG_DIR}")


if __name__ == "__main__":
    main()
