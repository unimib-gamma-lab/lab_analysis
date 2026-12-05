from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from iminuit import Minuit
from iminuit.cost import LeastSquares
from scipy.stats import chi2 as chi2_dist

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "Linearity"
SAVE_DIR = PROJECT_ROOT / "results" / "Linearity"
SAVE_DIR.mkdir(parents=True, exist_ok=True)
FILE = DATA_DIR / "CAEN_PULSER_LINEARITY.csv"

df = pd.read_csv(FILE)

# --- 1. VOLTAGES AND UNCERTAINTIES ---
# Input voltage Vin (v_nom)
n_v_nom = df[["v_nom1 [mV]", "v_nom2 [mV]"]].notna().sum(axis=1).to_numpy()
df["v_nom_mean"] = df[["v_nom1 [mV]", "v_nom2 [mV]"]].mean(axis=1)
lsb_nom = df["div_nom_v [mV]"].to_numpy(dtype=float) / 32.0
sig_quant_nom = (lsb_nom / np.sqrt(12.0)) / np.sqrt(n_v_nom)
sig_gain_nom = (0.03 * df["v_nom_mean"].to_numpy()) / np.sqrt(3.0)
df["sigma_v_nom"] = np.sqrt(sig_quant_nom**2 + sig_gain_nom**2)

# Amplified voltage Vgain (v_gain)
n_v_gain = df[["v_gain1 [mV]", "v_gain2 [mV]"]].notna().sum(axis=1).to_numpy()
df["v_gain_mean"] = df[["v_gain1 [mV]", "v_gain2 [mV]"]].mean(axis=1)
lsb_gain = df["div_gain_v [mV]"].to_numpy(dtype=float) / 32.0
sig_quant_gain = (lsb_gain / np.sqrt(12.0)) / np.sqrt(n_v_gain)
sig_gain_gain = (0.03 * df["v_gain_mean"].to_numpy()) / np.sqrt(3.0)
df["sigma_v_gain"] = np.sqrt(sig_quant_gain**2 + sig_gain_gain**2)

# --- 2. MCA CHANNELS AND UNCERTAINTIES ---
n1 = df["ch1_counts"].to_numpy(dtype=float)
n2 = df["ch2_counts"].fillna(0.0).to_numpy(dtype=float)
n_tot = n1 + n2
p_hat = n2 / n_tot

df["ch_mean"] = df["ch1"].to_numpy(dtype=float) + p_hat
sigma_bin = np.sqrt((p_hat * (1.0 - p_hat)) / n_tot)
df["sigma_ch"] = np.where(n2 > 0, sigma_bin, 1.0 / np.sqrt(12.0))


def linear_model(x, m, q):
    return m * x + q


def fit_with_effective_variance(x, y, sx, sy, m_guess):
    lsq_init = LeastSquares(x, y, sy, linear_model)
    m_init = Minuit(lsq_init, m=m_guess, q=0.0)
    m_init.migrad()

    sigma_eff = np.sqrt(sy**2 + (m_init.values["m"] * sx) ** 2)
    lsq = LeastSquares(x, y, sigma_eff, linear_model)
    m_fit = Minuit(lsq, m=m_init.values["m"], q=m_init.values["q"])
    m_fit.migrad()
    m_fit.hesse()

    chi2_val = m_fit.fval
    ndof = len(x) - 2
    p_val = chi2_dist.sf(chi2_val, ndof)
    norm_res = (y - linear_model(x, m_fit.values["m"], m_fit.values["q"])) / sigma_eff

    return {
        "m": m_fit.values["m"],
        "err_m": m_fit.errors["m"],
        "q": m_fit.values["q"],
        "err_q": m_fit.errors["q"],
        "chi2": chi2_val,
        "ndof": ndof,
        "p_val": p_val,
        "norm_res": norm_res,
    }


def plot_single_gain(gain_label, color, marker, out_filename):
    sub = df[df["gain"] == gain_label].sort_values("v_nom_mean")
    x = sub["v_nom_mean"].to_numpy()
    sx = sub["sigma_v_nom"].to_numpy()

    y_ch = sub["ch_mean"].to_numpy()
    sy_ch = sub["sigma_ch"].to_numpy()
    f_ch = fit_with_effective_variance(x, y_ch, sx, sy_ch, m_guess=y_ch[-1] / x[-1])

    y_vg = sub["v_gain_mean"].to_numpy()
    sy_vg = sub["sigma_v_gain"].to_numpy()
    f_vg = fit_with_effective_variance(x, y_vg, sx, sy_vg, m_guess=y_vg[-1] / x[-1])

    print(f"=== GAIN: {gain_label} ===")
    print(
        f"[ch vs Vin]    m = {f_ch['m']:.6f} ± {f_ch['err_m']:.6f} ch/mV | "
        f"q = {f_ch['q']:.3f} ± {f_ch['err_q']:.3f} ch | "
        f"chi2/ndof = {f_ch['chi2']:.2f}/{f_ch['ndof']} (p = {f_ch['p_val']:.3f})"
    )
    print(
        f"[Vgain vs Vin] G = {f_vg['m']:.4f} ± {f_vg['err_m']:.4f} mV/mV | "
        f"q = {f_vg['q']:.2f} ± {f_vg['err_q']:.2f} mV | "
        f"chi2/ndof = {f_vg['chi2']:.2f}/{f_vg['ndof']} (p = {f_vg['p_val']:.3f})"
    )

    fig, axes = plt.subplots(
        2, 2, figsize=(13.5, 7.6), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.08, "wspace": 0.24}
    )
    x_grid = np.linspace(0, x.max() * 1.05, 300)

    # --- Left panel: ch vs Vin ---
    ax1, ax2 = axes[0, 0], axes[1, 0]
    ax1.errorbar(
        x, y_ch, xerr=sx, yerr=sy_ch,
        fmt=marker, color=color, ecolor=color,
        elinewidth=1.2, capsize=3, markersize=5.5, label=f"Data (Gain {gain_label})"
    )
    ax1.plot(
        x_grid, linear_model(x_grid, f_ch["m"], f_ch["q"]),
        "-", color="#d62728", linewidth=1.6, label="Linear fit: $c = m V_{\\mathrm{in}} + q$"
    )
    fit_text_ch = (
        f"$m = ({f_ch['m']:.6f} \\pm {f_ch['err_m']:.6f})\\ \\mathrm{{ch/mV}}$\n"
        f"$q = ({f_ch['q']:.3f} \\pm {f_ch['err_q']:.3f})\\ \\mathrm{{ch}}$\n"
        f"$\\chi^2 / \\mathrm{{ndof}} = {f_ch['chi2']:.2f} / {f_ch['ndof']}$ ($p = {f_ch['p_val']:.3f}$)"
    )
    ax1.text(
        0.04, 0.94, fit_text_ch, transform=ax1.transAxes,
        fontsize=9.5, verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cccccc", alpha=0.92)
    )
    ax1.set_ylabel("MCA Channel", fontsize=11)
    ax1.set_title(f"Gain {gain_label}: MCA Channel vs $V_{{\\mathrm{{in}}}}$", fontsize=12, pad=10)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, fontsize=9.5)

    ax2.axhline(0, color="#d62728", linestyle="-", linewidth=1.2)
    ax2.axhspan(-1, 1, color="#2ca02c", alpha=0.12, label="$\\pm 1\\sigma_{\\mathrm{eff}}$")
    ax2.axhspan(-2, 2, color="#2ca02c", alpha=0.06, label="$\\pm 2\\sigma_{\\mathrm{eff}}$")
    ax2.errorbar(
        x, f_ch["norm_res"], yerr=np.ones_like(x),
        fmt=marker, color=color, ecolor=color,
        elinewidth=1.2, capsize=3, markersize=5.5
    )
    ax2.set_xlabel("Input Voltage $V_{\\mathrm{in}}$ ($v_{\\mathrm{nom}}$) [mV]", fontsize=11)
    ax2.set_ylabel("Norm. Residuals\n$(c - c_{\\mathrm{fit}})/\\sigma_{\\mathrm{eff}}$", fontsize=9.5)
    ax2.set_ylim(-3.2, 3.2)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right", ncol=2, frameon=True, fontsize=9)

    # --- Right panel: Vgain vs Vin ---
    ax3, ax4 = axes[0, 1], axes[1, 1]
    ax3.errorbar(
        x, y_vg, xerr=sx, yerr=sy_vg,
        fmt=marker, color=color, ecolor=color,
        elinewidth=1.2, capsize=3, markersize=5.5, label=f"Data (Gain {gain_label})"
    )
    ax3.plot(
        x_grid, linear_model(x_grid, f_vg["m"], f_vg["q"]),
        "-", color="#d62728", linewidth=1.6, label="Linear fit: $V_{\\mathrm{gain}} = G V_{\\mathrm{in}} + q$"
    )
    fit_text_vg = (
        f"$G = ({f_vg['m']:.4f} \\pm {f_vg['err_m']:.4f})\\ \\mathrm{{mV/mV}}$\n"
        f"$q = ({f_vg['q']:.2f} \\pm {f_vg['err_q']:.2f})\\ \\mathrm{{mV}}$\n"
        f"$\\chi^2 / \\mathrm{{ndof}} = {f_vg['chi2']:.2f} / {f_vg['ndof']}$ ($p = {f_vg['p_val']:.3f}$)"
    )
    ax3.text(
        0.04, 0.94, fit_text_vg, transform=ax3.transAxes,
        fontsize=9.5, verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cccccc", alpha=0.92)
    )
    ax3.set_ylabel("Amplified Voltage $V_{\\mathrm{gain}}$ [mV]", fontsize=11)
    ax3.set_title(f"Gain {gain_label}: $V_{{\\mathrm{{gain}}}}$ vs $V_{{\\mathrm{{in}}}}$", fontsize=12, pad=10)
    ax3.grid(True, linestyle="--", alpha=0.45)
    ax3.legend(loc="lower right", frameon=True, fontsize=9.5)

    ax4.axhline(0, color="#d62728", linestyle="-", linewidth=1.2)
    ax4.axhspan(-1, 1, color="#2ca02c", alpha=0.12, label="$\\pm 1\\sigma_{\\mathrm{eff}}$")
    ax4.axhspan(-2, 2, color="#2ca02c", alpha=0.06, label="$\\pm 2\\sigma_{\\mathrm{eff}}$")
    ax4.errorbar(
        x, f_vg["norm_res"], yerr=np.ones_like(x),
        fmt=marker, color=color, ecolor=color,
        elinewidth=1.2, capsize=3, markersize=5.5
    )
    ax4.set_xlabel("Input Voltage $V_{\\mathrm{in}}$ ($v_{\\mathrm{nom}}$) [mV]", fontsize=11)
    ax4.set_ylabel("Norm. Residuals\n$(V_{\\mathrm{gain}} - V_{\\mathrm{fit}})/\\sigma_{\\mathrm{eff}}$", fontsize=9.5)
    ax4.set_ylim(-3.2, 3.2)
    ax4.grid(True, linestyle="--", alpha=0.45)
    ax4.legend(loc="upper right", ncol=2, frameon=True, fontsize=9)

    fig.suptitle(f"CAEN Pulser Linearity Analysis — Gain {gain_label}", fontsize=13.5, y=0.98)
    fig.savefig(SAVE_DIR / out_filename, dpi=200, bbox_inches="tight")
    plt.show()


plot_single_gain("20 + 0", "#1f77b4", "o", "CAEN_pulser_linearity_gain_20_0.png")
plot_single_gain("50 + 0", "#ff7f0e", "s", "CAEN_pulser_linearity_gain_50_0.png")