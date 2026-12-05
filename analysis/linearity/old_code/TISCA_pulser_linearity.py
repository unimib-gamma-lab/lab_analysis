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
FILE = DATA_DIR / "TISCA_PULSER_LINEARITY.csv"

df = pd.read_csv(FILE)
df["gain"] = df["gain"].ffill()

# 1. Voltages and uncertainties
n_v_nom = df[["v_nom1 [mV]", "v_nom2 [mV]"]].notna().sum(axis=1).to_numpy()
df["v_nom_mean"] = df[["v_nom1 [mV]", "v_nom2 [mV]"]].mean(axis=1)
lsb_nom = df["div_nom_v [mV]"].to_numpy(dtype=float) / 32.0
df["sigma_v_nom"] = np.sqrt(((lsb_nom / np.sqrt(12.0)) / np.sqrt(n_v_nom)) ** 2 + ((0.03 * df["v_nom_mean"].to_numpy()) / np.sqrt(3.0)) ** 2)

n_v_gain = df[["v_gain1 [mV]", "v_gain2 [mV]"]].notna().sum(axis=1).to_numpy()
df["v_gain_mean"] = df[["v_gain1 [mV]", "v_gain2 [mV]"]].mean(axis=1)
lsb_gain = df["div_gain_v [mV]"].to_numpy(dtype=float) / 32.0
df["sigma_v_gain"] = np.sqrt(((lsb_gain / np.sqrt(12.0)) / np.sqrt(n_v_gain)) ** 2 + ((0.03 * df["v_gain_mean"].to_numpy()) / np.sqrt(3.0)) ** 2)

# 2. MCA channels and uncertainties
n1 = df["ch1_counts"].to_numpy(dtype=float)
n2 = df["ch2_counts"].fillna(0.0).to_numpy(dtype=float)
n_tot = n1 + n2
p_hat = n2 / n_tot
df["ch_mean"] = df["ch1"].to_numpy(dtype=float) + p_hat
df["sigma_ch"] = np.where(n2 > 0, np.sqrt((p_hat * (1.0 - p_hat)) / n_tot), 1.0 / np.sqrt(12.0))


def linear_model(x, m, q):
    return m * x + q


def fit_eff(x, y, sx, sy, m_guess):
    m_init = Minuit(LeastSquares(x, y, sy, linear_model), m=m_guess, q=0.0)
    m_init.migrad()
    sigma_eff = np.sqrt(sy**2 + (m_init.values["m"] * sx) ** 2)
    m_fit = Minuit(LeastSquares(x, y, sigma_eff, linear_model), m=m_init.values["m"], q=m_init.values["q"])
    m_fit.migrad()
    m_fit.hesse()
    chi2_val = m_fit.fval
    ndof = len(x) - 2
    p_val = chi2_dist.sf(chi2_val, ndof)
    norm_res = (y - linear_model(x, m_fit.values["m"], m_fit.values["q"])) / sigma_eff
    return m_fit.values["m"], m_fit.errors["m"], m_fit.values["q"], m_fit.errors["q"], chi2_val, ndof, p_val, norm_res


configs = [
    ("4 + 0", "#1f77b4", "o", "tisca_pulser_linearity_gain_4_0.png"),
    ("8 + 0", "#ff7f0e", "s", "tisca_pulser_linearity_gain_8_0.png"),
]

for g, color, marker, fname in configs:
    sub = df[df["gain"] == g].sort_values("v_nom_mean")
    x, sx = sub["v_nom_mean"].to_numpy(), sub["sigma_v_nom"].to_numpy()
    y_ch, sy_ch = sub["ch_mean"].to_numpy(), sub["sigma_ch"].to_numpy()
    y_vg, sy_vg = sub["v_gain_mean"].to_numpy(), sub["sigma_v_gain"].to_numpy()

    m_ch, em_ch, q_ch, eq_ch, c2_ch, nd_ch, p_ch, nr_ch = fit_eff(x, y_ch, sx, sy_ch, y_ch[-1] / x[-1])
    m_vg, em_vg, q_vg, eq_vg, c2_vg, nd_vg, p_vg, nr_vg = fit_eff(x, y_vg, sx, sy_vg, y_vg[-1] / x[-1])

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.08, "wspace": 0.24})
    x_grid = np.linspace(0, x.max() * 1.05, 300)

    ax1, ax2 = axes[0, 0], axes[1, 0]
    ax1.errorbar(x, y_ch, xerr=sx, yerr=sy_ch, fmt=marker, color=color, ecolor=color, elinewidth=1.2, capsize=3, markersize=5.5, label=f"Data (Gain {g})")
    ax1.plot(x_grid, linear_model(x_grid, m_ch, q_ch), "-", color="#d62728", linewidth=1.6, label="Linear fit: $c = m V_{\\mathrm{in}} + q$")
    ax1.text(0.04, 0.94, f"$m = ({m_ch:.6f} \\pm {em_ch:.6f})\\ \\mathrm{{ch/mV}}$\n$q = ({q_ch:.3f} \\pm {eq_ch:.3f})\\ \\mathrm{{ch}}$\n$\\chi^2 / \\mathrm{{ndof}} = {c2_ch:.2f} / {nd_ch}$ ($p = {p_ch:.3f}$)",
             transform=ax1.transAxes, fontsize=9.5, va="top", bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax1.set_ylabel("MCA Channel", fontsize=11)
    ax1.set_title(f"Gain {g}: MCA Channel vs $V_{{\\mathrm{{in}}}}$", fontsize=12, pad=10)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, fontsize=9.5)

    ax2.axhline(0, color="#d62728", linestyle="-", linewidth=1.2)
    ax2.axhspan(-1, 1, color="#2ca02c", alpha=0.12, label="$\\pm 1\\sigma_{\\mathrm{eff}}$")
    ax2.axhspan(-2, 2, color="#2ca02c", alpha=0.06, label="$\\pm 2\\sigma_{\\mathrm{eff}}$")
    ax2.errorbar(x, nr_ch, yerr=np.ones_like(x), fmt=marker, color=color, ecolor=color, elinewidth=1.2, capsize=3, markersize=5.5)
    ax2.set_xlabel("Input Voltage $V_{\\mathrm{in}}$ ($v_{\\mathrm{nom}}$) [mV]", fontsize=11)
    ax2.set_ylabel("Norm. Residuals\n$(c - c_{\\mathrm{fit}})/\\sigma_{\\mathrm{eff}}$", fontsize=9.5)
    ax2.set_ylim(-3.2, 3.2)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right", ncol=2, frameon=True, fontsize=9)

    ax3, ax4 = axes[0, 1], axes[1, 1]
    ax3.errorbar(x, y_vg, xerr=sx, yerr=sy_vg, fmt=marker, color=color, ecolor=color, elinewidth=1.2, capsize=3, markersize=5.5, label=f"Data (Gain {g})")
    ax3.plot(x_grid, linear_model(x_grid, m_vg, q_vg), "-", color="#d62728", linewidth=1.6, label="Linear fit: $V_{\\mathrm{gain}} = G V_{\\mathrm{in}} + q$")
    ax3.text(0.04, 0.94, f"$G = ({m_vg:.4f} \\pm {em_vg:.4f})\\ \\mathrm{{mV/mV}}$\n$q = ({q_vg:.2f} \\pm {eq_vg:.2f})\\ \\mathrm{{mV}}$\n$\\chi^2 / \\mathrm{{ndof}} = {c2_vg:.2f} / {nd_vg}$ ($p = {p_vg:.3f}$)",
             transform=ax3.transAxes, fontsize=9.5, va="top", bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax3.set_ylabel("Amplified Voltage $V_{\\mathrm{gain}}$ [mV]", fontsize=11)
    ax3.set_title(f"Gain {g}: $V_{{\\mathrm{{gain}}}}$ vs $V_{{\\mathrm{{in}}}}$", fontsize=12, pad=10)
    ax3.grid(True, linestyle="--", alpha=0.45)
    ax3.legend(loc="lower right", frameon=True, fontsize=9.5)

    ax4.axhline(0, color="#d62728", linestyle="-", linewidth=1.2)
    ax4.axhspan(-1, 1, color="#2ca02c", alpha=0.12, label="$\\pm 1\\sigma_{\\mathrm{eff}}$")
    ax4.axhspan(-2, 2, color="#2ca02c", alpha=0.06, label="$\\pm 2\\sigma_{\\mathrm{eff}}$")
    ax4.errorbar(x, nr_vg, yerr=np.ones_like(x), fmt=marker, color=color, ecolor=color, elinewidth=1.2, capsize=3, markersize=5.5)
    ax4.set_xlabel("Input Voltage $V_{\\mathrm{in}}$ ($v_{\\mathrm{nom}}$) [mV]", fontsize=11)
    ax4.set_ylabel("Norm. Residuals\n$(V_{\\mathrm{gain}} - V_{\\mathrm{fit}})/\\sigma_{\\mathrm{eff}}$", fontsize=9.5)
    ax4.set_ylim(-3.2, 3.2)
    ax4.grid(True, linestyle="--", alpha=0.45)
    ax4.legend(loc="upper right", ncol=2, frameon=True, fontsize=9)

    fig.suptitle(f"TISCA_PULSER Linearity Analysis — Gain {g}", fontsize=13.5, y=0.98)
    fig.savefig(SAVE_DIR / fname, dpi=200, bbox_inches="tight")
    plt.show()