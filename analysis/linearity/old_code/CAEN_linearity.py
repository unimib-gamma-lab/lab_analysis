'''
CAEN_linearity.py

Fit a linear function to the CAEN data and plot the results.
 Otherwise, if the chi2 is large, the CAEN is not linear and polynomial fitting should be used instead.

Errors: For the voltage values, the errors are assumed from the 
oscilloscope manual applying the proper factors.

In case more values are present (two voltages, etc), we take the average for the voltage.
'''

from pathlib import Path

import numpy as np
import pandas as pd

from iminuit import Minuit 
from iminuit.cost import LeastSquares

from scipy.stats import chi2 as chi2_dist

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "Linearity"
SAVE_DIR = PROJECT_ROOT / "results" / "Linearity"
FILE = DATA_DIR / "CAEN_linearity.csv"

df = pd.read_csv(FILE)

# --- 1. VOLTAGE AND UNCERTAINTIES NOMINAL---
n_v_nominal = df[["v_nom1 [mV]", "v_nom2 [mV]"]].notna().sum(axis=1).to_numpy()
df["v_nominal_mean"] = df[["v_nom1 [mV]", "v_nom2 [mV]"]].mean(axis=1)

#qunantization error for the nominal voltage, in mV
lsb_v_nominal = df["div_nom_v [mV]"].to_numpy(dtype=float) / 32.0
sigma_quant_v_nominal = (lsb_v_nominal / np.sqrt(12.0)) / np.sqrt(n_v_nominal)

#3% gain error for the oscilloscope, in mV
sigma_gain_v_nominal = (0.03 * df["v_nominal_mean"].to_numpy()) / np.sqrt(3.0)

df["sigma_v_nominal"] = np.sqrt(sigma_quant_v_nominal**2 + sigma_gain_v_nominal**2)

# --- 2. VOLTAGE AND UNCERTAINTIES AMPLIFIED ---
n_v_amp = df[["v_gain1 [mV]", "v_gain2 [mV]"]].notna().sum(axis=1).to_numpy()
df["v_amp_mean"] = df[["v_gain1 [mV]", "v_gain2 [mV]"]].mean(axis=1)

#qunantization error for the amplified voltage, in mV
lsb_v_amp = df["div_gain_v [mV]"].to_numpy(dtype=float) / 32.0
sigma_quant_v_amp = (lsb_v_amp / np.sqrt(12.0)) / np.sqrt(n_v_amp)

#3% gain error for the oscilloscope, in mV 
sigma_gain_v_amp = (0.03 * df["v_amp_mean"].to_numpy()) / np.sqrt(3.0)


df["sigma_v_amp"] = np.sqrt(sigma_quant_v_amp**2 + sigma_gain_v_amp**2)

# --- 3. LINEAR FIT WITH ERRORS ON BOTH AXES (x = v_mean_nominal, y = v_amp_mean) ---
def linear_model(x, m, q):
    return m * x + q

x = df["v_nominal_mean"].to_numpy()
y = df["v_amp_mean"].to_numpy()
sx = df["sigma_v_nominal"].to_numpy()
sy = df["sigma_v_amp"].to_numpy()

# Step 1: initial fit ignoring the voltage uncertainties, to get a first estimate of the slope
lsq_init = LeastSquares(x, y, sy, linear_model)
m_init = Minuit(lsq_init, m=16, q=0.0)
m_init.migrad()

# Step 2: propagate the voltage uncertainties to the channel measurements using the estimated slope and perform the final fit
sigma_eff = np.sqrt(sy**2 + (m_init.values["m"] * sx)**2)
lsq = LeastSquares(x, y, sigma_eff, linear_model)
m_fit = Minuit(lsq, m=m_init.values["m"], q=m_init.values["q"])
m_fit.migrad()
m_fit.hesse()

# Results and chi2 test
chi2_val = m_fit.fval
ndof = len(x) - 2
p_val = chi2_dist.sf(chi2_val, ndof)
print(f"m = {m_fit.values['m']:.6f} ± {m_fit.errors['m']:.6f} mV")
print(f"q = {m_fit.values['q']:.3f} ± {m_fit.errors['q']:.3f} mV")
print(f"chi2 / ndof = {chi2_val:.2f} / {ndof} (chi2_red = {chi2_val/ndof:.2f}, p-value = {p_val:.3f})")

# --- 4. PLOT OF THE LINEAR FIT + NORMALIZED RESIDUALS ---
y_fit = linear_model(x, m_fit.values["m"], m_fit.values["q"])
norm_residuals = (y - y_fit) / sigma_eff

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(8.5, 6.5), sharex=True,
    gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.08}
)

# Above panel: data and linear fit
ax1.errorbar(
    x, y, xerr=sx, yerr=sy,
    fmt="o", color="#1f77b4", ecolor="#1f77b4",
    elinewidth=1.2, capsize=3, markersize=5, label="Data"
)
x_grid = np.linspace(0, max(x) * 1.04, 300)
ax1.plot(
    x_grid, linear_model(x_grid, m_fit.values["m"], m_fit.values["q"]),
    "-", color="#d62728", linewidth=1.6, label="Linear fit: $V_{\\mathrm{amp}} = m V_{\\mathrm{in}} + q$"
)

fit_text = (
    f"$m = ({m_fit.values['m']:.6f} \\pm {m_fit.errors['m']:.6f})\\ \\mathrm{{mV/mV}}$\n"
    f"$q = ({m_fit.values['q']:.3f} \\pm {m_fit.errors['q']:.3f})\\ \\mathrm{{mV}}$\n"
    f"$\\chi^2 / \\mathrm{{ndof}} = {chi2_val:.2f} / {ndof}$ ($p = {p_val:.3f}$)"
)
ax1.text(
    0.04, 0.94, fit_text, transform=ax1.transAxes,
    fontsize=10, verticalalignment="top",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cccccc", alpha=0.92)
)

ax1.set_ylabel("Amplified Voltage $V_{\\mathrm{amp}}$ [mV]", fontsize=11)
ax1.set_title("CAEN Amplifier linearity", fontsize=13, pad=10)
ax1.grid(True, linestyle="--", alpha=0.45)
ax1.legend(loc="lower right", frameon=True, fontsize=10)

# Below panel: normalized residuals
ax2.axhline(0, color="#d62728", linestyle="-", linewidth=1.2)
ax2.axhspan(-1, 1, color="#2ca02c", alpha=0.12, label="$\\pm 1\\sigma_{\\mathrm{eff}}$")
ax2.axhspan(-2, 2, color="#2ca02c", alpha=0.06, label="$\\pm 2\\sigma_{\\mathrm{eff}}$")
ax2.errorbar(
    x, norm_residuals, yerr=np.ones_like(norm_residuals),
    fmt="o", color="#1f77b4", ecolor="#1f77b4",
    elinewidth=1.2, capsize=3, markersize=5
)

ax2.set_xlabel("Nominal Voltage $V_{\\mathrm{in}}$ [mV]", fontsize=11)
ax2.set_ylabel("Normalized Residuals\n$(V_{\\mathrm{amp}} - V_{\\mathrm{amp,fit}})/\\sigma_{\\mathrm{eff}}$", fontsize=10)
ax2.set_ylim(-3.2, 3.2)
ax2.grid(True, linestyle="--", alpha=0.45)
ax2.legend(loc="upper right", ncol=2, frameon=True, fontsize=9)

fig.savefig(SAVE_DIR / "CAEN_linearity_plot.png", dpi=200, bbox_inches="tight")
plt.show()
