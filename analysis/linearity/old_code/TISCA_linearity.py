'''
TISCA_linearity.py

Fit a linear function to the TISCA data and plot the results.
 Otherwise, if the chi2 is large, the TISCA is not linear and polynomial fitting should be used instead.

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
FILE = DATA_DIR / "TISCA_linearity.csv"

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
ax1.set_title("TISCA Amplifier linearity", fontsize=13, pad=10)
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

fig.savefig(SAVE_DIR / "TISCA_linearity_plot.png", dpi=200, bbox_inches="tight")
plt.show()


# --- 5. POLYNOMIAL EIV FIT (DEGREE 1, 2, 3) WITH MINUIT ---

from numpy.polynomial.polynomial import Polynomial
from numpy.polynomial.polynomial import polyval, polyfit
from scipy.optimize import least_squares

def fit_eiv_poly(deg, x_data, y_data, sx_data, sy_data):
    n_pts = len(x_data)

    # Normalizza x_data su [-1, 1] per stabilità numerica
    x_mid = 0.5 * (np.max(x_data) + np.min(x_data))
    x_scale = 0.5 * (np.max(x_data) - np.min(x_data))
    u_meas = (x_data - x_mid) / x_scale
    su_data = sx_data / x_scale

    # Stima iniziale sul dominio normalizzato u
    slope_u = (y_data[-1] - y_data[0]) / max(u_meas[-1] - u_meas[0], 1e-6)
    yerr_init = np.sqrt(sy_data**2 + (slope_u * su_data) ** 2)
    c0_u = polyfit(u_meas, y_data, deg, w=1.0 / yerr_init)
    p0 = np.concatenate([c0_u, u_meas])

    def residuals_eiv(params):
        c_u = params[: deg + 1]
        u_true = params[deg + 1 :]
        ry = (y_data - polyval(u_true, c_u)) / sy_data
        ru = (u_meas - u_true) / su_data
        return np.concatenate([ry, ru])

    sol = least_squares(residuals_eiv, p0, method="lm", ftol=1e-13, xtol=1e-13, gtol=1e-13)
    chi2_val = float(np.sum(sol.fun**2))
    ndof_eiv = n_pts - (deg + 1)

    # Matrice di covarianza totale dal Jacobiano (J_res^T J_res)^-1
    J_res = sol.jac
    cov_all = np.linalg.inv(J_res.T @ J_res)
    cov_u = cov_all[: deg + 1, : deg + 1]

    # Riconverte il polinomio da u = (x - x_mid)/x_scale a x [mV]
    c_u_fit = sol.x[: deg + 1]
    u_to_x = Polynomial([-x_mid / x_scale, 1.0 / x_scale])
    coeffs_x = Polynomial(c_u_fit)(u_to_x).coef

    # Jacobiano della trasformazione c_u -> coeffs_x (con padding sicuro degli zeri)
    J_tr = np.zeros((deg + 1, deg + 1))
    for k in range(deg + 1):
        ek = np.zeros(deg + 1)
        ek[k] = 1.0
        col = Polynomial(ek)(u_to_x).coef
        J_tr[: len(col), k] = col

    cov_x = J_tr @ cov_u @ J_tr.T
    errs_x = np.sqrt(np.diag(cov_x))

    u_true_fit = sol.x[deg + 1 :]
    x_true = x_mid + x_scale * u_true_fit
    x_true_err = x_scale * np.sqrt(np.diag(cov_all)[deg + 1 :])

    return {
        "coeffs": coeffs_x,
        "errors": errs_x,
        "x_true": x_true,
        "x_true_err": x_true_err,
        "chi2": chi2_val,
        "ndof": ndof_eiv,
        "valid": bool(sol.success),
    }

# Sort by x for clean plotting
idx = np.argsort(x)
x_s, y_s, sx_s, sy_s = x[idx], y[idx], sx[idx], sy[idx]

eiv_fits = {}
for deg in (1, 2, 3):
    res = fit_eiv_poly(deg, x_s, y_s, sx_s, sy_s)
    eiv_fits[deg] = res
    pval = chi2_dist.sf(res["chi2"], res["ndof"])
    print(f"\n[EIV degree {deg}] valid={res['valid']} | chi2/ndof = {res['chi2']:.2f}/{res['ndof']} (red={res['chi2']/res['ndof']:.2f}, p={pval:.3f})")
    for i, (c, e) in enumerate(zip(res["coeffs"], res["errors"])):
        print(f"  a{i} = {c:+.6e} ± {e:.6e}")

print("\n[Delta-chi2 test between consecutive degrees]")
for deg in (1, 2):
    dchi2 = eiv_fits[deg]["chi2"] - eiv_fits[deg + 1]["chi2"]
    pval = chi2_dist.sf(max(dchi2, 0.0), 1)
    a_hi = eiv_fits[deg + 1]["coeffs"][deg + 1]
    e_hi = eiv_fits[deg + 1]["errors"][deg + 1]
    print(f"  deg {deg} -> {deg+1}: Δχ² = {dchi2:.3f}, p = {pval:.3f} | a{deg+1} = {a_hi:+.4e} ± {e_hi:.4e} ({a_hi/e_hi:+.2f}σ)")

# Plot comparing EIV degree 1, 2, 3 and estimated x_true (degree 1)
fig, (ax_fit, ax_xt) = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)

ax_fit.errorbar(x_s, y_s, xerr=sx_s, yerr=sy_s, fmt="o", color="0.35", capsize=2, label="Data")
x_dense = np.linspace(0.0, max(x_s) * 1.04, 400)
for deg in (1, 2, 3):
    ax_fit.plot(x_dense, polyval(x_dense, eiv_fits[deg]["coeffs"]), label=f"EIV deg {deg}")
ax_fit.set_xlabel("Nominal Voltage $V_{\\mathrm{in}}$ [mV]")
ax_fit.set_ylabel("Amplified Voltage $V_{\\mathrm{amp}}$ [mV]")
ax_fit.set_title("EIV Polynomial Comparison")
ax_fit.legend()
ax_fit.grid(True, linestyle="--", alpha=0.4)

ax_xt.errorbar(x_s, eiv_fits[2]["x_true"], xerr=sx_s, yerr=eiv_fits[2]["x_true_err"], fmt="o", capsize=3, label="$x_{\\mathrm{true}}$ (EIV deg 2)")
ax_xt.plot([x_s.min(), x_s.max()], [x_s.min(), x_s.max()], "k--", lw=1.0, label="$x_{\\mathrm{true}} = x_{\\mathrm{meas}}$")
ax_xt.set_xlabel("Measured $V_{\\mathrm{in}}$ [mV]")
ax_xt.set_ylabel("Estimated true $V_{\\mathrm{in}}$ [mV]")
ax_xt.set_title("EIV Nuisance Estimates (Degree 2)")
ax_xt.legend()
ax_xt.grid(True, linestyle="--", alpha=0.4)

fig.savefig(SAVE_DIR / "TISCA_linearity_EIV.png", dpi=200, bbox_inches="tight")
plt.show()

