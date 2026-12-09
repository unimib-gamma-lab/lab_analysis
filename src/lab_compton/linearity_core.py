"""
Shared statistical and plotting utilities for linearity analyses in `lab_compton`.

Provides:
  - `mca_centroid`: two-channel MCA peak centroid with `sigma_ch = sqrt(sigma_bin^2 + 1/12)`
    and channel-adjacency diagnostics.
  - `fit_linear_minuit`: linear fit `y = m * x + q` using `iminuit.cost.LeastSquares`
    and `Minuit` (supports both 1D effective errors and 2D m-dependent block covariance
    matrices via iterative updates, plus optional `minos()` asymmetric errors).
  - `fit_poly_gls`: polynomial comparison (`deg = 1, 2, 3`) consistent with either 1D
    uncertainties or 2D block covariance matrices.
  - `inl_metrics`: integral non-linearity (`INL_pct`) and RMS residual (`RMS_pct`).
  - `plot_fit_with_pulls`: standardized two-panel figure (fit + normalized pull panel).
"""

from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from iminuit import Minuit
from iminuit.cost import LeastSquares
from numpy.polynomial.polynomial import Polynomial, polyval
from scipy.stats import chi2 as chi2_dist


CH_FLOOR = 1.0 / np.sqrt(12.0)  # irreducible 1-channel MCA quantization floor [ch]


# ---------------------------------------------------------------------------
# MCA Centroid Extraction
# ---------------------------------------------------------------------------
def mca_centroid(
    df: pd.DataFrame,
    ch1_col: str = "ch1",
    n1_col: str = "ch1_counts",
    n2_col: str = "ch2_counts",
    ch2_col: str = "ch2",
    source_label: str = "",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute MCA peak centroid and uncertainty `sqrt(sigma_bin^2 + 1/12)` from
    two adjacent channels (`ch1`, `ch2 = ch1 + 1`).

    Returns `(ch_mean, sigma_ch, sigma_bin)`.
    """
    n1 = df[n1_col].to_numpy(dtype=float)
    has_n2 = df[n2_col].notna() & (df[n2_col].fillna(0.0) > 0.0)
    if ch2_col in df.columns:
        has_ch2 = df[ch2_col].notna() & has_n2
    else:
        has_ch2 = has_n2

    n2 = np.where(has_ch2, df[n2_col].fillna(0.0).to_numpy(dtype=float), 0.0)
    n_tot = n1 + n2
    if np.any(n_tot <= 0.0):
        tag = f"[{source_label}] " if source_label else ""
        raise ValueError(f"{tag}Found rows with non-positive total MCA counts.")

    ch1 = df[ch1_col].to_numpy(dtype=float)
    if ch2_col in df.columns:
        ch2 = df[ch2_col].fillna(pd.Series(ch1 + 1.0, index=df.index)).to_numpy(dtype=float)
        bad_adj = has_ch2 & (np.abs(ch2 - ch1) != 1.0)
        for idx in np.where(bad_adj)[0]:
            tag = f"{source_label} " if source_label else ""
            print(
                f"[WARNING] {tag}row {idx}: ch1={ch1[idx]}, ch2={ch2[idx]} "
                f"(expected ch2 = ch1 + 1)"
            )
    else:
        ch2 = ch1 + 1.0

    p_hat = n2 / n_tot
    ch_mean = np.where(has_ch2, ch1 + p_hat * (ch2 - ch1), ch1)
    sigma_bin = np.sqrt(np.maximum(p_hat * (1.0 - p_hat), 0.0) / n_tot)
    sigma_ch = np.sqrt(sigma_bin ** 2 + CH_FLOOR ** 2)
    return ch_mean, sigma_ch, sigma_bin


# ---------------------------------------------------------------------------
# INL Metrics
# ---------------------------------------------------------------------------
def inl_metrics(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """
    Return `(INL_pct, RMS_pct)` relative to an unweighted reference line and
    output full scale `max(y) - min(y)`.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xm, ym = x.mean(-1, keepdims=True), y.mean(-1, keepdims=True)
    slope = ((x - xm) * (y - ym)).sum(-1, keepdims=True) / ((x - xm) ** 2).sum(-1, keepdims=True)
    res = (y - ym) - slope * (x - xm)
    fs = y.max(-1) - y.min(-1)
    n = x.shape[-1]
    inl_pct = 100.0 * np.abs(res).max(-1) / fs
    rms_pct = 100.0 * np.sqrt((res ** 2).sum(-1) / (n - 2)) / fs
    return inl_pct, rms_pct


# ---------------------------------------------------------------------------
# Linear Fit via iminuit.cost.LeastSquares + Minuit
# ---------------------------------------------------------------------------
class GeneralizedLeastSquares:
    """2D-covariance chi-square cost function compatible with `iminuit.Minuit`."""

    errordef = Minuit.LEAST_SQUARES

    def __init__(self, x: np.ndarray, y: np.ndarray, cov_inv: np.ndarray):
        self.x = x
        self.y = y
        self.cov_inv = cov_inv
        self.ndata = len(y)

    def __call__(self, m: float, q: float) -> float:
        r = self.y - (m * self.x + q)
        return float(r @ self.cov_inv @ r)


def fit_linear_minuit(
    x: np.ndarray,
    y: np.ndarray,
    sy: np.ndarray,
    sx: np.ndarray | float = 0.0,
    cov_builder: Callable[[float], np.ndarray] | None = None,
    use_minos: bool = False,
    max_iter: int = 12,
    rtol: float = 1e-8,
) -> dict:
    """
    Fit `y = m * x + q` via `iminuit.Minuit`.

    - If `cov_builder` is provided (`cov_builder(m) -> (N, N)` covariance matrix),
      iterates `GeneralizedLeastSquares(x, y, C(m)^-1)` until `m` converges.
    - Otherwise propagates `sx` iteratively into `sigma_eff = sqrt(sy^2 + (m*sx)^2)`
      using `iminuit.cost.LeastSquares`.
    """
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

    m_fix, q_fix = np.polyfit(x, y, 1)
    C = None
    Cinv = None
    sigma_diag = None
    mi = None

    for _ in range(max_iter):
        if cov_builder is not None:
            C = np.asarray(cov_builder(float(m_fix)), dtype=float)
            Cinv = np.linalg.inv(C)
            sigma_diag = np.sqrt(np.diag(C))
            cost = GeneralizedLeastSquares(x, y, Cinv)
        else:
            sigma_diag = np.sqrt(sy ** 2 + (float(m_fix) * sx_arr) ** 2)
            cost = LeastSquares(x, y, sigma_diag, linear_model)

        mi = Minuit(cost, m=float(m_fix), q=float(q_fix))
        mi.strategy = 2
        mi.migrad()
        m_new = float(mi.values["m"])
        q_new = float(mi.values["q"])
        done = abs(m_new - m_fix) <= rtol * max(abs(m_fix), 1e-12)
        m_fix, q_fix = m_new, q_new
        if done:
            break

    mi.hesse()
    m_minos = (np.nan, np.nan)
    q_minos = (np.nan, np.nan)
    if use_minos:
        mi.minos()
        if "m" in mi.merrors:
            m_minos = (float(mi.merrors["m"].lower), float(mi.merrors["m"].upper))
        if "q" in mi.merrors:
            q_minos = (float(mi.merrors["q"].lower), float(mi.merrors["q"].upper))

    m_val = float(mi.values["m"])
    q_val = float(mi.values["q"])
    res = y - linear_model(x, m_val, q_val)
    pull = res / sigma_diag

    chi2_val = float(mi.fval)
    ndof = len(x) - 2
    p_val = float(chi2_dist.sf(chi2_val, ndof))
    inl_pct, rms_pct = inl_metrics(x, y)

    return dict(
        m=m_val,
        m_err=float(mi.errors["m"]),
        m_minos_lo=m_minos[0],
        m_minos_hi=m_minos[1],
        q=q_val,
        q_err=float(mi.errors["q"]),
        q_minos_lo=q_minos[0],
        q_minos_hi=q_minos[1],
        sigma_eff=sigma_diag,
        cov_matrix=C,
        cov_inv=Cinv,
        chi2=chi2_val,
        ndof=ndof,
        chi2_red=chi2_val / ndof,
        p_value=p_val,
        inl_pct=float(inl_pct),
        rms_pct=float(rms_pct),
        valid=bool(mi.valid),
        pull=pull,
    )


# ---------------------------------------------------------------------------
# Polynomial GLS Fit (deg = 1, 2, 3) consistent with block covariance
# ---------------------------------------------------------------------------
def fit_poly_gls(
    deg: int,
    x: np.ndarray,
    y: np.ndarray,
    sy: np.ndarray,
    sx: np.ndarray | float = 0.0,
    cov_builder: Callable[[np.ndarray], np.ndarray] | None = None,
    n_iter: int = 8,
) -> dict | None:
    """
    Fit polynomial `y = sum_{k=0..deg} c_k x^k` using exact Cholesky-whitened
    GLS consistent with `cov_builder(dy_dx)` (or diagonal `sy^2 + (dy_dx * sx)^2`).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sy = np.asarray(sy, dtype=float)
    sx_arr = (
        np.full_like(x, float(sx), dtype=float)
        if np.ndim(sx) == 0
        else np.asarray(sx, dtype=float)
    )

    ndof = len(x) - (deg + 1)
    if ndof < 1:
        return None

    #rescale x to [-1, 1] for numerical stability of Vandermonde matrix
    x_mid = 0.5 * (float(np.max(x)) + float(np.min(x)))
    x_scale = max(0.5 * (float(np.max(x)) - float(np.min(x))), 1e-12)
    u = (x - x_mid) / x_scale
    U = np.vander(u, deg + 1, increasing=True)

    m_init, _ = np.polyfit(x, y, 1)
    deriv = np.full_like(x, float(m_init))
    c_u = np.zeros(deg + 1)
    cov_u = np.eye(deg + 1)
    chi2_val = np.nan

    for _ in range(n_iter):
        if cov_builder is not None:
            C = cov_builder(deriv)
        else:
            C = np.diag(sy ** 2 + (deriv * sx_arr) ** 2)

        L = np.linalg.cholesky(C)
        Linv = np.linalg.inv(L)
        Uw = Linv @ U
        yw = Linv @ y
        cov_u = np.linalg.inv(Uw.T @ Uw)
        c_u = cov_u @ (Uw.T @ yw)
        chi2_val = float(np.sum((yw - Uw @ c_u) ** 2))

        if deg >= 1:
            dc_u = np.array([k * c_u[k] for k in range(1, deg + 1)], dtype=float)
            deriv = polyval(u, dc_u) / x_scale
        else:
            deriv = np.zeros_like(u)

    u_to_x = Polynomial([-x_mid / x_scale, 1.0 / x_scale])
    coeffs_x = Polynomial(c_u)(u_to_x).coef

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
        coeffs=coeffs_x,        # ascending order: c0 + c1*x + c2*x^2 + ...
        errors=errs_x,
        chi2=chi2_val,
        ndof=ndof,
        chi2_red=chi2_val / ndof,
        p_value=float(chi2_dist.sf(chi2_val, ndof)),
    )


# ---------------------------------------------------------------------------
# Standardized Plotting Helper
# ---------------------------------------------------------------------------
def plot_fit_with_pulls(
    x: np.ndarray,
    y: np.ndarray,
    sx: np.ndarray | None,
    sy: np.ndarray | None,
    m: float,
    q: float,
    pull: np.ndarray,
    *,
    xlabel: str,
    ylabel: str,
    title: str,
    info_text: str,
    out_paths: list[Path],
    x_raw: np.ndarray | None = None,
    y_raw: np.ndarray | None = None,
    extra_curves: list[tuple[np.ndarray, np.ndarray, str, str]] | None = None,
    pull_ylabel: str = "Pull\n$(y - y_{\\mathrm{fit}})/\\sigma$",
    xticks: np.ndarray | None = None,
) -> None:
    """Save standardized two-panel figure (data + linear fit above, pulls below)."""
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(8.0, 5.8),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.08},
    )

    if x_raw is not None and y_raw is not None:
        ax1.plot(x_raw, y_raw, "o", mfc="none", mec="gray", ms=6.5, label="Raw data")

    ax1.errorbar(
        x,
        y,
        xerr=sx,
        yerr=sy,
        fmt="o",
        color="#1f77b4",
        ecolor="#1f77b4",
        elinewidth=1.2,
        capsize=3,
        markersize=5,
        label="Range-adjusted" if (x_raw is not None or y_raw is not None) else "Data",
    )

    span = max(float(np.max(x) - np.min(x)), 1e-9)
    xg = np.linspace(float(np.min(x)) - 0.03 * span, float(np.max(x)) + 0.03 * span, 250)
    ax1.plot(xg, m * xg + q, "-", color="#d62728", linewidth=1.6, label="Linear fit")

    if extra_curves:
        for cx, cy, clabel, cstyle in extra_curves:
            ax1.plot(cx, cy, cstyle, linewidth=1.3, label=clabel)

    ax1.text(
        0.035,
        0.95,
        info_text,
        transform=ax1.transAxes,
        fontsize=8.8,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax1.set_ylabel(ylabel, fontsize=10.5)
    ax1.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)

    ax2.axhline(0.0, color="#d62728", linestyle="-", linewidth=1.1)
    ax2.axhspan(-1.0, 1.0, color="#2ca02c", alpha=0.12, label="$\\pm 1\\sigma$")
    ax2.axhspan(-2.0, 2.0, color="#2ca02c", alpha=0.06, label="$\\pm 2\\sigma$")
    ax2.errorbar(
        x,
        pull,
        yerr=np.ones_like(x),
        fmt="o",
        color="#1f77b4",
        ecolor="#1f77b4",
        elinewidth=1.2,
        capsize=3,
        markersize=4.5,
    )
    ax2.set_xlabel(xlabel, fontsize=10.5)
    ax2.set_ylabel(pull_ylabel, fontsize=9.5)
    if xticks is not None:
        ax2.set_xticks(xticks)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", ncol=2, frameon=True, fontsize=8)

    for path in out_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
