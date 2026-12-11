"""
Unified linearity analysis for MCA, amplifiers, preamplifiers, and pulser chains.

Statistical model:
  - Oscilloscope readings carry per-point ADC quantization `LSB / sqrt(12 * N_read)`
    with `LEVELS_PER_DIV = 25` (`LSB = 0.04 div`, RS PRO IDS2204E 8-bit ADC) plus
    shared per-range vertical DC gain tolerances (+/-3% for >= 2 mV/div, +/-5%
    at 1 mV/div).
  - By the Woodbury identity, profiling/marginalizing the shared range scale
    factors `(a_r, b_r)` yields a 2-parameter Generalized Least Squares (GLS)
    problem `Minuit(LeastSquares(x, y, C(m), linear_model))` with exact closed-form
    recovery of the range scale shifts at the minimum.
  - Primary linearity verdict compares observed `INL (% FS)` against the 95th
    percentile of the Monte Carlo null distribution (`null95`).
  - Automatic polynomial GLS comparison (`deg = 1, 2, 3`) using the exact same
    block covariance matrix runs whenever `verdict == "excess INL"` (or `--poly`).

Outputs:
  - Global summaries in `results/tables/linearity/` (`linearity_summary.csv`,
    `linearity_range_scales.csv`, `linearity_poly_gls.csv`) and
    `results/figures/linearity/linearity_overview.pdf`
  - Per-module tables and figures in `results/tables/linearity/<module>/` and
    `results/figures/linearity/<module>/`

Usage:
  python analysis/linearity/linearity_analysis.py
  python analysis/linearity/linearity_analysis.py --minos --include-dial --png
"""

import argparse
import re
from pathlib import Path
from types import SimpleNamespace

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

LEVELS_PER_DIV = 25              # RS PRO IDS2204E: 25 codes/div (LSB = 0.04 div)
SCALE_BOUND_DEFAULT = 0.03       # +/-3% DC vertical gain accuracy (>= 2 mV/div)
SCALE_BOUND_1MV = 0.05           # +/-5% DC vertical gain accuracy (1 mV/div)
SIGMA_READ_DIV = 0.0             # extra reading jitter [div] (diagnostic printed at startup)
P_CHI2_FLAG = 0.01               # threshold for flagging scatter > quantization model
N_TOYS = 5000
SEED = 12345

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
    dict(device="MCA", module="mca", file="MCA_linearity.csv", kind="mca"),
    dict(device="CAEN (square)", module="caen", file="CAEN_linearity.csv", kind="amp"),
    dict(device="TISCA (square)", module="tisca", file="TISCA_linearity.csv", kind="amp"),
    dict(device="CAEN (pulser)", module="caen", file="CAEN_PULSER_LINEARITY.csv", kind="pulser"),
    dict(device="TISCA (pulser)", module="tisca", file="TISCA_PULSER_LINEARITY.csv", kind="pulser"),
    dict(device="PREAMP_CAEN", module="preamp_caen", file="PREAMP_CAEN_linearity.csv", kind="pulser"),
    dict(device="PREAMP_SILENA", module="preamp_silena", file="PREAMP_SILENA_linearity.csv", kind="pulser"),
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
    "in": ("$V_{\\mathrm{in}}$ [mV]", "mV"),
    "out": ("$V_{\\mathrm{out}}$ [mV]", "mV"),
    "ch": ("MCA Channel", "ch"),
    "dial": ("Pulser dial [a.u.]", "a.u."),
}


# ---------------------------------------------------------------------------
# Scale Uncertainty & Covariance Helpers
# ---------------------------------------------------------------------------
def scale_sigma(range_key: str) -> float:
    """Return 1-sigma rectangular scale uncertainty (`bound / sqrt(3)`) for `range_key`."""
    try:
        div_mv = int(str(range_key).split("@", 1)[1])
        bound = SCALE_BOUND_1MV if div_mv <= 1 else SCALE_BOUND_DEFAULT
    except (IndexError, ValueError):
        bound = SCALE_BOUND_DEFAULT
    return bound / np.sqrt(3.0)


def make_block_cov_builder(
    x: np.ndarray,
    sx: np.ndarray,
    rx: np.ndarray | None,
    y: np.ndarray,
    sy: np.ndarray,
    ry: np.ndarray | None,
):
    """Return `cov_builder(deriv_y_x)` producing the (N, N) Woodbury GLS covariance matrix."""
    n = len(x)

    same_x = (rx[:, None] == rx[None, :]).astype(float) if rx is not None else None
    same_y = (ry[:, None] == ry[None, :]).astype(float) if ry is not None else None

    sx_scale = np.array([scale_sigma(r) for r in rx], dtype=float) if rx is not None else None
    sy_scale = np.array([scale_sigma(r) for r in ry], dtype=float) if ry is not None else None

    By = (
        same_y * (sy_scale[:, None] * y[:, None]) * (sy_scale[None, :] * y[None, :])
        if ry is not None
        else np.zeros((n, n), dtype=float)
    )

    def cov_builder(deriv_y_x: float | np.ndarray) -> np.ndarray:
        d = np.asarray(deriv_y_x, dtype=float)
        if d.ndim == 0:
            d = np.full(n, float(d), dtype=float)
        C = np.diag(sy ** 2 + (d * sx) ** 2) + By
        if rx is not None:
            dx_s = d * sx_scale * x
            C = C + same_x * (dx_s[:, None] * dx_s[None, :])
        return C

    return cov_builder


def recover_range_nuisance(
    x: np.ndarray,
    rx: np.ndarray | None,
    y: np.ndarray,
    ry: np.ndarray | None,
    m: float,
    q: float,
    Cinv: np.ndarray,
) -> dict[str, float]:
    """Closed-form MAP recovery of shared per-range scale shifts `a_r` (x) and `b_r` (y)."""
    alpha = Cinv @ (y - m * x - q)
    nuis = {}
    if rx is not None:
        for r in sorted(set(rx)):
            mask = (rx == r).astype(float)
            sig_r = scale_sigma(r)
            nuis[r] = float(-(sig_r ** 2) * np.dot(m * x * mask, alpha))
    if ry is not None:
        for r in sorted(set(ry)):
            mask = (ry == r).astype(float)
            sig_r = scale_sigma(r)
            nuis[r] = float(+(sig_r ** 2) * np.dot(y * mask, alpha))
    return nuis


# ---------------------------------------------------------------------------
# Data Extraction & Diagnostics
# ---------------------------------------------------------------------------
def run_data_diagnostics() -> None:
    """Print empirical oscilloscope double-reading repeatability across all CSVs."""
    sq_diffs_div = []
    for spec in DATASETS:
        path = DATA_DIR / spec["file"]
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for key, cols in COLS[spec["kind"]].items():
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
        emp_sigma = np.sqrt(0.5 * np.mean(sq_diffs_div))
        lsb_sigma = (1.0 / LEVELS_PER_DIV) / np.sqrt(12.0)
        print(
            f"[Diagnostic] Scope double-reading repeatability: "
            f"sigma_read_emp = {emp_sigma:.4f} div "
            f"(ideal LSB/sqrt(12) = {lsb_sigma:.4f} div for {LEVELS_PER_DIV} levels/div)"
        )


def scope_quantity(df: pd.DataFrame, c1: str, c2: str, div_col: str, label: str) -> SimpleNamespace:
    n = df[[c1, c2]].notna().sum(axis=1).to_numpy()
    val = df[[c1, c2]].mean(axis=1).to_numpy(copy=True)
    div = df[div_col].to_numpy(float)
    lsb = div / LEVELS_PER_DIV
    sig = np.sqrt((lsb ** 2 / 12.0 + (SIGMA_READ_DIV * div) ** 2) / np.maximum(n, 1))
    rng = np.array([f"{label}@{int(d)}" for d in div])
    return SimpleNamespace(val=val, sig=sig, rng=rng)


def build_quantities(sub: pd.DataFrame, spec: dict, apply_exclusions: bool) -> dict:
    q = {}
    for key, cols in COLS[spec["kind"]].items():
        if key == "ch":
            ch_mean, sigma_ch, _ = mca_centroid(
                sub, ch1_col=cols[0], n1_col=cols[1], n2_col=cols[2], source_label=spec["file"]
            )
            q[key] = SimpleNamespace(val=ch_mean, sig=sigma_ch, rng=None)
        elif key == "dial":
            val = sub[cols[0]].to_numpy(float)
            q[key] = SimpleNamespace(val=val, sig=np.zeros_like(val), rng=None)
        else:
            q[key] = scope_quantity(sub, *cols, key)

    if apply_exclusions:
        for i, row in enumerate(sub["_row"]):
            ex = EXCLUDE.get((spec["file"], int(row)))
            if ex and ex[0] in q:
                q[ex[0]].val[i] = np.nan
    return q


def iter_groups(spec: dict):
    df = pd.read_csv(DATA_DIR / spec["file"])
    df["_row"] = np.arange(len(df))
    df["gain"] = df["gain"].ffill() if "gain" in df else "-"
    for g, sub in df.groupby("gain", sort=False):
        yield g, sub.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Monte Carlo Null INL Distribution
# ---------------------------------------------------------------------------
def null_inl(
    x: np.ndarray,
    sx: np.ndarray,
    rx: np.ndarray | None,
    sy: np.ndarray,
    ry: np.ndarray | None,
    m: float,
    q: float,
    rng: np.random.Generator,
    n_toys: int,
) -> np.ndarray:
    """Simulate ideal linear device including shared per-range scope gain tolerances."""
    n = len(x)
    xt = np.tile(x, (n_toys, 1))
    yt = m * xt + q

    def draw(keys):
        out = {
            r: rng.uniform(-scale_sigma(r) * np.sqrt(3.0), scale_sigma(r) * np.sqrt(3.0), n_toys)
            for r in set(keys)
        }
        return np.stack([out[r] for r in keys], axis=1)

    xo = xt * (1.0 + draw(rx)) if rx is not None else xt.copy()
    xo = xo + rng.normal(0.0, 1.0, (n_toys, n)) * sx

    yo = yt * (1.0 + draw(ry)) if ry is not None else yt.copy()
    yo = yo + rng.normal(0.0, 1.0, (n_toys, n)) * sy
    return inl_metrics(xo, yo)[0]


# ---------------------------------------------------------------------------
# Single-test Runner & Polynomial GLS Diagnostic
# ---------------------------------------------------------------------------
def run_test(qx, qy, rng: np.random.Generator, n_toys: int, use_minos: bool) -> dict | None:
    ok = np.isfinite(qx.val) & np.isfinite(qy.val)
    if ok.sum() < 3:
        return None

    x, sx = qx.val[ok], qx.sig[ok]
    rx = qx.rng[ok] if qx.rng is not None else None
    y, sy = qy.val[ok], qy.sig[ok]
    ry = qy.rng[ok] if qy.rng is not None else None

    cov_builder = make_block_cov_builder(x, sx, rx, y, sy, ry)
    fit = fit_linear_minuit(x, y, sy, sx=sx, cov_builder=cov_builder, use_minos=use_minos)
    fit["nuis"] = recover_range_nuisance(x, rx, y, ry, fit["m"], fit["q"], fit["cov_inv"])
    fit["cov_builder"] = cov_builder

    inl_pct, rms_pct = inl_metrics(x, y)
    null_pct = null_inl(x, sx, rx, sy, ry, fit["m"], fit["q"], rng, n_toys)

    return dict(
        x=x,
        sx=sx,
        rx=rx,
        y=y,
        sy=sy,
        ry=ry,
        n=int(ok.sum()),
        fit=fit,
        inl=float(inl_pct),
        rms=float(rms_pct),
        null95=float(np.quantile(null_pct, 0.95)),
        p_inl=float(np.mean(null_pct >= inl_pct)),
    )


def run_poly_check(
    r: dict,
    xk: str,
    yk: str,
    mod_dir: str,
    title: str,
    tag: str,
    fig_dir: Path,
    save_png: bool,
) -> list[dict]:
    """Compare degree 1, 2, 3 GLS polynomials using the exact same block covariance."""
    x, y, sy, sx = r["x"], r["y"], r["sy"], r["sx"]
    cov_builder = r["fit"]["cov_builder"]

    fits = {}
    for deg in (1, 2, 3):
        res = fit_poly_gls(deg, x, y, sy, sx=sx, cov_builder=cov_builder)
        if res is not None:
            fits[deg] = res

    print(f"\n  [Block-Cov Polynomial Check] {title}")
    poly_rows = []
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

        poly_rows.append(
            dict(
                module=mod_dir,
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

    xlab, _ = LABELS[xk]
    ylab, yunit = LABELS[yk]
    xg = np.linspace(float(x.min()), float(x.max()), 300)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.0, 5.8), sharex=True, gridspec_kw={"height_ratios": [2.1, 1.1], "hspace": 0.08}
    )
    ax1.errorbar(x, y, xerr=sx, yerr=sy, fmt="o", color="black", ms=5, lw=1, label="Data")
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

    ax1.set_ylabel(ylab)
    ax1.set_title(f"{title} — GLS Polynomial Comparison", fontweight="bold")
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.legend(loc="best", fontsize=8.5)

    ax2.axhline(0.0, color="k", lw=0.8)
    ax2.set_xlabel(xlab)
    ax2.set_ylabel(f"Residual [{yunit}]")
    ax2.grid(alpha=0.3, linestyle="--")
    ax2.legend(loc="best", fontsize=8)

    paths = [fig_dir / f"poly_gls_{tag}.pdf"]
    if save_png:
        paths.append(fig_dir / f"poly_gls_{tag}.png")
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return poly_rows


def plot_overview(df: pd.DataFrame, save_png: bool) -> None:
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(9.5, max(4.5, 0.36 * len(df))))
    labels = [
        f"{r.device} [{r.gain}] {r.test}" + (" (clean)" if r.excl == "yes" else "")
        for r in df.itertuples()
    ]
    y = np.arange(len(df))
    colors = [
        "#d62728" if v == "excess INL" else ("#ff7f0e" if v == "scatter > model" else "#2ca02c")
        for v in df["verdict"]
    ]
    ax.barh(y, df["INL_pct"], color=colors, alpha=0.85, height=0.62, label="Observed INL")
    ax.plot(df["null95_pct"], y, "k|", ms=13, mew=2, label="95% null limit (with V/div tol.)")
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Integral Non-Linearity [% full scale]")
    ax.set_title("Linearity Summary Across Devices", fontweight="bold")
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    ax.legend(loc="lower right")

    paths = [FIG_DIR / "linearity_overview.pdf"]
    if save_png:
        paths.append(FIG_DIR / "linearity_overview.png")
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Linearity analysis with Woodbury GLS range model.")
    parser.add_argument("--toys", type=int, default=N_TOYS, help="Number of Monte Carlo toys.")
    parser.add_argument("--minos", action="store_true", help="Compute asymmetric Minos errors.")
    parser.add_argument("--include-dial", action="store_true", help="Include fits vs pulser dial.")
    parser.add_argument("--poly", action="store_true", help="Force GLS polynomial check on all tests.")
    parser.add_argument("--png", action="store_true", help="Also save PNG copies alongside PDFs.")
    args = parser.parse_args()

    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    run_data_diagnostics()

    rng = np.random.default_rng(SEED)
    rows, scales, poly_all = [], [], []

    for spec in DATASETS:
        path = DATA_DIR / spec["file"]
        if not path.exists():
            continue

        mod_dir = spec["module"]
        mod_fig_dir = FIG_DIR / mod_dir
        mod_fig_dir.mkdir(parents=True, exist_ok=True)

        has_bad = any(f == spec["file"] for (f, _) in EXCLUDE)
        test_list = list(BASE_TESTS[spec["kind"]])
        if args.include_dial and spec["kind"] in DIAL_TESTS:
            test_list.extend(DIAL_TESTS[spec["kind"]])

        for apply_ex in ([True, False] if has_bad else [False]):
            for gain, sub in iter_groups(spec):
                q = build_quantities(sub, spec, apply_ex)
                for xk, yk in test_list:
                    r = run_test(q[xk], q[yk], rng, args.toys, args.minos)
                    if r is None:
                        continue

                    f = r["fit"]
                    verdict = (
                        "excess INL"
                        if r["inl"] > r["null95"]
                        else "scatter > model"
                        if f["p_value"] < P_CHI2_FLAG
                        else "within model"
                    )
                    birge_factor = np.sqrt(max(f["chi2_red"], 1.0))
                    err_m_birge = f["m_err"] * birge_factor if verdict == "scatter > model" else np.nan

                    ex_tag = "_clean" if apply_ex else ("_raw" if has_bad else "")
                    tag = re.sub(
                        r"[^A-Za-z0-9]+", "_", f"{spec['device']}_{gain}_{yk}_vs_{xk}{ex_tag}"
                    ).strip("_")
                    title = (
                        f"{spec['device']} (gain {gain}) — {yk} vs {xk}"
                        + (" [anomaly excluded]" if apply_ex else "")
                    )

                    nuis = f["nuis"]
                    xa = r["x"] * (1.0 - np.array([nuis[k] for k in r["rx"]])) if (nuis and r["rx"] is not None) else r["x"]
                    ya = r["y"] * (1.0 - np.array([nuis[k] for k in r["ry"]])) if (nuis and r["ry"] is not None) else r["y"]
                    pull_adj = (ya - (f["m"] * xa + f["q"])) / np.hypot(r["sy"], f["m"] * r["sx"])

                    info_text = (
                        f"$m = {f['m']:.4g} \\pm {f['m_err']:.2g}\\ \\mathrm{{{LABELS[yk][1]}/{LABELS[xk][1]}}}$\n"
                        f"$q = {f['q']:.3g} \\pm {f['q_err']:.2g}\\ \\mathrm{{{LABELS[yk][1]}}}$\n"
                        f"$\\chi^2/\\mathrm{{ndof}} = {f['chi2']:.1f}/{f['ndof']}$ ($p = {f['p_value']:.3f}$)\n"
                        f"$\\mathrm{{INL}} = {r['inl']:.2f}\\%$ (95% null: ${r['null95']:.2f}\\%$)"
                    )
                    fig_paths = [mod_fig_dir / f"linearity_{tag}.pdf"]
                    if args.png:
                        fig_paths.append(mod_fig_dir / f"linearity_{tag}.png")

                    plot_fit_with_pulls(
                        xa,
                        ya,
                        r["sx"],
                        r["sy"],
                        f["m"],
                        f["q"],
                        pull_adj,
                        xlabel=LABELS[xk][0],
                        ylabel=LABELS[yk][0],
                        title=title,
                        info_text=info_text,
                        out_paths=fig_paths,
                        x_raw=r["x"] if nuis else None,
                        y_raw=r["y"] if nuis else None,
                        pull_ylabel="Pull\n$(y_{\\mathrm{adj}} - y_{\\mathrm{fit}})/\\sigma_{\\mathrm{pt}}$",
                    )

                    if verdict == "excess INL" or args.poly:
                        poly_all.extend(
                            run_poly_check(r, xk, yk, mod_dir, title, tag, mod_fig_dir, args.png)
                        )

                    max_sc = 100.0 * max(abs(v) for v in nuis.values()) if nuis else np.nan
                    row = dict(
                        device=spec["device"],
                        module=mod_dir,
                        gain=gain,
                        test=f"{yk} vs {xk}",
                        excl="yes" if apply_ex else ("no" if has_bad else "-"),
                        n=r["n"],
                        m=f["m"],
                        err_m=f["m_err"],
                        err_m_birge=err_m_birge,
                        q=f["q"],
                        err_q=f["q_err"],
                        max_scale_pct=max_sc,
                        chi2=f["chi2"],
                        ndof=f["ndof"],
                        chi2_ndof=f["chi2_red"],
                        p_chi2=f["p_value"],
                        INL_pct=r["inl"],
                        RMS_pct=r["rms"],
                        null95_pct=r["null95"],
                        p_INL=r["p_inl"],
                        verdict=verdict,
                    )
                    if args.minos:
                        row["m_minos_lo"] = f["m_minos_lo"]
                        row["m_minos_hi"] = f["m_minos_hi"]
                    rows.append(row)

                    for rng_key, val in nuis.items():
                        scales.append(
                            dict(
                                device=spec["device"],
                                module=mod_dir,
                                gain=gain,
                                test=f"{yk} vs {xk}",
                                excl="yes" if apply_ex else ("no" if has_bad else "-"),
                                range=rng_key,
                                bound_pct=100.0 * scale_sigma(rng_key) * np.sqrt(3.0),
                                delta_pct=100.0 * val,
                            )
                        )

    df = pd.DataFrame(rows)
    df_scales = pd.DataFrame(scales)
    df_poly = pd.DataFrame(poly_all)

    # Global summary tables
    df.to_csv(TAB_DIR / "linearity_summary.csv", index=False)
    if not df_scales.empty:
        df_scales.to_csv(TAB_DIR / "linearity_range_scales.csv", index=False)
    if not df_poly.empty:
        df_poly.to_csv(TAB_DIR / "linearity_poly_gls.csv", index=False)

    # Per-module tables
    if not df.empty:
        for mod_dir, sub_df in df.groupby("module", sort=False):
            mod_tab_dir = TAB_DIR / str(mod_dir)
            mod_tab_dir.mkdir(parents=True, exist_ok=True)
            sub_df.to_csv(mod_tab_dir / f"{mod_dir}_linearity_summary.csv", index=False)

            if not df_scales.empty:
                sub_sc = df_scales[df_scales["module"] == mod_dir]
                if not sub_sc.empty:
                    sub_sc.to_csv(mod_tab_dir / f"{mod_dir}_linearity_range_scales.csv", index=False)

            if not df_poly.empty:
                sub_pl = df_poly[df_poly["module"] == mod_dir]
                if not sub_pl.empty:
                    sub_pl.to_csv(mod_tab_dir / f"{mod_dir}_linearity_poly_gls.csv", index=False)

    plot_overview(df[df["excl"] != "no"], args.png)

    pd.set_option("display.width", 240, "display.max_columns", 30)
    print(f"\nLEVELS_PER_DIV: {LEVELS_PER_DIV} | Toys: {args.toys}")
    print(df.round(4).to_string(index=False))
    print(f"\nSaved global tables to: {TAB_DIR}")
    print(f"Saved per-module tables and figures under: {TAB_DIR}/<module>/ and {FIG_DIR}/<module>/")

    print("\nFlagged single-point anomalies:")
    for (fn, row), (col, reason) in EXCLUDE.items():
        print(f"  - {fn} row {row} ({col}): {reason}")


if __name__ == "__main__":
    main()
