"""
Parallel Bayesian generative linearity analysis (NumPyro + JAX) across all
datasets and tests from `linearity_analysis.py`, with interactive display only
(no files or figures saved to disk).

Run without modifying your main environment:
  uv run --with numpyro --with jax --with matplotlib --with pandas --with PyQt6 \
      analysis/linearity/bayesian_linearity_all.py
"""

import argparse
import os
import re
from pathlib import Path
from types import SimpleNamespace

# MUST be set before importing JAX so XLA partitions the CPU into parallel host devices
N_CHAINS = min(4, os.cpu_count() or 1)
import numpyro

numpyro.enable_x64()
numpyro.set_host_device_count(N_CHAINS)

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS, Predictive, init_to_value

try:
    from lab_compton.linearity_core import mca_centroid
except ImportError:
    def mca_centroid(
        df: pd.DataFrame,
        ch1_col: str = "ch1",
        n1_col: str = "counts_ch1",
        n2_col: str = "counts_ch2",
        source_label: str = "",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ch1 = df[ch1_col].to_numpy(dtype=float)
        n1 = df[n1_col].fillna(0.0).to_numpy(dtype=float)
        n2 = df[n2_col].fillna(0.0).to_numpy(dtype=float)
        tot = n1 + n2
        p = np.where(tot > 0, n2 / tot, 0.0)
        ch_mean = ch1 + p
        sigma_bin = np.where(tot > 0, np.sqrt(p * (1.0 - p) / np.maximum(tot, 1.0)), 0.0)
        sigma_ch = np.sqrt(sigma_bin ** 2 + 1.0 / 12.0)
        return ch_mean, sigma_ch, sigma_bin


# ---------------------------------------------------------------------------
# Configuration (aligned with `linearity_analysis.py`)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "Linearity"
GLS_SUMMARY_CSV = PROJECT_ROOT / "results" / "tables" / "linearity" / "linearity_summary.csv"

LEVELS_PER_DIV = 25          # RS PRO IDS2204E 8-bit ADC: 25 codes/div (LSB = 0.04 div)
SCALE_BOUND_DEFAULT = 0.03   # +/-3% DC vertical gain accuracy (>= 2 mV/div)
SCALE_BOUND_1MV = 0.05       # +/-5% DC vertical gain accuracy (1 mV/div)

EXCLUDE = {
    ("TISCA_PULSER_LINEARITY.csv", 2): ("in", "v_nom = 304/308 mV misread"),
    ("PREAMP_CAEN_linearity.csv", 4): ("out", "v_gain = 3078/3080 mV misread"),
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


# ---------------------------------------------------------------------------
# Data Extraction
# ---------------------------------------------------------------------------
def scope_quantity(df: pd.DataFrame, c1: str, c2: str, div_col: str, label: str) -> SimpleNamespace:
    n = df[[c1, c2]].notna().sum(axis=1).to_numpy()
    val = df[[c1, c2]].mean(axis=1).to_numpy(copy=True)
    div = df[div_col].to_numpy(dtype=float)
    lsb = div / LEVELS_PER_DIV
    sig = np.sqrt((lsb ** 2 / 12.0) / np.maximum(n, 1))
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
            val = sub[cols[0]].to_numpy(dtype=float)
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


def encode_ranges(rng: np.ndarray | None) -> tuple[np.ndarray | None, np.ndarray | None, list[str]]:
    if rng is None:
        return None, None, []
    unique_ranges = sorted(set(rng), key=lambda s: int(s.split("@")[1]))
    idx = np.array([unique_ranges.index(lbl) for lbl in rng], dtype=int)
    bounds = np.array(
        [
            SCALE_BOUND_1MV if int(lbl.split("@")[1]) <= 1 else SCALE_BOUND_DEFAULT
            for lbl in unique_ranges
        ],
        dtype=float,
    )
    return idx, bounds, unique_ranges


# ---------------------------------------------------------------------------
# Generative Bayesian Model (General: Scope/MCA/Dial on Either Axis)
# ---------------------------------------------------------------------------
def linearity_model(
    x_obs,
    sx,
    rx_idx,
    bounds_x,
    y_obs,
    sy,
    ry_idx,
    bounds_y,
    x_min: float,
    x_max: float,
    m_scale: float,
    q_scale: float,
    has_sx: bool,
):
    m = numpyro.sample("m", dist.Normal(0.0, m_scale))
    q = numpyro.sample("q", dist.Normal(0.0, q_scale))

    has_rx = bounds_x is not None and len(bounds_x) > 0
    has_ry = bounds_y is not None and len(bounds_y) > 0

    if has_rx:
        with numpyro.plate("ranges_x", len(bounds_x)):
            a_r = numpyro.sample("a_r", dist.Uniform(-bounds_x, bounds_x))
    if has_ry:
        with numpyro.plate("ranges_y", len(bounds_y)):
            b_r = numpyro.sample("b_r", dist.Uniform(-bounds_y, bounds_y))

    n_pts = len(sy)
    with numpyro.plate("data", n_pts):
        if has_sx:
            x_true = numpyro.sample("x_true", dist.Uniform(x_min, x_max))
            x_mean = x_true * (1.0 + a_r[rx_idx]) if has_rx else x_true
            numpyro.sample("x_obs", dist.Normal(x_mean, sx), obs=x_obs)
        else:
            x_true = x_obs

        y_true = m * x_true + q
        y_mean = y_true * (1.0 + b_r[ry_idx]) if has_ry else y_true
        numpyro.sample("y_obs", dist.Normal(y_mean, sy), obs=y_obs)


# ---------------------------------------------------------------------------
# Vectorized INL & Diagnostics
# ---------------------------------------------------------------------------
def batch_inl_pct(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute INL (% FS) relative to unweighted OLS line for batch (S, N)."""
    xm = x - x.mean(axis=1, keepdims=True)
    ym = y - y.mean(axis=1, keepdims=True)
    m = np.sum(xm * ym, axis=1) / np.sum(xm ** 2, axis=1)
    q = y.mean(axis=1) - m * x.mean(axis=1)
    res = y - (m[:, None] * x + q[:, None])
    fs = np.ptp(y, axis=1)
    return 100.0 * np.max(np.abs(res), axis=1) / fs


def max_rhat_from_mcmc(mcmc: MCMC) -> float:
    from numpyro.diagnostics import summary

    stats = summary(mcmc.get_samples(group_by_chain=True))
    rhats = [float(np.nanmax(v["r_hat"])) for v in stats.values() if "r_hat" in v]
    return max(rhats) if rhats else np.nan


def run_bayesian_test(
    qx: SimpleNamespace,
    qy: SimpleNamespace,
    rng_key: jax.Array,
    num_warmup: int,
    num_samples: int,
) -> dict | None:
    ok = np.isfinite(qx.val) & np.isfinite(qy.val)
    if ok.sum() < 3:
        return None

    x, sx = qx.val[ok], qx.sig[ok]
    y, sy = qy.val[ok], qy.sig[ok]
    rx_idx, bounds_x, _ = encode_ranges(qx.rng[ok] if qx.rng is not None else None)
    ry_idx, bounds_y, _ = encode_ranges(qy.rng[ok] if qy.rng is not None else None)

    has_sx = bool(np.any(sx > 0))
    m_init, q_init = np.polyfit(x, y, 1)
    m_scale = max(50.0, 5.0 * abs(float(m_init)))
    q_scale = max(500.0, 2.0 * float(np.max(np.abs(y))))
    x_span = float(np.ptp(x))
    x_min = min(0.0, float(np.min(x)) - 0.2 * x_span)
    x_max = float(np.max(x)) + 0.3 * max(x_span, 1.0)

    init_vals = {
        "m": jnp.array(float(m_init)),
        "q": jnp.array(float(q_init)),
    }
    if has_sx:
        init_vals["x_true"] = jnp.array(x)
    if bounds_x is not None:
        init_vals["a_r"] = jnp.zeros_like(bounds_x)
    if bounds_y is not None:
        init_vals["b_r"] = jnp.zeros_like(bounds_y)

    model_kwargs = dict(
        sx=jnp.array(sx),
        rx_idx=jnp.array(rx_idx) if rx_idx is not None else None,
        bounds_x=jnp.array(bounds_x) if bounds_x is not None else None,
        sy=jnp.array(sy),
        ry_idx=jnp.array(ry_idx) if ry_idx is not None else None,
        bounds_y=jnp.array(bounds_y) if bounds_y is not None else None,
        x_min=x_min,
        x_max=x_max,
        m_scale=m_scale,
        q_scale=q_scale,
        has_sx=has_sx,
    )

    kernel = NUTS(
        linearity_model,
        target_accept_prob=0.9,
        init_strategy=init_to_value(values=init_vals),
    )
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=N_CHAINS,
        chain_method="parallel",
        progress_bar=False,
    )
    k_mcmc, k_ppc = jax.random.split(rng_key)
    mcmc.run(k_mcmc, x_obs=jnp.array(x), y_obs=jnp.array(y), **model_kwargs)

    samples = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    m_post, q_post = samples["m"], samples["q"]
    n_div = int(np.sum(np.asarray(mcmc.get_extra_fields()["diverging"])))
    rhat_max = max_rhat_from_mcmc(mcmc)

    # Posterior Predictive Check (PPC)
    ppc = Predictive(linearity_model, posterior_samples=mcmc.get_samples())
    ppc_draws = ppc(
        k_ppc,
        x_obs=None if has_sx else jnp.array(x),
        y_obs=None,
        **model_kwargs,
    )
    x_rep = np.asarray(ppc_draws["x_obs"]) if has_sx else np.broadcast_to(x[None, :], (len(m_post), len(x)))
    y_rep = np.asarray(ppc_draws["y_obs"])

    inl_obs = float(batch_inl_pct(x[None, :], y[None, :])[0])
    inl_rep = batch_inl_pct(x_rep, y_rep)
    ppc95 = float(np.quantile(inl_rep, 0.95))
    p_inl = float(np.mean(inl_rep >= inl_obs))

    return dict(
        n=int(ok.sum()),
        m_mean=float(m_post.mean()),
        m_std=float(m_post.std()),
        m_q16=float(np.quantile(m_post, 0.16)),
        m_q84=float(np.quantile(m_post, 0.84)),
        q_mean=float(q_post.mean()),
        q_std=float(q_post.std()),
        INL_pct=inl_obs,
        PPC95_pct=ppc95,
        p_INL=p_inl,
        max_rhat=rhat_max,
        n_div=n_div,
        verdict="excess INL" if inl_obs > ppc95 else "within PPC",
    )


# ---------------------------------------------------------------------------
# Interactive Overview Plot (No Disk Output)
# ---------------------------------------------------------------------------
def show_overview(df: pd.DataFrame) -> None:
    has_gls = GLS_SUMMARY_CSV.exists()
    ncols = 2 if has_gls else 1
    fig, axes = plt.subplots(
        1,
        ncols,
        figsize=(13.5 if has_gls else 9.5, max(5.0, 0.36 * len(df))),
        sharey=True,
        gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.08} if has_gls else None,
    )
    ax1 = axes[0] if has_gls else axes

    labels = [
        f"{r.device} [{r.gain}] {r.test}" + (" (clean)" if r.excl == "yes" else "")
        for r in df.itertuples()
    ]
    y = np.arange(len(df))
    colors = ["#d62728" if v == "excess INL" else "#2ca02c" for v in df["verdict"]]

    ax1.barh(y, df["INL_pct"], color=colors, alpha=0.85, height=0.62, label="Observed INL")
    ax1.plot(df["PPC95_pct"], y, "k|", ms=13, mew=2.0, label="Bayesian PPC 95% threshold")
    ax1.set_yticks(y, labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Integral Non-Linearity [% full scale]")
    ax1.set_title(f"Bayesian HMC Linearity Overview ({N_CHAINS} parallel chains)", fontweight="bold")
    ax1.grid(axis="x", alpha=0.3, linestyle="--")
    ax1.legend(loc="lower right", fontsize=8.5)

    if has_gls:
        ax2 = axes[1]
        gls = pd.read_csv(GLS_SUMMARY_CSV)
        merged = df.merge(gls, on=["device", "gain", "test", "excl"], how="left", suffixes=("_bayes", "_gls"))
        rel_diff = 100.0 * (merged["m_mean"] - merged["m"]) / merged["m"]
        rel_err_b = 100.0 * merged["m_std"] / merged["m"]
        rel_err_g = 100.0 * merged["err_m"] / merged["m"]

        ax2.axvline(0.0, color="k", lw=0.9)
        ax2.errorbar(
            rel_diff,
            y - 0.14,
            xerr=rel_err_b,
            fmt="o",
            color="#1f77b4",
            ms=4.5,
            capsize=2.5,
            label="Bayesian HMC ($\\pm 1\\sigma$)",
        )
        ax2.errorbar(
            np.zeros_like(y, dtype=float),
            y + 0.14,
            xerr=rel_err_g,
            fmt="s",
            color="#ff7f0e",
            ms=4.0,
            capsize=2.5,
            label="Woodbury GLS ($\\pm 1\\sigma$)",
        )
        ax2.set_xlabel("Relative Slope Difference $(m_{\\mathrm{Bayes}} - m_{\\mathrm{GLS}})/m_{\\mathrm{GLS}}$ [%]")
        ax2.set_title("Slope Agreement: HMC vs GLS", fontweight="bold")
        ax2.grid(axis="x", alpha=0.3, linestyle="--")
        ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel Bayesian linearity check across all datasets.")
    parser.add_argument("--device", default="all", help="Filter by device name substring (e.g. CAEN, PREAMP).")
    parser.add_argument("--warmup", type=int, default=800, help="NUTS warmup steps per chain.")
    parser.add_argument("--samples", type=int, default=1500, help="NUTS posterior samples per chain.")
    parser.add_argument("--include-raw", action="store_true", help="Also run uncleaned (excl=no) outlier datasets.")
    parser.add_argument("--include-dial", action="store_true", help="Also fit vs pulser dial.")
    args = parser.parse_args()

    print(f"Running NumPyro NUTS with {N_CHAINS} parallel host CPU devices (x64 enabled)...")
    rng_key = jax.random.PRNGKey(42)
    rows = []

    for spec in DATASETS:
        if args.device != "all" and args.device.lower() not in spec["device"].lower():
            continue
        path = DATA_DIR / spec["file"]
        if not path.exists():
            continue

        has_bad = any(f == spec["file"] for (f, _) in EXCLUDE)
        ex_modes = ([True, False] if args.include_raw else [True]) if has_bad else [False]

        test_list = list(BASE_TESTS[spec["kind"]])
        if args.include_dial and spec["kind"] in DIAL_TESTS:
            test_list.extend(DIAL_TESTS[spec["kind"]])

        for apply_ex in ex_modes:
            for gain, sub in iter_groups(spec):
                q = build_quantities(sub, spec, apply_ex)
                for xk, yk in test_list:
                    rng_key, subkey = jax.random.split(rng_key)
                    excl_lbl = "yes" if apply_ex else ("no" if has_bad else "-")
                    print(f"  Sampling {spec['device']:15s} [{str(gain):6s}] {yk} vs {xk} (excl={excl_lbl})...")

                    res = run_bayesian_test(q[xk], q[yk], subkey, args.warmup, args.samples)
                    if res is None:
                        continue

                    rows.append(
                        dict(
                            device=spec["device"],
                            gain=gain,
                            test=f"{yk} vs {xk}",
                            excl=excl_lbl,
                            **res,
                        )
                    )

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 240, "display.max_columns", 20)
    print("\n=== BAYESIAN HMC LINEARITY SUMMARY (ALL DATASETS) ===")
    print(df.round(4).to_string(index=False))

    if not df.empty:
        show_overview(df)


if __name__ == "__main__":
    main()
