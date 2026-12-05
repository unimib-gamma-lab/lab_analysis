"""
Exploratory benchmark of ALL 60 composite lineshape models in MODELS
(5 signals x 6 backgrounds x 2 step) on the 511 keV photopeak.

Uses the same dataset configuration (_config.py), physical mode (`peak_position()`),
and fit validity / resolution selection as the nominal pipeline.
"""

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import DEFAULT_SCINT, SCINT_CONFIG, get_context
from lab_compton.config import parse_filename
from lab_compton.maestro_reader import read_dir
from lab_compton.models import MODELS
from lab_compton.peak_finder import find_peak_candidates
from lab_compton.spectrum_fit import fit_peak

MODELS_TO_TRY = tuple(MODELS.keys())
SAVE_KW = dict(bbox_inches="tight", dpi=200)


def fit_all_combinations(ctx: dict, verbose_fits: bool = False) -> pd.DataFrame:
    cfg = ctx["cfg"]
    spectra = read_dir(ctx["data_dir"], pattern="*.Spe")
    exclude_set = set(cfg["exclude"])
    r_lo, r_hi = cfg["r_range"]
    ch0 = cfg["zero_channel"]
    ch0_err = cfg["zero_channel_err"]

    print(f"Found {len(spectra)} spectra, {len(MODELS_TO_TRY)} models")

    rows = []
    for name, s in spectra.items():
        if name in exclude_set or "bkg" in name.lower():
            continue

        key = parse_filename(name)
        if key is None:
            print(f"[skip] {name}: unparseable filename")
            continue
        V, G, S = key

        dead_pct = 100.0 * (1.0 - s.live / s.real) if (s.real and s.real > 0) else np.nan
        if cfg["dead_max"] is not None and np.isfinite(dead_pct) and dead_pct > cfg["dead_max"]:
            print(f"[skip] {name}: dead time {dead_pct:.1f}% > {cfg['dead_max']}%")
            continue

        cands = find_peak_candidates(
            s,
            mu_ref=cfg["mu_target"],
            min_channel=cfg["min_channel"],
            fit_half_fwhm=2.5,
            r_range=cfg["r_range"],
            zero_channel=ch0,
        )
        if not cands:
            print(f"[skip] {name}: no peak candidate found")
            continue

        w = cands[0]["window"]
        print(f"\n{name}  (V={V}, G={G:g}, S={S:g})  window={w}")

        for model in MODELS_TO_TRY:
            try:
                fit = fit_peak(s.channels, s.counts, window=w, model=model)
            except Exception as e:
                if verbose_fits:
                    print(f"  [{model:24s}] FAIL: {e}")
                continue

            if not fit.valid or fit.ndof <= 0:
                continue

            R, R_err = fit.peak_resolution(zero_channel=ch0, zero_channel_err=ch0_err)
            if not np.isfinite(R) or not (r_lo <= R <= r_hi):
                continue

            d_ndof = fit.deviance / fit.ndof
            x_pk, x_pk_err = fit.peak_position()

            rows.append({
                "name": name,
                "V": V,
                "G": G,
                "S": S,
                "model": model,
                "mu": x_pk,
                "mu_err": x_pk_err,
                "R": R,
                "R_err": R_err,
                "deviance": fit.deviance,
                "ndof": fit.ndof,
                "D_ndof": d_ndof,
                "valid": fit.valid,
                "n_params": len(fit.names),
                "aic": fit.deviance + 2.0 * len(fit.names),
            })
            if verbose_fits:
                print(f"  [{model:24s}] D/ndof={d_ndof:.2f}  R={100 * R:.3f}%")
        df = pd.DataFrame(rows)
        if not df.empty:
            df["delta_aic"] = df["aic"] - df.groupby("name")["aic"].transform("min")
    return df


def print_summary(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 80)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 80)

    n_files = df["name"].nunique()
    n_models = df["model"].nunique()
    print(f"\n{n_files} files, {n_models} models with valid 511 keV fit (total rows: {len(df)})")

    print("\n=== Median D/ndof per model (sorted) ===")
    med = df.groupby("model")["D_ndof"].agg(["median", "min", "max", "count"]).sort_values("median")
    print(med.round(3).to_string())

    print("\n=== Median R (%) and std per model ===")
    med_r = df.groupby("model")["R"].agg(["median", "std", "count"]).copy()
    med_r["median"] *= 100.0
    med_r["std"] *= 100.0
    med_r.columns = ["median_%", "std_%", "count"]
    print(med_r.loc[med.index].round(3).to_string())

    print("\n=== Best model per file (lowest D/ndof) ===")
    best = df.loc[df.groupby("name")["D_ndof"].idxmin()]
    for _, r in best.iterrows():
        print(
            f"  {r['name']:24s}  best: {r['model']:24s}  "
            f"D/ndof={r['D_ndof']:.3f}  R={100 * r['R']:.3f}%"
        )

    spread = (
        df.groupby("name")
        .agg(
            R_mean=("R", "mean"),
            R_spread=("R", lambda s: (s.max() - s.min()) / 2.0 if len(s) > 1 else np.nan),
            n_models=("R", "count"),
        )
        .reset_index()
    )
    spread["R_mean_pct"] = spread["R_mean"] * 100.0
    spread["R_spread_pct"] = spread["R_spread"] * 100.0
    spread["rel_%"] = (spread["R_spread"] / spread["R_mean"]) * 100.0

    print("\n=== R spread per file (max-min)/2 across all valid models ===")
    print(spread[["name", "R_mean_pct", "R_spread_pct", "rel_%", "n_models"]].to_string(index=False))
    print(
        f"\nMedian R_spread: {spread['R_spread_pct'].median():.4f}% "
        f"(relative: {spread['rel_%'].median():.3f}%)"
    )
    return spread


def make_plots(df: pd.DataFrame, spread: pd.DataFrame, fig_dir: Path, show: bool = True):
    # 1. Median D/ndof horizontal bar chart
    med = df.groupby("model")["D_ndof"].median().sort_values()
    n = len(med)

    fig, ax = plt.subplots(figsize=(8.5, max(4, 0.22 * n + 2)))
    y = np.arange(n)
    colors = ["green" if v < 1.1 else ("orange" if v < 1.5 else "red") for v in med.values]
    ax.barh(y, med.values, color=colors, alpha=0.75)
    ax.set_yticks(y)
    ax.set_yticklabels(med.index, fontsize=7)
    ax.axvline(1.0, color="black", ls="--", alpha=0.5, label="D/ndof = 1")
    ax.set_xlabel("Median D/ndof")
    ax.set_title("Median D/ndof per model (sorted)")
    ax.legend()
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(fig_dir / "model_comparison_D_ndof_median.pdf", **SAVE_KW)

    # 2. Heatmap D/ndof per (model, file)
    pv = df.pivot_table(index="model", columns="name", values="D_ndof", aggfunc="mean").loc[med.index]
    fig2, ax2 = plt.subplots(
        figsize=(max(8, 0.9 * len(pv.columns) + 3), max(6, 0.22 * len(pv.index) + 2))
    )
    im = ax2.imshow(pv.values, aspect="auto", cmap="RdYlGn_r", vmin=0.8, vmax=2.0)
    ax2.set_yticks(np.arange(len(pv.index)))
    ax2.set_yticklabels(pv.index, fontsize=6)
    ax2.set_xticks(np.arange(len(pv.columns)))
    ax2.set_xticklabels(pv.columns, rotation=45, ha="right", fontsize=7)

    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            if np.isfinite(v):
                ax2.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5)

    ax2.set_title("D/ndof per (model, file)")
    fig2.colorbar(im, ax=ax2, label="D/ndof")
    fig2.tight_layout()
    fig2.savefig(fig_dir / "model_comparison_D_ndof_heatmap.pdf", **SAVE_KW)

    # 3. R spread per file
    fig3, ax3 = plt.subplots(figsize=(12, 4.8))
    x = np.arange(len(spread))
    ax3.bar(x, spread["R_spread_pct"], color="steelblue", label="Per-file spread")
    ax3.axhline(
        spread["R_spread_pct"].median(), color="red", ls="--",
        label=f"Median = {spread['R_spread_pct'].median():.3f}%",
    )
    ax3.set_xticks(x)
    ax3.set_xticklabels(spread["name"], rotation=45, ha="right", fontsize=8)
    ax3.set_ylabel("R spread (%) — (max-min)/2 across all models")
    ax3.set_title("Exploratory R spread across all 60 models")
    ax3.legend()
    ax3.grid(alpha=0.3, axis="y")
    fig3.tight_layout()
    fig3.savefig(fig_dir / "model_comparison_R_spread.pdf", **SAVE_KW)

    if show:
        plt.show()
    else:
        plt.close("all")


def main():
    parser = argparse.ArgumentParser(description="Benchmark all 60 peak models on a dataset.")
    parser.add_argument("--scint", default=DEFAULT_SCINT, choices=list(SCINT_CONFIG))
    parser.add_argument("--verbose-fits", action="store_true")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    ctx = get_context(args.scint)
    ctx["tables_dir"].mkdir(parents=True, exist_ok=True)
    ctx["figures_dir"].mkdir(parents=True, exist_ok=True)

    df = fit_all_combinations(ctx, verbose_fits=args.verbose_fits)
    if df.empty:
        print("\nNo valid fits succeeded.")
        return

    out_all = ctx["tables_dir"] / "model_comparison_all.csv"
    df.to_csv(out_all, index=False)
    print(f"\nFull table saved to: {out_all}")

    spread = print_summary(df)
    spread.to_csv(ctx["tables_dir"] / "model_comparison_all_R_spread.csv", index=False)

    make_plots(df, spread, ctx["figures_dir"], show=not args.no_show)


if __name__ == "__main__":
    main()
