"""
Evaluate window and lineshape-model systematic uncertainties on the 511 keV
resolution scan using the exact same dataset configuration and cuts as
`run_optimization.py`, attach total uncertainties to `scan_fits.csv`,
and propagate variants to R(V) curve optima (V_opt, R_opt).
"""

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import DEFAULT_SCINT, SCINT_CONFIG, get_context
from lab_compton.systematics import (
    attach_systematics,
    combine_systematics,
    curve_systematics,
    model_systematics,
    print_systematics,
    window_systematics,
)


def plot_uncertainty_breakdown(df_merged: pd.DataFrame, scint: str, out_path: Path):
    """Compare statistical, window, model, and total uncertainty on R per spectrum."""
    sub = df_merged[df_merged["valid"]].dropna(subset=["R", "R_err"]).sort_values(["G", "S", "V"])
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(max(10, 0.45 * len(sub)), 4.6))
    x = np.arange(len(sub))

    ax.plot(x, 100.0 * sub["R_err"], "o-", color="steelblue", label="Statistical σ_stat")
    if "syst_window" in sub.columns:
        ax.plot(x, 100.0 * sub["syst_window"], "s--", color="darkorange", label="Window syst.")
    if "syst_model" in sub.columns:
        ax.plot(x, 100.0 * sub["syst_model"], "^--", color="seagreen", label="Model syst.")
    if "R_tot_err" in sub.columns:
        ax.plot(x, 100.0 * sub["R_tot_err"], "D-", color="crimson", lw=1.8, label="Total σ_tot")

    ax.set_xticks(x)
    ax.set_xticklabels(sub["name"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Absolute uncertainty on R (% points)")
    ax.set_title(f"Resolution uncertainty budget — {scint}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run window + model systematics on a dataset.")
    parser.add_argument("--scint", default=DEFAULT_SCINT, choices=list(SCINT_CONFIG))
    parser.add_argument("--shaping", type=float, default=None, help="Optional shaping filter (e.g. 0.5 or 1.0)")
    args = parser.parse_args()

    ctx = get_context(args.scint)
    cfg = ctx["cfg"]
    tables_dir = ctx["tables_dir"]
    figures_dir = ctx["figures_dir"]
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    load_kw = dict(
        mu_ref=cfg["mu_target"],
        shaping=args.shaping,
        min_channel=cfg["min_channel"],
        dead_max=cfg["dead_max"],
        zero_channel=cfg["zero_channel"],
        zero_channel_err=cfg["zero_channel_err"],
        r_range=cfg["r_range"],
        max_d_ndof=cfg["max_d_ndof"],
        exclude=cfg["exclude"],
    )

    print(f"=== Systematics study: {ctx['scint']} (mode={cfg['mode']}) ===")
    df_w, sp_w = window_systematics(ctx["data_dir"], **load_kw)
    df_m, sp_m = model_systematics(ctx["data_dir"], **load_kw)

    print_systematics(sp_w, "Window systematics (fit_half_fwhm)")
    print_systematics(sp_m, "Model systematics (plausible lineshapes)")

    combined = combine_systematics(sp_w, sp_m)
    print_systematics(combined, "Combined systematics (quadrature)")

    df_w.to_csv(tables_dir / "systematics_window_variants.csv", index=False)
    df_m.to_csv(tables_dir / "systematics_model_variants.csv", index=False)
    combined.to_csv(tables_dir / "systematics_combined.csv", index=False)

    # Attach total errors onto nominal scan_fits.csv if already generated
    nominal_csv = tables_dir / "scan_fits.csv"
    if nominal_csv.exists():
        df_nom = pd.read_csv(nominal_csv)
        df_tot = attach_systematics(df_nom, combined)
        out_tot = tables_dir / "scan_fits_with_syst.csv"
        df_tot.to_csv(out_tot, index=False)
        print(f"\nAttached total uncertainties to: {out_tot}")
        plot_uncertainty_breakdown(df_tot, ctx["scint"], figures_dir / "systematics_breakdown.pdf")

    # Propagate systematics onto fitted R(V) curve optima
    print("\n=== Propagation to R(V) curve minima ===")
    if cfg["mode"] == "fixed_channel":
        _, sum_w = curve_systematics(df_w, "fit_half_fwhm", shaping=args.shaping, model="pmt")
        _, sum_m = curve_systematics(df_m, "model", shaping=args.shaping, model="pmt")

        v_syst = float(np.hypot(sum_w["V_opt_spread"], sum_m["V_opt_spread"]))
        r_syst = float(np.hypot(sum_w["R_opt_spread"], sum_m["R_opt_spread"]))
        curve_df = pd.DataFrame([
            sum_w,
            sum_m,
            {
                "variant_col": "combined_quadrature",
                "model": "pmt",
                "n_valid_variants": min(sum_w["n_valid_variants"], sum_m["n_valid_variants"]),
                "V_opt_mean": np.nanmean([sum_w["V_opt_mean"], sum_m["V_opt_mean"]]),
                "V_opt_spread": v_syst,
                "R_opt_mean": np.nanmean([sum_w["R_opt_mean"], sum_m["R_opt_mean"]]),
                "R_opt_spread": r_syst,
                "R_opt_iqr2": float(np.hypot(sum_w["R_opt_iqr2"], sum_m["R_opt_iqr2"])),
            },
        ])
        print(curve_df.to_string(index=False))
        curve_df.to_csv(tables_dir / "curve_systematics_summary.csv", index=False)
    else:
        group_rows = []
        ok_w = df_w[df_w["valid"]]
        for (g, s_val), _ in ok_w.groupby(["G", "S"], sort=True):
            try:
                _, sw = curve_systematics(df_w, "fit_half_fwhm", gain=g, shaping=s_val, model="pmt")
                _, sm = curve_systematics(df_m, "model", gain=g, shaping=s_val, model="pmt")
                group_rows.append({
                    "G": g,
                    "S": s_val,
                    "V_opt_syst_win": sw["V_opt_spread"],
                    "V_opt_syst_mod": sm["V_opt_spread"],
                    "V_opt_syst_tot": float(np.hypot(sw["V_opt_spread"], sm["V_opt_spread"])),
                    "R_opt_syst_win": sw["R_opt_spread"],
                    "R_opt_syst_mod": sm["R_opt_spread"],
                    "R_opt_syst_tot": float(np.hypot(sw["R_opt_spread"], sm["R_opt_spread"])),
                })
            except ValueError:
                continue

        if group_rows:
            g_df = pd.DataFrame(group_rows)
            print(g_df.to_string(index=False))
            g_df.to_csv(tables_dir / "curve_systematics_by_group.csv", index=False)
        else:
            print("[info] No (G, S) group had enough valid points for curve_systematics.")


if __name__ == "__main__":
    main()
