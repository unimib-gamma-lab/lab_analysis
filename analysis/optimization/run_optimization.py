"""
Unified HV / Gain / Shaping optimization pipeline.
Supports both independent (G, V) grid scans (`mode="grid"`) and
iso-channel scans (`mode="fixed_channel"`).
"""

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import DEFAULT_MODEL, DEFAULT_SCINT, SCINT_CONFIG, get_context
from lab_compton.maestro_reader import read_dir
from lab_compton.resolution_scan import (
    best_setting,
    fit_curve,
    fit_groups,
    fit_surface,
    load_scan,
)
from lab_compton.scan_plotting import (
    plot_groups,
    plot_mu_vs_V,
    plot_optimum_map,
    plot_R_vs_G,
    plot_surface,
    print_group_summary,
    print_summary_R_vs_G,
)
from lab_compton.spectrum_fit import fit_peak


def save_single_fit_diagnostic(
    spectrum,
    row,
    out_path,
    *,
    model=DEFAULT_MODEL,
    min_channel=40,
    mu_target=None,
):
    """Refit on the selected window and save full-spectrum + zoom + residuals PDF."""
    win = (int(row["win_lo"]), int(row["win_hi"]))
    fit = fit_peak(spectrum.channels, spectrum.counts, window=win, model=model)
    comp = fit.components(n_points=400)

    fig = plt.figure(figsize=(13.5, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.0], height_ratios=[3, 1])

    ax_full = fig.add_subplot(gs[:, 0])
    ax_fit = fig.add_subplot(gs[0, 1])
    ax_res = fig.add_subplot(gs[1, 1], sharex=ax_fit)

    # Left panel: full spectrum + selected window
    mask = spectrum.channels >= min_channel
    ax_full.step(
        spectrum.channels[mask],
        spectrum.counts[mask],
        where="mid",
        color="steelblue",
        lw=1.0,
        label="Spectrum",
    )
    ax_full.axvspan(win[0], win[1], color="tab:green", alpha=0.20, label=f"Fit window {win}")
    ax_full.axvline(row["mu"], color="tab:green", ls="--", lw=1.2)
    if mu_target is not None and np.isfinite(mu_target):
        ax_full.axvline(mu_target, color="crimson", ls=":", lw=1.1, label=f"Target {mu_target:.0f}")
    ax_full.set_xlabel("Channel")
    ax_full.set_ylabel("Counts")
    ax_full.set_title(
        f"{row['name']}  (dead={row['dead_pct']:.1f}%, rate={row['rate_hz']:.0f} Hz)",
        fontsize=9.5,
    )
    ax_full.legend(fontsize=8)
    ax_full.grid(alpha=0.3)

    # Top-right panel: peak fit and components
    ax_fit.errorbar(
        fit.channels,
        fit.counts,
        yerr=np.sqrt(np.maximum(fit.counts, 1.0)),
        fmt="o",
        ms=3.2,
        capsize=2,
        color="steelblue",
        label="Data",
    )
    ax_fit.plot(comp["x"], comp["signal"], "--", color="seagreen", lw=1.5, label="Signal")
    ax_fit.plot(comp["x"], comp["background"], ":", color="firebrick", lw=1.5, label="Background")
    if np.any(comp["step"] > 0):
        ax_fit.plot(comp["x"], comp["step"], "-.", color="gray", lw=1.3, label="Compton step")
    ax_fit.plot(comp["x"], comp["total"], "-", color="darkorange", lw=1.9, label="Total fit")
    ax_fit.set_ylabel("Counts")
    d_ndof = row["deviance"] / row["ndof"] if row["ndof"] > 0 else np.nan
    ax_fit.set_title(
        f"peak={row['mu']:.2f}±{row['mu_err']:.2f} | "
        f"R={100 * row['R']:.2f}%±{100 * row['R_err']:.2f}% | "
        f"D/ndof={d_ndof:.2f}",
        fontsize=9.5,
    )
    ax_fit.legend(fontsize=8)
    ax_fit.grid(alpha=0.3)
    plt.setp(ax_fit.get_xticklabels(), visible=False)

    # Bottom-right panel: normalized residuals
    ax_res.axhline(0, color="k", lw=0.7)
    ax_res.axhline(2, color="gray", ls=":", lw=0.7)
    ax_res.axhline(-2, color="gray", ls=":", lw=0.7)
    ax_res.bar(fit.channels, fit.residuals(), width=0.9, color="steelblue")
    ax_res.set_xlabel("Channel")
    ax_res.set_ylabel("Residuals (σ)")
    ax_res.set_ylim(-4, 4)
    ax_res.grid(alpha=0.3)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fixed_mu_scan(valid_df, mu_target, tol, curve_pmt=None, curve_par=None):
    """Diagnostic figure for iso-channel scans: R(V) curve + peak drift mu - mu_target."""
    sub = valid_df.dropna(subset=["V", "G", "mu", "R", "R_err"]).copy()
    if sub.empty:
        return None

    sub["delta_mu"] = sub["mu"] - mu_target
    sub["on_target"] = sub["delta_mu"].abs() <= tol

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    off, on = sub[~sub["on_target"]], sub[sub["on_target"]]
    if not off.empty:
        ax.errorbar(
            off["V"], 100.0 * off["R"], yerr=100.0 * off["R_err"],
            fmt="o", capsize=3, color="lightslategray", alpha=0.75,
            label=f"|μ - {mu_target:.0f}| > {tol:.0f} ch",
        )
    if not on.empty:
        on_sorted = on.sort_values("V")
        ax.errorbar(
            on_sorted["V"], 100.0 * on_sorted["R"], yerr=100.0 * on_sorted["R_err"],
            fmt="o", capsize=3, color="seagreen", zorder=5,
            label=f"On target μ ≈ {mu_target:.0f} (±{tol:.0f} ch)",
        )
        for _, r in on_sorted.iterrows():
            ax.annotate(
                f"G_eff={r['G']:g}\nμ={r['mu']:.0f}",
                (r["V"], 100.0 * r["R"]),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8,
            )

    for cf, color, ls, name in (
        (curve_pmt, "seagreen", "-", "PMT model"),
        (curve_par, "darkorange", "--", "Parabola"),
    ):
        if cf is not None and cf.valid and len(cf.V_data) >= 2:
            v_grid = np.linspace(cf.V_data.min(), cf.V_data.max(), 300)
            m = cf.minimum()
            v_opt, r_opt = m["V_opt"], m["R_opt"]
            ax.plot(
                v_grid, 100.0 * cf.eval(v_grid), ls=ls, color=color, lw=1.9, zorder=4,
                label=f"{name} (V0={v_opt:.1f} V, R0={100 * r_opt:.2f}%)",
            )
            if np.isfinite(v_opt):
                ax.axvline(v_opt, color=color, ls=":", lw=1.1, alpha=0.7)

    ax.set_xlabel("HV V (V)")
    ax.set_ylabel("Resolution R (%)")
    ax.set_title("R vs HV (iso-channel scan)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    sc = ax2.scatter(
        sub["V"], sub["delta_mu"], c=np.log10(sub["G"]),
        s=75, cmap="viridis", edgecolor="k", zorder=5,
    )
    plt.colorbar(sc, ax=ax2, label="log10(G_eff)")
    ax2.axhline(0, color="crimson", ls="--", lw=1.2, label=f"Target μ = {mu_target:.0f}")
    ax2.axhspan(-tol, tol, color="seagreen", alpha=0.12, label=f"±{tol:.0f} ch")
    ax2.set_xlabel("HV V (V)")
    ax2.set_ylabel(f"μ - {mu_target:.0f} (channels)")
    ax2.set_title("Peak position stability")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description="Run HV/gain/shaping resolution optimization.")
    parser.add_argument("--scint", default=DEFAULT_SCINT, choices=list(SCINT_CONFIG))
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Nominal lineshape model")
    parser.add_argument("--shaping", type=float, default=None, help="Optional shaping filter (e.g. 0.5 or 1.0)")
    parser.add_argument("--no-fit-plots", action="store_true", help="Skip saving per-spectrum fit PDFs")
    parser.add_argument("--no-show", action="store_true", help="Save outputs without opening GUI windows")
    args = parser.parse_args()

    ctx = get_context(args.scint)
    cfg = ctx["cfg"]
    tables_dir = ctx["tables_dir"]
    figures_dir = ctx["figures_dir"]
    fits_fig_dir = ctx["fits_fig_dir"]

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    mode = cfg["mode"]
    mu_target = cfg["mu_target"]
    mu_tol = cfg["mu_tol"]

    print(f"=== Analysis: {ctx['scint']} (mode={mode}, model={args.model}, shaping={args.shaping}) ===")
    df = load_scan(
        ctx["data_dir"],
        mu_ref=mu_target,
        shaping=args.shaping,
        model=args.model,
        min_channel=cfg["min_channel"],
        dead_max=cfg["dead_max"],
        zero_channel=cfg["zero_channel"],
        zero_channel_err=cfg["zero_channel_err"],
        r_range=cfg["r_range"],
        max_d_ndof=cfg["max_d_ndof"],
        exclude=cfg["exclude"],
        verbose=True,
    )

    scan_csv = tables_dir / "scan_fits.csv"
    df.to_csv(scan_csv, index=False)
    print(f"Saved scan table to: {scan_csv}")

    valid_df = df[df["valid"]].copy()
    if valid_df.empty:
        print("No valid spectra found.")
        return

    valid_df["R_pct"] = 100.0 * valid_df["R"]
    valid_df["R_err_pct"] = 100.0 * valid_df["R_err"]
    valid_df["D_ndof"] = np.where(
        valid_df["ndof"] > 0, valid_df["deviance"] / valid_df["ndof"], np.nan
    )

    print("\n=== Valid spectra (sorted by ascending R) ===")
    cols = ["name", "G", "S", "V", "mu", "R_pct", "R_err_pct", "D_ndof", "dead_pct"]
    if mu_target is not None:
        valid_df["delta_mu"] = valid_df["mu"] - mu_target
        cols.insert(5, "delta_mu")
    print(valid_df.sort_values("R")[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    if mode == "fixed_channel":
        print("\n=== Fit R(V) on iso-channel scan ===")
        curve_pmt, curve_par = None, None
        curve_rows = []
        for m_name in ("pmt", "parabola"):
            try:
                cf = fit_curve(df, model=m_name)
                if m_name == "pmt":
                    curve_pmt = cf
                else:
                    curve_par = cf
                curve_rows.append(cf.minimum())
                try:
                    best_setting(cf, require_in_range=True)
                except ValueError:
                    best_setting(cf, require_in_range=False)
            except ValueError as e:
                print(f"[info] '{m_name}' fit unavailable ({e})")

        if curve_rows:
            pd.DataFrame(curve_rows).to_csv(tables_dir / "iso_channel_fit_summary.csv", index=False)
        best_setting(df, method="data")

        fig_fixed = plot_fixed_mu_scan(
            valid_df, mu_target=mu_target, tol=mu_tol, curve_pmt=curve_pmt, curve_par=curve_par
        )
        if fig_fixed is not None:
            fig_fixed.savefig(figures_dir / "fixed_mu_scan.pdf", bbox_inches="tight")

    else:
        results, summary = fit_groups(df, min_points=4)
        print_group_summary(summary)
        print_summary_R_vs_G(df)
        summary.to_csv(tables_dir / "group_summary.csv", index=False)

        print("\n=== Optimal setting selection (1D per group) ===")
        try:
            best_setting(summary, method="pmt", require_in_range=True)
        except ValueError as e:
            print(f"[info] In-range PMT optimum unavailable ({e})")
        best_setting(summary, method="data")

        if results:
            fig_r_v, _ = plot_groups(results, summary)
            fig_r_v.savefig(figures_dir / "R_vs_V.pdf", bbox_inches="tight")

        if summary["G"].nunique() >= 2 and summary["S"].nunique() >= 2:
            ax_map = plot_optimum_map(summary, method="pmt", value="R")
            ax_map.figure.savefig(figures_dir / "optimum_map.pdf", bbox_inches="tight")

        try:
            surf = fit_surface(df, min_points=5, include_cross=False)
            pd.DataFrame([surf.minimum()]).to_csv(tables_dir / "gv_surface_summary.csv", index=False)
            try:
                best_setting(surf, require_in_range=True)
            except ValueError:
                best_setting(surf, require_in_range=False)
            ax_surf = plot_surface(surf)
            ax_surf.figure.savefig(figures_dir / "R_vs_GV_surface.pdf", bbox_inches="tight")
        except ValueError as e:
            print(f"[info] 2D R(G, V) surface fit skipped ({e})")

    ax_r_g = plot_R_vs_G(df)
    ax_r_g.figure.savefig(figures_dir / "R_vs_G.pdf", bbox_inches="tight")

    fig_mu_v, _ = plot_mu_vs_V(df)
    fig_mu_v.savefig(figures_dir / "mu_vs_V.pdf", bbox_inches="tight")

    if not args.no_fit_plots:
        fits_fig_dir.mkdir(parents=True, exist_ok=True)
        spectra = read_dir(ctx["data_dir"])
        for _, row in valid_df.iterrows():
            name = row["name"]
            if name in spectra:
                save_single_fit_diagnostic(
                    spectra[name],
                    row,
                    fits_fig_dir / f"{name}.pdf",
                    model=args.model,
                    min_channel=cfg["min_channel"],
                    mu_target=mu_target,
                )
        print(f"Saved {len(valid_df)} single-fit PDFs to: {fits_fig_dir}")

    if not args.no_show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
