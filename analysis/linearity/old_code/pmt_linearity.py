"""
PMT + amplifier gain-law characterization:
    log(mu - ch0) = c + alpha * log(V) + beta * log(G_eff)

Fits each shaping time S separately (unless --pool-shaping is passed),
propagates zero_channel_err and full fit covariance onto V(G_eff) predictions,
and checks for anode/amplifier saturation via pulls vs mu_net.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from iminuit import Minuit

import lab_compton.parameters as par
from lab_compton.config import parse_run
from lab_compton.resolution_scan import load_scan

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def fit_gain_law_group(
    sub: pd.DataFrame,
    *,
    zero_channel: float = 0.0,
    zero_channel_err: float = 0.0,
    syst_floor: float = 1.5e-2,
    mu_target: float = 1680.0,
):
    """Fit log(mu - ch0) = c + alpha*log(V) + beta*log(G_eff) on one shaping group."""
    V = sub["V"].to_numpy(dtype=float)
    G = sub["G"].to_numpy(dtype=float)
    mu_net = sub["mu"].to_numpy(dtype=float) - float(zero_channel)
    mu_err = sub["mu_err"].to_numpy(dtype=float)

    log_V = np.log(V)
    log_G = np.log(G)
    y = np.log(mu_net)

    y_err_stat = np.hypot(mu_err, float(zero_channel_err)) / mu_net
    y_err = np.hypot(y_err_stat, float(syst_floor))

    def chi2(c, alpha, beta):
        pred = c + alpha * log_V + beta * log_G
        return float(np.sum(((y - pred) / y_err) ** 2))

    c0 = float(np.mean(y) - 6.0 * np.mean(log_V) - 1.0 * np.mean(log_G))
    m = Minuit(chi2, c=c0, alpha=6.0, beta=1.0)
    m.limits["alpha"] = (0.0, 20.0)
    m.limits["beta"] = (0.0, 5.0)
    m.strategy = 2
    m.migrad()
    m.hesse()

    if not m.valid:
        raise RuntimeError(f"Gain-law fit failed to converge: {m.fmin}")

    c = float(m.values["c"])
    alpha = float(m.values["alpha"])
    beta = float(m.values["beta"])
    dc = float(m.errors["c"])
    dalpha = float(m.errors["alpha"])
    dbeta = float(m.errors["beta"])
    cov = np.array(m.covariance, dtype=float) if m.covariance is not None else None

    chi2_val = float(m.fval)
    ndof = len(sub) - 3
    chi2_ndof = chi2_val / ndof if ndof > 0 else np.nan
    pred = c + alpha * log_V + beta * log_G
    residuals_log = y - pred
    pulls = residuals_log / y_err

    # Estimate V(G) for mu_target with full covariance propagation
    predictions = []
    if (mu_target - zero_channel) > 0 and alpha > 0:
        ln_target = np.log(mu_target - zero_channel)
        for g_val in sorted(np.unique(G)):
            ln_v = (ln_target - c - beta * np.log(g_val)) / alpha
            v_est = float(np.exp(ln_v))
            if cov is not None and np.all(np.isfinite(cov)):
                grad = np.array([
                    -v_est / alpha,
                    -v_est * ln_v / alpha,
                    -v_est * np.log(g_val) / alpha,
                ])
                v_err = float(np.sqrt(max(grad @ cov @ grad, 0.0)))
            else:
                v_err = np.nan
            predictions.append({"G_eff": float(g_val), "V_est": v_est, "V_err": v_err})

    return {
        "n_points": len(sub),
        "c": c,
        "c_err": dc,
        "alpha": alpha,
        "alpha_err": dalpha,
        "beta": beta,
        "beta_err": dbeta,
        "chi2": chi2_val,
        "ndof": ndof,
        "chi2_ndof": chi2_ndof,
        "std_log": float(residuals_log.std()),
        "log_V": log_V,
        "log_G": log_G,
        "G": G,
        "mu_net": mu_net,
        "y": y,
        "y_err": y_err,
        "y_err_stat": y_err_stat,
        "pulls": pulls,
        "predictions": predictions,
    }


def plot_gain_law_diagnostics(fit: dict, scint: str, sh_label: str, out_path: Path, show: bool = True):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    ax_fit, ax_pull_v, ax_pull_mu = axes

    log_V = fit["log_V"]
    log_G = fit["log_G"]
    G = fit["G"]
    y = fit["y"]
    pulls = fit["pulls"]
    c, alpha, beta = fit["c"], fit["alpha"], fit["beta"]

    # Panel 1: log(mu - ch0) vs log(V)
    sc = ax_fit.scatter(log_V, y, c=np.log10(G), s=65, cmap="viridis", edgecolor="k", zorder=5)
    plt.colorbar(sc, ax=ax_fit, label="log10(G_eff)")
    lv_grid = np.linspace(log_V.min() - 0.04, log_V.max() + 0.04, 100)
    for g_val in sorted(np.unique(G)):
        ax_fit.plot(lv_grid, c + alpha * lv_grid + beta * np.log(g_val), "--", alpha=0.45, lw=1.1, label=f"G={g_val:g}")
    ax_fit.set_xlabel("ln(V)")
    ax_fit.set_ylabel("ln(μ - ch0)")
    ax_fit.set_title(
        f"α={alpha:.2f}±{fit['alpha_err']:.2f}, β={beta:.2f}±{fit['beta_err']:.2f}\n"
        f"χ²/ndof={fit['chi2_ndof']:.2f}"
    )
    ax_fit.legend(fontsize=7, ncol=2, loc="best")
    ax_fit.grid(alpha=0.3)

    # Panel 2: pulls vs ln(V)
    ax_pull_v.scatter(log_V, pulls, c=np.log10(G), s=55, cmap="viridis", edgecolor="k")
    for level, ls, col in ((0.0, "--", "k"), (2.0, ":", "red"), (-2.0, ":", "red")):
        ax_pull_v.axhline(level, ls=ls, color=col, lw=0.85, alpha=0.7)
    ax_pull_v.set_xlabel("ln(V)")
    ax_pull_v.set_ylabel("Pull [(y - fit) / σ]")
    ax_pull_v.set_title("Pulls vs HV")
    ax_pull_v.grid(alpha=0.3)

    # Panel 3: pulls vs net channel (checks PMT / amplifier saturation)
    ax_pull_mu.scatter(fit["mu_net"], pulls, c=np.log10(G), s=55, cmap="viridis", edgecolor="k")
    for level, ls, col in ((0.0, "--", "k"), (2.0, ":", "red"), (-2.0, ":", "red")):
        ax_pull_mu.axhline(level, ls=ls, color=col, lw=0.85, alpha=0.7)
    ax_pull_mu.set_xlabel("Net peak position μ - ch0 (channels)")
    ax_pull_mu.set_ylabel("Pull [(y - fit) / σ]")
    ax_pull_mu.set_title("Linearity / Saturation check vs Amplitude")
    ax_pull_mu.grid(alpha=0.3)

    fig.suptitle(f"PMT + Amplifier Gain Law — {scint} ({sh_label})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Fit PMT + amplifier gain law.")
    parser.add_argument("--scint", default="Scintillator1", help="Folder under data/Optimization/")
    parser.add_argument("--model", default="gauss_exp")
    parser.add_argument("--zero-channel", type=float, default=0.0)
    parser.add_argument("--zero-channel-err", type=float, default=0.0)
    parser.add_argument("--syst-floor", type=float, default=1.5e-2, help="Relative floor on mu_net")
    parser.add_argument("--mu-target", type=float, default=1680.0, help="Target channel for V(G) estimate")
    parser.add_argument("--pool-shaping", action="store_true", help="Pool all shaping times S together")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / "data" / "Optimization" / args.scint
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    tab_dir = PROJECT_ROOT / "results" / "tables" / "linearity" / args.scint
    fig_dir = PROJECT_ROOT / "results" / "figures" / "linearity" / args.scint
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_scan(
        data_dir,
        model=args.model,
        zero_channel=args.zero_channel,
        zero_channel_err=args.zero_channel_err,
        min_channel=40,
        r_range=(par.R_MIN_511, par.R_MAX_511),
        max_d_ndof=par.D_NDOF_MAX,
        dead_max=20.0,
        verbose=True,
    )

    # Attach fine-gain knob metadata if present in filename
    fgs = []
    for name in df["name"]:
        rc = parse_run(name)
        fgs.append(rc.FG if rc is not None else 0.0)
    df["FG"] = fgs

    sub = df[df["valid"]].dropna(subset=["V", "G", "mu", "mu_err"]).copy()
    sub = sub[(sub["V"] > 0) & (sub["G"] > 0) & ((sub["mu"] - args.zero_channel) > 0)]

    groups = [("all_S", sub)] if args.pool_shaping else [
        (f"S={s_val:g}", grp) for s_val, grp in sub.groupby("S", sort=True)
    ]

    summary_rows = []
    for sh_label, grp in groups:
        if len(grp) < 4:
            print(f"[skip] {sh_label}: only {len(grp)} valid points (need >= 4)")
            continue

        fit = fit_gain_law_group(
            grp,
            zero_channel=args.zero_channel,
            zero_channel_err=args.zero_channel_err,
            syst_floor=args.syst_floor,
            mu_target=args.mu_target,
        )

        print("\n" + "=" * 72)
        print(f"GAIN LAW ({args.scint}, {sh_label}, N={fit['n_points']}): ln(mu - ch0) = c + alpha*ln(V) + beta*ln(G_eff)")
        print("=" * 72)
        print(f"  c         = {fit['c']:.4f} ± {fit['c_err']:.4f}   (exp(c) = {np.exp(fit['c']):.4g})")
        print(f"  alpha     = {fit['alpha']:.3f} ± {fit['alpha_err']:.3f}")
        print(f"  beta      = {fit['beta']:.3f} ± {fit['beta_err']:.3f}   (FG points in group: {int((grp['FG'] > 0).sum())})")
        print(f"  chi2/ndof = {fit['chi2']:.2f}/{fit['ndof']} = {fit['chi2_ndof']:.2f}")
        print(f"  std(log)  = {fit['std_log']:.4f} ({100.0 * (np.exp(fit['std_log']) - 1.0):.2f}% on mu_net)")

        if fit["predictions"]:
            print(f"\n  Estimated HV for mu_target = {args.mu_target:.0f} ch:")
            for pr in fit["predictions"]:
                print(f"    G_eff = {pr['G_eff']:6g}  ->  V = {pr['V_est']:7.1f} ± {pr['V_err']:4.1f} V")

        summary_rows.append({
            "scint": args.scint,
            "shaping_group": sh_label,
            "n_points": fit["n_points"],
            "c": fit["c"],
            "c_err": fit["c_err"],
            "alpha": fit["alpha"],
            "alpha_err": fit["alpha_err"],
            "beta": fit["beta"],
            "beta_err": fit["beta_err"],
            "chi2": fit["chi2"],
            "ndof": fit["ndof"],
            "chi2_ndof": fit["chi2_ndof"],
            "std_log": fit["std_log"],
        })

        tag = sh_label.replace("=", "").replace(".", "p")
        plot_gain_law_diagnostics(
            fit,
            args.scint,
            sh_label,
            fig_dir / f"gain_law_{tag}.pdf",
            show=not args.no_show,
        )

    if summary_rows:
        out_csv = tab_dir / "gain_law_summary.csv"
        pd.DataFrame(summary_rows).to_csv(out_csv, index=False)
        print(f"\nSaved summary table to: {out_csv}")


if __name__ == "__main__":
    main()
