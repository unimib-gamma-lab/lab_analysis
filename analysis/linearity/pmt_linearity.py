"""
PMT + amplifier gain-law characterization:
    log(mu - ch0) = c + alpha * log(V) + beta * log(G_eff)

Fits each shaping time S separately (unless --pool-shaping is passed),
separates statistical, HV-setting (`--hv-err`), and residual systematic errors,
propagates full fit covariance onto V(G_eff) predictions, flags outliers (`|pull| > 3`),
and runs quantitative saturation diagnostics (Spearman rank correlation of pulls
vs net amplitude + restricted linear-regime fit below `--mu-cut`).

Outputs:
  - `results/tables/linearity/<scint>/gain_law_summary.csv`
  - `results/tables/linearity/<scint>/gain_law_points_<tag>.csv`
  - `results/tables/linearity/<scint>/gain_law_hv_predictions_<tag>.csv`
  - `results/figures/linearity/<scint>/gain_law_<tag>.pdf` (+ `.png` with `--png`)

Usage:
  python analysis/linearity/pmt_linearity.py --scint Scintillator1 --hv-err 1.0 --minos
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from iminuit import Minuit
from iminuit.cost import LeastSquares
from scipy.stats import chi2 as chi2_dist, spearmanr

import lab_compton.parameters as par
from lab_compton.config import parse_run
from lab_compton.resolution_scan import load_scan


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def fit_gain_law_group(
    sub: pd.DataFrame,
    *,
    zero_channel: float = 0.0,
    zero_channel_err: float = 0.0,
    hv_err: float = 0.0,
    syst_floor: float = 1.5e-2,
    mu_target: float = 1680.0,
    use_minos: bool = False,
) -> dict:
    """Fit `log(mu - ch0) = c + alpha*log(V) + beta*log(G_eff)` via `LeastSquares` + `Minuit`."""
    V = sub["V"].to_numpy(dtype=float)
    G = sub["G"].to_numpy(dtype=float)
    mu_net = sub["mu"].to_numpy(dtype=float) - float(zero_channel)
    mu_err = sub["mu_err"].to_numpy(dtype=float)

    log_V = np.log(V)
    log_G = np.log(G)
    y = np.log(mu_net)

    y_err_stat = np.hypot(mu_err, float(zero_channel_err)) / mu_net
    rel_hv = float(hv_err) / V

    def model(x_mat, c, alpha, beta):
        return c + alpha * x_mat[0] + beta * x_mat[1]

    x_mat = np.vstack([log_V, log_G])
    c0 = float(np.mean(y) - 6.0 * np.mean(log_V) - 1.0 * np.mean(log_G))

    # Iterative fit to propagate alpha * (sigma_V / V) into y_err
    alpha_est = 6.0
    m = None
    y_err = None
    for _ in range(8):
        y_err = np.sqrt(y_err_stat ** 2 + (alpha_est * rel_hv) ** 2 + float(syst_floor) ** 2)
        lsq = LeastSquares(x_mat, y, y_err, model)
        m = Minuit(lsq, c=c0, alpha=alpha_est, beta=1.0)
        m.limits["alpha"] = (0.0, 20.0)
        m.limits["beta"] = (0.0, 5.0)
        m.strategy = 2
        m.migrad()
        alpha_new = float(m.values["alpha"])
        if abs(alpha_new - alpha_est) < 1e-7:
            alpha_est = alpha_new
            break
        alpha_est = alpha_new

    m.hesse()
    if not m.valid:
        raise RuntimeError(f"Gain-law fit failed to converge: {m.fmin}")

    if use_minos:
        m.minos()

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
    p_val = float(chi2_dist.sf(chi2_val, ndof)) if ndof > 0 else np.nan

    pred = model(x_mat, c, alpha, beta)
    residuals_log = y - pred
    pulls = residuals_log / y_err

    rho_s, p_spearman = spearmanr(mu_net, pulls)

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

    out = dict(
        n_points=len(sub),
        c=c,
        c_err=dc,
        alpha=alpha,
        alpha_err=dalpha,
        beta=beta,
        beta_err=dbeta,
        chi2=chi2_val,
        ndof=ndof,
        chi2_ndof=chi2_ndof,
        p_value=p_val,
        std_log=float(residuals_log.std()),
        spearman_rho=float(rho_s),
        spearman_p=float(p_spearman),
        log_V=log_V,
        log_G=log_G,
        G=G,
        mu_net=mu_net,
        y=y,
        y_err=y_err,
        y_err_stat=y_err_stat,
        residuals_log=residuals_log,
        pulls=pulls,
        predictions=predictions,
    )
    if use_minos and "alpha" in m.merrors and "beta" in m.merrors:
        out["alpha_minos_lo"] = float(m.merrors["alpha"].lower)
        out["alpha_minos_hi"] = float(m.merrors["alpha"].upper)
        out["beta_minos_lo"] = float(m.merrors["beta"].lower)
        out["beta_minos_hi"] = float(m.merrors["beta"].upper)
    return out


def plot_gain_law_diagnostics(
    fit: dict,
    scint: str,
    sh_label: str,
    mu_cut: float,
    out_paths: list[Path],
    show: bool = True,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    ax_fit, ax_pull_v, ax_pull_mu = axes

    log_V = fit["log_V"]
    G = fit["G"]
    y = fit["y"]
    pulls = fit["pulls"]
    c, alpha, beta = fit["c"], fit["alpha"], fit["beta"]

    # Panel 1: log(mu - ch0) vs log(V)
    sc = ax_fit.scatter(log_V, y, c=np.log10(G), s=65, cmap="viridis", edgecolor="k", zorder=5)
    plt.colorbar(sc, ax=ax_fit, label="$\\log_{10}(G_{\\mathrm{eff}})$")
    lv_grid = np.linspace(float(log_V.min()) - 0.04, float(log_V.max()) + 0.04, 100)
    for g_val in sorted(np.unique(G)):
        ax_fit.plot(
            lv_grid,
            c + alpha * lv_grid + beta * np.log(g_val),
            "--",
            alpha=0.5,
            lw=1.1,
            label=f"$G={g_val:g}$",
        )
    ax_fit.set_xlabel("$\\ln(V)$")
    ax_fit.set_ylabel("$\\ln(\\mu - \\mathrm{ch}_0)$")
    ax_fit.set_title(
        f"$\\alpha={alpha:.2f}\\pm{fit['alpha_err']:.2f}$, $\\beta={beta:.2f}\\pm{fit['beta_err']:.2f}$\n"
        f"$\\chi^2/\\mathrm{{ndof}}={fit['chi2_ndof']:.2f}$"
    )
    ax_fit.legend(fontsize=7, ncol=2, loc="best")
    ax_fit.grid(alpha=0.3, linestyle="--")

    # Panel 2: pulls vs ln(V)
    ax_pull_v.scatter(log_V, pulls, c=np.log10(G), s=55, cmap="viridis", edgecolor="k")
    for level, ls, col in ((0.0, "--", "k"), (2.0, ":", "red"), (-2.0, ":", "red")):
        ax_pull_v.axhline(level, ls=ls, color=col, lw=0.85, alpha=0.7)
    ax_pull_v.set_xlabel("$\\ln(V)$")
    ax_pull_v.set_ylabel("Pull $[(y - \\mathrm{fit}) / \\sigma]$")
    ax_pull_v.set_title("Pulls vs HV")
    ax_pull_v.grid(alpha=0.3, linestyle="--")

    # Panel 3: pulls vs net channel (saturation check)
    ax_pull_mu.scatter(fit["mu_net"], pulls, c=np.log10(G), s=55, cmap="viridis", edgecolor="k")
    for level, ls, col in ((0.0, "--", "k"), (2.0, ":", "red"), (-2.0, ":", "red")):
        ax_pull_mu.axhline(level, ls=ls, color=col, lw=0.85, alpha=0.7)
    ax_pull_mu.axvline(mu_cut, ls="-.", color="tab:orange", lw=1.0, label=f"$\\mu_{{\\mathrm{{cut}}}}={mu_cut:g}$")
    ax_pull_mu.set_xlabel("Net peak position $\\mu - \\mathrm{ch}_0$ [ch]")
    ax_pull_mu.set_ylabel("Pull $[(y - \\mathrm{fit}) / \\sigma]$")
    ax_pull_mu.set_title(
        f"Saturation check ($\\rho_S={fit['spearman_rho']:.2f}$, $p={fit['spearman_p']:.2g}$)"
    )
    ax_pull_mu.legend(fontsize=8, loc="best")
    ax_pull_mu.grid(alpha=0.3, linestyle="--")

    fig.suptitle(f"PMT + Amplifier Gain Law — {scint} ({sh_label})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit PMT + amplifier gain law.")
    parser.add_argument("--scint", default="Scintillator1", help="Folder under data/Optimization/")
    parser.add_argument("--model", default="gauss_exp")
    parser.add_argument("--zero-channel", type=float, default=0.0, help="MCA zero-energy pedestal [ch]")
    parser.add_argument("--zero-channel-err", type=float, default=0.0)
    parser.add_argument("--hv-err", type=float, default=1.0, help="HV supply setting uncertainty [V]")
    parser.add_argument("--syst-floor", type=float, default=1.5e-2, help="Relative systematic floor on mu_net")
    parser.add_argument("--mu-target", type=float, default=1680.0, help="Target channel for V(G) estimate")
    parser.add_argument("--mu-cut", type=float, default=1200.0, help="Linear-regime upper channel cut")
    parser.add_argument(
        "--outlier-sigma",
        type=float,
        default=5.0,
        help="Iteratively reject single worst run with |pull| > threshold (0 to disable)",
    )
    parser.add_argument("--exclude", nargs="*", default=[], help="Explicit run names to exclude")
    parser.add_argument("--pool-shaping", action="store_true", help="Pool all shaping times S together")
    parser.add_argument("--minos", action="store_true", help="Compute asymmetric Minos errors")
    parser.add_argument("--png", action="store_true", help="Also save PNG copies alongside PDFs")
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

    fgs = []
    for name in df["name"]:
        rc = parse_run(name)
        fgs.append(rc.FG if rc is not None else 0.0)
    df["FG"] = fgs

    sub = df[df["valid"]].dropna(subset=["V", "G", "mu", "mu_err"]).copy()
    sub = sub[(sub["V"] > 0) & (sub["G"] > 0) & ((sub["mu"] - args.zero_channel) > 0)]
    if args.exclude:
        sub = sub[~sub["name"].isin(args.exclude)].copy()

    groups = (
        [("all_S", sub)]
        if args.pool_shaping
        else [(f"S={s_val:g}", grp) for s_val, grp in sub.groupby("S", sort=True)]
    )

    summary_rows = []
    for sh_label, grp in groups:
        if len(grp) < 4:
            print(f"[skip] {sh_label}: only {len(grp)} valid points (need >= 4)")
            continue

        # Iterative single-worst-outlier rejection (catches mis-locked 1275 keV peaks)
        active = grp.copy()
        rejected_runs = []
        while True:
            fit = fit_gain_law_group(
                active,
                zero_channel=args.zero_channel,
                zero_channel_err=args.zero_channel_err,
                hv_err=args.hv_err,
                syst_floor=args.syst_floor,
                mu_target=args.mu_target,
                use_minos=args.minos,
            )
            if args.outlier_sigma <= 0 or len(active) <= 5:
                break
            worst_idx = int(np.argmax(np.abs(fit["pulls"])))
            worst_pull = float(fit["pulls"][worst_idx])
            if abs(worst_pull) <= args.outlier_sigma:
                break
            bad_row = active.iloc[worst_idx]
            rejected_runs.append((bad_row["name"], float(bad_row["V"]), float(bad_row["G"]), worst_pull))
            active = active.drop(active.index[worst_idx]).copy()

        # Restricted linear-regime comparison fit (mu_net <= mu_cut)
        grp_lin = active[(active["mu"] - args.zero_channel) <= args.mu_cut]
        fit_lin = None
        if len(grp_lin) >= 4 and grp_lin["V"].nunique() >= 2 and grp_lin["G"].nunique() >= 2:
            try:
                fit_lin = fit_gain_law_group(
                    grp_lin,
                    zero_channel=args.zero_channel,
                    zero_channel_err=args.zero_channel_err,
                    hv_err=args.hv_err,
                    syst_floor=args.syst_floor,
                    mu_target=args.mu_target,
                    use_minos=False,
                )
            except RuntimeError:
                fit_lin = None

        print("\n" + "=" * 74)
        print(
            f"GAIN LAW ({args.scint}, {sh_label}, N={fit['n_points']}): "
            f"ln(mu - ch0) = c + alpha*ln(V) + beta*ln(G_eff)"
        )
        print("=" * 74)
        if rejected_runs:
            print("  Auto-rejected peak-lock outliers:")
            for rname, rv, rg, rpull in rejected_runs:
                print(f"    - {rname} (V={rv:g} V, G={rg:g}, initial pull={rpull:+.1f})")
        print(f"  c         = {fit['c']:.4f} +/- {fit['c_err']:.4f}   (exp(c) = {np.exp(fit['c']):.4g})")
        print(f"  alpha     = {fit['alpha']:.3f} +/- {fit['alpha_err']:.3f}")
        print(
            f"  beta      = {fit['beta']:.3f} +/- {fit['beta_err']:.3f}   "
            f"(FG > 0 points: {int((active['FG'] > 0).sum())})"
        )
        print(
            f"  chi2/ndof = {fit['chi2']:.2f}/{fit['ndof']} = {fit['chi2_ndof']:.2f} "
            f"(p = {fit['p_value']:.3g})"
        )
        print(
            f"  std(log)  = {fit['std_log']:.4f} "
            f"({100.0 * (np.exp(fit['std_log']) - 1.0):.2f}% on mu_net)"
        )
        print(
            f"  Spearman(mu_net, pull) = {fit['spearman_rho']:+.3f} "
            f"(p = {fit['spearman_p']:.3g})"
        )

        if fit_lin is not None:
            print(
                f"  Linear subset (mu_net <= {args.mu_cut:g}, N={fit_lin['n_points']}): "
                f"alpha = {fit_lin['alpha']:.3f} +/- {fit_lin['alpha_err']:.3f} "
                f"(Delta = {fit_lin['alpha'] - fit['alpha']:+.3f}), "
                f"beta = {fit_lin['beta']:.3f} +/- {fit_lin['beta_err']:.3f} "
                f"(Delta = {fit_lin['beta'] - fit['beta']:+.3f}), "
                f"chi2/ndof = {fit_lin['chi2_ndof']:.2f}"
            )

        grp_out = active.copy()
        grp_out["mu_net"] = fit["mu_net"]
        grp_out["res_log"] = fit["residuals_log"]
        grp_out["rel_diff_pct"] = 100.0 * (np.exp(fit["residuals_log"]) - 1.0)
        grp_out["pull"] = fit["pulls"]

        outliers = grp_out[np.abs(grp_out["pull"]) > 3.0]
        if not outliers.empty:
            print("\n  Remaining points with |pull| > 3:")
            for r in outliers.itertuples():
                print(
                    f"    - {r.name}: V={r.V:g} V, G={r.G:g}, mu_net={r.mu_net:.1f} ch, "
                    f"diff={r.rel_diff_pct:+.1f}%, pull={r.pull:+.1f}"
                )

        if fit["predictions"]:
            print(f"\n  Estimated HV for mu_target = {args.mu_target:.0f} ch:")
            for pr in fit["predictions"]:
                print(f"    G_eff = {pr['G_eff']:6g}  ->  V = {pr['V_est']:7.1f} +/- {pr['V_err']:4.1f} V")

        tag = sh_label.replace("=", "").replace(".", "p")
        grp_out.to_csv(tab_dir / f"gain_law_points_{tag}.csv", index=False)
        if fit["predictions"]:
            pd.DataFrame(fit["predictions"]).to_csv(
                tab_dir / f"gain_law_hv_predictions_{tag}.csv", index=False
            )

        row = dict(
            scint=args.scint,
            shaping_group=sh_label,
            n_points=fit["n_points"],
            n_outliers_rejected=len(rejected_runs),
            c=fit["c"],
            c_err=fit["c_err"],
            alpha=fit["alpha"],
            alpha_err=fit["alpha_err"],
            beta=fit["beta"],
            beta_err=fit["beta_err"],
            chi2=fit["chi2"],
            ndof=fit["ndof"],
            chi2_ndof=fit["chi2_ndof"],
            p_value=fit["p_value"],
            std_log=fit["std_log"],
            spearman_rho=fit["spearman_rho"],
            spearman_p=fit["spearman_p"],
            alpha_lin_sub=fit_lin["alpha"] if fit_lin is not None else np.nan,
            beta_lin_sub=fit_lin["beta"] if fit_lin is not None else np.nan,
        )
        if args.minos and "alpha_minos_lo" in fit:
            row["alpha_minos_lo"] = fit["alpha_minos_lo"]
            row["alpha_minos_hi"] = fit["alpha_minos_hi"]
            row["beta_minos_lo"] = fit["beta_minos_lo"]
            row["beta_minos_hi"] = fit["beta_minos_hi"]
        summary_rows.append(row)

        fig_paths = [fig_dir / f"gain_law_{tag}.pdf"]
        if args.png:
            fig_paths.append(fig_dir / f"gain_law_{tag}.png")
        plot_gain_law_diagnostics(
            fit,
            args.scint,
            sh_label,
            args.mu_cut,
            fig_paths,
            show=not args.no_show,
        )

    if summary_rows:
        out_csv = tab_dir / "gain_law_summary.csv"
        pd.DataFrame(summary_rows).to_csv(out_csv, index=False)
        print(f"\nSaved summary table to: {out_csv}")


if __name__ == "__main__":
    main()
