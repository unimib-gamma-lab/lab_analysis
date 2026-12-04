'''
scan_plotting.py

Plotting and text-summary utilities for the HV/gain/shaping scan.
Pure presentation: nothing here affects the fit or the results.

matplotlib is imported lazily inside each plotting function, so this
module can be imported on a headless server without a display.
'''

import numpy as np


# =========================================================================
# plot_scan: one R(V) panel (works with fit_groups and fit_curve)
# =========================================================================

def _overlay_curve(ax, cf, *, color, ls, label_name, show_bands):
    if cf is None or not getattr(cf, "valid", False):
        return
    V_d = cf.V_data
    if len(V_d) < 2:
        return

    V_fit = np.linspace(V_d.min(), V_d.max(), 300)
    chi2_ndof = cf.chi2 / cf.ndof if cf.ndof > 0 else np.nan
    ax.plot(
        V_fit, cf.eval(V_fit), "-", color=color,
        label=f"{label_name} (χ²/ndof = {chi2_ndof:.2f})",
    )

    m = cf.minimum()
    v_opt, r_opt = m["V_opt"], m["R_opt"]
    v_lo, v_hi = m["V_err_lo"], m["V_err_hi"]
    if not (np.isfinite(v_opt) and np.isfinite(r_opt)):
        return

    v_lbl = (
        f"V_opt = {v_opt:.0f} +{v_hi:.0f}/-{abs(v_lo):.0f} V"
        if np.isfinite(v_lo) and np.isfinite(v_hi)
        else f"V_opt = {v_opt:.0f} V"
    )
    ax.axvline(v_opt, color=color, ls=ls, alpha=0.55, label=v_lbl)
    if show_bands and np.isfinite(v_lo) and np.isfinite(v_hi) and (v_lo < v_hi):
        ax.axvspan(v_opt + v_lo, v_opt + v_hi, color=color, alpha=0.12, zorder=0)
    ax.plot([v_opt], [r_opt], "*", color=color, ms=14, zorder=6)


def plot_scan(df_or_cf, res_par=None, res_pmt=None, *,
              title=None, ax=None, show_bands=True,
              ylabel="Resolution R = FWHM / E"):
    '''
    Plot R(V) data with optional FitResult curve(s) overlaid.
    If `df_or_cf` is itself a 1D FitResult and neither `res_par` nor `res_pmt`
    is passed, it is automatically overlaid as well. Returns the Axes.
    '''
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))

    if hasattr(df_or_cf, "V_data"):
        V_d, R_d, R_e = df_or_cf.V_data, df_or_cf.R_data, df_or_cf.R_err
        if res_par is None and res_pmt is None:
            if getattr(df_or_cf, "model", None) == "parabola":
                res_par = df_or_cf
            else:
                res_pmt = df_or_cf
    else:
        sub = df_or_cf[df_or_cf["valid"]].dropna(subset=["V", "R", "R_err"])
        V_d, R_d, R_e = sub["V"].to_numpy(), sub["R"].to_numpy(), sub["R_err"].to_numpy()

    ax.errorbar(
        V_d, R_d, yerr=R_e,
        fmt="o", capsize=3, color="steelblue", label="data", zorder=5,
    )

    _overlay_curve(ax, res_par, color="darkorange", ls="--", label_name="parabola", show_bands=show_bands)
    _overlay_curve(ax, res_pmt, color="seagreen", ls=":", label_name="PMT model", show_bands=show_bands)

    if len(V_d) > 1:
        pad = 0.05 * (V_d.max() - V_d.min())
        ax.set_xlim(V_d.min() - pad, V_d.max() + pad)
    ax.set_xlabel("HV (V)")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    return ax


# =========================================================================
# plot_groups: grid of R(V) panels, one per (G, S)
# =========================================================================

def plot_groups(results, summary=None, *, ncols=3, **plot_kw):
    '''One R(V) panel per fitted (G, S). Returns (Figure, Axes).'''
    import matplotlib.pyplot as plt

    keys = list(results.keys())
    if not keys:
        fig, ax = plt.subplots()
        ax.set_title("No groups with enough valid points to plot")
        return fig, ax

    nrows = int(np.ceil(len(keys) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.8 * ncols, 3.6 * nrows), squeeze=False,
    )
    for ax, key in zip(axes.ravel(), keys):
        r = results[key]
        title = f"G = {key[0]:g}, S = {key[1]:g}"
        plot_scan(r["pmt"], r["parabola"], r["pmt"], ax=ax, title=title, **plot_kw)
    for ax in axes.ravel()[len(keys):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig, axes


# =========================================================================
# print_group_summary: one line per (G, S)
# =========================================================================

def print_group_summary(summary):
    '''Print one line per (G, S): optimum HV and resolution.'''
    def f(row, key, spec, default="   n/a"):
        v = row.get(key, np.nan)
        return default if v is None or not np.isfinite(v) else format(v, spec)

    print("\n=== (G, S) summary ===")
    print(
        "   G      S   n |  PMT model: V_opt [V]        R_opt [%]            chi2/n | "
        "parabola: V0 [V]   R0 [%]   | lowest point R [%] (V)"
    )
    for _, r in summary.iterrows():
        ndof = r.get("pmt_ndof", np.nan)
        pmt_chi2_n = r.get("pmt_chi2", np.nan) / ndof if (np.isfinite(ndof) and ndof > 0) else np.nan
        pmt_flags = []
        if not r.get("pmt_in_range", True):
            pmt_flags.append("outside range")
        if r.get("pmt_flat_plateau", False):
            pmt_flags.append("flat plateau")
        pmt_flag_s = f"  [{'; '.join(pmt_flags)}]" if pmt_flags else ""
        pmt = (
            f"{f(r, 'pmt_V_opt', '7.0f')} "
            f"+{f(r, 'pmt_V_err_hi', '.0f', '?')}/-{f(r, 'pmt_V_err_lo', '.0f', '?').lstrip('-')}"
            f"   {100 * r.get('pmt_R_opt', np.nan):6.3f} ± {100 * r.get('pmt_R_opt_err', np.nan):.3f}"
            f"   {format(pmt_chi2_n, '5.2f') if np.isfinite(pmt_chi2_n) else '  n/a'}"
            f"{pmt_flag_s}"
        )
        par = (
            f"{f(r, 'par_V_opt', '7.0f')}   {100 * r.get('par_R_opt', np.nan):6.3f}"
            f"{'' if r.get('par_in_range', True) else '  [outside range]'}"
        )
        print(
            f"  {r['G']:>5g} {r['S']:>5g} {int(r['n_valid']):3d} | {pmt} | {par} | "
            f"{100 * r.get('R_best_data', np.nan):.3f} ({f(r, 'V_best_data', '.0f')})"
        )


# =========================================================================
# plot_optimum_map & plot_surface: 2D views over (G, S) or (G, V)
# =========================================================================

def plot_optimum_map(summary, *, method="pmt", value="R", best=None, ax=None):
    '''
    Heatmap over the (G, S) grid of the optimum resolution (value="R", in %)
    or optimum HV (value="V"). The best setting is marked with a star.
    '''
    import matplotlib.pyplot as plt

    tag = "par" if method == "parabola" else method
    cols = {
        "pmt":  {"R": "pmt_R_opt",   "V": "pmt_V_opt"},
        "par":  {"R": "par_R_opt",   "V": "par_V_opt"},
        "data": {"R": "R_best_data", "V": "V_best_data"},
    }
    col = cols[tag][value]
    scale = 100.0 if value == "R" else 1.0
    pv = summary.pivot(index="S", columns="G", values=col) * scale

    if ax is None:
        _, ax = plt.subplots(figsize=(1.2 * len(pv.columns) + 3, 0.9 * len(pv.index) + 2.5))
    im = ax.imshow(pv.values, origin="lower", aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(pv.columns)), [f"{g:g}" for g in pv.columns])
    ax.set_yticks(range(len(pv.index)), [f"{s:g}" for s in pv.index])
    ax.set_xlabel("Gain G")
    ax.set_ylabel("Shaping S")
    
    finite = pv.values[np.isfinite(pv.values)]
    vmin, vmax = (float(finite.min()), float(finite.max())) if finite.size else (np.nan, np.nan)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            if np.isfinite(v):
                light = vmax > vmin and (v - vmin) / (vmax - vmin) < 0.5
                ax.text(
                    j, i, f"{v:.2f}" if value == "R" else f"{v:.0f}",
                    ha="center", va="center",
                    color="black" if light else "white", fontsize=9,
                )

    if value == "R":
        if best is None:
            from lab_compton.resolution_scan import best_setting
            try:
                best = best_setting(summary, method=method, verbose=False)
            except ValueError:
                best = None
        if best is not None and best.get("G") in pv.columns and best.get("S") in pv.index:
            ax.plot(
                [list(pv.columns).index(best["G"])],
                [list(pv.index).index(best["S"])],
                "*", color="red", ms=14, markeredgecolor="white",
            )

    ax.set_title(f"{'R at optimum HV (%)' if value == 'R' else 'Optimum HV (V)'}  [{method}]")
    plt.colorbar(im, ax=ax)
    return ax


def plot_surface(surf, *, ax=None, n_grid=120):
    '''Contour map of a 2D FitResult from `fit_surface` in (V, log10(G)) space.'''
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 5))

    G_d, V_d, R_d = surf.G_data, surf.V_data, surf.R_data
    v_lin = np.linspace(V_d.min(), V_d.max(), n_grid)
    g_lin = np.logspace(np.log10(G_d.min()), np.log10(G_d.max()), n_grid)
    VV, GG = np.meshgrid(v_lin, g_lin)
    RR = 100.0 * surf.eval(GG, VV)

    cf = ax.contourf(VV, GG, RR, levels=18, cmap="viridis_r")
    cs = ax.contour(VV, GG, RR, levels=8, colors="white", linewidths=0.6, alpha=0.6)
    ax.clabel(cs, inline=True, fontsize=8, fmt="%.2f%%")
    ax.scatter(V_d, G_d, c=100.0 * R_d, cmap="viridis_r", edgecolors="black", s=45, zorder=5, label="data")

    m = surf.minimum()
    if np.isfinite(m["G_opt"]) and np.isfinite(m["V_opt"]):
        ax.plot(
            [m["V_opt"]], [m["G_opt"]], "*", color="red", ms=15, markeredgecolor="white",
            zorder=6, label=f"min: G={m['G_opt']:.1f}, V={m['V_opt']:.0f} V ({100*m['R_opt']:.2f}%)",
        )

    ax.set_yscale("log")
    ax.set_xlabel("HV (V)")
    ax.set_ylabel("Gain G")
    ax.set_title("Fitted R(G, V) surface (%)")
    ax.legend(fontsize=8.5, loc="best")
    plt.colorbar(cf, ax=ax, label="R (%)")
    return ax


# =========================================================================
# plot_R_vs_G, plot_R_vs_G_grid, print_summary_R_vs_G, plot_mu_vs_V
# =========================================================================

def plot_R_vs_G(df, *, title=None, ax=None, log_x=True, marker_size=7):
    '''Plot R vs G (gain) at fixed HV. Returns Axes.'''
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5))

    sub = df[df["valid"]].dropna(subset=["G", "R", "R_err"]).copy()
    if sub.empty:
        ax.set_title("R vs G: no valid data")
        return ax

    Vs = sorted(sub["V"].unique())
    cmap = plt.cm.viridis
    V_to_color = {V: cmap(i / max(len(Vs) - 1, 1)) for i, V in enumerate(Vs)}
    multi_S = sub["S"].nunique() > 1

    for V in Vs:
        g_v = sub[sub["V"] == V].sort_values("G")
        color = V_to_color[V]
        multi_g = g_v["G"].nunique() >= 2
        label = f"V={V:g}" + (f", S={g_v['S'].iloc[0]:g}" if multi_S else "")
        ax.errorbar(
            g_v["G"], g_v["R"] * 100, yerr=g_v["R_err"] * 100,
            fmt="o-" if multi_g else "o", capsize=3 if multi_g else 2,
            color=color, alpha=1.0 if multi_g else 0.6,
            markersize=marker_size if multi_g else marker_size - 1,
            label=label, zorder=5 if multi_g else 3,
        )

    ax.set_xlabel("Gain G")
    ax.set_ylabel("R (%)")
    if log_x and sub["G"].min() > 0 and (sub["G"].max() / sub["G"].min() > 3):
        ax.set_xscale("log")
    ax.set_title(title or "R vs G (gain) — one series per HV setting")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, ncol=2, loc="best")
    return ax


def plot_R_vs_G_grid(df, *, ncols=3, log_x=True, marker_size=6):
    '''Grid of R vs G panels, one per V that has at least 2 G values.'''
    import matplotlib.pyplot as plt

    sub = df[df["valid"]].dropna(subset=["G", "R", "R_err"]).copy()
    if sub.empty:
        print("[plot_R_vs_G_grid] no valid data")
        return None

    V_counts = sub.groupby("V")["G"].nunique()
    V_curves = sorted(V_counts[V_counts >= 2].index.tolist())
    if not V_curves:
        print("[plot_R_vs_G_grid] no V with >= 2 G values")
        return None

    ncols = min(ncols, len(V_curves))
    nrows = int(np.ceil(len(V_curves) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.5 * ncols, 3.2 * nrows), squeeze=False,
    )
    for ax, V in zip(axes.ravel(), V_curves):
        g_v = sub[sub["V"] == V].sort_values("G")
        ax.errorbar(
            g_v["G"], g_v["R"] * 100, yerr=g_v["R_err"] * 100,
            fmt="o-", capsize=3, color="steelblue", markersize=marker_size,
        )
        ax.set_xlabel("Gain G")
        ax.set_ylabel("R (%)")
        ax.set_title(f"V = {V:g} V  (n_G = {len(g_v)})")
        if log_x and g_v["G"].min() > 0 and (g_v["G"].max() / g_v["G"].min() > 3):
            ax.set_xscale("log")
        ax.grid(alpha=0.3, which="both")

    for ax in axes.ravel()[len(V_curves):]:
        ax.set_visible(False)

    fig.suptitle("R vs G — one panel per HV setting (only V with >= 2 G)", fontsize=12)
    fig.tight_layout()
    return fig


def print_summary_R_vs_G(df):
    '''Text summary of R vs G for each V that has >= 2 G values.'''
    sub = df[df["valid"]].dropna(subset=["G", "R", "R_err"]).copy()
    if sub.empty:
        print("\n[print_summary_R_vs_G] no valid data")
        return

    print("\n=== R vs G summary (per HV setting, only V with >= 2 G) ===")
    print(
        f"  {'V':>6s}  {'n_G':>4s}  {'R_min (%)':>10s}  {'R_max (%)':>10s}  "
        f"{'spread rel':>11s}  {'G@min':>7s}  {'R@min ± err':>18s}"
    )
    print("  " + "-" * 82)

    for V, g in sub.groupby("V"):
        n_G = g["G"].nunique()
        if n_G < 2:
            continue
        i_min = g["R"].idxmin()
        r_min, r_err = g.loc[i_min, "R"], g.loc[i_min, "R_err"]
        r_max = g["R"].max()
        spread_rel = 100.0 * (r_max - r_min) / r_min if r_min > 0 else np.nan
        print(
            f"  {V:>6g}  {n_G:>4d}  {100*r_min:>10.3f}  {100*r_max:>10.3f}  "
            f"{spread_rel:>10.2f}%  {g.loc[i_min, 'G']:>7g}  "
            f"{100*r_min:>8.3f} ± {100*r_err:>4.3f}"
        )


def plot_mu_vs_V(df, *, title=None, ax=None):
    '''Plot 511 keV peak position mu vs HV, grouped by (G, S). Returns (Figure, Axes).'''
    import matplotlib.pyplot as plt

    owned_fig = ax is None
    if owned_fig:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
    else:
        fig = ax.figure

    sub = df[df["valid"]].dropna(subset=["V", "mu", "mu_err"]).copy()
    if sub.empty:
        ax.set_title("mu vs V: no valid data")
        return fig, ax

    for (g, s_val), grp in sub.groupby(["G", "S"]):
        grp = grp.sort_values("V")
        ax.errorbar(
            grp["V"], grp["mu"], yerr=grp["mu_err"],
            fmt="o-", capsize=3, label=f"G={g:g}, S={s_val:g}",
        )

    ax.set_xlabel("High Voltage V (V)")
    ax.set_ylabel("511 keV Peak Position μ (channels)")
    ax.set_title(title or "511 keV Peak Position vs HV")
    ax.grid(alpha=0.3)
    ax.legend()
    if owned_fig:
        fig.tight_layout()
    return fig, ax
