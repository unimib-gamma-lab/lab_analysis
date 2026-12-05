"""
Diagnostic tool for the logarithmic SNIP + Savitzky-Golay peak finder.
Prints a candidate table and saves a multipage PDF (avoiding dozens of GUI windows).
"""

import argparse
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import DEFAULT_SCINT, SCINT_CONFIG, get_context
from lab_compton.maestro_reader import read_dir
from lab_compton.peak_finder import find_peak_candidates, prepare_search

N_GRID = 2048


def plot_peak_finder_diagnostic(
    spectrum,
    *,
    mu_ref=None,
    min_channel=40,
    zero_channel=0.0,
    n_grid=N_GRID,
    r_range=(0.055, 0.200),
    title=None,
):
    """Plot logarithmic u-space SNIP search and linear channel-space fit window."""
    kw = dict(
        mu_ref=mu_ref,
        min_channel=min_channel,
        zero_channel=zero_channel,
        n_grid=n_grid,
        r_range=r_range,
    )
    P = prepare_search(spectrum, **kw)
    cands = find_peak_candidates(spectrum, **kw)

    fig, (ax_u, ax_x) = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle(title or spectrum.path.stem, fontsize=11.5, fontweight="bold")
    if P is None:
        for ax in (ax_u, ax_x):
            ax.text(
                0.5, 0.5, "Spectrum or search range too small",
                ha="center", va="center", transform=ax.transAxes,
            )
        return fig

    channels, counts = P["channels"], P["counts"]
    u_grid, x_grid = P["u_grid"], P["x_grid"]
    y_u, bkg_u, smooth_u = P["y_u"], P["bkg_u"], P["smooth_u"]

    # Left panel: logarithmic coordinate u
    jac = x_grid - zero_channel
    ax_u.plot(u_grid, y_u * jac, color="0.4", lw=1.0, label="Resampled y(u) · dx/du")
    ax_u.plot(u_grid, bkg_u * jac, color="tab:orange", lw=1.5, label="SNIP background · dx/du")
    ax_u.plot(u_grid, smooth_u, color="tab:blue", lw=1.5, label="Net Savitzky-Golay")
    for i, c in enumerate(cands):
        u_pk = np.log(c["center"] - zero_channel)
        ax_u.axvline(
            u_pk,
            color="tab:green" if i == 0 else "tab:red",
            ls="--" if i == 0 else ":",
            lw=1.3,
            label=f"Chosen ch {c['center']}" if i == 0 else f"Alt. cand. ch {c['center']}",
        )
    ax_u.set_xlabel(r"$u = \ln(\mathrm{channel} - \mathrm{ch}_0)$")
    ax_u.set_ylabel("Counts")
    ax_u.set_title("1. Logarithmic Space (Scale-Invariant Width)")
    ax_u.legend(fontsize=8)
    ax_u.grid(alpha=0.25)

    # Right panel: linear channel space and proposed window
    ax_x.step(channels, counts, where="mid", color="0.35", lw=0.9, label="Raw spectrum")
    bkg_x = np.interp(channels, x_grid, bkg_u, left=np.nan, right=np.nan)
    ax_x.plot(channels, bkg_x, color="tab:orange", lw=1.3, label="SNIP background")

    for i, c in enumerate(cands):
        if i == 0:
            lo_w, hi_w = c["window"]
            ax_x.axvspan(
                lo_w, hi_w, color="tab:green", alpha=0.20,
                label=f"Fit window [{lo_w}, {hi_w}]",
            )
            ax_x.axvline(c["center"], color="tab:green", ls="--", lw=1.3)
        else:
            ax_x.axvline(
                c["center"], color="tab:red", ls=":", lw=1.2,
                label=f"Rejected ch {c['center']} (R={c['R_est']:.3f})",
            )

    if mu_ref is not None:
        ax_x.axvline(mu_ref, color="purple", ls="-.", lw=1.0, alpha=0.7, label=f"mu_ref={mu_ref:.0f}")

    ax_x.set_xlim(0, P["last"])
    ax_x.set_xlabel("Channel")
    ax_x.set_ylabel("Counts")
    ax_x.set_title("2. Linear Channel Space and Proposed Window")
    ax_x.legend(fontsize=8)
    ax_x.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description="Peak-finder diagnostic plots.")
    parser.add_argument("--scint", default=DEFAULT_SCINT, choices=list(SCINT_CONFIG))
    parser.add_argument("--file", default=None, help="Optional single file stem to inspect interactively")
    parser.add_argument("--show", action="store_true", help="Display plots on screen (default saves PDF only unless --file)")
    args = parser.parse_args()

    ctx = get_context(args.scint)
    cfg = ctx["cfg"]
    ctx["diag_fig_dir"].mkdir(parents=True, exist_ok=True)

    spectra = read_dir(ctx["data_dir"], pattern="*.Spe")
    if args.file is not None:
        if args.file not in spectra:
            raise KeyError(f"File '{args.file}' not found in {ctx['data_dir']}")
        spectra = {args.file: spectra[args.file]}

    mu_ref = cfg["mu_target"]
    min_ch = cfg["min_channel"]
    ch0 = cfg["zero_channel"]
    r_range = cfg["r_range"]

    print(f"[{ctx['scint']}] min_channel={min_ch}  mu_ref={mu_ref}  r_range={r_range}  n_grid={N_GRID}")
    print(f"{'File':<26} {'N_cand':>6} {'Center':>7} {'Window':>13} {'FWHM_est':>9} {'R_est':>7} {'SNR':>7}")
    print("-" * 80)

    target_spectra = []
    for name, s in sorted(spectra.items()):
        if "bkg" in name.lower():
            continue
        target_spectra.append((name, s))
        cands = find_peak_candidates(
            s, mu_ref=mu_ref, min_channel=min_ch,
            zero_channel=ch0, n_grid=N_GRID, r_range=r_range,
        )
        if not cands:
            print(f"{name:<26} {0:>6} {'NONE':>7}")
            continue
        best = cands[0]
        win_str = f"({best['window'][0]}, {best['window'][1]})"
        print(
            f"{name:<26} {len(cands):>6} {best['center']:>7} {win_str:>13} "
            f"{best['fwhm_est']:>9.1f} {best['R_est']:>7.3f} {best['snr']:>7.1f}"
        )

    out_pdf = ctx["diag_fig_dir"] / (
        f"peak_finder_{args.file}.pdf" if args.file else "peak_finder_diagnostics.pdf"
    )
    with PdfPages(out_pdf) as pdf:
        for name, s in target_spectra:
            fig = plot_peak_finder_diagnostic(
                s,
                mu_ref=mu_ref,
                min_channel=min_ch,
                zero_channel=ch0,
                n_grid=N_GRID,
                r_range=r_range,
                title=f"{ctx['scint']} — {name}",
            )
            pdf.savefig(fig, bbox_inches="tight")
            if args.show or args.file is not None:
                plt.show()
            plt.close(fig)

    print(f"\nSaved {len(target_spectra)} diagnostic pages to: {out_pdf}")


if __name__ == "__main__":
    main()
