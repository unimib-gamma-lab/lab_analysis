"""
Quick visual overview (log scale) of all raw .Spe files in a dataset,
with dead-time and count-rate annotations.
"""

import argparse
import math
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import DEFAULT_SCINT, SCINT_CONFIG, get_context
from lab_compton.maestro_reader import read_dir

NCOLS = 5


def plot_raw_overview(spectra: dict, scint: str, dead_max: float = 20.0):
    items = sorted(spectra.items())
    n_files = len(items)
    ncols = min(NCOLS, max(n_files, 1))
    nrows = math.ceil(n_files / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.8 * ncols, 3.8 * nrows),
        constrained_layout=True,
        sharex=True,
    )
    axes_flat = np.atleast_1d(axes).ravel()

    for i, (name, s) in enumerate(items):
        ax = axes_flat[i]
        ax.step(s.channels, s.counts + 0.5, where="mid", color="steelblue", lw=0.9)
        ax.set_yscale("log")
        ax.set_xlim(0, len(s.channels) - 1)
        ax.grid(alpha=0.3)
        ax.set_title(name, fontsize=9.5, pad=4)

        dead_pct = 100.0 * (1.0 - s.live / s.real) if (s.real and s.real > 0) else np.nan
        rate_hz = s.counts.sum() / s.live if (s.live and s.live > 0) else np.nan
        high_dead = np.isfinite(dead_pct) and dead_pct > dead_max

        stats_text = (
            f"max={s.counts.max()} | tot={s.counts.sum():.0f}\n"
            f"live={s.live:.0f}s | dead={dead_pct:.1f}% ({rate_hz:.0f} Hz)"
        )
        ax.text(
            0.96,
            0.95,
            stats_text,
            transform=ax.transAxes,
            fontsize=7.3,
            ha="right",
            va="top",
            color="crimson" if high_dead else "black",
            bbox=dict(
                boxstyle="round,pad=0.25",
                fc="white",
                ec="crimson" if high_dead else "gray",
                alpha=0.88,
            ),
        )

        cumsum = np.cumsum(s.counts)
        if cumsum[-1] > 0:
            idx_95 = np.searchsorted(cumsum, 0.95 * cumsum[-1])
            ax.axvspan(0, idx_95, alpha=0.15, color="orange")
        ax.axvline(s.counts.argmax(), color="red", ls="--", lw=1.0)

        if i >= (nrows - 1) * ncols:
            ax.set_xlabel("Channel")
        if i % ncols == 0:
            ax.set_ylabel("Counts (log)")

    for ax in axes_flat[n_files:]:
        ax.set_visible(False)

    legend_elements = [
        Line2D([0], [0], color="red", ls="--", lw=1.0, label="Max bin"),
        Patch(facecolor="orange", alpha=0.3, label="95% of counts"),
    ]
    fig.legend(handles=legend_elements, loc="upper right", fontsize=9.5)
    fig.suptitle(f"Raw spectra overview — {scint} ({n_files} files)", fontsize=13)
    return fig


def main():
    parser = argparse.ArgumentParser(description="Overview of raw .Spe spectra.")
    parser.add_argument("--scint", default=DEFAULT_SCINT, choices=list(SCINT_CONFIG))
    parser.add_argument("--no-show", action="store_true", help="Save PDF without opening GUI window")
    args = parser.parse_args()

    ctx = get_context(args.scint)
    ctx["diag_fig_dir"].mkdir(parents=True, exist_ok=True)

    spectra = read_dir(ctx["data_dir"], pattern="*.Spe")
    print(f"[{ctx['scint']}] Found {len(spectra)} spectra in {ctx['data_dir']}")

    fig = plot_raw_overview(spectra, ctx["scint"], dead_max=ctx["cfg"]["dead_max"])
    out_pdf = ctx["diag_fig_dir"] / "raw_spectra_overview.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Saved overview to: {out_pdf}")

    if not args.no_show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
