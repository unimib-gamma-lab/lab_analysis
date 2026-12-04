# Analysis Scripts

Command-line analysis pipelines built on top of `lab_compton`.

```text
analysis/
├── optimization/
│   ├── _config.py              # Single source of truth for dataset paths, modes, and quality cuts
│   ├── inspect_spectra.py      # Log-scale raw overview + dead-time / rate check
│   ├── inspect_peak_finder.py  # Logarithmic SNIP + fit-window diagnostic (multipage PDF)
│   ├── run_optimization.py     # Nominal 511 keV fits + R(V) / R(G,V) optimum extraction
│   ├── run_systematics.py      # Window & lineshape systematics + R(V) minimum propagation
│   └── model_comparison.py     # Exploratory benchmark across all 60 registered models
└── linearity/
    └── gain_law.py             # PMT + amplifier gain-law fit: ln(mu - ch0) = c + alpha*ln(V) + beta*ln(G_eff)
```

---

## 1. Datasets & Configuration (`optimization/_config.py`)

All optimization scripts expect raw `.Spe` files directly inside:

```text
data/Optimization/<SCINT>/*.Spe
```

Configured datasets in `SCINT_CONFIG`:
* **`Scintillator0`** / **`Scintillator1`**: `mode="grid"` — independent scan over $(G, V, S)$.
* **`Scintillator0_fixed_ch`** / **`Scintillator1_fixed_ch`**: `mode="fixed_channel"` — iso-channel scan keeping the 511 keV peak near `mu_target`.

To change cuts (`dead_max`, `min_channel`, `zero_channel`, `exclude`) or add a new dataset, edit `SCINT_CONFIG` in `analysis/optimization/_config.py` — every optimization and systematics script inherits those settings automatically.

---

## 2. Standard Workflow

Run from the repository root with `uv run`:

```bash
# 1. Quick visual check of raw spectra, live time, and dead time
uv run analysis/optimization/inspect_spectra.py --scint Scintillator1 --no-show

# 2. Verify SNIP background and automatic fit windows (saves multipage PDF)
uv run analysis/optimization/inspect_peak_finder.py --scint Scintillator1
# Inspect a single file interactively:
uv run analysis/optimization/inspect_peak_finder.py --scint Scintillator1 --file D1_HV500_G200_SH0p5

# 3. Nominal optimization analysis (fits, R(V) curves, 1D/2D optima, per-fit PDFs)
uv run analysis/optimization/run_optimization.py --scint Scintillator1 --no-show
# Optional filters: --shaping 0.5  --model gauss_exp  --no-fit-plots

# 4. Systematic uncertainties (requires scan_fits.csv from step 3 to attach R_tot_err)
uv run analysis/optimization/run_systematics.py --scint Scintillator1

# 5. (Optional) Exploratory benchmark across all 60 models in MODELS
uv run analysis/optimization/model_comparison.py --scint Scintillator1 --no-show

# 6. PMT + amplifier gain-law linearity check (per shaping time S by default)
uv run analysis/linearity/gain_law.py --scint Scintillator1 --no-show
```

---

## 3. Output Structure

All outputs are written under `results/` grouped by study and dataset:

* **`results/tables/optimization/<SCINT>/`**:
  * `scan_fits.csv` — nominal per-spectrum fit parameters (`mu`, `R`, `deviance`, `ndof`, `dead_pct`, window).
  * `scan_fits_with_syst.csv` — nominal table merged with `syst_window`, `syst_model`, `R_tot_err`, and `mu_tot_err`.
  * `group_summary.csv` / `gv_surface_summary.csv` / `iso_channel_fit_summary.csv` — fitted $R(V)$ or $R(G, V)$ minima.
  * `systematics_combined.csv` & `curve_systematics_*.csv` — per-file and curve-optimum systematic spreads.
  * `model_comparison_all.csv` — full table from the 60-model exploratory benchmark.
* **`results/figures/optimization/<SCINT>/`**:
  * `diagnostics/` — `raw_spectra_overview.pdf` and `peak_finder_diagnostics.pdf`.
  * `fits/` — per-spectrum fit + residual PDFs.
  * `R_vs_V.pdf` (or `fixed_mu_scan.pdf`), `R_vs_G.pdf`, `mu_vs_V.pdf`, `optimum_map.pdf`, `R_vs_GV_surface.pdf`, `systematics_breakdown.pdf`.
* **`results/tables/linearity/<SCINT>/` & `results/figures/linearity/<SCINT>/`**:
  * `gain_law_summary.csv` and `gain_law_S*.pdf` (fit, HV pulls, and amplitude saturation check).
