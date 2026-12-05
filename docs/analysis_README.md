# Analysis Scripts

Command-line analysis pipelines built on top of `lab_compton` (`src/lab_compton/`).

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
    ├── linearity_analysis.py   # MCA, amp, preamp & pulser linearity (Woodbury GLS + MC INL)
    ├── gain_linearity.py       # CAEN & TISCA coarse/fine gain linearity & FG slope calibration
    └── pmt_linearity.py        # PMT + amplifier gain law: ln(mu - ch0) = c + alpha*ln(V) + beta*ln(G_eff)
```

---

## 1. Datasets & Configuration

* **Optimization & PMT gain-law (`data/Optimization/<SCINT>/*.Spe`)**:
  Configured in `SCINT_CONFIG` inside `analysis/optimization/_config.py`:
  * **`Scintillator0`** / **`Scintillator1`**: `mode="grid"` — independent scan over $(G, V, S)$.
  * **`Scintillator0_fixed_ch`** / **`Scintillator1_fixed_ch`**: `mode="fixed_channel"` — iso-channel scan keeping the 511 keV peak near `mu_target`.

  To change cuts (`dead_max`, `min_channel`, `zero_channel`, `exclude`) or add a new dataset, edit `SCINT_CONFIG` in `analysis/optimization/_config.py` — every optimization and systematics script inherits those settings automatically.
* **Electronic chain linearity (`data/Linearity/*.csv`)**:
  Used directly by `linearity_analysis.py` (oscilloscope + pulser + MCA tables) and `gain_linearity.py` (`CAEN` / `TISCA` coarse and fine gain tables).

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

# 6. Electronic chain linearity (MCA, amplifiers, preamplifiers, pulser)
uv run analysis/linearity/linearity_analysis.py --minos
# Optional flags: --include-dial  --poly  --toys 5000  --png

# 7. Coarse & fine gain linearity (CAEN and TISCA)
uv run analysis/linearity/gain_linearity.py --minos
# Optional flags: --device CAEN  --sigma-fg 0.01  --png

# 8. PMT + amplifier gain-law linearity check (per shaping time S by default)
uv run analysis/linearity/pmt_linearity.py --scint Scintillator1 --hv-err 1.0 --no-show
# Optional flags: --zero-channel 0.0  --mu-cut 1200  --pool-shaping  --minos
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
* **`results/tables/linearity/` & `results/figures/linearity/`**:
  * `linearity_summary.csv`, `linearity_range_scales.csv`, `linearity_poly_gls.csv` — GLS slopes, MC `null95` INL verdicts, and polynomial checks (`linearity_<test>.pdf`, `poly_gls_<test>.pdf`, `linearity_overview.pdf`).
  * `gain_coarse_summary.csv`, `gain_fine_summary.csv`, `<device>_*_points.csv` — coarse/fine gain fits and relative FG step (`<device>_coarse_gain_linearity.pdf`, `<device>_fine_gain_G<gain>.pdf`, `<device>_fine_gain_slope_scaling.pdf`).
  * `<SCINT>/gain_law_summary.csv`, `gain_law_points_*.csv`, `gain_law_hv_predictions_*.csv` — power-law exponents $(\alpha, \beta)$, HV predictions, and saturation diagnostics (`<SCINT>/gain_law_S*.pdf`).
