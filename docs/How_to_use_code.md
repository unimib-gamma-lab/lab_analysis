# `lab_compton` — Operational Guide

## 1. Constants and Filename Parsing (`parameters.py`, `config.py`)

* **Main constants (`lab_compton.parameters`)**:
  * Physical: `ELECTRON_MASS` (`510.99895` keV), `ELECTRON_RADIUS`, `NA22_511`, `NA22_1274`, `FWHM_FACTOR` ($2\sqrt{2\ln 2}$).
  * Quality cuts: `R_MIN_511` (`0.055`), `R_MAX_511` (`0.200`), `D_NDOF_MAX` (`3.0`).
* **Accepted filename formats** (case-insensitive, `p` = decimal point):
  * `D1_HV493_G200_SH0p5.Spe` (no fine gain $\rightarrow$ `FG = 0.0`)
  * `D1_HV493_G200_FG1p25_SH0p5.Spe`
  * `D1_HV490_G500FG2SH0p5.Spe`

```python
from lab_compton.config import parse_filename, parse_run, parse_detector, effective_gain

# Extract (V, G_eff, S) where G_eff = G * (1 + fg_slope * FG)
V, G_eff, S = parse_filename("D1_HV493_G200_FG1p25_SH0p5.Spe")

# Extract RunConfig(D, V, G, S, FG) with G = coarse gain
cfg = parse_run("D1_HV493_G200_FG1p25_SH0p5.Spe")
```

---

## 2. Reading Maestro Spectra (`maestro_reader.py`)

```python
from lab_compton.maestro_reader import read_spe, read_dir

# Single file -> Spectrum(channels, counts, live, real, date, date_str, description, path, raw_sections)
s = read_spe("spettro.Spe")
print(s.channels, s.counts, s.live, s.real)

# Entire folder -> dict {key: Spectrum}
# key = path.stem (if recursive=False) or relative path without extension (if recursive=True)
spectra = read_dir(
    "dati/",
    pattern="*.Spe",      # case-insensitive filter
    sort_by="name",       # "name" (natural order: run2 < run10) or "date"
    skip_errors=True,
    recursive=False,
)
for name, sp in spectra.items():
    print(name, sp.live, sp.counts.sum())
```

---

## 3. Composite Models (`models.py`)

Keys in the `MODELS` dictionary follow the pattern **`<signal>_<background>[_step]`**:

* **Signal (`SIGNALS`)**:
  * `gauss`: symmetric Gaussian (`n_sig`, `mu`, `sigma`)
  * `cb`: one-sided Crystal Ball with low-energy tail (`n_sig`, `mu`, `sigma`, `alpha`, `n`)
  * `agauss`: split asymmetric Gaussian (`n_sig`, `mu`, `sigma`, `asym`)
  * `emg`: Exponentially Modified Gaussian with low-energy tail (`n_sig`, `mu`, `sigma`, `K`)
  * `jsu`: Johnson SU (`n_sig`, `mu`, `sigma`, `gamma`, `delta`)
* **Background (`BACKGROUNDS`)**:
  * `flat`: constant (`b_flat`)
  * `lin`: linear (`b_left`, `b_right`)
  * `exp`: exponential (`b_left`, `b_right`)
  * `poly2` / `poly3`: degree-2 and degree-3 Bernstein polynomials (`b_left`, `b_c1`, `[b_c2,]`, `b_right`)
  * `exppoly2`: $\exp(\text{quadratic})$ (`b_left`, `b_mid`, `b_right`)
* **Compton step (optional)**:
  * Append `_step` at the end (e.g., `gauss_exp_step`, `cb_lin_step`) to include `ComptonStep` (parameter `h`).

---

## 4. Single Peak Fit (`spectrum_fit.py`)

```python
from lab_compton.spectrum_fit import fit_peak

res = fit_peak(
    s.channels,
    s.counts,
    window=(340, 430),                  # inclusive endpoints (minimum 12 consecutive channels)
    model="gauss_exp",                  # key from MODELS
    p0=None,                            # optional dict to override initial guesses
    strategy=2,                         # Minuit strategy (0, 1, 2)
    minos=("n_sig", "mu", "sigma"),     # tuple of parameter names, single name, True (all), or None
)

print(res.summary())
```

### Extracting Results from `FitResult`

* **Fit diagnostics**:
  * `res.valid`, `res.accurate`, `res.at_limit`, `res.above_max_edm`
  * `res.warnings()` — list of warnings on convergence, covariance, parameter limits, or MINOS
  * `res.reduced_deviance()` — reduced deviance $D / \text{ndof}$
* **Fit parameters**:
  * `val, err_lo, err_hi = res.param("mu", minos=True)` — returns `(value, lower_err <= 0, upper_err >= 0)` using MINOS if valid, otherwise symmetric HESSE.
* **Peak position**:
  * `x_pk, x_pk_err = res.peak_position()` — **physical peak mode** ($\mu + \sigma\,\text{mode}_z$) with HESSE error propagated from the full covariance matrix; use this for energy calibration and resolution (corrects the shift between the Gaussian core $\mu$ and the true peak maximum in EMG).
* **Width and resolution**:
  * `fw, fw_err = res.fwhm()` — FWHM in channels with symmetric HESSE error from the full covariance matrix.
  * `fw, fw_lo, fw_hi = res.fwhm_asym()` — asymmetric MINOS errors for `gauss`, symmetric HESSE errors for non-Gaussian models.
  * `R, R_err = res.peak_resolution(zero_channel=0.0, zero_channel_err=0.0)` — resolution $\text{FWHM} / (x_{\text{peak}} - \text{ch}_0)$ with full covariance propagation.
* **Counts, curves, and residuals**:
  * `n, n_err = res.n_events()` / `n, n_lo, n_hi = res.n_events_asym()`
  * `comp = res.components(n_points=400)` — dict `{"x", "signal", "background", "step", "total"}` evaluated on a fine grid for plotting.
  * `res.residuals()` — normalized residuals `(counts - expected) / sqrt(expected)`
  * `res.expected` — expected counts per bin inside the fit window

---

## 5. Automatic Peak Detection (`peak_finder.py`)

Resamples the spectrum onto $u = \ln(\text{ch} - \text{ch}_0)$ (where relative peak width $\text{FWHM}_u \approx R$ is constant across the spectrum), estimates and subtracts the Compton continuum via SNIP, applies Savitzky-Golay smoothing, and extracts physically plausible peak candidates.

```python
from lab_compton.peak_finder import find_peak_candidates, prepare_search, snip_background

# Find photopeak candidates (sorted by net prominence descending, or by distance to mu_ref)
candidates = find_peak_candidates(
    s,
    mu_ref=None,                # expected peak channel, or None to scan the full spectrum
    min_channel=30,             # ignore low-channel noise / X-ray edge
    search_half=None,           # search half-width around mu_ref (default: max(50, 0.5 * mu_ref))
    fit_half_fwhm=2.5,          # adaptive fit window half-width in units of estimated FWHM
    prominence_frac=0.10,       # minimum prominence relative to tallest peak in search range
    n_sigma=5.0,                # minimum significance above SNIP background (Poisson sigmas)
    r_range=(0.045, 0.30),      # allowed relative resolution bounds R = FWHM / (ch - ch0)
    zero_channel=0.0,
    n_grid=2048,
)

# Each candidate dict contains: 'center', 'window', 'fwhm_est', 'R_est', 'prominence', 'snr'
best = candidates[0]
res = fit_peak(s.channels, s.counts, window=best["window"], model="gauss_exp")
```

### Practical Tips
* **511 keV HV/gain scans**: `resolution_scan` automatically overrides `r_range` with `(par.R_MIN_511, par.R_MAX_511)` (`0.055–0.200`).
* **Calibration sources (< 511 keV) & Compton peaks**: keep the broader default `r_range=(0.045, 0.30)` because $R(E) \propto 1/\sqrt{E}$ increases at lower energies. For multi-line sources with weak peaks, lower `prominence_frac` (e.g., `0.02`) or query each line with `mu_ref`.
* **Diagnostics**: `prepare_search(s, ...)` returns the intermediate `u_grid`, `y_u`, `bkg_u`, and `smooth_u` arrays used by `find_peak_candidates`.

---

## 6. Resolution Scan Analysis (`resolution_scan.py`)

Loads a folder of `.Spe` spectra, locates and fits the 511 keV photopeak in each run, models $R(V)$ or $R(G, V)$ via Minuit least-squares, and extracts the optimal operating point.

```python
from lab_compton.resolution_scan import (
    load_scan,
    fit_curve,
    fit_groups,
    fit_surface,
    best_setting,
)

# 1. Load & fit 511 keV peak across a scan folder (one detector per folder)
df = load_scan(
    "data/Optimization/Scintillator1/",
    mu_ref=None,                # fixed channel (iso-channel scan), callable(V, G, S), or None
    model="gauss_exp",          # peak lineshape passed to fit_peak
    zero_channel=0.0,
    zero_channel_err=0.0,
    dead_max=20.0,              # reject runs with dead time > 20%
)

# 2A. Workflow A — Independent (G, V) grid scan
results, summary = fit_groups(df, min_points=4)
best_1d = best_setting(summary, method="pmt")       # method: "pmt", "parabola" ("par"), or "data"

surf = fit_surface(df, include_cross=False)         # 2D quadratic surface in (V, log10(G))
best_2d = best_setting(surf)

# 2B. Workflow B — Iso-channel scan (G and V adjusted together to keep peak at mu_ref)
df_iso = load_scan("data/Optimization/Scintillator1_fixed_ch/", mu_ref=1600)
curve = fit_curve(df_iso, model="pmt")              # model: "pmt" or "parabola"
best_iso = best_setting(curve)

# Inspect any ScanFitResult object (curve or surf)
m = curve.minimum()             # dict with V_opt, V_err_lo, V_err_hi, R_opt, R_opt_err, chi2, ndof, in_range
r_pred = curve.eval([800, 900]) # evaluate fitted curve (or surf.eval(G, V))
```

### Practical Tips
* **Models**: `"pmt"` fits $R(V) = \sqrt{R_0^2 + c^2(V/V_0 - V_0/V)^2}$; `"parabola"` fits $R(V) = R_0 + c(V - V_0)^2$ with Minos asymmetric uncertainties on $V_0$ and $R_0$.
* **Iso-channel vs. 2D grid**: `fit_surface` checks $\vert{}r(V, \log_{10} G)\vert{} \le 0.985$ and raises a `ValueError` on collinear iso-channel scans — use `fit_curve` in that case.
* **Out-of-range minima**: if the fitted minimum falls outside the scanned HV range, `best_setting` raises a `ValueError` unless `require_in_range=False` (or `method="data"` is used).

---

## 7. Scan Plotting & Summaries (`scan_plotting.py`)

Pure presentation utilities for visualizing HV/gain/shaping scans (`matplotlib` is imported lazily inside each function).

```python
from lab_compton.scan_plotting import (
    plot_scan,
    plot_groups,
    print_group_summary,
    plot_optimum_map,
    plot_surface,
    plot_R_vs_G,
    plot_R_vs_G_grid,
    print_summary_R_vs_G,
    plot_mu_vs_V,
)

# 1. Text summaries
print_group_summary(summary)        # one line per (G, S) with PMT & parabola optima
print_summary_R_vs_G(df)            # resolution spread vs gain at fixed HV

# 2. 1D resolution curves R(V)
plot_scan(curve_pmt, res_par=curve_par, title="Iso-channel scan")  # single panel (or pass df + ScanFitResults)
fig, axes = plot_groups(results, summary, ncols=3)                 # grid of all (G, S) groups

# 3. 2D maps over (G, S) or (G, V)
plot_optimum_map(summary, method="pmt", value="R")  # value="R" (%) or "V" (optimum HV)
plot_surface(surf)                                  # contour map of 2D R(G, V) surface fit

# 4. Gain dependence & peak position diagnostics
plot_R_vs_G(df)                     # all HV series overlaid on one plot
plot_R_vs_G_grid(df, ncols=3)       # one panel per HV with >= 2 gains
fig, ax = plot_mu_vs_V(df)          # 511 keV peak position vs HV
```

### Practical Tips
* **Iso-channel scans**: `plot_scan(curve)` automatically detects when the first argument is a `ScanFitResult` (`model="pmt"` or `"parabola"`) and overlays its curve and uncertainty band without extra arguments.
* **Headless execution**: `matplotlib` is only imported when a `plot_*` function is called, so text summaries (`print_group_summary`, `print_summary_R_vs_G`) work without a display backend.

---

## 8. Systematic Uncertainties (`systematics.py`)

Estimates per-file systematic uncertainties on resolution $R$ and peak position $\mu$ as the semi-dispersion $(\max - \min)/2$ across fit-window half-widths and peak lineshape models, combines both sources in quadrature, attaches total uncertainties to the nominal scan `DataFrame`, and propagates variants onto $R(V)$ curve optima.

```python
from lab_compton.systematics import (
    window_systematics,
    model_systematics,
    combine_systematics,
    attach_systematics,
    curve_systematics,
    print_systematics,
)

# Forward nominal load_scan settings so selection criteria stay identical
scan_kw = dict(mu_ref=1600.0, dead_max=10.0, exclude={"bad_run"})

# 1. Vary fit window half-width (in units of estimated FWHM)
df_w, spread_win = window_systematics(
    "data/Optimization/Scintillator1_fixed_ch/",
    variants=(1.5, 2.0, 2.5, 3.0, 4.0),
    **scan_kw,
)

# 2. Vary peak lineshape model
df_m, spread_mod = model_systematics(
    "data/Optimization/Scintillator1_fixed_ch/",
    models=None,                        # defaults to all registered models in _DEFAULT_MODELS
    exclude_models=("gauss_flat",),     # skip specific lineshape keys if needed
    **scan_kw,
)

# 3. Combine in quadrature and print summary
syst_df = combine_systematics(spread_win, spread_mod)
print_systematics(syst_df, label="Total systematics")

# 4. Merge onto nominal scan DataFrame -> adds R_tot_err and mu_tot_err
df_with_syst = attach_systematics(df, syst_df)

# 5. Propagate variant curves onto R(V) optimum (V_opt, R_opt)
_, curve_syst_win = curve_systematics(df_w, "fit_half_fwhm", model="pmt")
```

### Practical Tips
* **`exclude` vs `exclude_models`**: pass `exclude={...}` to skip specific `.Spe` filenames (forwarded to `load_scan`), and `exclude_models=(...)` to omit specific lineshape models from `model_systematics`.
* **Propagating total errors into curve fits**: `fit_curve` and `fit_groups` read the `"R_err"` column; if you want $R(V)$ parameter uncertainties to include systematics, pass `df_with_syst.assign(R_err=df_with_syst["R_tot_err"])`.
* **Minimum variants**: files where fewer than 2 variants pass convergence and $D/\text{ndof}$ checks get `NaN` for that systematic source so a single surviving fit is never mistaken for zero systematic spread.

---

## 9. Linearity Utilities (`linearity_core.py`)

Shared statistical and plotting utilities for pulser, oscilloscope, and MCA linearity analyses.

```python
from pathlib import Path
from lab_compton.linearity_core import (
    mca_centroid,
    fit_linear_minuit,
    fit_poly_gls,
    inl_metrics,
    plot_fit_with_pulls,
)

# 1. Two-channel MCA centroid with quantization floor sqrt(sigma_bin^2 + 1/12)
ch_mean, sigma_ch, sigma_bin = mca_centroid(
    df,
    ch1_col="ch1",
    n1_col="ch1_counts",
    n2_col="ch2_counts",
    ch2_col="ch2",
)

# 2. Linear fit y = m*x + q (1D effective errors or 2D m-dependent block covariance)
res = fit_linear_minuit(
    x, y, sy,
    sx=0.0,                 # scalar/array x-error (ignored if cov_builder is provided)
    cov_builder=None,       # optional callable(m) -> (N, N) covariance matrix
    use_minos=False,
)
# res keys: 'm', 'm_err', 'q', 'q_err', 'chi2', 'ndof', 'chi2_red', 'p_value',
#           'inl_pct', 'rms_pct', 'valid', 'pull', 'sigma_eff', 'cov_matrix', 'cov_inv'

# 3. Cholesky-whitened polynomial GLS comparison (deg = 1, 2, 3)
poly2 = fit_poly_gls(deg=2, x=x, y=y, sy=sy, sx=sx, cov_builder=None)

# 4. Integral non-linearity (% full scale) and standardized two-panel figure
inl_pct, rms_pct = inl_metrics(x, y)
plot_fit_with_pulls(
    x, y, sx, sy, res["m"], res["q"], res["pull"],
    xlabel="Input", ylabel="Output", title="Linearity Fit",
    info_text=f"INL = {inl_pct:.2f}%",
    out_paths=[Path("linearity_fit.pdf")],
)
```

### Practical Tips
* **Woodbury GLS covariance**: pass `cov_builder` (from `linearity_analysis.make_block_cov_builder`) to marginalize correlated per-range oscilloscope DC gain tolerances without adding nuisance parameters to Minuit.
* **Vectorized Monte Carlo INL**: `inl_metrics(x, y)` operates along `axis=-1`, accepting 2D arrays `(n_toys, n_points)` directly to simulate null INL distributions.
