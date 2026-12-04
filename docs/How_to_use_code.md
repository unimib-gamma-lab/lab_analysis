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

# Extract (V, G_eff, S) where G_eff = G * (1 + 0.2 * FG)
V, G_eff, S = parse_filename("D1_HV493_G200_FG1p25_SH0p5.Spe")

# Extract RunConfig(D, V, G, S, FG) with G = coarse gain (also reads FG from .Spe header if missing in filename)
cfg = parse_run("D1_HV493_G200_SH0p5.Spe", spe_source="dati/D1_HV493_G200_SH0p5.Spe")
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
  * `mu, mu_err = res.centroid()` — fit location parameter `mu` with symmetric HESSE error.
* **Width and resolution**:
  * `fw, fw_err = res.fwhm()` — FWHM in channels with symmetric HESSE error from the full covariance matrix.
  * `fw, fw_lo, fw_hi = res.fwhm_asym()` — asymmetric MINOS errors for `gauss`, symmetric HESSE errors for non-Gaussian models.
  * `R, R_err = res.peak_resolution(zero_channel=0.0, zero_channel_err=0.0)` — resolution $\text{FWHM} / (x_{\text{peak}} - \text{ch}_0)$ with full covariance propagation.
* **Counts and residuals**:
  * `n, n_err = res.n_events()` / `n, n_lo, n_hi = res.n_events_asym()`
  * `res.residuals()` — normalized residuals `(counts - expected) / sqrt(expected)`
  * `res.expected` — expected counts per bin inside the fit window
