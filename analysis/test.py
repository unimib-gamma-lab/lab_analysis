	from lab_compton.maestro_reader import read_spe, read_dir

# Single file -> Spectrum(channels, counts, live, real, date, date_str, description, path, raw_sections)
s = read_spe("/home/ale_bomei/Uni/lab_analysis/data/Optimization/Scintillator1_two_fixed_ch/D1_HV612_G20FG6SH1.Spe")
print(s.channels, s.counts, s.live, s.real)

from lab_compton.peak_finder import find_peak_candidates, prepare_search, snip_background
from lab_compton.spectrum_fit import fit_peak

# Find photopeak candidates (sorted by net prominence descending, or by distance to mu_ref)
candidates = find_peak_candidates(
    s,
    mu_ref=660,                # expected peak channel, or None to scan the full spectrum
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
    
print(res.summary())

