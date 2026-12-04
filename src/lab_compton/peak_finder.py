'''
peak_finder.py

Scale-invariant peak detection for gamma-ray spectra using:
  1. Resampling onto u = ln(channel - zero_channel), where gain/HV shifts
     become rigid translations and relative peak width FWHM_u ≈ R is constant.
  2. SNIP (Sensitive Nonlinear Iterative Peak clipping) background estimation
     to strip the Compton continuum and step underneath photopeaks.
  3. Savitzky-Golay smoothing + scipy.signal.find_peaks constrained by the
     physical resolution bounds r_range (default R_RANGE_DEFAULT).
'''

import numpy as np
from scipy.signal import find_peaks, savgol_filter

# Default relative resolution range FWHM/(ch - ch0) for ANY photopeak in NaI(Tl):
R_RANGE_DEFAULT = (0.045, 0.30)


def snip_background(y, half_window, *, n_iter=None, decreasing=True, pad_edges=True):
    """
    Estimate the smooth continuum under peaks using the SNIP algorithm
    (Morháč et al., NIM A 401, 1997).

    Parameters
    ----------
    y : np.ndarray
        1D non-negative counts array.
    half_window : int
        Half-width of the clipping filter in bins (should exceed ~1.5 * FWHM).
    n_iter : int, optional
        Number of clipping iterations. Defaults to `half_window`.
    decreasing : bool
        If True (recommended), decrease filter width from `half_window` down
        to 1 for smoother background estimation under wide peaks.
    pad_edges : bool
        If True, pad the array edges before clipping so peaks near either end
        of the spectrum are not under-clipped by boundary pinning.

    Returns
    -------
    np.ndarray
        Estimated background array, same shape as `y`.
    """
    y_pos = np.maximum(np.asarray(y, dtype=float), 0.0)
    n = len(y_pos)
    if n < 5:
        return y_pos.copy()

    max_half = (n - 1) // 2
    target = int(half_window) if n_iter is None else int(n_iter)
    m = max(1, min(target, max_half))

    # LLS variance-stabilizing transform: v = ln(ln(sqrt(y + 1) + 1) + 1)
    v = np.log(np.log(np.sqrt(y_pos + 1.0) + 1.0) + 1.0)
    if pad_edges:
        v = np.pad(v, m, mode="edge")

    steps = range(m, 0, -1) if decreasing else range(1, m + 1)
    
    for p in steps:
        avg = 0.5 * (v[:-2 * p] + v[2 * p:])
        v[p:-p] = np.minimum(v[p:-p], avg)

    if pad_edges:
        v = v[m:-m]
    
    # Inverse LLS transform
    bkg = (np.exp(np.exp(v) - 1.0) - 1.0) ** 2 - 1.0
    return np.maximum(bkg, 0.0)


def _odd_int(x, minimum=5):
    k = max(int(round(x)), minimum)
    return k if k % 2 == 1 else k + 1


def prepare_search(spectrum, mu_ref=None, *, min_channel=0, search_half=None,
                   r_range=R_RANGE_DEFAULT, zero_channel=0.0, n_grid=None):
    """
    Resample the spectrum on u = ln(channel - zero_channel), subtract the SNIP background and
    smooth it. This is the part of the pipeline shared by `find_peak_candidates` and by the
    diagnostic plots (inspect_peak_finder.py), so that they cannot diverge.

    Returns None if the spectrum or the search range is too small, otherwise a dict with
        u_grid, x_grid, y_u, bkg_u, net_u, smooth_u : arrays on the logarithmic grid
        du            : grid step in u
        lo_x, hi_x    : linear search range [channels]
        s_lo, s_hi    : slice of the grid inside [lo_x, hi_x]; peaks are searched there
        r_lo, r_hi    : resolution range actually used
        channels, counts : the spectrum arrays used (float)
        first, last   : first and last channel
    """
    counts = np.asarray(spectrum.counts, dtype=float)
    channels = np.asarray(spectrum.channels, dtype=float)
    if len(channels) < 5 or len(counts) != len(channels):
        return None

    first, last = int(channels[0]), int(channels[-1])

    x_floor = max(float(first), float(min_channel), float(zero_channel) + 5.0)
    x_ceil = float(last)
    if x_ceil <= x_floor + 12:
        return None

    n_bins = max(2048, 2 * int(np.ceil(x_ceil - x_floor))) if n_grid is None else int(n_grid)
    if n_bins < 16:
        raise ValueError("n_grid must be at least 16")

    if mu_ref is None:
        lo_x, hi_x = x_floor, x_ceil
    else:
        if search_half is None:
            search_half = max(50.0, 0.5 * float(mu_ref))
        lo_x = max(x_floor, float(mu_ref) - float(search_half))
        hi_x = min(x_ceil, float(mu_ref) + float(search_half))

    if hi_x <= lo_x + 12:
        return None

    # 1. Resample onto uniform logarithmic axis u = ln(x - zero_channel)
    u_min = np.log(x_floor - zero_channel)
    u_max = np.log(x_ceil - zero_channel)
    u_grid = np.linspace(u_min, u_max, n_bins)
    du = (u_max - u_min) / (n_bins - 1)
    x_grid = zero_channel + np.exp(u_grid)
    y_u = np.interp(x_grid, channels, counts)

    # 2. SNIP in counts/channel; apply Jacobian dx/du = (x - zero_channel) to net signal & noise
    r_lo, r_hi = r_range if r_range is not None else R_RANGE_DEFAULT
    snip_half_u = max(5, int(round(1.5 * r_hi / du)))
    bkg_u = snip_background(y_u, half_window=snip_half_u, decreasing=True)
    jac = x_grid - zero_channel
    net_u = np.maximum(y_u - bkg_u, 0.0) * jac
    noise_u = np.sqrt(np.maximum(bkg_u, 1.0)) * jac

    # 3. Savitzky-Golay smoothing matched to minimum expected resolution
    max_sg = n_bins if n_bins % 2 == 1 else n_bins - 1
    sg_win = min(_odd_int(0.8 * r_lo / du, minimum=5), max_sg)
    smooth_u = np.maximum(savgol_filter(net_u, window_length=sg_win, polyorder=2), 0.0)

    in_search = np.flatnonzero((x_grid >= lo_x) & (x_grid <= hi_x))
    if len(in_search) < 5:
        return None

    return dict(
        u_grid=u_grid, x_grid=x_grid, y_u=y_u, bkg_u=bkg_u,
        net_u=net_u, smooth_u=smooth_u, noise_u=noise_u,
        du=du, lo_x=lo_x, hi_x=hi_x,
        s_lo=int(in_search[0]), s_hi=int(in_search[-1]) + 1,
        r_lo=r_lo, r_hi=r_hi,
        channels=channels, counts=counts, first=first, last=last,
    )


def find_peak_candidates(spectrum, mu_ref=None, *, min_channel=0,
                         search_half=None, fit_half_fwhm=2.5, min_half=8,
                         prominence_frac=0.10, n_sigma=5.0,
                         r_range=R_RANGE_DEFAULT,
                         zero_channel=0.0, n_grid=None):
    """
    Find all physically plausible photopeak candidates in `spectrum`.

    Returns
    -------
    list[dict]
        Each dict contains:
            'center'     : int, peak channel
            'window'     : (lo, hi), adaptive fit window in channels
            'fwhm_est'   : float, estimated FWHM in channels
            'R_est'      : float, estimated relative resolution FWHM / (ch - ch0)
            'prominence' : float, net prominence above SNIP background
            'snr'        : float, peak significance in Poisson sigmas
        Sorted by distance to `mu_ref` (if given) or by net prominence descending.
    """
    P = prepare_search(spectrum, mu_ref, min_channel=min_channel, search_half=search_half,
                        r_range=r_range, zero_channel=zero_channel, n_grid=n_grid)
    if P is None:
        return []
    
    x_grid, smooth_u, noise_u, du = P["x_grid"], P["smooth_u"], P["noise_u"], P["du"]
    r_lo, r_hi, s_lo, s_hi = P["r_lo"], P["r_hi"], P["s_lo"], P["s_hi"]
    first, last = P["first"], P["last"]

    smooth_sub = smooth_u[s_lo:s_hi]
    top = float(smooth_sub.max())
    if top <= 0:
        return []
	
    med_noise = float(np.median(noise_u[s_lo:s_hi]))
    min_dist_u = max(3, int(round(0.8 * r_lo / du)))
    w_min_u = max(2.0, 0.55 * r_lo / du)
    w_max_u = max(w_min_u + 2.0, 1.50 * r_hi / du)

    peaks_sub, props = find_peaks(
        smooth_sub,
        prominence=max(prominence_frac * top, n_sigma * med_noise),
        distance=min_dist_u,
        width=(w_min_u, w_max_u),
    )
    if len(peaks_sub) == 0:
        return []

    peaks = peaks_sub + s_lo
    widths_u = props["widths"]

    candidates = []
    for idx, prom, w_u in zip(peaks, props["prominences"], widths_u):
        snr = float(prom / max(noise_u[idx], 1.0))
        if snr < n_sigma:
            continue

        x_pk = float(x_grid[idx])
        centre = int(round(x_pk))
        if centre < min_channel:
            continue

        fwhm_u = float(w_u * du)
        fwhm_ch = fwhm_u * max(x_pk - zero_channel, 1.0)
        r_est = fwhm_u  # since FWHM_u ≈ FWHM_x / (x - zero_channel)

        half = max(int(round(fit_half_fwhm * fwhm_ch)), min_half)
        lo_w = max(centre - half, int(min_channel), first)
        hi_w = min(centre + half, last)
        if hi_w - lo_w < 12:
            continue

        candidates.append({
            "center": centre,
            "window": (lo_w, hi_w),
            "fwhm_est": fwhm_ch,
            "R_est": r_est,
            "prominence": float(prom),
            "snr": snr,
        })

    if mu_ref is not None:
        candidates.sort(key=lambda d: abs(d["center"] - mu_ref))
    else:
        candidates.sort(key=lambda d: d["prominence"], reverse=True)

    return candidates


def _find_peak_window(spectrum, mu_ref=None, *, min_channel=0,
                      search_half=None, fit_half_fwhm=2.5, min_half=8,
                      prominence_frac=0.10, n_sigma=5.0,
                      r_range=R_RANGE_DEFAULT,
                      zero_channel=0.0, n_grid=None, **kwargs):
    """
    Find the primary photopeak and return (window, found, fwhm_est).
    Returns the window of the best candidate (the one found by find_peak_candidates).
    """
    cands = find_peak_candidates(
        spectrum,
        mu_ref=mu_ref,
        min_channel=min_channel,
        search_half=search_half,
        fit_half_fwhm=fit_half_fwhm,
        min_half=min_half,
        prominence_frac=prominence_frac,
        n_sigma=n_sigma,
        r_range=r_range,
        zero_channel=zero_channel,
        n_grid=n_grid
    )
    if not cands:
        return None, False, np.nan
    best = cands[0]
    return best["window"], True, best["fwhm_est"]
