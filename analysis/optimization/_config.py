"""
Shared configuration and path helpers for the optimization analysis scripts.
"""

from pathlib import Path
import lab_compton.parameters as par

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SCINT = "Scintillator1"
DEFAULT_MODEL = "gauss_exp"

SCINT_CONFIG = {
    "Scintillator0": {
        "mode": "grid",           # independent scan on (G, V) grid
        "mu_target": None,
        "mu_tol": None,
        "dead_max": 20.0,
        "min_channel": 40,
        "zero_channel": 0.0,
        "zero_channel_err": 0.0,
        "r_range": (par.R_MIN_511, par.R_MAX_511),
        "max_d_ndof": par.D_NDOF_MAX,
        "exclude": set(),
    },
    "Scintillator1": {
        "mode": "grid",
        "mu_target": None,
        "mu_tol": None,
        "dead_max": 20.0,
        "min_channel": 40,
        "zero_channel": 0.0,
        "zero_channel_err": 0.0,
        "r_range": (par.R_MIN_511, par.R_MAX_511),
        "max_d_ndof": par.D_NDOF_MAX,
        "exclude": {"D1_HV493_G200_FG0_SH0p5", "D1_HV493_G200_SH0p5"},
    },
    "Scintillator0_fixed_ch": {
        "mode": "fixed_channel",  # iso-channel scan near mu_target
        "mu_target": 660.0,
        "mu_tol": 80.0,
        "dead_max": 50.0,
        "min_channel": 40,
        "zero_channel": 0.0,
        "zero_channel_err": 0.0,
        "r_range": (par.R_MIN_511, par.R_MAX_511),
        "max_d_ndof": par.D_NDOF_MAX,
        "exclude": {"D0_HV550_G500FG3p50SH1"},
    },
    "Scintillator1_fixed_ch": {
        "mode": "fixed_channel",
        "mu_target": 1600.0,
        "mu_tol": 80.0,
        "dead_max": 10.0,
        "min_channel": 40,
        "zero_channel": 0.0,
        "zero_channel_err": 0.0,
        "r_range": (par.R_MIN_511, par.R_MAX_511),
        "max_d_ndof": par.D_NDOF_MAX,
        "exclude": set(),
    },
    "Scintillator1_two_fixed_ch": {
        "mode": "fixed_channel",
        "mu_target": 660.0,
        "mu_tol": 80.0,
        "dead_max": 10.0,
        "min_channel": 40,
        "zero_channel": 0.0,
        "zero_channel_err": 0.0,
        "r_range": (par.R_MIN_511, par.R_MAX_511),
        "max_d_ndof": par.D_NDOF_MAX,
        "exclude": set(),
    },
    "Scintillator1_sh_time_SINGLEPEAK": {
        "mode": "fixed_channel",
        "mu_target": 1500.0,
        "mu_tol": 80.0,
        "dead_max": 10.0,
        "min_channel": 40,
        "zero_channel": 0.0,
        "zero_channel_err": 0.0,
        "r_range": (par.R_MIN_511, par.R_MAX_511),
        "max_d_ndof": par.D_NDOF_MAX,
        "exclude": set(),
    },
        "Scintillator0_sh_time": {
        "mode": "fixed_channel",
        "mu_target": 900,
        "mu_tol": 80.0,
        "dead_max": 10.0,
        "min_channel": 40,
        "zero_channel": 0.0,
        "zero_channel_err": 0.0,
        "r_range": (par.R_MIN_511, par.R_MAX_511),
        "max_d_ndof": par.D_NDOF_MAX,
        "exclude": set(),
    },
}


def get_context(scint: str = DEFAULT_SCINT) -> dict:
    """Return validated configuration and output directories for `scint`."""
    if scint not in SCINT_CONFIG:
        raise ValueError(f"Unknown dataset '{scint}'. Choose from: {list(SCINT_CONFIG)}")

    data_dir = PROJECT_ROOT / "data" / "Optimization" / scint
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    tables_dir = PROJECT_ROOT / "results" / "tables" / "optimization" / scint
    figures_dir = PROJECT_ROOT / "results" / "figures" / "optimization" / scint

    return {
        "scint": scint,
        "cfg": dict(SCINT_CONFIG[scint]),
        "data_dir": data_dir,
        "tables_dir": tables_dir,
        "figures_dir": figures_dir,
        "fits_fig_dir": figures_dir / "fits",
        "diag_fig_dir": figures_dir / "diagnostics",
    }
