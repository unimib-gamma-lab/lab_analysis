import re
from pathlib import Path
from typing import NamedTuple, Optional

'''
Accepted file names (case-insensitive, 'p' = decimal point):
    D1_HV493_G200_SH0p5.Spe              no FG in the name -> FG = DEFAULT_FG (0)
    D1_HV493_G200_FG1p25_SH0p5.Spe       FG with separators
    D1_HV490_G500FG2SH0p5.Spe            FG attached to G and SH
    hv1000_g050_fg1_sh1.Spe
'''

DEFAULT_FG = 0.0   # FG assumed when the name has no FG token
DEFAULT_FG_SLOPE = 0.2     # f(FG)/f(0) = 1 + FG_SLOPE*FG ; 0.2 = nominal (f = 0.5 + 0.1*FG)

FG_SLOPES: dict[int, float] = {
    0: 0.200,  
    1: 0.200, 
}

_NUM = r"\d+(?:p\d+)?"
_FG = r"(?:fg|fine[_\-]?gain|fine)"
_FILENAME_RE = re.compile(
    rf"(?:^|[_\-])h?v(?P<V>{_NUM})[_\-]?g(?P<G>{_NUM})"
    rf"(?:[_\-]?{_FG}[_\-]?{_NUM})?[_\-]?sh?(?P<S>{_NUM})"
    rf"(?:[_\-]?{_FG}[_\-]?{_NUM})?",
    re.IGNORECASE,
)
_DETECTOR_RE = re.compile(r"(?:^|[_\-])d(?P<D>\d+)(?:[_\-.]|$)", re.IGNORECASE)
_FINE_GAIN_NAME_RE = re.compile(
    rf"(?:^|(?<=[\d_\-])){_FG}[_\-]?(?P<FG>{_NUM})(?=[_\-.]|s|$)",
    re.IGNORECASE,
)



class RunConfig(NamedTuple):
    D:  Optional[int]
    V:  int | float
    G:  int | float
    S:  int | float
    FG: int | float

    def g_eff(self, fg_slope: Optional[float] = None) -> float:
        return effective_gain(self.G, self.FG, D=self.D, fg_slope=fg_slope)


def _to_number(token: str) -> int | float:
    """'050' -> 50, '0p5' -> 0.5"""
    x = float(token.lower().replace("p", "."))
    return int(x) if x.is_integer() else x


def parse_detector(name: str) -> Optional[int]:
    """Extract detector index D (e.g. 0 or 1) from a filename, or None if absent."""
    m = _DETECTOR_RE.search(name)
    return int(m.group("D")) if m else None


def parse_fine_gain(name: str) -> Optional[int | float]:
    """Extract fine gain FG from a filename (e.g. FG1p25 -> 1.25), or None if absent."""
    m = _FINE_GAIN_NAME_RE.search(name)
    return _to_number(m.group("FG")) if m else None

def effective_gain(
    G: float,
    FG: float = DEFAULT_FG,
    D: Optional[int] = None,
    fg_slope: Optional[float] = None,
) -> float:
    """G_eff = G * (1 + fg_slope * FG) with slope specific for detector D."""
    if not 0 <= FG <= 10:
        raise ValueError(f"fine gain {FG} outside the knob range 0-10")
    if fg_slope is None:
        fg_slope = FG_SLOPES.get(D, DEFAULT_FG_SLOPE) if D is not None else DEFAULT_FG_SLOPE
    return G * (1.0 + fg_slope * FG)


def _parse_vgs(name: str):
    """(V, G, S) with the COARSE gain, or None if the name does not match."""
    m = _FILENAME_RE.search(name)
    if not m:
        return None
    return _to_number(m.group("V")), _to_number(m.group("G")), _to_number(m.group("S"))


def parse_filename(name: str):
    """
    Extract (V, G_eff, S) from a filename, with G_eff = effective_gain(G, FG).
    G_eff == G when FG = 0 or the name has no FG.
    
    Returns
    -------
    (V, G_eff, S) : tuple of int/float, or None if the name does not match.
    """
    vgs = _parse_vgs(name)
    if vgs is None:
        return None
    V, G, S = vgs
    fg = parse_fine_gain(name)
    d = parse_detector(name)
    return V, effective_gain(G, DEFAULT_FG if fg is None else fg, D=d), S


def parse_run(name: str) -> Optional[RunConfig]:
    """
    Extract RunConfig(D, V, G, S, FG) from a filename (and optional .Spe text/path),
    or None if (V, G, S) does not match.
    """
    vgs = _parse_vgs(name)
    if vgs is None:
        return None
    fg = parse_fine_gain(name)
    if fg is None:
        fg = DEFAULT_FG
    return RunConfig(parse_detector(name), *vgs, FG=fg)      # G = coarse gain