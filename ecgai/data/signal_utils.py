"""Convert raw ECG recordings of any sampling rate and lead order into the canonical stored form."""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from ecgai.core import FS, LEADS, N_LEADS, N_SAMPLES, UV_PER_MV

_LEAD_ALIASES = {
    "AVR": "aVR",
    "AVL": "aVL",
    "AVF": "aVF",
    "MLII": "II",
}


def normalize_lead_name(name: str) -> str:
    n = name.strip()
    up = n.upper()
    if up in _LEAD_ALIASES:
        return _LEAD_ALIASES[up]
    for lead in LEADS:
        if lead.upper() == up:
            return lead
    return n


_UNIT_TO_MV = {"mv": 1.0, "uv": 1e-3, "µv": 1e-3, "μv": 1e-3, "v": 1e3}


def read_wfdb(path: str) -> tuple[np.ndarray, float, list[str]]:
    """Read a WFDB record as (signal in mV [n_samples, n_leads], sampling rate, lead names).

    Works with wfdb 6.x (read_record) and older releases (rdsamp).
    """
    import wfdb

    if hasattr(wfdb, "read_record"):
        rec = wfdb.read_record(path, layout="uniform")
        sig = np.asarray(rec.signals.values, dtype=np.float64)
        fs = float(rec.metadata.fs)
        names = [ch.logical.name for ch in rec.metadata.channels]
        units = [ch.logical.units for ch in rec.metadata.channels]
    else:  # wfdb < 6
        sig, fields = wfdb.rdsamp(path)
        sig = np.asarray(sig, dtype=np.float64)
        fs = float(fields["fs"])
        names = list(fields["sig_name"])
        units = list(fields["units"])
    for j, unit in enumerate(units):
        factor = _UNIT_TO_MV.get(str(unit).strip().lower())
        if factor is None:
            raise ValueError(f"{path}: unsupported unit {unit!r} on channel {names[j]}")
        if factor != 1.0:
            sig[:, j] *= factor
    return sig, fs, names


def remove_held_tail(sig: np.ndarray, min_len: int = 8) -> tuple[np.ndarray, int]:
    """Remove a constant tail (every lead frozen at its last value) and return (signal, samples removed).

    Some sources pad the end of each record by repeating the last sample (every PTB-XL record
    ends with about 0.1 s of it). Drawn on a page this is a flat step at the right edge that real
    printouts do not have, and it marks the source dataset. The frozen samples are dropped and
    the remaining recording is stretched back to its original length with cubic interpolation, a
    time stretch of about 1% that leaves amplitudes untouched.

    sig: [n_samples, n_leads]. Tails shorter than min_len samples are left alone.
    """
    sig = np.asarray(sig, dtype=np.float64)
    n = sig.shape[0]
    frozen = np.all(sig == sig[-1], axis=1)
    moving = np.flatnonzero(~frozen)
    if moving.size == 0:
        return sig, 0  # flat line: nothing to recover
    held = n - 1 - int(moving[-1]) - 1  # repeats after the first frozen sample, which is real
    if held < min_len:
        return sig, 0
    keep = n - held
    from scipy.interpolate import CubicSpline

    stretched = CubicSpline(np.arange(keep), sig[:keep], axis=0)(np.linspace(0.0, keep - 1, n))
    return stretched, held


def to_canonical(sig_mv: np.ndarray, fs: float, lead_names: list[str] | tuple[str, ...]) -> np.ndarray:
    """Convert a recording to int16 microvolts, shape [12, N_SAMPLES], lead order LEADS, rate FS.

    sig_mv: float array [n_samples, n_leads] in millivolts (WFDB "physical" layout).
    fs: sampling rate of sig_mv in Hz.
    lead_names: names of the columns of sig_mv.

    Leads that are absent stay zero. NaN samples become zero. Recordings longer than
    DURATION_S are truncated from the start; shorter ones are zero padded at the end.
    """
    sig_mv = np.asarray(sig_mv, dtype=np.float64)
    if sig_mv.ndim != 2:
        raise ValueError(f"expected [n_samples, n_leads], got shape {sig_mv.shape}")
    if sig_mv.shape[1] != len(lead_names):
        raise ValueError("lead_names length does not match signal columns")
    sig_mv = np.nan_to_num(sig_mv, nan=0.0, posinf=0.0, neginf=0.0)

    if int(round(fs)) != FS:
        ratio = Fraction(FS, int(round(fs))).limit_denominator(1000)
        sig_mv = resample_poly(sig_mv, ratio.numerator, ratio.denominator, axis=0)

    out = np.zeros((N_LEADS, N_SAMPLES), dtype=np.float64)
    names = [normalize_lead_name(n) for n in lead_names]
    n = min(sig_mv.shape[0], N_SAMPLES)
    for j, lead in enumerate(LEADS):
        if lead in names:
            out[j, :n] = sig_mv[:n, names.index(lead)]
    out_uv = np.clip(np.round(out * UV_PER_MV), -32768, 32767)
    return out_uv.astype(np.int16)
