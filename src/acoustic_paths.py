from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import io, signal

from config import RAW_DATA_DIR, SAMPLE_RATE


PANDAR_SOURCE = "RWTH Aachen PANDAR measured Bose QC20 in-ear ANC headphone paths"


@dataclass(frozen=True)
class HeadphonePaths:
    primary: np.ndarray
    secondary: np.ndarray
    estimated_secondary: np.ndarray
    source: str
    profile: str


def _normalize_path(path: np.ndarray, peak: float = 1.0) -> np.ndarray:
    path = np.asarray(path, dtype=np.float64).reshape(-1)
    path = np.nan_to_num(path)
    max_abs = np.max(np.abs(path)) if path.size else 0.0
    if max_abs > 0:
        path = peak * path / max_abs
    return path


def _trim_or_pad(path: np.ndarray, taps: int) -> np.ndarray:
    path = np.asarray(path, dtype=np.float64).reshape(-1)
    if path.size >= taps:
        return path[:taps]
    return np.pad(path, (0, taps - path.size))


def _minimum_phase_fir(
    sample_rate: int,
    taps: int,
    breakpoints_hz: list[float],
    gains_db: list[float],
    delay_samples: int,
    peak: float,
) -> np.ndarray:
    freqs = np.asarray(breakpoints_hz, dtype=np.float64)
    gains = 10 ** (np.asarray(gains_db, dtype=np.float64) / 20)
    if freqs[0] > 0:
        freqs = np.insert(freqs, 0, 0.0)
        gains = np.insert(gains, 0, gains[0])
    nyquist = sample_rate / 2
    if freqs[-1] < nyquist:
        freqs = np.append(freqs, nyquist)
        gains = np.append(gains, gains[-1])
    linear = signal.firwin2(taps, freqs, gains, fs=sample_rate, window="hann")
    minimum = signal.minimum_phase(linear + 1e-8, method="homomorphic")
    path = np.zeros(taps, dtype=np.float64)
    usable = min(taps - delay_samples, minimum.size)
    path[delay_samples : delay_samples + usable] = minimum[:usable]
    return _normalize_path(path, peak=peak)


def _qc20_like_paths(
    sample_rate: int,
    mismatch: float,
    profile: str,
    seed: int,
) -> HeadphonePaths:
    """Fallback FIRs shaped from public QC20 in-ear ANC measurement context."""
    rng = np.random.default_rng(seed)

    leakage_profiles = {
        "sealed": ([20, 40, 80, 150, 300, 700, 1500, 4000, 7800], [-18, -14, -8, -4, -1, -5, -11, -20, -30]),
        "leaky": ([20, 40, 80, 150, 300, 700, 1500, 4000, 7800], [-6, -5, -3, -1, 0, -3, -8, -16, -24]),
        "shallow_fit": ([20, 40, 80, 150, 300, 700, 1500, 4000, 7800], [-3, -2, -1, 0, -1, -5, -12, -22, -30]),
    }
    secondary_profiles = {
        "sealed": ([20, 80, 150, 300, 700, 1200, 2500, 5000, 7800], [-12, -4, 0, 1, 4, 1, -4, -13, -24]),
        "leaky": ([20, 80, 150, 300, 700, 1200, 2500, 5000, 7800], [-16, -7, -2, 0, 2, 0, -6, -15, -26]),
        "shallow_fit": ([20, 80, 150, 300, 700, 1200, 2500, 5000, 7800], [-18, -8, -3, 0, 3, 1, -3, -12, -22]),
    }
    if profile not in leakage_profiles:
        raise ValueError(f"Unsupported headphone profile: {profile}")

    primary_freqs, primary_gains = leakage_profiles[profile]
    secondary_freqs, secondary_gains = secondary_profiles[profile]

    primary = _minimum_phase_fir(
        sample_rate,
        taps=161,
        breakpoints_hz=primary_freqs,
        gains_db=primary_gains,
        delay_samples=max(3, round(0.00045 * sample_rate)),
        peak=0.45,
    )
    secondary = _minimum_phase_fir(
        sample_rate,
        taps=129,
        breakpoints_hz=secondary_freqs,
        gains_db=secondary_gains,
        delay_samples=max(2, round(0.00018 * sample_rate)),
        peak=0.35,
    )

    estimated_secondary = secondary + rng.normal(
        0.0,
        mismatch * (np.std(secondary) + 1e-12),
        size=secondary.shape,
    )
    estimated_secondary = signal.lfilter(signal.firwin(9, 0.35), [1.0], estimated_secondary)

    return HeadphonePaths(
        primary=primary,
        secondary=secondary,
        estimated_secondary=_trim_or_pad(estimated_secondary, secondary.size),
        source=f"QC20-like fallback shaped from {PANDAR_SOURCE}; MAT files were not found locally.",
        profile=profile,
    )


def _iter_numeric_arrays(obj: Any) -> list[np.ndarray]:
    arrays: list[np.ndarray] = []
    if isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.number) and obj.size >= 16:
            arrays.append(np.asarray(obj, dtype=np.float64).reshape(-1))
        elif obj.dtype == object:
            for item in obj.flat:
                arrays.extend(_iter_numeric_arrays(item))
    elif hasattr(obj, "_fieldnames"):
        for field in obj._fieldnames:
            arrays.extend(_iter_numeric_arrays(getattr(obj, field)))
    return arrays


def _load_first_path(paths: list[Path], keywords: tuple[str, ...], taps: int) -> np.ndarray | None:
    candidates = [
        path
        for path in paths
        if any(keyword in path.name.lower() for keyword in keywords)
    ]
    for path in candidates:
        try:
            mat = io.loadmat(path, squeeze_me=True, struct_as_record=False)
        except (NotImplementedError, ValueError, OSError):
            continue
        arrays: list[np.ndarray] = []
        for key, value in mat.items():
            if key.startswith("__"):
                continue
            arrays.extend(_iter_numeric_arrays(value))
        if arrays:
            longest = max(arrays, key=lambda arr: arr.size)
            return _trim_or_pad(_normalize_path(longest), taps)
    return None


def load_headphone_paths(
    sample_rate: int = SAMPLE_RATE,
    mismatch: float = 0.08,
    profile: str = "sealed",
    seed: int = 42,
    source: str = "auto",
) -> HeadphonePaths:
    if source == "qc20_synthetic":
        return _qc20_like_paths(sample_rate, mismatch, profile, seed)
    if source != "auto":
        raise ValueError(f"Unsupported path source: {source}")

    pandar_dir = RAW_DATA_DIR / "pandar"
    mat_files = sorted(pandar_dir.rglob("*.mat")) if pandar_dir.exists() else []
    primary = _load_first_path(mat_files, ("primary", "p_path", "ppath"), taps=160)
    secondary = _load_first_path(mat_files, ("secondary", "s_path", "spath"), taps=128)
    if primary is None or secondary is None:
        return _qc20_like_paths(sample_rate, mismatch, profile, seed)

    rng = np.random.default_rng(seed)
    estimated_secondary = secondary + rng.normal(
        0.0,
        mismatch * (np.std(secondary) + 1e-12),
        size=secondary.shape,
    )
    return HeadphonePaths(
        primary=primary,
        secondary=secondary,
        estimated_secondary=estimated_secondary,
        source=f"{PANDAR_SOURCE}; loaded from {pandar_dir}.",
        profile=profile,
    )
