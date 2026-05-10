from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from acoustic_paths import load_headphone_paths
from config import FIGURES_DIR, METRICS_DIR, RANDOM_SEED, SAMPLE_RATE


DEFAULT_STEP_SIZES = {
    "fxlms": 0.0008,
    "nfxlms": 0.02,
}


@dataclass(frozen=True)
class FxLMSConfig:
    sample_rate: int = SAMPLE_RATE
    duration_seconds: float = 6.0
    control_filter_taps: int = 96
    step_size: float = 0.02
    normalization_epsilon: float = 1e-4
    control_limit: float = 8.0
    window_samples: int = 1024
    secondary_path_mismatch: float = 0.08
    noise_kind: str = "engine"
    algorithm: str = "nfxlms"
    path_source: str = "auto"
    headphone_profile: str = "sealed"
    seed: int = RANDOM_SEED


def _decaying_path(rng: np.random.Generator, taps: int, delay: int) -> np.ndarray:
    path = np.zeros(taps, dtype=np.float64)
    active = taps - delay
    envelope = np.exp(-np.linspace(0.0, 3.0, active))
    path[delay:] = rng.normal(0.0, 1.0, active) * envelope
    norm = np.linalg.norm(path)
    if norm > 0:
        path /= norm
    return path


def _make_reference_noise(config: FxLMSConfig) -> np.ndarray:
    rng = np.random.default_rng(config.seed)
    n_samples = int(config.sample_rate * config.duration_seconds)
    white = rng.normal(0.0, 1.0, n_samples)

    if config.noise_kind == "engine":
        lowpass = signal.firwin(129, 450, fs=config.sample_rate)
        shaped = signal.lfilter(lowpass, [1.0], white)
        t = np.arange(n_samples) / config.sample_rate
        tones = 0.45 * np.sin(2 * np.pi * 90 * t) + 0.25 * np.sin(2 * np.pi * 180 * t)
        x = shaped + tones
    elif config.noise_kind == "broadband":
        bandpass = signal.firwin(129, [80, 1200], pass_zero=False, fs=config.sample_rate)
        x = signal.lfilter(bandpass, [1.0], white)
    else:
        raise ValueError(f"Unsupported noise kind: {config.noise_kind}")

    return x / (np.std(x) + 1e-12)


def _windowed_rms_db(values: np.ndarray, window_samples: int) -> np.ndarray:
    usable = values[: len(values) - (len(values) % window_samples)]
    windows = usable.reshape(-1, window_samples)
    rms = np.sqrt(np.mean(windows**2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-12)


def run_fxlms(config: FxLMSConfig) -> dict[str, object]:
    rng = np.random.default_rng(config.seed)
    reference = _make_reference_noise(config)

    if config.path_source == "random":
        primary_path = _decaying_path(rng, taps=128, delay=16)
        secondary_path = _decaying_path(rng, taps=96, delay=8)
        estimated_secondary_path = secondary_path + rng.normal(
            0.0,
            config.secondary_path_mismatch * np.std(secondary_path),
            size=secondary_path.shape,
        )
        path_metadata = {
            "path_source": "random synthetic decaying FIRs",
            "headphone_profile": "none",
        }
    else:
        paths = load_headphone_paths(
            sample_rate=config.sample_rate,
            mismatch=config.secondary_path_mismatch,
            profile=config.headphone_profile,
            seed=config.seed,
            source=config.path_source,
        )
        primary_path = paths.primary
        secondary_path = paths.secondary
        estimated_secondary_path = paths.estimated_secondary
        path_metadata = {
            "path_source": paths.source,
            "headphone_profile": paths.profile,
        }

    desired = signal.lfilter(primary_path, [1.0], reference)
    filtered_reference = signal.lfilter(estimated_secondary_path, [1.0], reference)

    weights = np.zeros(config.control_filter_taps, dtype=np.float64)
    reference_buffer = np.zeros(config.control_filter_taps, dtype=np.float64)
    filtered_reference_buffer = np.zeros(config.control_filter_taps, dtype=np.float64)
    secondary_buffer = np.zeros(len(secondary_path), dtype=np.float64)

    control = np.zeros_like(reference)
    secondary_output = np.zeros_like(reference)
    error = np.zeros_like(reference)

    for n, sample in enumerate(reference):
        reference_buffer[1:] = reference_buffer[:-1]
        reference_buffer[0] = sample
        filtered_reference_buffer[1:] = filtered_reference_buffer[:-1]
        filtered_reference_buffer[0] = filtered_reference[n]

        raw_control = float(np.dot(weights, reference_buffer))
        control[n] = float(np.clip(raw_control, -config.control_limit, config.control_limit))

        secondary_buffer[1:] = secondary_buffer[:-1]
        secondary_buffer[0] = control[n]
        secondary_output[n] = float(np.dot(secondary_path, secondary_buffer))

        error[n] = desired[n] + secondary_output[n]
        if config.algorithm == "fxlms":
            update_gain = config.step_size
        elif config.algorithm == "nfxlms":
            update_gain = config.step_size / (
                config.normalization_epsilon
                + float(np.dot(filtered_reference_buffer, filtered_reference_buffer))
            )
        else:
            raise ValueError(f"Unsupported algorithm: {config.algorithm}")
        weights -= update_gain * error[n] * filtered_reference_buffer

    warmup = int(0.2 * len(error))
    tail = int(0.25 * len(error))
    input_rms = float(np.sqrt(np.mean(desired[warmup:] ** 2)))
    residual_rms = float(np.sqrt(np.mean(error[-tail:] ** 2)))
    reduction_db = float(20 * np.log10((input_rms + 1e-12) / (residual_rms + 1e-12)))

    return {
        "config": asdict(config),
        "input_rms": input_rms,
        "residual_rms": residual_rms,
        "reduction_db": reduction_db,
        "final_weight_l2": float(np.linalg.norm(weights)),
        **path_metadata,
        "desired": desired,
        "error": error,
        "control": control,
        "primary_path": primary_path,
        "secondary_path": secondary_path,
        "error_rms_db": _windowed_rms_db(error, config.window_samples),
        "desired_rms_db": _windowed_rms_db(desired, config.window_samples),
    }


def save_outputs(result: dict[str, object], output_stem: str) -> tuple[Path, Path]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_path = METRICS_DIR / f"{output_stem}_metrics.json"
    figure_path = FIGURES_DIR / f"{output_stem}.png"

    metrics = {
        key: value
        for key, value in result.items()
        if key
        not in {
            "desired",
            "error",
            "control",
            "primary_path",
            "secondary_path",
            "error_rms_db",
            "desired_rms_db",
        }
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    desired_rms_db = np.asarray(result["desired_rms_db"])
    error_rms_db = np.asarray(result["error_rms_db"])
    seconds = (
        np.arange(len(error_rms_db))
        * result["config"]["window_samples"]
        / result["config"]["sample_rate"]
    )

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)
    axes[0].plot(seconds, desired_rms_db, label="Before control", linewidth=1.8)
    axes[0].plot(seconds, error_rms_db, label=f"After {result['config']['algorithm']}", linewidth=1.8)
    axes[0].set_title("ANC residual error over time")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Windowed RMS (dB)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    preview = min(2500, len(result["desired"]))
    t = np.arange(preview) / result["config"]["sample_rate"]
    axes[1].plot(t, np.asarray(result["desired"])[:preview], label="Before control", alpha=0.8)
    axes[1].plot(t, np.asarray(result["error"])[:preview], label="Residual", alpha=0.8)
    axes[1].set_title("Waveform preview")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(np.asarray(result["primary_path"]), label="Primary path", linewidth=1.6)
    axes[2].plot(np.asarray(result["secondary_path"]), label="Secondary path", linewidth=1.6)
    axes[2].set_title("Headphone acoustic path FIRs")
    axes[2].set_xlabel("Tap")
    axes[2].set_ylabel("Amplitude")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.savefig(figure_path, dpi=160)
    plt.close(fig)
    return metrics_path, figure_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single-channel feedforward headphone ANC simulation.")
    parser.add_argument("--noise-kind", choices=["engine", "broadband"], default="engine")
    parser.add_argument("--step-size", type=float, default=None)
    parser.add_argument("--algorithm", choices=["fxlms", "nfxlms"], default=FxLMSConfig.algorithm)
    parser.add_argument("--duration-seconds", type=float, default=FxLMSConfig.duration_seconds)
    parser.add_argument("--secondary-path-mismatch", type=float, default=FxLMSConfig.secondary_path_mismatch)
    parser.add_argument("--path-source", choices=["auto", "qc20_synthetic", "random"], default=FxLMSConfig.path_source)
    parser.add_argument("--headphone-profile", choices=["sealed", "leaky", "shallow_fit"], default=FxLMSConfig.headphone_profile)
    parser.add_argument("--output-stem", default="fxlms_baseline")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    step_size = args.step_size
    if step_size is None:
        step_size = DEFAULT_STEP_SIZES[args.algorithm]
    config = FxLMSConfig(
        duration_seconds=args.duration_seconds,
        step_size=step_size,
        algorithm=args.algorithm,
        secondary_path_mismatch=args.secondary_path_mismatch,
        noise_kind=args.noise_kind,
        path_source=args.path_source,
        headphone_profile=args.headphone_profile,
    )
    result = run_fxlms(config)
    metrics_path, figure_path = save_outputs(result, args.output_stem)
    print(f"{config.algorithm} reduction: {result['reduction_db']:.2f} dB")
    print(f"Path source: {result['path_source']}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    main()
