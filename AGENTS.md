# AGENTS.md

## Project Summary

This repository is an ANC-oriented audio AI prototype titled **Noise Environment Classification for Adaptive ANC Profile Selection**.

The central idea is not to replace classical active noise cancellation with an end-to-end neural controller. Instead, the project treats AI as an environment-awareness front end: a lightweight model classifies short environmental audio windows, maps the predicted scene to an ANC operating profile, and leaves low-latency anti-noise generation to a classical ANC controller.

The project currently combines two tracks:

1. A small log-mel CNN for environmental scene awareness and ANC profile selection.
2. A single-channel feedforward headphone ANC simulation using FxLMS / normalized FxLMS.

## Product Framing

The target application is a TWS earbud or headphone system where ANC behavior depends on:

- external noise type, such as bus, metro, traffic, speech-rich indoor ambience, or quiet outdoor sound;
- acoustic conditions, such as fit, leakage, user motion, and ear-canal coupling;
- system constraints, such as latency, power, model size, stability, comfort, and safety;
- product behavior, such as profile switching, transparency transitions, and cancellation aggressiveness.

The recommended framing is:

> The ML model provides scene context for adaptive ANC profile selection. The real-time ANC controller remains responsible for anti-noise generation and residual-error control.

Avoid claiming this is a production ANC system or that the neural model directly synthesizes final anti-noise.

## Repository Layout

```text
.
├── README.md
├── requirements.txt
├── AGENTS.md
├── data
│   ├── raw
│   └── processed
├── docs
│   ├── literature_review.md
│   ├── project_brief.md
│   ├── resume_interview_notes.md
│   └── weekly_plan.md
├── experiments
│   └── experiment_log.md
├── outputs
│   ├── figures
│   └── metrics
└── src
    ├── acoustic_paths.py
    ├── anc_profiles.py
    ├── config.py
    ├── dataset.py
    ├── evaluate.py
    ├── features.py
    ├── fxlms_sim.py
    ├── model.py
    ├── train.py
    └── visualize_model.py
```

## Core Components

### Scene-Awareness Model

- `src/features.py` loads mono audio and converts waveforms into log-mel spectrograms.
- Default feature settings are in `src/config.py`: 16 kHz audio, 1-second clips, 64 mel bins, `n_fft=512`, and `hop_length=160`.
- `src/model.py` defines `SmallAudioCNN`, a configurable CNN over log-mel features.
- `src/visualize_model.py` renders model architecture diagrams and prints parameter summaries.
- `src/train.py` is currently a placeholder training entrypoint. It supports architecture controls, but dataset parsing, DataLoader setup, train/validation split, and the epoch loop still need to be implemented.
- `src/dataset.py` contains the dataset wrapper and currently returns no real samples from `build_placeholder_samples()`.

The model architecture is controlled with:

- `--conv-channels`, for example `16,32,64` or `8,16`;
- `--classifier-hidden`, for example `128` or `128,64`;
- `--dropout`, applied after classifier hidden layers.

### ANC Profile Mapping

`src/anc_profiles.py` maps scene labels to coarse ANC profiles:

- `airport`, `shopping_mall`, `metro_station` -> `indoor_public`
- `street_pedestrian`, `public_square`, `street_traffic` -> `urban_outdoor`
- `tram`, `bus`, `metro` -> `transit`
- `park` -> `quiet_comfort`

Unknown scenes default to `indoor_public`.

This mapping is intentionally interpretable and safer than giving a classifier direct control over closed-loop ANC filter parameters.

### ANC Simulation

`src/fxlms_sim.py` implements a single-channel feedforward ANC simulation with:

- engine-like low-frequency noise generation;
- low-frequency broadband noise generation;
- primary and secondary acoustic paths;
- FxLMS and normalized FxLMS update modes;
- secondary-path mismatch;
- output figures and JSON metrics.

`src/acoustic_paths.py` loads headphone acoustic paths. It first looks for RWTH Aachen PANDAR measured Bose QC20 path MAT files under `data/raw/pandar/`. If those files are absent, it uses deterministic QC20-like fallback FIRs with `sealed`, `leaky`, and `shallow_fit` profiles.

Current local data only contains `.gitkeep` placeholders, so the simulation uses the QC20-like fallback paths.

## Useful Commands

Install dependencies in a Python environment:

```bash
pip install -r requirements.txt
```

Visualize the default CNN:

```bash
python src/visualize_model.py --num-classes 4 --conv-channels 16,32,64
```

Visualize a smaller edge-oriented CNN:

```bash
python src/visualize_model.py --num-classes 4 --conv-channels 8,16 --output outputs/figures/model_architecture_tiny.png
```

Run the training placeholder:

```bash
python src/train.py --conv-channels 16,32,64 --classifier-hidden 128 --dropout 0.2
```

Run scene-to-profile mapping examples:

```bash
python src/evaluate.py
```

Run normalized FxLMS headphone simulations:

```bash
python src/fxlms_sim.py --output-stem nfxlms_headphone_engine
python src/fxlms_sim.py --noise-kind broadband --headphone-profile leaky --output-stem nfxlms_headphone_broadband_leaky
```

Run classic FxLMS baselines:

```bash
python src/fxlms_sim.py --algorithm fxlms --step-size 0.0008 --output-stem fxlms_baseline
python src/fxlms_sim.py --algorithm fxlms --step-size 0.0008 --noise-kind broadband --output-stem fxlms_broadband
```

## Current Outputs

Existing figures are stored in `outputs/figures/`.

Existing metrics are stored in `outputs/metrics/`.

Notable current normalized FxLMS results:

- Engine-like low-frequency noise, sealed QC20-like fallback path: about `35.22 dB` reduction.
- Low-frequency broadband noise, leaky QC20-like fallback path: about `38.90 dB` reduction.

Older classic FxLMS baseline outputs show smaller reductions, around `3.8-4.1 dB`.

Treat these as simulation artifacts only, not production headset claims.

## Documentation Notes

- `README.md` is the main project narrative and contains diagrams, commands, status, and interview framing.
- `docs/project_brief.md` summarizes the problem statement, inputs, outputs, scene labels, ANC profiles, evaluation questions, and non-goals.
- `docs/literature_review.md` lists the ANC research path: FxLMS baseline, PANDAR headphone paths, Deep ANC, WaveNet-Volterra neural ANC, Latent FxLMS, and wireless ANC context.
- `docs/resume_interview_notes.md` contains resume bullets and short verbal explanations.
- `docs/weekly_plan.md` outlines a four-week roadmap.
- `experiments/experiment_log.md` is still a mostly empty template.

## Dependencies

The project uses Python with:

- `numpy`
- `scipy`
- `librosa`
- `soundfile`
- `matplotlib`
- `scikit-learn`
- `torch`
- `torchaudio`
- `pandas`
- `tqdm`

## Current Status

Completed:

- ANC-oriented project framing.
- Scene-to-profile mapping.
- Log-mel feature extraction.
- Configurable small CNN definition.
- Model architecture visualization.
- Single-channel feedforward ANC simulation.
- Normalized FxLMS headphone-path simulation with QC20-like fallback paths.
- Engine-like and low-frequency broadband simulation figures and metrics.

Still needed:

- Integrate a real dataset, ideally TAU Urban Acoustic Scenes 2022 Mobile.
- Implement dataset parsing in `src/dataset.py`.
- Add a real training loop, validation split, metrics, and confusion matrix export.
- Compare rule-based profile selection with CNN-based scene classification.
- Add model size, latency, quantization, and edge-export discussion.
- Add profile hysteresis to avoid unstable rapid switching.
- Connect classifier outputs more directly to ANC simulation/profile experiments.
- Explore neural ANC reproductions only after the classical normalized FxLMS baseline remains stable.

## Development Guidance For Future Agents

- Preserve the project framing: AI supports adaptive ANC profile selection; it does not replace the ANC controller.
- Prefer small, interpretable additions over broad rewrites.
- Keep generated artifacts under `outputs/figures`, `outputs/metrics`, or `outputs/models`.
- Keep raw and processed datasets under `data/raw` and `data/processed`.
- Be careful when editing `src/fxlms_sim.py` and `src/acoustic_paths.py`; they encode the ANC control-path story and current metrics.
- If adding dataset support, make it configurable and document the expected folder structure.
- If changing simulation defaults, regenerate metrics and update README claims so the numbers stay consistent.
- Do not present fallback QC20-like paths as measured data. They are deterministic synthetic paths shaped around the PANDAR/QC20 measurement context.
- When adding interviews or resume material, emphasize realistic product constraints: latency, power, comfort, stability, leakage, and safety-aware profile behavior.
