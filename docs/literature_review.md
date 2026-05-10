# ANC Paper Survey and Reproduction Plan

Last updated: 2026-05-08

## Goal

This project currently frames ANC as environment-aware profile selection. To move closer to true active noise control, the most practical path is:

1. Reproduce a classical feedforward FxLMS / normalized FxLMS baseline in simulation.
2. Add realistic constraints: measured or headphone-shaped primary and secondary paths, secondary-path mismatch, broadband noise, nonlinear loudspeaker behavior, and latency.
3. Reproduce a recent neural ANC idea on top of the same simulation harness.

## Recommended paper stack

### 1. FxLMS baseline and computational tradeoffs

- Paper: "A survey on filtered-x least mean square-based active noise control systems with emphasis on reducing computational complexity"
- Year: 2023
- Link: https://link.springer.com/article/10.1186/s13634-023-01088-x
- Why it matters: FxLMS is still the baseline that most ANC papers need to beat. This is the right starting point for a credible reproduction because it gives us the standard signal flow and the common efficiency variants.
- Reproduction target: single-channel feedforward normalized FxLMS with primary path, secondary path, estimated secondary path, residual-error curve, and noise-reduction metric.

### 1a. Headphone acoustic paths

- Dataset: RWTH Aachen PANDAR database.
- Device context: measured primary, secondary, and feedback paths for a Bose QC20 in-ear ANC headphone.
- Link: https://www.iks.rwth-aachen.de/en/research/tools-downloads/databases/paths-for-active-noise-cancellation-development-and-research/
- Reproduction target: use the measured MAT files when available under `data/raw/pandar/`; otherwise use a deterministic QC20-like fallback with sealed, leaky, and shallow-fit profiles.

### 2. Deep ANC

- Paper: "Deep ANC: A Deep Learning Approach to Active Noise Control"
- Year: 2021
- Link: https://pmc.ncbi.nlm.nih.gov/articles/PMC8328877/
- Why it matters: This is one of the core deep-learning ANC references. It uses a convolutional recurrent network to estimate the canceling signal from the reference signal, and introduces delay compensation for ANC latency.
- Reproduction target: simplified CRN or causal temporal model trained in simulation to predict anti-noise, then compared against FxLMS.

### 3. WaveNet-Volterra Neural Networks for ANC

- Paper: "WaveNet-Volterra Neural Networks for Active Noise Control: A Fully Causal Approach"
- Year: 2025
- Link: https://arxiv.org/abs/2504.04450
- Why it matters: This is a strong recent candidate because it explicitly focuses on causality, nonlinear modeling, and fairer comparison against optimized adaptive-filter baselines. The arXiv page also reports that source code is available.
- Reproduction target: after FxLMS is stable, implement or adapt a causal dilated-convolution controller and compare against the same simulated nonlinear path.

### 4. Latent FxLMS

- Paper: "Latent FxLMS: Accelerating Active Noise Control with Neural Adaptive Filters"
- Year: 2025
- Link: https://arxiv.org/abs/2507.03854
- Why it matters: This is a clean bridge between classical FxLMS and neural methods. It keeps the adaptive-filter framing but constrains filter adaptation to a learned low-dimensional manifold.
- Reproduction target: generate a bank of steady-state FxLMS filters for multiple synthetic paths, train a small autoencoder on filter coefficients, then update a latent vector instead of all filter taps.

### 5. Wireless ANC survey

- Paper: "A Survey of Integrating Wireless Technology into Active Noise Control"
- Year: 2024
- Link: https://arxiv.org/abs/2405.12496
- Why it matters: Useful product context for earbuds, headphones, windows, and headrests. It is less central for the first reproduction, but good for interview framing around practical systems.

## Suggested first reproduction

Start with `src/fxlms_sim.py` and `src/acoustic_paths.py`.

Expected outputs:

- `outputs/metrics/fxlms_baseline_metrics.json`
- `outputs/figures/fxlms_baseline.png`

Metrics:

- input RMS at the error microphone before control
- residual RMS after convergence
- dB reduction
- convergence curve in short windows

Success criteria for the first pass:

- residual error decreases over time with normalized FxLMS
- dB reduction is positive and stable across at least two noise types
- secondary-path mismatch can visibly degrade performance

## Next upgrade path

1. Add a dataset of synthetic acoustic paths and store steady-state control filters.
2. Train a coefficient autoencoder for Latent FxLMS.
3. Add a nonlinear loudspeaker stage and compare FxLMS against a causal neural controller.
4. Tie the existing environment classifier to controller/profile selection so the project story becomes: environment awareness plus adaptive ANC algorithm selection.
