# ANC-Oriented Audio AI Project

`Noise Environment Classification for Adaptive ANC Profile Selection`

This repository is an ANC-oriented audio AI project focused on a realistic headphone / earbud use case: using a lightweight model to understand the current noise environment and support adaptive ANC profile selection. It combines that environment-awareness front end with a normalized FxLMS headphone ANC simulation so the project stays connected to the actual control problem.

The project does not claim to replace classical ANC with a black-box model. Instead, it frames AI as an environment-awareness front end. The classical ANC controller remains responsible for low-latency anti-noise generation and residual-error control.

## Project Focus

In a real TWS earbud or headphone system, ANC performance depends on more than the controller alone:

- Noise type: subway rumble, bus engine noise, traffic, speech, mall ambience, wind-like broadband noise
- Acoustic conditions: fit, leakage, user motion, and ear-canal coupling
- System constraints: latency, power, model size, stability, and comfort
- Product behavior: cancellation strength, safety awareness, transparency-mode transitions, and profile switching

This project positions the AI model as:

> An environment-awareness module for adaptive ANC support, not a complete end-to-end ANC controller.

The model classifies short environmental audio segments and maps the predicted scene to a small set of ANC operating profiles. The ANC controller can then use that context to choose a more appropriate strategy.

## System Overview

```mermaid
flowchart LR
    A["External reference mic"] --> B["Short audio window<br/>1s mono audio"]
    B --> C["Log-mel features<br/>64 mel bins"]
    C --> D["SmallAudioCNN<br/>scene classifier"]
    D --> E["Scene label<br/>bus / metro / park / traffic"]
    E --> F["Profile mapping<br/>scene -> ANC profile"]
    F --> G["ANC strategy selection<br/>attenuation / comfort / safety"]
    G --> H["Classical ANC controller<br/>normalized FxLMS"]
    H --> I["Speaker anti-noise output"]
    I --> J["Error mic<br/>residual noise"]
    J --> H
```

This architecture is closer to a product system than a standalone audio classifier: AI provides context, while the ANC loop remains a real-time control problem.

## AI Model Path

The current AI baseline uses a small CNN over log-mel spectrogram features.

```mermaid
flowchart TD
    A["Raw audio<br/>16 kHz mono"] --> B["Mel spectrogram<br/>n_fft=512, hop=160"]
    B --> C["Log compression"]
    C --> D["Conv2d 1 -> 16<br/>ReLU + MaxPool"]
    D --> E["Conv2d 16 -> 32<br/>ReLU + MaxPool"]
    E --> F["Conv2d 32 -> 64<br/>ReLU + GlobalAvgPool"]
    F --> G["Linear classifier"]
    G --> H["Noise scene prediction"]
```

Design intent:

- Keep the model small enough for edge / earbud deployment discussion
- Use time-frequency features that preserve low-frequency rumble and broadband-noise differences
- Predict scene context rather than directly generating anti-noise
- Leave room for later CRNN, TCN, tiny conformer, quantization, or ONNX/TorchScript export work

### Visualize and Control the AI Model

The CNN is now configurable so a user can see how architecture choices change the network before running a full training job. The main controls are:

- `--conv-channels`: comma-separated convolution widths. The number of entries controls the number of CNN blocks, e.g. `8,16` creates two convolution blocks and `16,32,64,96` creates four.
- `--classifier-hidden`: optional comma-separated dense hidden layer widths after global average pooling, e.g. `128` or `128,64`.
- `--dropout`: dropout applied after dense hidden layers.

Generate a visual architecture diagram and parameter summary:

```bash
python src/visualize_model.py --num-classes 4 --conv-channels 16,32,64 --classifier-hidden 128 --dropout 0.2
```

Try a smaller edge-oriented version:

```bash
python src/visualize_model.py --num-classes 4 --conv-channels 8,16 --output outputs/figures/model_architecture_tiny.png
```

Use the same architecture controls from the training entrypoint:

```bash
python src/train.py --conv-channels 16,32,64,96 --classifier-hidden 128,64 --dropout 0.2
```

Related code:

- `src/model.py`: configurable audio CNN, layer parsing, parameter summary, and diagram renderer
- `src/visualize_model.py`: CLI for generating a model architecture visualization
- `src/features.py`: waveform to log-mel feature extraction
- `src/dataset.py`: dataset wrapper
- `src/train.py`: training entrypoint with model layer controls
- `src/evaluate.py`: profile mapping example

## ANC Profile Mapping

Scene predictions are mapped to a small number of ANC profiles. This keeps the AI output interpretable and avoids giving the model direct control over high-risk closed-loop filter parameters.

| Scene examples | Profile | Practical motivation |
| --- | --- | --- |
| `bus`, `metro`, `tram` | `transit` | Stronger low-frequency-oriented cancellation for steady rumble |
| `street_traffic`, `street_pedestrian`, `public_square` | `urban_outdoor` | Balanced outdoor suppression with caution around safety-relevant sounds |
| `airport`, `shopping_mall`, `metro_station` | `indoor_public` | Balanced suppression for speech-rich, reflective indoor spaces |
| `park` | `quiet_comfort` | Lower aggressiveness for naturalness and listening comfort |

The mapping lives in `src/anc_profiles.py`.

## ANC Control Path

To keep the project close to ANC itself, the repository includes a single-channel feedforward headphone ANC simulation using normalized filtered-x LMS. Normalized FxLMS keeps the standard ANC signal flow, but scales each adaptive-filter update by the filtered-reference energy, which makes the simulation more robust when the reference-noise level changes.

```mermaid
flowchart LR
    X["x(n)<br/>reference noise"] --> P["Primary path P(z)<br/>noise path"]
    P --> D["d(n)<br/>noise at ear"]

    X --> W["Adaptive control filter W(z)"]
    W --> Y["y(n)<br/>control signal"]
    Y --> S["Secondary path S(z)<br/>speaker + acoustic path"]
    S --> SUM(("sum"))
    D --> SUM
    SUM --> E["e(n)<br/>residual error"]

    X --> SHAT["Estimated S_hat(z)"]
    SHAT --> XF["filtered-x"]
    XF --> UPDATE["normalized LMS update"]
    E --> UPDATE
    UPDATE --> W
```

The normalized FxLMS simulation highlights practical ANC concerns:

- Anti-noise passes through the speaker and acoustic secondary path before reaching the ear
- The adaptive update must use filtered reference noise, not only the raw reference signal
- Normalization improves step-size robustness when the reference signal level changes
- Secondary-path mismatch can degrade convergence and stability
- Latency and causality are core constraints for real headphone ANC

Current simulation artifacts:

- `src/fxlms_sim.py`: engine-like and low-frequency broadband noise generation, primary path, secondary path, and normalized FxLMS update
- `src/acoustic_paths.py`: PANDAR-aware headphone acoustic paths with QC20-like fallback paths
- `outputs/figures/nfxlms_headphone_engine.png`: normalized headphone ANC result
- `outputs/figures/nfxlms_headphone_broadband_leaky.png`: normalized headphone ANC result with leaky fit

Headphone ANC simulation results:

| Scenario | Acoustic path profile | Algorithm | Input RMS | Residual RMS | Reduction |
| --- | --- | --- | ---: | ---: | ---: |
| Engine-like low-frequency noise | Sealed QC20-like path | normalized FxLMS | 0.8986 | 0.0156 | 35.22 dB |
| Low-frequency broadband noise | Leaky QC20-like path | normalized FxLMS | 0.8754 | 0.0099 | 38.90 dB |

These are simulation results, not a production headset claim. The path loader first looks for local RWTH Aachen PANDAR measured Bose QC20 paths under `data/raw/pandar/`; if those MAT files are absent, it uses deterministic QC20-like fallback FIRs shaped around the same in-ear ANC measurement context.

Run the simulation:

```bash
python src/fxlms_sim.py --output-stem nfxlms_headphone_engine
python src/fxlms_sim.py --noise-kind broadband --headphone-profile leaky --output-stem nfxlms_headphone_broadband_leaky
```

![Normalized headphone ANC engine result](outputs/figures/nfxlms_headphone_engine.png)

![Normalized headphone ANC leaky broadband result](outputs/figures/nfxlms_headphone_broadband_leaky.png)

## Realistic ANC Application Story

A realistic product loop can be described as:

1. The reference microphone captures external noise.
2. A lightweight AI model classifies the current environment from a short audio window.
3. The system maps the predicted scene to an ANC profile such as stronger low-frequency suppression, balanced outdoor mode, or quiet-comfort mode.
4. The real-time ANC controller continues generating anti-noise and adapting from error-microphone feedback.
5. Product logic monitors model confidence, profile-switching frequency, comfort, and failure cases.

This is more ANC-relevant than a generic audio classifier because the model output is placed inside a controllable audio-system architecture.

## Repository Layout

```text
.
├── README.md
├── requirements.txt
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
    ├── anc_profiles.py
    ├── acoustic_paths.py
    ├── config.py
    ├── dataset.py
    ├── evaluate.py
    ├── features.py
    ├── fxlms_sim.py
    ├── model.py
    └── train.py
```

## Current Status

Completed:

- ANC-oriented project framing
- Scene-to-profile mapping
- Log-mel feature extraction
- Small CNN model definition
- Single-channel feedforward normalized FxLMS headphone simulation
- QC20-like sealed and leaky-fit headphone path experiments
- Engine-like and low-frequency broadband ANC simulation outputs

Remaining work:

- Integrate a real dataset such as TAU Urban Acoustic Scenes 2022 Mobile
- Implement the full training loop, validation split, and confusion matrix export
- Compare a rule-based baseline with the CNN classifier
- Add model size, inference latency, and quantization discussion
- Connect environment classification more directly to controller / profile selection experiments

## Suggested Dataset

Primary recommendation:

- TAU Urban Acoustic Scenes 2022 Mobile

Lighter alternatives:

- ESC-50
- UrbanSound8K

Suggested scene-to-profile grouping:

- `airport`, `shopping_mall`, `metro_station` -> `indoor_public`
- `street_pedestrian`, `public_square`, `street_traffic` -> `urban_outdoor`
- `tram`, `bus`, `metro` -> `transit`
- `park` -> `quiet_comfort`

## Evaluation Plan

AI model metrics:

- Scene classification accuracy
- Macro F1
- Confusion matrix
- Per-profile accuracy
- Low-confidence and unstable-switching cases

ANC application metrics:

- Profile selection accuracy
- Model size
- Inference latency
- Profile switching frequency
- Qualitative failure cases

ANC simulation metrics:

- Input RMS before control
- Residual RMS after convergence
- dB noise reduction
- Convergence curve
- Sensitivity to secondary-path mismatch

## Interview Framing

Recommended phrasing:

> I built an ANC-oriented environmental awareness front end for adaptive profile selection under TWS-like constraints. The AI model does not replace the classical ANC controller; it provides scene context so the system can choose a more appropriate ANC profile while respecting latency, power, comfort, and safety constraints.

Avoid claiming:

- The project is a complete production-grade ANC system
- The model directly synthesizes the final anti-noise signal
- The profiles represent proprietary production tuning values

## Next Technical Upgrades

1. Integrate a real dataset and export a confusion matrix.
2. Add second-stage decision features such as low-frequency energy ratio, SPL proxy, and wind flag.
3. Add profile hysteresis to avoid rapid switching from unstable scene predictions.
4. Train a tiny CNN / CRNN and export it with TorchScript or ONNX.
5. Add latency, secondary-path mismatch, and nonlinear speaker experiments to the normalized FxLMS simulation.
6. Reproduce a simplified neural ANC controller and compare it with normalized FxLMS in the same simulation harness.
