# ANC-Oriented Audio ML Project Template

This repository is a practical template for an ANC-adjacent audio ML project:

`Noise Environment Classification for Adaptive ANC Profile Selection`

The goal is not to build a full production ANC stack. The goal is to build a believable, interview-ready prototype for:

- audio MLE roles
- applied ML roles in audio, speech, and edge ML
- ANC / audio algorithm roles at Apple and similar companies

## Project idea

This project treats environment awareness as a front-end module for adaptive ANC.

Pipeline:

1. Ingest short environmental audio segments
2. Extract lightweight time-frequency features
3. Classify the noise environment
4. Map the predicted environment to an ANC profile
5. Evaluate both ML metrics and deployment-oriented constraints

Example ANC profiles:

- `transit`: stronger low-frequency suppression
- `urban_outdoor`: balanced suppression for traffic-like environments
- `indoor_public`: balanced mode for speech-rich public spaces
- `quiet_comfort`: lower aggressiveness for comfort and naturalness

## Why this project is good for your background

- It stays close to ANC rather than generic ML.
- It is credible for TWS / earbuds / wearable audio.
- It lets you talk about latency, power, comfort, and product tradeoffs.
- It avoids pretending you built a full end-to-end closed-loop ANC system without hardware.

## Suggested datasets

Primary recommendation:

- TAU Urban Acoustic Scenes 2022 Mobile

Optional lighter alternatives:

- ESC-50
- UrbanSound8K

## Suggested 4-week plan

### Week 1

- Read enough about ASC to define the task clearly
- Pick dataset and labels
- Write the first version of your problem statement
- Implement preprocessing and feature extraction

### Week 2

- Train a baseline classifier
- Save metrics and confusion matrix
- Create the environment-to-ANC-profile mapping

### Week 3

- Improve the model with simple augmentations
- Measure model size and inference latency
- Write down product tradeoffs and failure cases

### Week 4

- Finalize README and charts
- Prepare resume bullets
- Prepare a 2-minute and 5-minute interview explanation

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── docs
│   ├── project_brief.md
│   ├── resume_interview_notes.md
│   └── weekly_plan.md
├── data
│   ├── raw
│   └── processed
├── experiments
│   └── experiment_log.md
├── outputs
│   ├── figures
│   ├── metrics
│   └── models
└── src
    ├── anc_profiles.py
    ├── config.py
    ├── dataset.py
    ├── features.py
    ├── model.py
    ├── train.py
    └── evaluate.py
```

## Recommended project framing

When you describe this project, say:

`I built an ANC-oriented environmental awareness front end for adaptive profile selection under TWS-like constraints.`

Avoid claiming:

- that you implemented a complete production ANC controller
- that the system directly synthesizes anti-noise
- that the profiles represent proprietary tuning values

## Minimum viable deliverables

Before calling this project "done", aim to have:

- one dataset integrated
- one baseline model trained
- one confusion matrix
- one mapping from scene to ANC profile
- one short latency/model-size discussion
- one polished README
- two resume bullets

## Nice-to-have upgrades

- add a second stage using noise level or LF energy ratio
- compare rule-based baseline vs ML classifier
- export a tiny model for edge inference discussion
- add a short demo notebook

## Headphone ANC simulation

The repository now includes a single-channel feedforward headphone ANC simulation in
`src/fxlms_sim.py`. It defaults to normalized filtered-x LMS (`nfxlms`), which is
usually more practical than fixed-step FxLMS because the update is scaled by the
filtered-reference signal energy:

```bash
python src/fxlms_sim.py --output-stem nfxlms_headphone_engine
python src/fxlms_sim.py --noise-kind broadband --headphone-profile leaky --output-stem nfxlms_headphone_broadband_leaky
```

The acoustic path layer is in `src/acoustic_paths.py`. It looks first for local
RWTH Aachen PANDAR MAT files under `data/raw/pandar/`; PANDAR contains measured
primary, secondary, and feedback paths for a Bose QC20 in-ear ANC headphone. If
those files are not present, the simulation falls back to reproducible QC20-like
FIRs shaped around the same in-ear ANC measurement context, with selectable fit
profiles: `sealed`, `leaky`, and `shallow_fit`.

Use `--algorithm fxlms` to compare against fixed-step FxLMS, `--path-source random`
for the older random FIR baseline, or `--path-source qc20_synthetic` to force the
headphone-shaped fallback.

## Interview message

The key message is:

`I am not replacing classical ANC with a black box. I am using lightweight ML to add environment awareness that can support adaptive ANC decisions in a realistic product setting.`
