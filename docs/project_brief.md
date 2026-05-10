# Project Brief

## Working title

Noise Environment Classification for Adaptive ANC Profile Selection

## Problem statement

Active noise cancellation performance in earbuds depends not only on the ANC algorithm itself, but also on the acoustic environment, user motion, fit, leakage, and comfort constraints.

This project explores a lightweight ML front end that classifies short environmental audio segments and maps the result to a small set of ANC operating profiles. The intent is to approximate a realistic product architecture for adaptive ANC support rather than to build a full closed-loop ANC controller.

## Product motivation

- Different environments emphasize different noise characteristics.
- Aggressive cancellation is not always best for comfort or transparency.
- A lightweight environment-aware module can support profile selection for a TWS-style device.

## Input

- short audio segment
- optional future context: sound level, LF energy ratio, motion flag, wind indicator

## Output

- scene label
- ANC profile suggestion

## Candidate scene labels

- airport
- shopping_mall
- metro_station
- street_pedestrian
- public_square
- street_traffic
- tram
- bus
- metro
- park

## Candidate ANC profiles

### transit

- intended for steady low-frequency rumble
- likely stronger low-frequency attenuation

### urban_outdoor

- intended for traffic-like and mixed outdoor noise
- balanced attenuation with caution around safety-related sounds

### indoor_public

- intended for speech-rich, reflective indoor spaces
- balanced suppression with comfort considerations

### quiet_comfort

- intended for quieter environments
- reduced aggressiveness for naturalness and comfort

## Evaluation questions

- How accurate is scene classification?
- Which scenes are commonly confused?
- Is the model small and fast enough for edge-oriented discussion?
- Does the profile mapping look plausible from a product perspective?

## Non-goals

- production-grade ANC filter design
- closed-loop acoustic plant modeling
- proprietary tuning claims
