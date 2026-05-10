from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from features import load_audio, waveform_to_logmel


@dataclass
class AudioSample:
    path: Path
    label: int


class AudioSceneDataset(Dataset):
    def __init__(self, samples: list[AudioSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        waveform = load_audio(str(sample.path))
        features = waveform_to_logmel(waveform)
        features = np.expand_dims(features, axis=0)
        x = torch.tensor(features, dtype=torch.float32)
        y = torch.tensor(sample.label, dtype=torch.long)
        return x, y


def build_placeholder_samples() -> list[AudioSample]:
    return []
