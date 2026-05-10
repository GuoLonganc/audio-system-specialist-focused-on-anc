from __future__ import annotations

import librosa
import numpy as np

from config import HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE


def load_audio(path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    waveform, _ = librosa.load(path, sr=sample_rate, mono=True)
    return waveform.astype(np.float32)


def waveform_to_logmel(waveform: np.ndarray) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    return logmel.astype(np.float32)
