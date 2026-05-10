from __future__ import annotations

import torch

from config import LEARNING_RATE, NUM_EPOCHS
from dataset import build_placeholder_samples
from model import SmallAudioCNN


def main() -> None:
    samples = build_placeholder_samples()
    if not samples:
        print("No samples found yet. Add dataset parsing logic in src/dataset.py first.")
        return

    num_classes = len({sample.label for sample in samples})
    model = SmallAudioCNN(num_classes=num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = torch.nn.CrossEntropyLoss()

    print(f"Placeholder training entrypoint ready. epochs={NUM_EPOCHS}, classes={num_classes}")
    print("Next step: build DataLoader, train/val split, and epoch loop.")
    _ = optimizer
    _ = criterion


if __name__ == "__main__":
    main()
