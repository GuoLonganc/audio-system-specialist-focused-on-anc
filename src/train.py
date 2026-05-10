from __future__ import annotations

import argparse

import torch

from config import LEARNING_RATE, NUM_EPOCHS
from dataset import build_placeholder_samples
from model import AudioCNNConfig, SmallAudioCNN, model_summary, parse_layer_widths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the ANC scene-awareness audio CNN.")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Number of training epochs.")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE, help="Optimizer learning rate.")
    parser.add_argument(
        "--conv-channels",
        default="16,32,64",
        help="Comma-separated convolution widths. Add/remove numbers to control CNN depth.",
    )
    parser.add_argument(
        "--classifier-hidden",
        default="",
        help="Comma-separated classifier hidden widths, e.g. '128' or '128,64'.",
    )
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout after classifier hidden layers.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model_config = AudioCNNConfig(
        conv_channels=parse_layer_widths(args.conv_channels),
        classifier_hidden_layers=parse_layer_widths(args.classifier_hidden),
        dropout=args.dropout,
    )
    model_config.validate()

    samples = build_placeholder_samples()
    if not samples:
        print("No samples found yet. Add dataset parsing logic in src/dataset.py first.")
        print("Model layer controls are available with --conv-channels and --classifier-hidden.")
        return

    num_classes = len({sample.label for sample in samples})
    model = SmallAudioCNN(num_classes=num_classes, config=model_config)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = torch.nn.CrossEntropyLoss()

    print(model_summary(model, num_classes))
    print(f"Placeholder training entrypoint ready. epochs={args.epochs}, classes={num_classes}")
    print("Next step: build DataLoader, train/val split, and epoch loop.")
    _ = optimizer
    _ = criterion


if __name__ == "__main__":
    main()
