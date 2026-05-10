from __future__ import annotations

import argparse

from config import FIGURES_DIR
from model import AudioCNNConfig, SmallAudioCNN, draw_model_architecture, model_summary, parse_layer_widths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize and summarize a configurable audio CNN.")
    parser.add_argument("--num-classes", type=int, default=4, help="Number of scene labels/logits in the classifier head.")
    parser.add_argument(
        "--conv-channels",
        default="16,32,64",
        help="Comma-separated convolution widths. This controls the number and size of CNN blocks.",
    )
    parser.add_argument(
        "--classifier-hidden",
        default="",
        help="Comma-separated dense hidden layer widths after global pooling, e.g. '128,64'.",
    )
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout used after dense hidden layers.")
    parser.add_argument(
        "--output",
        default=str(FIGURES_DIR / "model_architecture.png"),
        help="Path for the generated architecture diagram.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = AudioCNNConfig(
        conv_channels=parse_layer_widths(args.conv_channels),
        classifier_hidden_layers=parse_layer_widths(args.classifier_hidden),
        dropout=args.dropout,
    )
    model = SmallAudioCNN(num_classes=args.num_classes, config=config)
    diagram_path = draw_model_architecture(config, args.num_classes, args.output)
    print(model_summary(model, args.num_classes))
    print(f"Diagram saved to: {diagram_path}")


if __name__ == "__main__":
    main()
