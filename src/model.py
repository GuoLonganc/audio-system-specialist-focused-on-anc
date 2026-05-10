from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import torch
from torch import nn


@dataclass(frozen=True)
class AudioCNNConfig:
    """Configurable architecture for the log-mel scene classifier."""

    conv_channels: tuple[int, ...] = (16, 32, 64)
    classifier_hidden_layers: tuple[int, ...] = ()
    dropout: float = 0.0

    def validate(self) -> None:
        if not self.conv_channels:
            raise ValueError("conv_channels must contain at least one layer width.")
        if any(channel <= 0 for channel in self.conv_channels):
            raise ValueError("All conv_channels values must be positive integers.")
        if any(width <= 0 for width in self.classifier_hidden_layers):
            raise ValueError("All classifier_hidden_layers values must be positive integers.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0.0, 1.0).")


def parse_layer_widths(value: str | Iterable[int] | None) -> tuple[int, ...]:
    """Parse comma-separated layer widths such as ``16,32,64``."""
    if value is None:
        return ()
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return ()
        return tuple(int(part.strip()) for part in stripped.split(",") if part.strip())
    return tuple(int(part) for part in value)


class SmallAudioCNN(nn.Module):
    def __init__(self, num_classes: int, config: AudioCNNConfig | None = None) -> None:
        super().__init__()
        self.config = config or AudioCNNConfig()
        self.config.validate()

        feature_layers: list[nn.Module] = []
        in_channels = 1
        for layer_index, out_channels in enumerate(self.config.conv_channels):
            feature_layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.ReLU(),
                ]
            )
            if layer_index < len(self.config.conv_channels) - 1:
                feature_layers.append(nn.MaxPool2d(2))
            else:
                feature_layers.append(nn.AdaptiveAvgPool2d((1, 1)))
            in_channels = out_channels
        self.features = nn.Sequential(*feature_layers)

        classifier_layers: list[nn.Module] = []
        in_features = self.config.conv_channels[-1]
        for hidden_width in self.config.classifier_hidden_layers:
            classifier_layers.append(nn.Linear(in_features, hidden_width))
            classifier_layers.append(nn.ReLU())
            if self.config.dropout > 0.0:
                classifier_layers.append(nn.Dropout(self.config.dropout))
            in_features = hidden_width
        classifier_layers.append(nn.Linear(in_features, num_classes))
        self.classifier = nn.Sequential(*classifier_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.flatten(1)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def architecture_steps(config: AudioCNNConfig, num_classes: int) -> list[str]:
    config.validate()
    steps = ["Input log-mel spectrogram (1 x mel x time)"]
    in_channels = 1
    for layer_index, out_channels in enumerate(config.conv_channels, start=1):
        suffix = "GlobalAvgPool" if layer_index == len(config.conv_channels) else "MaxPool"
        steps.append(f"Conv block {layer_index}: {in_channels}->{out_channels}, ReLU, {suffix}")
        in_channels = out_channels
    for layer_index, hidden_width in enumerate(config.classifier_hidden_layers, start=1):
        dropout_text = f", Dropout {config.dropout:.2f}" if config.dropout > 0 else ""
        steps.append(f"Dense block {layer_index}: Linear {hidden_width}, ReLU{dropout_text}")
    steps.append(f"Output classifier: {num_classes} scene logits")
    return steps


def model_summary(model: SmallAudioCNN, num_classes: int) -> str:
    steps = architecture_steps(model.config, num_classes)
    lines = ["Audio CNN architecture", "======================", *[f"- {step}" for step in steps]]
    lines.append(f"- Trainable parameters: {count_parameters(model):,}")
    return "\n".join(lines)


def draw_model_architecture(
    config: AudioCNNConfig,
    num_classes: int,
    output_path: str | Path,
    title: str = "Configurable Audio CNN for ANC Scene Awareness",
) -> Path:
    """Render a simple architecture diagram so users can visualize layer choices."""
    steps = architecture_steps(config, num_classes)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig_width = max(10.0, len(steps) * 1.8)
    fig, ax = plt.subplots(figsize=(fig_width, 4.8))
    ax.axis("off")
    ax.set_title(title, fontsize=14, weight="bold", pad=18)

    box_width = 1.45
    y = 0.5
    for index, step in enumerate(steps):
        x = index * 1.9
        color = "#D9EAF7" if index == 0 else "#D8F3DC" if index < len(steps) - 1 else "#FFE5D9"
        rect = plt.Rectangle((x, y), box_width, 1.7, facecolor=color, edgecolor="#2F3E46", linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + box_width / 2, y + 0.85, step, ha="center", va="center", fontsize=8.5, wrap=True)
        if index < len(steps) - 1:
            ax.annotate(
                "",
                xy=(x + box_width + 0.38, y + 0.85),
                xytext=(x + box_width + 0.05, y + 0.85),
                arrowprops={"arrowstyle": "->", "linewidth": 1.4, "color": "#2F3E46"},
            )

    ax.set_xlim(-0.2, (len(steps) - 1) * 1.9 + box_width + 0.2)
    ax.set_ylim(0, 2.7)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output
