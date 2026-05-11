from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


OUTPUT = Path("outputs/figures/model_architecture_readable.png")


def add_box(ax, xy, width, height, title, body, facecolor, edgecolor="#24343A"):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=1.4,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(patch)
    ax.text(x + 0.18, y + height - 0.22, title, ha="left", va="top", fontsize=12, weight="bold", color="#15272E")
    ax.text(x + 0.18, y + height - 0.52, body, ha="left", va="top", fontsize=10.5, color="#26393F", linespacing=1.35)


def add_arrow(ax, start, end):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=15,
        linewidth=1.4,
        color="#50656C",
        shrinkA=8,
        shrinkB=8,
    )
    ax.add_patch(arrow)


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 12))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis("off")

    ax.text(
        5,
        11.55,
        "Audio Scene Classifier for Adaptive ANC Profile Selection",
        ha="center",
        va="center",
        fontsize=18,
        weight="bold",
        color="#102027",
    )
    ax.text(
        5,
        11.18,
        "Log-mel CNN: scene awareness only; ANC control remains classical FxLMS / N-FxLMS",
        ha="center",
        va="center",
        fontsize=11,
        color="#4A5B61",
    )

    boxes = [
        (
            9.75,
            "Input feature",
            "1-second mono audio -> log-mel spectrogram\nShape: 1 x 64 mel bins x time frames",
            "#DCEBF7",
        ),
        (
            8.35,
            "Convolution block 1",
            "Conv2D: 1 -> 16 channels, kernel 3x3\nReLU activation\nMaxPool2D for time-frequency downsampling",
            "#DDF3E4",
        ),
        (
            6.95,
            "Convolution block 2",
            "Conv2D: 16 -> 32 channels, kernel 3x3\nReLU activation\nMaxPool2D for compact features",
            "#DDF3E4",
        ),
        (
            5.55,
            "Convolution block 3",
            "Conv2D: 32 -> 64 channels, kernel 3x3\nReLU activation\nGlobal average pooling -> 64-d embedding",
            "#DDF3E4",
        ),
        (
            4.15,
            "Classifier head",
            "Linear: 64 -> 128\nReLU activation\nDropout: 0.20",
            "#FFF0C9",
        ),
        (
            2.75,
            "Scene logits",
            "Linear: 128 -> 4 output scores\nExample classes map to ANC profiles",
            "#FFE0D2",
        ),
        (
            1.35,
            "ANC profile selection",
            "indoor_public | urban_outdoor | transit | quiet_comfort\nProfile choice informs ANC behavior; it does not synthesize anti-noise",
            "#E9E4F7",
        ),
    ]

    x = 1.3
    width = 7.4
    height = 0.95
    for index, (y, title, body, color) in enumerate(boxes):
        add_box(ax, (x, y), width, height, title, body, color)
        if index < len(boxes) - 1:
            add_arrow(ax, (5, y - 0.02), (5, boxes[index + 1][0] + height + 0.02))

    ax.text(
        1.3,
        0.55,
        "Architecture config: conv_channels=(16, 32, 64), classifier_hidden=(128), dropout=0.2, num_classes=4",
        ha="left",
        va="center",
        fontsize=10,
        color="#52676E",
    )

    fig.savefig(OUTPUT, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
