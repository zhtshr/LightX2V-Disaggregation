"""Generate the shared legend strip for the real-time throughput figure."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


plt.rcParams.update({"font.size": 18, "pdf.fonttype": 42, "ps.fonttype": 42})

ENTRIES = [
    ("Vena", "s", "#2ca02c"),
    ("Vena-S161", "o", "#1f77b4"),
    ("Vena-S152", "^", "#9467bd"),
    ("Vena-Static", "o", "#ff7f0e"),
]


def main() -> None:
    handles = [
        Line2D([], [], color=color, marker=marker, linewidth=2.4, markersize=9, label=label)
        for label, marker, color in ENTRIES
    ]

    # Narrower canvas + tighter column spacing: when LaTeX scales to \linewidth,
    # the legend text renders a bit larger than before.
    fig = plt.figure(figsize=(10.0, 0.5))
    fig.legend(
        handles=handles,
        loc="center",
        ncol=4,
        frameon=False,
        fontsize=18,
        columnspacing=1.0,
        handlelength=1.4,
        handletextpad=0.3,
        borderpad=0.05,
    )

    output_dir = Path(__file__).resolve().parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "realtime_legend.pdf"
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
