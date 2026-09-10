from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


plt.rcParams.update(
    {
        "font.size": 18,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def main() -> None:
    fig, ax = plt.subplots(figsize=(10.8, 0.3))
    ax.axis("off")

    handles = [
        Patch(
            facecolor="#A6C8E8",
            edgecolor="black",
            linewidth=1.1,
            hatch="////",
            label="LightX2V",
        ),
        Patch(
            facecolor="#FFD2A1",
            edgecolor="black",
            linewidth=1.1,
            hatch="xx",
            label="Vena",
        ),
    ]

    ax.legend(
        handles=handles,
        loc="center",
        ncol=2,
        frameon=False,
        fontsize=18,
        handlelength=1.4,
        handletextpad=0.45,
        columnspacing=1.0,
        borderpad=0.1,
    )

    output_dir = Path(__file__).resolve().parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "scalability_legend.pdf"
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
