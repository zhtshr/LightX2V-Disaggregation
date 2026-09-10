import csv
from pathlib import Path

import matplotlib.pyplot as plt


plt.rcParams.update(
    {
        "font.size": 17,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def load_efficiency(csv_path: Path) -> tuple[list[int], list[float]]:
    degrees: list[int] = []
    values: list[float] = []
    with csv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        for row in reader:
            degrees.append(int(row["parallelism"]))
            values.append(float(row["efficiency"]))
    return degrees, values


def plot_parallel_scale(base_dir: Path) -> Path:
    series = {
        "TP": load_efficiency(base_dir / "TP_scale.csv"),
        "Ulysses SP": load_efficiency(base_dir / "SP_scale.csv"),
    }

    colors = {
        "TP": "#4C78A8",
        "Ulysses SP": "#F58518",
    }
    markers = {
        "TP": "o",
        "Ulysses SP": "s",
    }

    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    degrees_all: list[int] = []
    for label, (degrees, values) in series.items():
        degrees_all = degrees
        ax.plot(
            degrees,
            values,
            marker=markers[label],
            linewidth=2.2,
            markersize=8,
            color=colors[label],
            label=label,
        )

    ax.axhline(
        100,
        color="red",
        linestyle="--",
        linewidth=2.0,
    )
    ax.text(
        0.99,
        0.845,
        "Linear scaling",
        transform=ax.transAxes,
        color="red",
        va="top",
        ha="right",
        fontsize=13,
    )

    ax.set_xscale("log", base=2)
    ax.set_xticks(degrees_all)
    ax.set_xticklabels([str(p) for p in degrees_all])
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("GPUs")
    ax.set_ylabel("Scale eff. (%)")
    ax.grid(True, which="both", linestyle=":", linewidth=0.8, alpha=0.7)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.42, 0.98),
        ncol=2,
        frameon=False,
        columnspacing=0.8,
        handlelength=1.4,
        handletextpad=0.4,
        fontsize=16,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])

    output_dir = base_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "parallel_scale.pdf"
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return output_path


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    output_path = plot_parallel_scale(base_dir)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
