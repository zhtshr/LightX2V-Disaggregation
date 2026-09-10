import argparse
from pathlib import Path
import re

import matplotlib.pyplot as plt
import pandas as pd


SERIES_ORDER = ["baseline", "vena"]

plt.rcParams.update(
    {
        "font.size": 20,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def parse_segmented_csv(csv_path: Path) -> tuple[dict[str, pd.DataFrame], str]:
    """Parse a segmented CSV file with blocks like:

    baseline
    GPUs, qps
    4, 0.092
    8, 0.18

    """
    lines = [line.strip() for line in csv_path.read_text(encoding="utf-8").splitlines()]

    sections: dict[str, list[tuple[float, float]]] = {}
    current_label: str | None = None
    metric_name = "qps"

    for line in lines:
        if not line:
            continue

        lower = line.lower()
        if lower in SERIES_ORDER:
            current_label = lower
            sections[current_label] = []
            continue

        header_match = re.fullmatch(r"gpus\s*,\s*(qps|qpm)", lower)
        if header_match:
            metric_name = header_match.group(1)
            continue

        if current_label is None:
            continue

        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue

        gpus = float(parts[0])
        qps = float(parts[1])
        sections[current_label].append((gpus, qps))

    parsed: dict[str, pd.DataFrame] = {}
    for label in SERIES_ORDER:
        rows = sections.get(label, [])
        if not rows:
            continue
        df = pd.DataFrame(rows, columns=["GPUs", "qps"]).sort_values("GPUs")
        parsed[label] = df

    return parsed, metric_name


def plot_scalability(csv_path: Path, half: bool = False) -> Path:
    series_map, metric_name = parse_segmented_csv(csv_path)

    if not series_map:
        raise ValueError(f"No valid series parsed from: {csv_path}")

    if half:
        plt.rcParams.update({"font.size": 18})
    fig, ax = plt.subplots(figsize=(3.6, 3.6) if half else (7.2, 3))
    colors = {
        "baseline": "#A6C8E8",
        "vena": "#FFD2A1",
    }
    hatches = {
        "baseline": "////",
        "vena": "xx",
    }
    display_labels = {
        "baseline": "Baseline",
        "vena": "Vena",
    }
    all_gpus = sorted({gpu for df in series_map.values() for gpu in df["GPUs"].tolist()})
    group_pitch = 0.75
    y_positions = {gpu: idx * group_pitch for idx, gpu in enumerate(all_gpus)}
    bar_height = 0.3

    for series_idx, label in enumerate(SERIES_ORDER):
        if label not in series_map:
            continue
        df = series_map[label]
        offsets = [y_positions[gpu] + (series_idx - 0.5) * bar_height for gpu in df["GPUs"]]
        ax.barh(
            offsets,
            df["qps"],
            height=bar_height,
            label=display_labels[label],
            color=colors[label],
            hatch=hatches[label],
            edgecolor="black",
            linewidth=1.1,
        )
        # Add value labels on the right side of bars
        for offset, qps_value in zip(offsets, df["qps"]):
            ax.text(
                qps_value,
                offset - 0.05,
                f" {qps_value:.3g}",
                va="center",
                ha="left",
                fontsize=14 if half else None,
            )

    ax.set_xlabel(metric_name.upper())
    ax.set_ylabel("GPUs")
    ax.set_yticks(
        [y_positions[gpu] for gpu in all_gpus],
        [int(gpu) if float(gpu).is_integer() else gpu for gpu in all_gpus],
    )
    ax.tick_params(axis="x")
    ax.tick_params(axis="y")
    ax.grid(axis="x", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    if half:
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 0.98),
            ncol=2,
            frameon=False,
            handlelength=1.4,
            handletextpad=0.4,
            columnspacing=0.8,
            fontsize=16,
        )
    else:
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1.1, 0.02),
            frameon=False,
            handlelength=1.8,
            handletextpad=0.6,
        )
    if half:
        # Reserve headroom for the top legend before the tight crop.
        fig.tight_layout(rect=[0, 0, 1, 0.88])
    else:
        fig.tight_layout()

    output_dir = csv_path.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_half" if half else ""
    output_path = output_dir / f"{csv_path.stem}{suffix}.pdf"

    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close()

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot scalability curves from segmented CSV.")
    parser.add_argument(
        "csv",
        nargs="?",
        default="scalability_wan22_A10_4step.csv",
        help="Input CSV path (default: scalability_wan22_A10_4step.csv)",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="render at half-column size (for side-by-side subfigures)",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = Path(__file__).resolve().parent / csv_path

    out = plot_scalability(csv_path, half=args.half)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
