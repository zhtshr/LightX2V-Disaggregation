import argparse
from pathlib import Path
import re

import matplotlib.pyplot as plt
import pandas as pd


SERIES_ORDER = ["baseline", "vena"]
DEFAULT_CSVS = [
    "scalability_wan21_A10_4step.csv",
    "scalability_wan22_A10_4step.csv",
    "scalability_wan22_4090_4step.csv",
    "scalability_qwen_4090_8step.csv",
]

plt.rcParams.update(
    {
        "font.size": 24,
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


def plot_scalability(csv_path: Path) -> Path:
    series_map, metric_name = parse_segmented_csv(csv_path)

    if not series_map:
        raise ValueError(f"No valid series parsed from: {csv_path}")

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    colors = {
        "baseline": "#A6C8E8",
        "vena": "#FFD2A1",
    }
    hatches = {
        "baseline": "////",
        "vena": "xx",
    }
    display_labels = {
        "baseline": "LightX2V",
        "vena": "Vena",
    }

    all_gpus = sorted({gpu for df in series_map.values() for gpu in df["GPUs"].tolist()})
    group_pitch = 1.0
    x_positions = {gpu: idx * group_pitch for idx, gpu in enumerate(all_gpus)}
    bar_width = 0.32

    for series_idx, label in enumerate(SERIES_ORDER):
        if label not in series_map:
            continue

        df = series_map[label]
        offsets = [x_positions[gpu] + (series_idx - 0.5) * bar_width for gpu in df["GPUs"]]
        ax.bar(
            offsets,
            df["qps"],
            width=bar_width,
            label=display_labels[label],
            color=colors[label],
            hatch=hatches[label],
            edgecolor="black",
            linewidth=1.1,
        )

        for offset, qps_value in zip(offsets, df["qps"]):
            ax.text(
                offset,
                qps_value,
                f"{qps_value:.3g}",
                va="bottom",
                ha="center",
                rotation=90,
            )

    ax.set_xlabel("GPUs")
    ax.set_ylabel(metric_name.upper())
    ax.set_xticks(
        [x_positions[gpu] for gpu in all_gpus],
        [int(gpu) if float(gpu).is_integer() else gpu for gpu in all_gpus],
    )
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=5))
    ax.tick_params(axis="y")
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.set_xlim(-0.6, max(x_positions.values()) + 0.6)
    ax.set_ylim(0, max(float(df["qps"].max()) for df in series_map.values()) * 1.25)
    fig.tight_layout()

    output_dir = csv_path.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{csv_path.stem}_eval.pdf"

    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close()

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot scalability curves from segmented CSV.")
    parser.add_argument(
        "csv",
        nargs="?",
        default=None,
        help="Input CSV path. If omitted, plots all scalability CSVs in the workspace.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    csv_paths = [Path(args.csv)] if args.csv is not None else [root / name for name in DEFAULT_CSVS]

    for csv_path in csv_paths:
        if not csv_path.is_absolute():
            csv_path = root / csv_path

        out = plot_scalability(csv_path)
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
