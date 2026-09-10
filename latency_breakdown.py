from __future__ import annotations

from pathlib import Path
import re

import matplotlib.pyplot as plt
import pandas as pd


plt.rcParams.update({"font.size": 16})


def parse_time_value(value: str) -> float:
    match = re.search(r"([0-9]*\.?[0-9]+)", value)
    if match is None:
        raise ValueError(f"Cannot parse time value: {value!r}")
    return float(match.group(1))


def parse_latency_csv(csv_path: Path) -> tuple[list[dict[str, float | str]], float]:
    df = pd.read_csv(csv_path, header=None)
    segments: list[dict[str, float | str]] = []
    total_time = 0.0

    for _, row in df.iterrows():
        name = str(row[0]).strip()
        if name.lower() == "total":
            total_time = parse_time_value(str(row[1]))
            continue

        time_value = parse_time_value(str(row[1]))
        segments.append({"name": name, "time": time_value})

    if total_time <= 0:
        total_time = sum(float(item["time"]) for item in segments)

    for item in segments:
        item["percentage"] = float(item["time"]) / total_time * 100

    return segments, total_time


def main() -> None:

    datasets = [
        ("baseline", Path(__file__).with_name("latency_breakdown_base.csv")),
        ("Vena", Path(__file__).with_name("latency_breakdown.csv")),
    ]
    parsed_data = []
    category_order: list[str] = []
    seen_categories: set[str] = set()

    for label, csv_path in datasets:
        segments, total_time = parse_latency_csv(csv_path)
        parsed_data.append((label, segments, total_time))
        for segment in segments:
            name = str(segment["name"])
            if name not in seen_categories:
                seen_categories.add(name)
                category_order.append(name)

    preferred_order = ["Model", "P2P", "Encode", "DiT", "Decode"]
    category_order = [
        name for name in preferred_order if name in seen_categories
    ] + [
        name for name in category_order if name not in preferred_order
    ]

    colors = {
        "baseline": "#A6C8E8",
        "Vena": "#FFD2A1",
    }
    category_colors = {
        "Model": "#D9C2E9",
        "Encode": "#A6C8E8",
        "P2P": "#F4B6B6",
        "DiT": "#FFD2A1",
        "Decode": "#B8E0B5",
    }
    category_hatches = {
        "Model": "/",
        "Encode": "x",
        "P2P": ".",
        "DiT": "-",
        "Decode": "\\",
    }

    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    x_positions = [0, 1]
    bar_width = 0.56

    for idx, (label, segments, total_time) in enumerate(parsed_data):
        x = x_positions[idx]
        bottom = 0.0
        segment_map = {str(item["name"]): item for item in segments}

        for category in category_order:
            segment = segment_map.get(category)
            if segment is None:
                continue

            height = float(segment["time"])
            if height <= 0:
                continue

            color = category_colors.get(category, colors[label])
            ax.bar(
                x,
                height,
                bottom=bottom,
                width=bar_width,
                color=color,
                hatch=category_hatches.get(category, ""),
                edgecolor="#333",
                linewidth=0.6,
            )
            bottom += height

        ax.text(
            x,
            bottom + max(total_time * 0.02, 1.0),
            f"{total_time:.3f}s",
            va="bottom",
            ha="center",
        )

    max_total_time = max(total_time for _, _, total_time in parsed_data)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, max_total_time * 1.14)
    ax.set_ylabel("Time (s)")
    ax.set_xticks(x_positions, ["Baseline", "Vena"])
    ax.tick_params(axis="y")
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)

    legend_handles = []
    legend_labels = []
    for category in category_order:
        legend_handles.append(
            plt.Rectangle(
                (0, 0),
                1,
                1,
                color=category_colors.get(category, "#CCCCCC"),
                hatch=category_hatches.get(category, ""),
                ec="#333",
                lw=0.6,
            )
        )
        legend_labels.append(category)

    ax.legend(
        legend_handles,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        ncol=1,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.0,
    )

    fig.subplots_adjust(right=0.78)
    plt.tight_layout()
    output_path = Path(__file__).with_name("figures") / "latency_breakdown.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    main()
