import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    plt.rcParams.update({"font.size": 24})

    csv_path = Path(__file__).with_name("latency_breakdown.csv")
    df = pd.read_csv(csv_path, header=None)

    # Parse the CSV: columns are (name, time, percentage)
    data = []
    for _, row in df.iterrows():
        name = str(row[0]).strip()
        percentage_str = str(row[2]).strip().rstrip("%")
        percentage = float(percentage_str)

        # Skip the "total" row
        if name.lower() != "total":
            data.append({"name": name, "percentage": percentage})

    # Calculate "others" percentage to reach 100%
    total_percentage = sum(item["percentage"] for item in data)
    others_percentage = 100 - total_percentage
    if others_percentage > 0:
        data.append({"name": "Others", "percentage": others_percentage})

    # Create stacked bar chart
    fig, ax = plt.subplots(figsize=(7, 5))

    y = [0]
    colors = [
        "#A8D5F7",
        "#FCDBB1",
        "#B8E6BD",
        "#F5B5B5",
        "#C9DEF8",
        "#E8D5E8",
    ]

    left = 0
    for idx, item in enumerate(data):
        percentage = item["percentage"]
        color = colors[idx % len(colors)]

        # Draw the bar segment
        bar = ax.barh(y, percentage, left=left, label=item["name"], color=color, height=0.6, edgecolor="#333", linewidth=0.5)

        left += percentage

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlabel("Percentage (%)", fontsize=24)
    # ax.set_title("Latency Breakdown", fontsize=28)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=20)

    # Create custom legend with percentage values
    legend_labels = [
        f"{item['name']} ({item['percentage']:.2f}%)" for item in data
    ]
    ax.legend(
        legend_labels,
        loc="lower left",
        fontsize=18,
        frameon=True,
        fancybox=False,
        edgecolor="#333",
        shadow=False,
    )

    plt.tight_layout()
    plt.savefig("figures/latency_breakdown.pdf", bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
