from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


plt.rcParams.update({"font.size": 25})


def load_latency_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, skipinitialspace=True)
    expected = {"strategy", "latency_prob_percent", "latency_sec", "total_time_s"}
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")

    df = df.copy()
    def format_latency_label(row):
        pct = int(row["latency_prob_percent"]) if not pd.isna(row["latency_prob_percent"]) else row["latency_prob_percent"]
        sec = float(row["latency_sec"]) if not pd.isna(row["latency_sec"]) else row["latency_sec"]
        if sec >= 1:
            time_str = f"{int(sec)}s"
        else:
            # Show fractional seconds as decimals (e.g., 0.2s instead of 200ms)
            time_str = f"{sec}s"
        return f"{pct}%/{time_str}"

    df = df.copy()
    df["label"] = df.apply(format_latency_label, axis=1)
    df["requests_per_minute"] = 30 / df["total_time_s"] * 60
    return df


def plot_latency(csv_path: Path) -> Path:
    df = load_latency_data(csv_path)
    labels = [
        "5%/0.2s",
        "10%/0.2s",
        "10%/2s",
        "20%/2s",
    ]
    strategies = ["async", "sync"]
    label_map = {"async": "Vena", "sync": "Vena-Sync"}
    colors = {"async": "#A6C8E8", "sync": "#FFD2A1"}
    hatches = {"async": "/", "sync": "x"}

    pivot = (
        df.pivot(index="label", columns="strategy", values="requests_per_minute")
        .reindex(labels)
        .reindex(columns=strategies)
    )

    x = range(len(labels))
    width = 0.36

    plt.figure(figsize=(10, 4.0))
    for idx, strategy in enumerate(strategies):
        values = pivot[strategy].to_list()
        offsets = [i + (idx - 0.5) * width for i in x]
        plt.bar(
            offsets,
            values,
            width=width,
            label=label_map.get(strategy, strategy),
            color=colors[strategy],
            hatch=hatches[strategy],
            edgecolor="black",
            linewidth=1.1,
        )
        for bar_index, (x_pos, value) in enumerate(zip(offsets, values)):
            plt.text(
                x_pos,
                value + 0.06,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=23,
            )

    # compute No Latency y as the maximum QPM across all bars (so the line is at/above the highest bar)
    try:
        no_latency_y = pivot.max().max()
        if pd.isna(no_latency_y):
            no_latency_y = 3.956
    except Exception:
        no_latency_y = 3.956

    plt.axhline(y=no_latency_y, color="red", linestyle="--", linewidth=2)
    plt.text(
        len(labels) - 0.45,
        no_latency_y - 0.36,
        "Ideal",
        color="red",
        fontsize=23,
        ha="right",
        va="bottom",
        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1),
    )

    plt.xticks(list(x), labels, fontsize=23)
    plt.yticks(fontsize=23)
    plt.ylim(top=5)
    plt.xlabel("Network Latency Setting", fontsize=23)
    plt.ylabel("QPM", fontsize=23)
    # place legend above the plot, centered
    plt.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=23)
    plt.tight_layout()

    output_dir = csv_path.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{csv_path.stem}_eval.pdf"

    plt.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close()
    return output_path


def main() -> None:
    csv_path = Path(__file__).with_name("network_latency.csv")
    output_path = plot_latency(csv_path)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()