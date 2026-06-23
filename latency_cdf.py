from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.ticker import LogFormatterMathtext
import pandas as pd


plt.rcParams.update({"font.size": 18})


def load_filtered_latencies(csv_path: Path) -> pd.Series:
    df = pd.read_csv(csv_path, skipinitialspace=True)

    expected = {"room", "end_to_end_delay_s"}
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")

    filtered = df.loc[df["room"] >= 12, ["room", "end_to_end_delay_s"]].copy()
    filtered["end_to_end_delay_s"] = pd.to_numeric(
        filtered["end_to_end_delay_s"], errors="coerce"
    )
    filtered = filtered.dropna(subset=["end_to_end_delay_s"])

    if len(filtered) != 100:
        raise ValueError(f"Expected 100 rows after filtering room 0-11, got {len(filtered)}")

    return filtered["end_to_end_delay_s"].sort_values().reset_index(drop=True)


def load_latencies(csv_path: Path) -> pd.Series:
    df = pd.read_csv(csv_path, skipinitialspace=True)

    expected = {"end_to_end_delay_s"}
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")

    latencies = pd.to_numeric(df["end_to_end_delay_s"], errors="coerce").dropna()
    return latencies.sort_values().reset_index(drop=True)


def plot_series_cdf(ax: plt.Axes, latencies: pd.Series, label: str, color: str) -> None:
    n = len(latencies)
    cdf = pd.Series(range(1, n + 1), dtype=float) / n
    ax.plot(latencies, cdf, linewidth=2.5, label=label, color=color)


def plot_cdf(csv_path: Path) -> Path:
    latencies = load_filtered_latencies(csv_path)
    baseline_path = csv_path.with_name("latency_cdf_baseline.csv")
    baseline_latencies = load_latencies(baseline_path)
    min_latency = min(latencies.min(), baseline_latencies.min())
    max_latency = max(latencies.max(), baseline_latencies.max())
    vena_color = "#ff7f0e"
    baseline_color = "#1f77b4"

    fig, ax = plt.subplots(figsize=(7, 4.5))
    plot_series_cdf(ax, latencies, label="Vena", color=vena_color)
    plot_series_cdf(ax, baseline_latencies, label="LightX2V", color=baseline_color)
    ax.set_xscale("log")
    ax.set_xlabel("End-to-End Latency (s)")
    ax.set_ylabel("Request Ratio")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:.0f}%"))
    ax.set_xlim(min_latency * 0.9, max(max_latency * 1.05, 1e4))
    ax.set_xticks([1e2, 1e3, 1e4])
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    x_axis_min = ax.get_xlim()[0]

    for pct in (0.5, 0.99):
        vena_p = float(latencies.quantile(pct))
        baseline_p = float(baseline_latencies.quantile(pct))
        if vena_p <= 0 or baseline_p <= 0:
            continue
        ratio = baseline_p / vena_p
        x_left = min(vena_p, baseline_p)
        x_right = max(vena_p, baseline_p)
        ax.annotate(
            "",
            xy=(x_left, pct),
            xytext=(x_right, pct),
            arrowprops=dict(arrowstyle="<->", color="#222", lw=1.4),
        )
        ax.plot([x_axis_min, x_left], [pct, pct], linestyle="--", color="#666", lw=1.1)
        ax.text(
            0.15,
            pct - 0.1,
            f"{int(pct * 100)}%",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=18,
            # color="#444",
            clip_on=False,
        )
        x_text = (x_left * x_right) ** 0.5
        ax.text(
            x_text,
            pct - 0.13,
            f"{ratio:.1f}x",
            ha="center",
            va="bottom",
            # fontsize=18,
            # color="#222",
        )
        ax.scatter([vena_p], [pct], s=36, color=vena_color, zorder=5)
        ax.scatter([baseline_p], [pct], s=36, color=baseline_color, zorder=5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, frameon=False)

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    output_dir = csv_path.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "latency_cdf.pdf"

    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    csv_path = Path(__file__).with_name("latency_cdf.csv")
    output_path = plot_cdf(csv_path)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()