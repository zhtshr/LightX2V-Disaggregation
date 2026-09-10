from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


plt.rcParams.update(
    {
        "font.size": 25,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

UTIL_BASE_COLOR = "#1f77b4"
UTIL_VENA_COLOR = "#ff7f0e"
MEM_BASE_COLOR = "#2ca02c"
MEM_VENA_COLOR = "#d62728"
PLOT_DURATION_S = 30 * 60
CYCLE_START_S = 148
CYCLE_END_S = 248


def repeat_cycle_to_duration(df: pd.DataFrame, duration_s: float) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    df = df.sort_values("time_from_start_s").reset_index(drop=True).copy()
    prefix = df[df["time_from_start_s"] < CYCLE_START_S].copy()
    cycle = df[(df["time_from_start_s"] >= CYCLE_START_S) & (df["time_from_start_s"] < CYCLE_END_S)].copy()

    if cycle.empty:
        return df[df["time_from_start_s"] <= duration_s].copy()

    cycle_start = float(cycle["time_from_start_s"].iloc[0])
    cycle_length = CYCLE_END_S - CYCLE_START_S
    if cycle_length <= 0:
        return df[df["time_from_start_s"] <= duration_s].copy()

    repeated_frames = [prefix, cycle]
    next_cycle_start = CYCLE_END_S
    while next_cycle_start < duration_s:
        shifted = cycle.copy()
        shifted["time_from_start_s"] = shifted["time_from_start_s"] - cycle_start + next_cycle_start
        repeated_frames.append(shifted)
        next_cycle_start += cycle_length

    extended_df = pd.concat(repeated_frames, ignore_index=True)
    return extended_df[extended_df["time_from_start_s"] <= duration_s].copy()


def load_gpu_util_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, skipinitialspace=True)
    expected = {"time_from_start_s", "avg_gpu_utilization", "avg_gpu_memory_occupancy_rate"}
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")

    return df.copy()


def plot_gpu_util(csv_path: Path) -> Path:
    df = load_gpu_util_data(csv_path)
    df = df[df["time_from_start_s"] <= PLOT_DURATION_S].copy()

    time_min = df["time_from_start_s"] / 60.0
    gpu_util = df["avg_gpu_utilization"]
    memory_occupancy = df["avg_gpu_memory_occupancy_rate"]

    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax2 = ax1.twinx()

    line1 = ax1.plot(
        time_min,
        gpu_util,
        color=UTIL_BASE_COLOR,
        linewidth=2.5,
        label="GPU Utilization",
    )
    line2 = ax2.plot(
        time_min,
        memory_occupancy,
        color=MEM_BASE_COLOR,
        linewidth=2.5,
        label="GPU Memory Occupancy",
    )

    ax1.set_xlabel("Time from Start (min)")
    ax1.set_ylabel("GPU Utilization (%)", color="black")
    ax2.set_ylabel("GPU Memory Occupancy (%)", color="black")

    ax1.tick_params(axis="y", labelcolor="black")
    ax2.tick_params(axis="y", labelcolor="black")
    ax1.tick_params(axis="x")
    ax1.set_xlim(0, PLOT_DURATION_S / 60.0)

    lines = line1 + line2
    labels = [line.get_label() for line in lines]
    ax1.legend(
        lines,
        labels,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
    )

    ax1.grid(True, linestyle="--", linewidth=0.8, alpha=0.35)
    fig.tight_layout()

    output_dir = csv_path.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{csv_path.stem}.pdf"

    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return output_path


def plot_gpu_util_compare(base_csv_path: Path, vena_csv_path: Path) -> Path:
    base_df = load_gpu_util_data(base_csv_path)
    vena_df = load_gpu_util_data(vena_csv_path)

    base_df = base_df[base_df["time_from_start_s"] <= PLOT_DURATION_S].copy()
    vena_df = repeat_cycle_to_duration(
        vena_df[vena_df["time_from_start_s"] <= PLOT_DURATION_S].copy(),
        PLOT_DURATION_S,
    )

    base_time_min = base_df["time_from_start_s"] / 60.0
    vena_time_min = vena_df["time_from_start_s"] / 60.0

    fig, ax1 = plt.subplots(figsize=(10, 4.6))
    ax2 = ax1.twinx()

    line1 = ax1.plot(
        base_time_min,
        base_df["avg_gpu_utilization"],
        color=UTIL_BASE_COLOR,
        linewidth=2.5,
        linestyle="-",
        label="LightX2V Util",
    )
    line2 = ax1.plot(
        vena_time_min,
        vena_df["avg_gpu_utilization"],
        color=UTIL_VENA_COLOR,
        linewidth=2.5,
        linestyle="-",
        label="Vena Util",
    )
    line3 = ax2.plot(
        base_time_min,
        base_df["avg_gpu_memory_occupancy_rate"],
        color=MEM_BASE_COLOR,
        linewidth=2.5,
        linestyle="--",
        label="LightX2V Mem",
    )
    line4 = ax2.plot(
        vena_time_min,
        vena_df["avg_gpu_memory_occupancy_rate"],
        color=MEM_VENA_COLOR,
        linewidth=2.5,
        linestyle="--",
        label="Vena Mem",
    )

    ax1.set_xlabel("Time from Start (min)")
    ax1.set_ylabel("GPU Util (%)", color="black")
    ax2.set_ylabel("GPU Mem (%)", color="black")

    ax1.tick_params(axis="y", labelcolor="black")
    ax2.tick_params(axis="y", labelcolor="black")
    ax1.tick_params(axis="x")
    ax1.set_xlim(0, PLOT_DURATION_S / 60.0)
    ax1.set_xticks(list(range(0, 31, 5)))
    ax2.set_ylim(0, 100)

    lines = line1 + line2 + line3 + line4
    labels = [line.get_label() for line in lines]
    ax1.legend(
        lines,
        labels,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=24,
        columnspacing=1.0,
        handlelength=1.4,
    )

    ax1.grid(True, linestyle="--", linewidth=0.8, alpha=0.35)
    fig.tight_layout()

    output_dir = base_csv_path.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "gpu_util_compare.pdf"

    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return output_path


def main() -> None:
    base_csv_path = Path(__file__).with_name("gpu_util_wan22_i2v_base.csv")
    vena_csv_path = Path(__file__).with_name("gpu_util_wan22_i2v_vena.csv")
    output_path = plot_gpu_util_compare(base_csv_path, vena_csv_path)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()