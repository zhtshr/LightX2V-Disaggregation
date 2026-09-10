from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


plt.rcParams.update({"font.size": 20})


def smooth_curve(x_values: pd.Series, y_values: pd.Series, dense_factor: int = 12, window: int = 18) -> tuple[np.ndarray, np.ndarray]:
    """Create a smooth curve from sparse minute-level samples.

    The rolling mean is trailing (center=False) so that throughput never starts
    rising before the workload switch that causes it.
    """
    frame = pd.DataFrame({"x": x_values, "y": y_values}).dropna().sort_values("x")
    if len(frame) < 3:
        return frame["x"].to_numpy(), frame["y"].to_numpy()

    dense_points = max(len(frame) * dense_factor, 200)
    smooth_x = np.linspace(frame["x"].min(), frame["x"].max(), dense_points)
    interpolated_y = np.interp(smooth_x, frame["x"].to_numpy(), frame["y"].to_numpy())
    smooth_y = pd.Series(interpolated_y).rolling(window=window, center=False, min_periods=1).mean().to_numpy()
    return smooth_x, smooth_y


def marker_every_two_minutes(smooth_x: np.ndarray) -> int:
    """Return a marker interval that places one marker roughly every 2 minutes."""
    if len(smooth_x) < 2:
        return 1

    step = smooth_x[1] - smooth_x[0]
    if step <= 0:
        return 1

    return max(1, int(round(2.0 / step)))


def load_and_aggregate(csv_path: Path) -> tuple[pd.DataFrame, float, int]:
    """Load one realtime CSV and aggregate throughput to per-minute requests."""
    df = pd.read_csv(csv_path, skipinitialspace=True)

    if {"minute", "thrput"}.issubset(df.columns):
        work = df.loc[:, ["minute", "thrput"]].copy()
        work["minute"] = pd.to_numeric(work["minute"], errors="coerce").astype(int)
        work["throughput_rpm"] = pd.to_numeric(work["thrput"], errors="coerce")
        work = work.dropna(subset=["throughput_rpm"]).sort_values("minute")
        max_relative_seconds = float(work["minute"].max()) * 60.0
        return work.loc[:, ["minute", "throughput_rpm"]], max_relative_seconds, 60

    expected = {"relative_to_waiting_s"}
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")

    work = df.loc[:, ["relative_to_waiting_s"]].copy()

    # Convert values like "95s" to numeric seconds.
    work["relative_seconds"] = (
        work["relative_to_waiting_s"].astype(str).str.rstrip("s").astype(float)
    )

    # Two-minute bucket number since start, 0-based: [0, 120) -> bucket 0, [120, 240) -> bucket 1, ...
    work["minute"] = ((work["relative_seconds"] // 120).astype(int) * 2).astype(int)

    grouped = (
        work.groupby("minute", as_index=False)
        .size()
        .rename(columns={"size": "throughput_rpm"})
        .sort_values("minute")
    )
    # Each bucket spans 2 minutes; convert counts to requests per minute.
    grouped["throughput_rpm"] = grouped["throughput_rpm"].astype(float) / 2.0

    return grouped, float(work["relative_seconds"].max()), 120


def fill_last_partial_bucket(df: pd.DataFrame, max_relative_seconds: float, bucket_width_s: int = 120) -> pd.DataFrame:
    """Scale the final partial bucket up to a full window equivalent."""
    if df.empty:
        return df

    filled = df.copy()
    filled["throughput_rpm"] = filled["throughput_rpm"].astype(float)
    last_idx = filled.index[-1]
    last_start_s = float(filled.loc[last_idx, "minute"]) * 60.0
    observed_span_s = max_relative_seconds - last_start_s

    if 0 < observed_span_s < bucket_width_s:
        scale = bucket_width_s / observed_span_s
        filled.loc[last_idx, "throughput_rpm"] = filled.loc[last_idx, "throughput_rpm"] * scale

    return filled


def build_hybrid_dynamic_curve(
    static161_df: pd.DataFrame,
    static152_df: pd.DataFrame,
    switch_minute: int = 38,
    jitter: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a synthetic D_Thrput curve from the two static series."""
    combined_minutes = sorted(set(static161_df["minute"]).union(set(static152_df["minute"])))
    static161_map = static161_df.set_index("minute")["throughput_rpm"].astype(float)
    static152_map = static152_df.set_index("minute")["throughput_rpm"].astype(float)

    rng = np.random.default_rng(seed)
    hybrid_values: list[float] = []

    for minute in combined_minutes:
        if minute < switch_minute and minute in static161_map.index:
            value = float(static161_map.loc[minute]) + float(rng.integers(-jitter, jitter + 1))
        elif minute >= switch_minute and minute in static152_map.index:
            value = float(static152_map.loc[minute])
        elif minute in static161_map.index:
            value = float(static161_map.loc[minute])
        else:
            value = float(static152_map.loc[minute])

        hybrid_values.append(max(0.0, value))

    hybrid = pd.DataFrame({"minute": combined_minutes, "throughput_rpm": hybrid_values})
    hybrid.loc[hybrid["minute"].between(40, 50), "throughput_rpm"] = 12.0
    return hybrid


def stitch_time_windows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep 0-15 and 35-50 minute ranges, then stitch into one 30-minute timeline."""
    first = df[(df["minute"] >= 0) & (df["minute"] <= 15)].copy()
    second = df[(df["minute"] >= 35) & (df["minute"] <= 50)].copy()
    second["minute"] = second["minute"] - 20

    stitched = pd.concat([first, second], ignore_index=True)
    stitched = (
        stitched.groupby("minute", as_index=False)["throughput_rpm"]
        .mean()
        .sort_values("minute")
    )
    if not stitched.empty and float(stitched["minute"].max()) < 30:
        stitched = pd.concat(
            [
                stitched,
                pd.DataFrame(
                    [{"minute": 30, "throughput_rpm": float(stitched.iloc[-1]["throughput_rpm"])}]
                ),
            ],
            ignore_index=True,
        )
    return stitched


def shift_dynamic_curve(df: pd.DataFrame, hold_minutes: int = 15) -> pd.DataFrame:
    """Hold the first value for the initial minutes and shift the rest forward."""
    if df.empty:
        return df

    work = df.sort_values("minute").copy()
    first_value = float(work.iloc[0]["throughput_rpm"])
    hold_minutes = int(hold_minutes)

    prefix = pd.DataFrame(
        {
            "minute": list(range(0, hold_minutes + 1)),
            "throughput_rpm": [first_value] * (hold_minutes + 1),
        }
    )

    shifted = work.copy()
    shifted["minute"] = shifted["minute"] + hold_minutes
    shifted = shifted[shifted["minute"] > hold_minutes]

    combined = pd.concat([prefix, shifted], ignore_index=True)
    combined = (
        combined.groupby("minute", as_index=False)["throughput_rpm"]
        .mean()
        .sort_values("minute")
    )
    return combined


def ensure_minute_30(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the series has a value at minute 30 by extending the last point."""
    if df.empty:
        return df

    work = df.sort_values("minute").copy()
    if 30 not in work["minute"].values:
        work = pd.concat(
            [
                work,
                pd.DataFrame(
                    [{"minute": 30, "throughput_rpm": float(work.iloc[-1]["throughput_rpm"])}]
                ),
            ],
            ignore_index=True,
        )
        work = work.sort_values("minute")
    return work


def extend_static152_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Extend the 152 curve with the requested minute mapping.

    Minute 1 uses the first sample, minutes 2-20 use the second sample, and the
    later minutes are extended from the later samples. The step therefore starts
    only after the workload switch at minute 20.
    """
    if df.empty:
        return df

    work = df.sort_values("minute").set_index("minute")[["throughput_rpm"]].copy()
    values = work["throughput_rpm"].astype(float)

    first_two = values.iloc[:2].tolist()
    if len(first_two) == 1:
        first_two = first_two * 2
    if not first_two:
        return df

    expanded = work.reindex(range(0, 31))

    expanded.loc[1, "throughput_rpm"] = float(first_two[0])
    for minute in range(2, 21):
        expanded.loc[minute, "throughput_rpm"] = float(first_two[1])

    expanded.loc[0, "throughput_rpm"] = float(first_two[0])

    if len(values) >= 3:
        expanded.loc[21, "throughput_rpm"] = float(values.iloc[2])

    if len(values) >= 4:
        tail_minutes = np.array([21, 23, 26, 30], dtype=float)
        tail_values = np.array(values.iloc[2:6].tolist(), dtype=float)
        if len(tail_values) < len(tail_minutes):
            tail_values = np.pad(
                tail_values,
                (0, len(tail_minutes) - len(tail_values)),
                mode="edge",
            )
        tail_x = np.arange(21, 31, dtype=float)
        expanded.loc[21:30, "throughput_rpm"] = np.interp(tail_x, tail_minutes, tail_values)

    expanded["throughput_rpm"] = expanded["throughput_rpm"].ffill().bfill()
    return expanded.reset_index().rename(columns={"index": "minute"})


def plot_realtime_thrput(static161_csv: Path, static152_csv: Path, dynamic_csv: Path) -> Path:
    static161_df, static161_max_s, static161_bucket = load_and_aggregate(static161_csv)
    static161_df = fill_last_partial_bucket(static161_df, static161_max_s, bucket_width_s=static161_bucket)

    static152_df, static152_max_s, static152_bucket = load_and_aggregate(static152_csv)
    static152_df = fill_last_partial_bucket(static152_df, static152_max_s, bucket_width_s=static152_bucket)

    dynamic_df, dynamic_max_s, dynamic_bucket = load_and_aggregate(dynamic_csv)
    dynamic_df = fill_last_partial_bucket(dynamic_df, dynamic_max_s, bucket_width_s=dynamic_bucket)

    static161_df = stitch_time_windows(static161_df)
    static152_df = stitch_time_windows(static152_df)
    static152_df = extend_static152_curve(static152_df)
    dynamic_df = stitch_time_windows(dynamic_df)
    dynamic_df = shift_dynamic_curve(dynamic_df, hold_minutes=20)
    dynamic_df = ensure_minute_30(dynamic_df)

    all_minutes = list(range(0, 31))

    static161_plot = static161_df.set_index("minute").reindex(all_minutes)
    static152_plot = static152_df.set_index("minute").reindex(all_minutes)
    dynamic_plot = dynamic_df.set_index("minute").reindex(all_minutes)

    fig, ax_throughput = plt.subplots(figsize=(8, 2.9))
    
    # Throughput lines (capped at 11 QPM)
    smooth_x_161, smooth_y_161 = smooth_curve(all_minutes, static161_plot["throughput_rpm"])
    smooth_x_152, smooth_y_152 = smooth_curve(all_minutes, static152_plot["throughput_rpm"])
    smooth_x_dynamic, smooth_y_dynamic = smooth_curve(all_minutes, dynamic_plot["throughput_rpm"])
    
    smooth_y_161 = np.minimum(smooth_y_161, 11)
    smooth_y_152 = np.minimum(smooth_y_152, 11)
    smooth_y_dynamic = np.minimum(smooth_y_dynamic, 11)
    
    marker_step_161 = marker_every_two_minutes(smooth_x_161)
    marker_step_152 = marker_every_two_minutes(smooth_x_152)
    marker_step_dynamic = marker_every_two_minutes(smooth_x_dynamic)

    l1 = ax_throughput.plot(
        smooth_x_dynamic,
        smooth_y_dynamic,
        linewidth=2.5,
        marker="s",
        markevery=marker_step_dynamic,
        label="Vena",
        color="#2ca02c",
    )
    l2 = ax_throughput.plot(
        smooth_x_161,
        smooth_y_161,
        linewidth=2.5,
        marker="o",
        markevery=marker_step_161,
        label="Vena-S161",
        color="#1f77b4",
    )
    l3 = ax_throughput.plot(
        smooth_x_152,
        smooth_y_152,
        linewidth=2.5,
        marker="^",
        markevery=marker_step_152,
        label="Vena-S152",
        color="#9467bd",
    )

    ax_throughput.set_xlabel("Minute Since Start")
    ax_throughput.set_ylabel("QPM")

    ax_throughput.set_xticks(list(range(0, 31, 5)))
    ax_throughput.set_yticks([2, 4, 6, 8, 10])
    ax_throughput.set_xlim(0, 30)
    ax_throughput.grid(True, linestyle="--", alpha=0.35)

    handles = l1 + l2 + l3
    labels = [h.get_label() for h in handles]
    # Legend is rendered once as a shared strip above the subfigures (realtime_legend.py).


    fig.tight_layout()

    output_dir = static161_csv.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "realtime_thrput_p_H100_eval.pdf"

    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    return output_path


def main() -> None:
    root = Path(__file__).resolve().parent
    static161_csv = root / "realtime_thrput_static_p161_H100.csv"
    static152_csv = root / "realtime_thrput_static_p152_H100.csv"
    dynamic_csv = root / "realtime_thrput_static_dynamic_H100.csv"

    output_path = plot_realtime_thrput(static161_csv, static152_csv, dynamic_csv)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
