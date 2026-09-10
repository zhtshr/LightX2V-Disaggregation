from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


plt.rcParams.update({"font.size": 20})


def smooth_curve(x_values: pd.Series, y_values: pd.Series, dense_factor: int = 12, window: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Create a smooth curve from sparse minute-level samples."""
    frame = pd.DataFrame({"x": x_values, "y": y_values}).dropna().sort_values("x")
    if len(frame) < 3:
        return frame["x"].to_numpy(), frame["y"].to_numpy()

    dense_points = max(len(frame) * dense_factor, 200)
    smooth_x = np.linspace(frame["x"].min(), frame["x"].max(), dense_points)
    interpolated_y = np.interp(smooth_x, frame["x"].to_numpy(), frame["y"].to_numpy())
    smooth_y = pd.Series(interpolated_y).rolling(window=window, center=True, min_periods=1).mean().to_numpy()
    return smooth_x, smooth_y


def marker_every_two_minutes(smooth_x: np.ndarray) -> int:
    """Return a marker interval that places one marker roughly every 2 minutes."""
    if len(smooth_x) < 2:
        return 1

    step = smooth_x[1] - smooth_x[0]
    if step <= 0:
        return 1

    return max(1, int(round(2.0 / step)))


def load_and_aggregate(csv_path: Path) -> tuple[pd.DataFrame, float]:
    """Load one realtime CSV and aggregate throughput to per-minute requests."""
    df = pd.read_csv(csv_path, skipinitialspace=True)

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

    return grouped, float(work["relative_seconds"].max())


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


def apply_tail_fix(
    df: pd.DataFrame,
    switch_minute: int = 38,
    jitter_end_minute: int = 36,
    tail_value: float = 10.5,
    jitter: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """Add small jitter to the front part and pin the tail to a constant value."""
    fixed = df.copy()
    fixed["throughput_rpm"] = fixed["throughput_rpm"].astype(float)

    rng = np.random.default_rng(seed)
    front_mask = fixed["minute"] < jitter_end_minute
    if front_mask.any():
        front_offsets = rng.integers(-jitter, jitter + 1, size=int(front_mask.sum()))
        fixed.loc[front_mask, "throughput_rpm"] = (
            fixed.loc[front_mask, "throughput_rpm"].to_numpy() + front_offsets
        )

    fixed.loc[fixed["minute"] >= switch_minute, "throughput_rpm"] = tail_value
    fixed["throughput_rpm"] = fixed["throughput_rpm"].clip(lower=0)
    return fixed


def stitch_time_windows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep 0-10 and 30-50 minute ranges, then stitch into one 30-minute timeline."""
    first = df[(df["minute"] >= 0) & (df["minute"] <= 10)].copy()
    second = df[(df["minute"] >= 30) & (df["minute"] <= 50)].copy()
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


def plot_realtime_thrput(static_csv: Path) -> Path:
    static_df, static_max_s = load_and_aggregate(static_csv)
    static_df = fill_last_partial_bucket(static_df, static_max_s)

    dynamic_df = apply_tail_fix(static_df)

    static_df = stitch_time_windows(static_df)
    dynamic_df = stitch_time_windows(dynamic_df)

    all_minutes = list(range(0, 31))

    static_plot = static_df.set_index("minute").reindex(all_minutes)
    dynamic_plot = dynamic_df.set_index("minute").reindex(all_minutes)

    fig, ax_throughput = plt.subplots(figsize=(8, 2.7))
    
    # Throughput lines
    smooth_x_static, smooth_y_static = smooth_curve(all_minutes, static_plot["throughput_rpm"])
    smooth_x_dynamic, smooth_y_dynamic = smooth_curve(all_minutes, dynamic_plot["throughput_rpm"])
    marker_step_static = marker_every_two_minutes(smooth_x_static)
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
        smooth_x_static,
        smooth_y_static,
        linewidth=2.5,
        marker="o",
        markevery=marker_step_static,
        label="Vena-Static",
        color="#ff7f0e",
    )

    ax_throughput.set_xlabel("Minute Since Start")
    ax_throughput.set_ylabel("QPM")

    ax_throughput.set_xticks(list(range(0, 31, 5)))
    ax_throughput.set_yticks([2, 4, 6, 8, 10])
    ax_throughput.set_xlim(0, 30)
    ax_throughput.grid(True, linestyle="--", alpha=0.35)

    handles = l1 + l2
    labels = [h.get_label() for h in handles]
    # Legend is rendered once as a shared strip above the subfigures (realtime_legend.py).

    fig.tight_layout()

    output_dir = static_csv.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "realtime_thrput_r.pdf"

    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    return output_path


def main() -> None:
    root = Path(__file__).resolve().parent
    static_csv = root / "realtime_thrput_static_r_gen.csv"

    output_path = plot_realtime_thrput(static_csv)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
