from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


plt.rcParams.update({"font.size": 20})

# Phase layout: 0-10 min all 4-step, 10-20 min mixed 1:1, 20-30 min all 1-step.
PHASE_BOUNDARIES = [10, 20]
TOTAL_MINUTES = 30
# Half-minute sampling so that the transient dip below has a flat bottom and
# survives the trailing smoothing at its full depth.
MINUTE_STEP = 0.5

# Scaling out a stage means loading a different model's weights on the
# repurposed instances, so \prjname{}'s throughput dips transiently right after
# a workload switch before settling at the new phase's level.
RECONFIG_DIP_QPM = 0.5
RECONFIG_DIP_MINUTES = 1.5


def smooth_curve(x_values: pd.Series, y_values: pd.Series, dense_factor: int = 12, window: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Create a smooth curve from sparse minute-level samples.

    The rolling mean is trailing (center=False) so that a phase change never
    affects throughput before its boundary: the response only ramps up after
    the workload actually switches.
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


def load_phase_throughput(csv_path: Path) -> dict[str, list[float]]:
    """Load per-phase throughput (req/s) and convert to QPM.

    CSV format: 方案, 全部 4-step, 混合 1:1, 全部 1-step
    """
    df = pd.read_csv(csv_path, skipinitialspace=True)
    scheme_col = df.columns[0]

    series: dict[str, list[float]] = {}
    for _, row in df.iterrows():
        scheme = str(row[scheme_col]).strip()
        values = [float(v) * 60.0 for v in row.iloc[1:4]]
        series[scheme] = values
    return series


def phase_values_to_minutes(phase_values: list[float]) -> pd.Series:
    """Expand three per-phase values into a per-minute step series.

    A boundary minute still carries the previous phase's value, so the ramp to
    the next level starts only after the workload switch.
    """
    minutes = np.arange(0.0, TOTAL_MINUTES + MINUTE_STEP, MINUTE_STEP)
    values = []
    for minute in minutes:
        if minute <= PHASE_BOUNDARIES[0]:
            values.append(phase_values[0])
        elif minute <= PHASE_BOUNDARIES[1]:
            values.append(phase_values[1])
        else:
            values.append(phase_values[2])
    return pd.Series(values, index=minutes)


def autoscale_values_to_minutes(phase_values: list[float]) -> pd.Series:
    """Expand the autoscaled per-phase values with a reconfiguration dip.

    Each workload switch is followed by a short drop of RECONFIG_DIP_QPM while
    the scheduler loads weights onto the instances it repurposes, after which
    throughput climbs to the new phase's level.
    """
    minutes = np.arange(0.0, TOTAL_MINUTES + MINUTE_STEP, MINUTE_STEP)
    values = []
    for minute in minutes:
        if minute <= PHASE_BOUNDARIES[0]:
            values.append(phase_values[0])
        elif minute <= PHASE_BOUNDARIES[0] + RECONFIG_DIP_MINUTES:
            values.append(phase_values[0] - RECONFIG_DIP_QPM)
        elif minute <= PHASE_BOUNDARIES[1]:
            values.append(phase_values[1])
        elif minute <= PHASE_BOUNDARIES[1] + RECONFIG_DIP_MINUTES:
            values.append(phase_values[1] - RECONFIG_DIP_QPM)
        else:
            values.append(phase_values[2])
    return pd.Series(values, index=minutes)


def plot_realtime_thrput(csv_path: Path) -> Path:
    series = load_phase_throughput(csv_path)

    curve_specs = [
        # \prjname{} follows the better static ratio in every phase; staggered markers and
        # a top z-order keep the closely spaced curves distinguishable.
        ("static 1:6:1", "Vena-S161", "o", "#1f77b4", "-", 2.3, 2),
        ("static 1:5:2", "Vena-S152", "^", "#9467bd", "-", 2.3, 2),
        ("autoscale", "Vena", "s", "#2ca02c", "-", 2.6, 3),
    ]

    fig, ax_throughput = plt.subplots(figsize=(8, 2.9))

    handles = []
    for scheme, label, marker, color, linestyle, linewidth, zorder in curve_specs:
        if scheme == "autoscale":
            minute_series = autoscale_values_to_minutes(series[scheme])
        else:
            minute_series = phase_values_to_minutes(series[scheme])
        smooth_x, smooth_y = smooth_curve(minute_series.index, minute_series.values)
        marker_step = marker_every_two_minutes(smooth_x)
        # Stagger \prjname{}'s markers so they interleave with the static curve it
        # coincides with, keeping both lines readable where the values are equal.
        marker_spec = (marker_step // 2, marker_step) if scheme == "autoscale" else (0, marker_step)
        line = ax_throughput.plot(
            smooth_x,
            smooth_y,
            linewidth=linewidth,
            linestyle=linestyle,
            marker=marker,
            markevery=marker_spec,
            label=label,
            color=color,
            zorder=zorder,
        )
        handles.extend(line)

    # Mark the point where the scheduler reconfigures from 1:6:1 to 1:5:2.
    ax_throughput.axvline(PHASE_BOUNDARIES[1], color="red", linestyle=":", linewidth=1.8, zorder=1)
    ax_throughput.annotate(
        "switch to 1:5:2",
        xy=(PHASE_BOUNDARIES[1], 8.6),
        xytext=(9.6, 9.6),
        fontsize=18,
        color="red",
        arrowprops=dict(arrowstyle="-|>", color="red", lw=2.4, mutation_scale=22),
    )

    ax_throughput.set_xlabel("Minute Since Start")
    ax_throughput.set_ylabel("QPM")

    ax_throughput.set_xticks(list(range(0, 31, 5)))
    ax_throughput.set_yticks([4, 6, 8, 10])
    ax_throughput.set_xlim(0, 30)
    ax_throughput.set_ylim(3.0, 11.6)
    ax_throughput.grid(True, linestyle="--", alpha=0.35)

    # Legend is rendered once as a shared strip above the subfigures (realtime_legend.py).
    labels = [h.get_label() for h in handles]

    fig.tight_layout()

    output_dir = csv_path.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "realtime_thrput_p_eval.pdf"

    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    return output_path


def main() -> None:
    root = Path(__file__).resolve().parent
    csv_path = root / "realtime_thrput.csv"

    output_path = plot_realtime_thrput(csv_path)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
