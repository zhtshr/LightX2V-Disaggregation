import re
from pathlib import Path
import argparse

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd


def parse_gb(text: str) -> float:
    """Extract the first numeric GB value from strings like '8.5 GB' or '~10-12 GB'."""
    m = re.search(r"\d+(?:\.\d+)?", str(text))
    if not m:
        raise ValueError(f"Cannot parse GB value from: {text}")
    return float(m.group())


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot model memory; use --show to preview the figure")
    parser.add_argument("--show", action="store_true", help="Show interactive preview after saving")
    args = parser.parse_args()

    plt.rcParams.update({"font.size": 28})

    csv_path = Path(__file__).with_name("model memory.csv")
    df = pd.read_csv(csv_path)

    targets = [
        "Wan2.1-14B BF16",
        "Wan2.1-14B INT8",
        "Qwen-2512 BF16",
        "Qwen-2512 INT8",
        "Hunyuan FP16",
        "Hunyuan FP8",
        "Hunyuan INT4",
    ]
    display_meta = {
        "Wan2.1-14B BF16": ("Wan", "BF16"),
        "Wan2.1-14B INT8": ("Wan", "INT8"),
        "Qwen-2512 BF16": ("Qwen", "BF16"),
        "Qwen-2512 INT8": ("Qwen", "INT8"),
        "Hunyuan FP16": ("Hunyuan", "FP16"),
        "Hunyuan FP8": ("Hunyuan", "FP8"),
        "Hunyuan INT4": ("Hunyuan", "INT4"),
    }
    parts = ["Emb", "Enc", "Trans", "Dec"]

    data = {cfg: {part: 0.0 for part in parts} for cfg in targets}

    work_df = df.copy()
    work_df["WeightMemoryGB"] = work_df[" Weight Memory"].map(parse_gb)

    for _, row in work_df.iterrows():
        config = str(row["Config"]).strip()
        value = float(row["WeightMemoryGB"])

        matched_cfg = next((c for c in targets if config.startswith(c)), None)
        matched_part = next((p for p in parts if config.endswith(p)), None)

        if matched_cfg and matched_part:
            data[matched_cfg][matched_part] = value

    group_centers = {"Wan": 0.0, "Qwen": 0.9, "Hunyuan": 2.0}
    quant_offsets = {"BF16": -0.18, "INT8": 0.18, "FP16": -0.36, "FP8": 0.0, "INT4": 0.36}
    x = [group_centers[display_meta[c][0]] + quant_offsets[display_meta[c][1]] for c in targets]
    bar_width = 0.32
    emb = [data[c]["Emb"] for c in targets]
    enc = [data[c]["Enc"] for c in targets]
    trans = [data[c]["Trans"] for c in targets]
    dec = [data[c]["Dec"] for c in targets]
    colors = {"Emb": "#D9C2E9", "Enc": "#A6C8E8", "Trans": "#FFD2A1", "Dec": "#B8E0B5"}
    hatches = {"Emb": "-", "Enc": "/", "Trans": ".", "Dec": "\\"}

    # Top = compressed strip [high_min, high_max]; bottom = 0–100 GB; raw GB capped at high_max for bar height.
    fig, axes = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(12, 6),
        gridspec_kw={"height_ratios": [0.4, 3.2], "hspace": 0.05},
    )
    ax_top, ax_bottom = axes[0], axes[1]

    low_max = 100.0
    high_min = 150.0
    high_max = 160.0
    # Map raw GB in (low_max, high_max] linearly onto [high_min, high_max] so total == high_max meets the 160 tick.
    y_cap = high_max
    scale = (high_max - high_min) / (y_cap - low_max)

    part_order = ["Emb", "Enc", "Trans", "Dec"]

    for i, xi in enumerate(x):
        cum = 0.0
        up_stack = 0.0
        for part in part_order:
            h = {"Emb": emb, "Enc": enc, "Trans": trans, "Dec": dec}[part][i]
            b = cum
            top = min(b + h, y_cap)
            h_eff = top - b
            if h_eff <= 0:
                cum += h
                continue
            if b >= low_max:
                h_low = 0.0
                h_up_raw = h_eff
            elif b + h_eff <= low_max:
                h_low = h_eff
                h_up_raw = 0.0
            else:
                h_low = low_max - b
                h_up_raw = h_eff - h_low
            h_up = h_up_raw * scale
            if h_low > 0:
                ax_bottom.bar(
                    xi,
                    h_low,
                    width=bar_width,
                    bottom=b,
                    label=part if i == 0 else "_nolegend_",
                    color=colors[part],
                    hatch=hatches[part],
                    edgecolor="#333",
                    linewidth=0.8,
                )
            if h_up > 0:
                ax_top.bar(
                    xi,
                    h_up,
                    width=bar_width,
                    bottom=high_min + up_stack,
                    color=colors[part],
                    hatch=hatches[part],
                    edgecolor="#333",
                    linewidth=0.8,
                )
            cum += h
            up_stack += h_up

    ax_bottom.set_ylim(0, low_max)
    ax_top.set_ylim(high_min, high_max)
    # Avoid 100 / 150 tick labels crowding at the seam (broken-axis convention).
    ax_bottom.yaxis.set_major_locator(MaxNLocator(nbins=6, prune="upper"))
    ax_top.yaxis.set_major_locator(MaxNLocator(nbins=1, prune="lower"))
    ax_bottom.spines["top"].set_visible(False)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.xaxis.tick_top()
    ax_top.tick_params(axis="x", bottom=False, labelbottom=False, labeltop=False)
    ax_bottom.xaxis.tick_bottom()

    # Break marks at the panel join (Matplotlib gallery / common print style).
    # https://matplotlib.org/stable/gallery/subplots_axes_and_figures/broken_axis.html
    d = 0.5  # vertical : horizontal extent of each slanted segment (axes-relative)
    break_kwargs = dict(
        marker=[(-1, -d), (1, d)],
        markersize=20,
        linestyle="none",
        color="k",
        mec="k",
        mew=1.5,
        clip_on=False,
        zorder=10,
    )
    ax_top.plot([0, 1], [0, 0], transform=ax_top.transAxes, **break_kwargs)
    ax_bottom.plot([0, 1], [1, 1], transform=ax_bottom.transAxes, **break_kwargs)

    gpu_y_levels = [24, 40, 80]
    for y in gpu_y_levels:
        if y > low_max:
            continue
        ax_bottom.axhline(y=y, color="red", linestyle="--", linewidth=1.5, alpha=0.8)
    totals = [emb[i] + enc[i] + trans[i] + dec[i] for i in range(len(x))]

    for i, cfg in enumerate(targets):
        _, quant = display_meta[cfg]
        ax_bottom.text(
            x[i],
            12,
            quant,
            ha="center",
            va="center",
            color="black",
        )
        if totals[i] <= low_max:
            ax_bottom.text(
                x[i],
                totals[i] + 1.2,
                f"{totals[i]:.1f}",
                ha="center",
                va="bottom",
                color="black",
            )
        else:
            t = min(totals[i], y_cap)
            y_top = high_min + (t - low_max) * scale
            ax_top.text(
                x[i] + bar_width / 2,
                y_top - 4,
                f"{totals[i]:.1f}",
                ha="left",
                va="center",
                color="black",
            )

    model_x = [group_centers["Wan"], group_centers["Qwen"], group_centers["Hunyuan"]]
    ax_bottom.set_xticks(model_x)
    ax_bottom.set_xticklabels(["Wan", "Qwen", "Hunyuan"])
    ax_bottom.tick_params(axis="x", pad=12)

    ax_bottom.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.35)
    ax_top.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.35)
    ax_bottom.set_xlim(-0.45, 2.68)
    ax_top.set_xlim(-0.45, 2.68)
    ax_bottom.set_ylabel("GB")
    ax_top.set_ylabel("")
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=colors["Emb"], hatch=hatches["Emb"], ec="#333", lw=0.8),
        plt.Rectangle((0, 0), 1, 1, color=colors["Enc"], hatch=hatches["Enc"], ec="#333", lw=0.8),
        plt.Rectangle((0, 0), 1, 1, color=colors["Trans"], hatch=hatches["Trans"], ec="#333", lw=0.8),
        plt.Rectangle((0, 0), 1, 1, color=colors["Dec"], hatch=hatches["Dec"], ec="#333", lw=0.8),
    ]
    ax_top.legend(
        legend_handles,
        ["Emb", "Enc", "Trans", "Dec"],
        loc="upper center",
        bbox_to_anchor=(0.5, 2.4),
        ncol=4,
        frameon=False,
        columnspacing=1.5,
        handletextpad=0.35,
        handlelength=1.5,
    )
    fig.tight_layout(rect=[0.02, 0.08, 0.98, 0.84])

    output_dir = csv_path.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "model_memory.pdf", bbox_inches="tight")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
