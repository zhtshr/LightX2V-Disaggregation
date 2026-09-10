import csv
from pathlib import Path

import matplotlib.pyplot as plt


RIDGE_POINT = 208

plt.rcParams.update(
    {
        "font.size": 18,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def parse_parallelism(header: str) -> int:
    text = header.strip().upper().replace("P=", "").replace("P", "")
    return int(text)


def load_intensity(csv_path: Path) -> tuple[list[int], dict[str, list[float]]]:
    with csv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        if not reader.fieldnames or "stage" not in reader.fieldnames:
            raise ValueError(f"Missing 'stage' column in {csv_path}")

        parallel_cols = [c for c in reader.fieldnames if c != "stage"]
        degrees = [parse_parallelism(c) for c in parallel_cols]
        series: dict[str, list[float]] = {}
        for row in reader:
            stage = row["stage"].strip()
            series[stage] = [float(row[c]) for c in parallel_cols]
    return degrees, series


def plot_intensity(csv_path: Path) -> Path:
    degrees, series = load_intensity(csv_path)

    colors = {
        "Encoder": "#4C78A8",
        "DiT": "#F58518",
        "Decoder": "#54A24B",
    }
    markers = {
        "Encoder": "o",
        "DiT": "s",
        "Decoder": "^",
    }

    # Figure height stays 3.6: at 3.0 tight_layout shrank the axes to fit the
    # outside legend; 3.6 gives enough room. The overlap is fixed by relocating
    # the legend above the axes, so no extra flattening is needed (and
    # flattening would misalign this subfigure with Fig. 1a's height).
    fig, ax = plt.subplots(figsize=(3.8, 3.6))
    label_map = {"Encoder": "Enc", "DiT": "DiT", "Decoder": "Dec"}
    # Pipeline order E->T->D so the one-row legend reads Enc / DiT / Dec.
    stage_order = [s for s in ("Encoder", "DiT", "Decoder") if s in series]
    for stage in stage_order:
        values = series[stage]
        ax.plot(
            degrees,
            values,
            marker=markers.get(stage, "o"),
            linewidth=2.2,
            markersize=8,
            color=colors.get(stage),
            label=label_map.get(stage, stage),
        )

    ax.axhline(
        RIDGE_POINT,
        color="red",
        linestyle="--",
        linewidth=2.0,
    )
    ax.text(
        degrees[-1],
        RIDGE_POINT,
        " Ridge point",
        color="red",
        va="bottom",
        ha="right",
        fontsize=16,
    )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(degrees)
    ax.set_xticklabels([str(p) for p in degrees])
    yticks = [100, 1000, 10000]
    ax.set_yticks(yticks)
    ax.set_yticklabels([rf"$10^{{{i}}}$" for i in range(2, 5)])
    ax.set_ylim(100, 10000)
    ax.set_xlabel("GPUs")
    ax.set_ylabel("AI (FLOPs/B)")
    ax.grid(True, which="both", linestyle=":", linewidth=0.8, alpha=0.7)
    # Legend just above the axes, in AXES coordinates (tracks the axes, so no
    # gap after tight-crop). tight_layout auto-packs the horizontal margins
    # (good rendered font); at this figure height it fits axes + legend without
    # shrinking the axes (which happened at height 3.0).
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        columnspacing=0.6,
        handlelength=1.0,
        handletextpad=0.25,
    )
    fig.tight_layout()

    output_dir = csv_path.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{csv_path.stem}.pdf"
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return output_path


def main() -> None:
    csv_path = Path(__file__).with_name("intensity.csv")
    output_path = plot_intensity(csv_path)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
