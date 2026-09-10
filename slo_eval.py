from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


plt.rcParams.update({"font.size": 20, "pdf.fonttype": 42, "ps.fonttype": 42})

SLO_TARGET = 0.9  # 90% attainment threshold

# scheme -> (label, marker, color)
SCHEME_STYLES = {
    "vena": ("Vena", "s", "#2ca02c"),
    "lightx2v_dp": ("LightX2V", "o", "#1f77b4"),
}


def load_results(root: Path) -> pd.DataFrame:
    frames = [pd.read_csv(p, skipinitialspace=True) for p in sorted(root.glob("slo_*.csv"))]
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["arrival_rate", "attainment"])
    return df.sort_values(["scheme", "arrival_rate"])


def plot_slo(root: Path) -> Path:
    df = load_results(root)

    fig, ax = plt.subplots(figsize=(8, 2.9))

    for scheme, (label, marker, color) in SCHEME_STYLES.items():
        sub = df[df["scheme"] == scheme]
        if sub.empty:
            continue
        ax.plot(
            sub["arrival_rate"],
            sub["attainment"] * 100,
            linewidth=2.5,
            marker=marker,
            markersize=9,
            label=label,
            color=color,
        )

    ax.axhline(SLO_TARGET * 100, color="red", linestyle="--", linewidth=1.8)
    ax.text(0.0865, SLO_TARGET * 100 + 3, "90% target", color="red", fontsize=17, va="bottom", ha="right")

    ax.set_xlabel("Arrival Rate (req/s)")
    ax.set_ylabel("SLO att. (%)")
    ax.set_xlim(0.005, 0.09)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True, linestyle="--", alpha=0.35)
    # Place the legend on the right, away from the two curves (both low at high
    # arrival rate), so it no longer overlaps the plotted lines.
    ax.legend(loc="center right", frameon=False)

    fig.tight_layout()

    output_dir = root / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "slo_attainment.pdf"
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    return output_path


def main() -> None:
    root = Path(__file__).resolve().parent
    out = plot_slo(root)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
