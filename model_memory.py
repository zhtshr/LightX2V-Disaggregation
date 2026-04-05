import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_gb(text: str) -> float:
    """Extract the first numeric GB value from strings like '8.5 GB' or '~10-12 GB'."""
    m = re.search(r"\d+(?:\.\d+)?", str(text))
    if not m:
        raise ValueError(f"Cannot parse GB value from: {text}")
    return float(m.group())


def main() -> None:
    plt.rcParams.update({"font.size": 14})

    csv_path = Path(__file__).with_name("model memory.csv")
    df = pd.read_csv(csv_path)

    # Keep only disaggregation rows and parse numeric GB from the weight-memory column.
    disagg_df = df[df["Config"].str.contains("Disagg", na=False)].copy()
    disagg_df["WeightMemoryGB"] = disagg_df[" Weight Memory"].map(parse_gb)

    targets = [
        "Wan2.1-14B BF16",
        "Wan2.1-14B INT8",
        "Qwen-2512 BF16",
        "Qwen-2512 INT8",
    ]
    parts = ["Enc", "DiT", "Dec"]

    data = {cfg: {part: 0.0 for part in parts} for cfg in targets}

    for _, row in disagg_df.iterrows():
        config = str(row["Config"]).strip()
        value = float(row["WeightMemoryGB"])

        matched_cfg = next((c for c in targets if config.startswith(c)), None)
        matched_part = next((p for p in parts if config.endswith(p)), None)

        if matched_cfg and matched_part:
            data[matched_cfg][matched_part] = value

    x = list(range(len(targets)))
    enc = [data[c]["Enc"] for c in targets]
    dit = [data[c]["DiT"] for c in targets]
    dec = [data[c]["Dec"] for c in targets]
    colors = {"Enc": "#4E79A7", "DiT": "#F28E2B", "Dec": "#59A14F"}

    plt.figure(figsize=(10, 6))
    plt.bar(x, enc, label="Enc", color=colors["Enc"])
    plt.bar(x, dit, bottom=enc, label="DiT", color=colors["DiT"])
    plt.bar(
        x,
        dec,
        bottom=[enc[i] + dit[i] for i in range(len(x))],
        label="Dec",
        color=colors["Dec"],
    )

    gpu_lines = [
        (24, "RTX 4090"),
        (24, "A10"),
        (40, "A100"),
        (80, "A100"),
        (80, "H100"),
    ]
    y_label_count = {}
    # Use different horizontal alignments and more distinct x positions
    # Position 1: Far right (end of axis)
    # Position 2: Middle-right (shifted left)
    x_positions = [len(targets) - 0.1, len(targets) - 1.5]
    alignments = ["right", "right"]
    
    for y, label in gpu_lines:
        plt.axhline(y=y, color="red", linestyle="--", linewidth=1.5, alpha=0.8)
        idx = y_label_count.get(y, 0)
        y_label_count[y] = idx + 1
        
        # Stagger both Y (offset) and X (position)
        y_offset = (0.2 + idx * 2.5) if len(gpu_lines) > 1 else 0.5
        x_pos = x_positions[idx % len(x_positions)]
        ha = alignments[idx % len(alignments)]
        
        plt.text(
            x_pos,
            y + y_offset,
            label,
            color="red",
            fontsize=24,
            ha=ha,
            va="bottom",
            bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1)
        )

    plt.xticks(x, targets, rotation=15, fontsize=24)
    plt.yticks(fontsize=24)
    plt.ylim(0, 100)
    plt.ylabel("GB", fontsize=24)
    # plt.title("Model Weight Memory (Stacked by Enc/DiT/Dec)", fontsize=24)
    plt.legend(fontsize=24, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, frameon=False)
    plt.tight_layout()
    plt.savefig("figures/model_memory.pdf", bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
