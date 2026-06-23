from pathlib import Path

import pandas as pd


def build_baseline_dataframe() -> pd.DataFrame:
    rows = []
    for room in range(100):
        relative_to_waiting_s = 22 * (room + 1)
        end_to_end_delay_s = relative_to_waiting_s - 2 * room
        rows.append(
            {
                "room": room,
                "relative_to_waiting_s": relative_to_waiting_s,
                "end_to_end_delay_s": end_to_end_delay_s,
            }
        )

    return pd.DataFrame(rows, columns=["room", "relative_to_waiting_s", "end_to_end_delay_s"])


def main() -> None:
    output_path = Path(__file__).with_name("latency_cdf_qwen_baseline.csv")
    df = build_baseline_dataframe()
    df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()