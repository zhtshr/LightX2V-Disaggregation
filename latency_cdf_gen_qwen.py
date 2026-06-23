from pathlib import Path

import pandas as pd


STAGES = [
    (0.4, 1),
    (15.0, 6),
    (1.6, 1),
]
ARRIVAL_INTERVAL_S = 2
NUM_REQUESTS = 100


def simulate_completion_times(
    num_requests: int,
    arrival_interval_s: float,
    stages: list[tuple[float, int]],
) -> tuple[list[float], list[float]]:
    arrivals = [room * arrival_interval_s for room in range(num_requests)]
    server_availability = [[0.0] * nodes for _, nodes in stages]
    completions: list[float] = []

    for arrival_time in arrivals:
        t = arrival_time
        for stage_idx, (service_time, nodes) in enumerate(stages):
            available = server_availability[stage_idx]
            server_idx = min(range(nodes), key=lambda i: available[i])
            start_time = max(t, available[server_idx])
            finish_time = start_time + service_time
            available[server_idx] = finish_time
            t = finish_time
        completions.append(t)

    return arrivals, completions


def build_qwen_dataframe() -> pd.DataFrame:
    arrivals, completions = simulate_completion_times(
        NUM_REQUESTS,
        ARRIVAL_INTERVAL_S,
        STAGES,
    )
    rows = []
    for room, (arrival_time, completion_time) in enumerate(zip(arrivals, completions)):
        rows.append(
            {
                "room": room,
                "relative_to_waiting_s": completion_time,
                "end_to_end_delay_s": completion_time - arrival_time,
            }
        )

    return pd.DataFrame(rows, columns=["room", "relative_to_waiting_s", "end_to_end_delay_s"])


def main() -> None:
    output_path = Path(__file__).with_name("latency_cdf_qwen_vena.csv")
    df = build_qwen_dataframe()
    df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
