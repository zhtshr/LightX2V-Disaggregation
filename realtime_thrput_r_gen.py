from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class PipelineConfig:
    stage_times_s: tuple[int, int, int] = (5, 75, 10)
    workers: tuple[int, int, int] = (1, 6, 1)
    duration_minutes: int = 30


@dataclass(frozen=True)
class PhaseConfig:
    duration_minutes: int
    stage_times_s: tuple[int, int, int]
    arrival_interval_s: int


def simulate_completion_times(
    workers: tuple[int, int, int],
    phases: tuple[PhaseConfig, ...],
) -> pd.DataFrame:
    """Simulate a 3-stage pipeline with time-varying stage durations.

    Each phase uses its own arrival interval and stage times.
    """

    stage_queues = [[0.0] * worker_count for worker_count in workers]

    completion_times: list[int] = []

    phase_start_s = 0
    for phase in phases:
        phase_end_s = phase_start_s + phase.duration_minutes * 60
        request_time_s = phase_start_s

        while request_time_s < phase_end_s:
            current_time = request_time_s

            for stage_time_s, stage_queue in zip(phase.stage_times_s, stage_queues):
                worker_available_at = heappop(stage_queue)
                stage_start = max(current_time, worker_available_at)
                stage_finish = stage_start + stage_time_s
                heappush(stage_queue, stage_finish)
                current_time = stage_finish

            completion_times.append(int(current_time))
            request_time_s += phase.arrival_interval_s

        phase_start_s = phase_end_s

    return pd.DataFrame({"relative_to_waiting_s": completion_times})


def main() -> None:
    config = PipelineConfig()
    phases = (
        PhaseConfig(duration_minutes=30, stage_times_s=(5, 75, 10), arrival_interval_s=10),
        PhaseConfig(duration_minutes=30, stage_times_s=(5, 75, 10), arrival_interval_s=5),
    )
    output_path = Path(__file__).with_name("realtime_thrput_static_r_gen.csv")
    df = simulate_completion_times(config.workers, phases)
    df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()