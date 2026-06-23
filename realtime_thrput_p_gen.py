from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class PipelineConfig:
    stage_times_s: tuple[int, int, int] = (5, 75, 10)
    workers: tuple[int, int, int] = (1, 5, 2)
    arrival_interval_s: int = 10
    duration_minutes: int = 30


@dataclass(frozen=True)
class PhaseConfig:
    duration_minutes: int
    stage_times_s: tuple[int, int, int]


def simulate_completion_times(
    workers: tuple[int, int, int],
    arrival_interval_s: int,
    phases: tuple[PhaseConfig, ...],
) -> pd.DataFrame:
    """Simulate a 3-stage pipeline with time-varying stage durations.

    A new task arrives every `arrival_interval_s` seconds for the full duration.
    Each phase uses its own stage times, selected by the task arrival time.
    """

    total_duration_s = sum(phase.duration_minutes for phase in phases) * 60
    total_requests = total_duration_s // arrival_interval_s
    stage_queues = [[0.0] * worker_count for worker_count in workers]

    completion_times: list[int] = []

    phase_boundaries_s: list[int] = []
    running_time_s = 0
    for phase in phases:
        running_time_s += phase.duration_minutes * 60
        phase_boundaries_s.append(running_time_s)

    def pick_stage_times(arrival_time_s: int) -> tuple[int, int, int]:
        for boundary_s, phase in zip(phase_boundaries_s, phases):
            if arrival_time_s < boundary_s:
                return phase.stage_times_s
        return phases[-1].stage_times_s

    for request_idx in range(total_requests):
        current_time = request_idx * arrival_interval_s
        stage_times_s = pick_stage_times(current_time)

        for stage_time_s, stage_queue in zip(stage_times_s, stage_queues):
            worker_available_at = heappop(stage_queue)
            stage_start = max(current_time, worker_available_at)
            stage_finish = stage_start + stage_time_s
            heappush(stage_queue, stage_finish)
            current_time = stage_finish

        completion_times.append(int(current_time))

    return pd.DataFrame({"relative_to_waiting_s": completion_times})


def main() -> None:
    config = PipelineConfig()
    phases = (
        PhaseConfig(duration_minutes=30, stage_times_s=(5, 75, 10)),
        PhaseConfig(duration_minutes=30, stage_times_s=(5, 20, 10)),
    )
    output_path = Path(__file__).with_name("realtime_thrput_static_p152_gen.csv")
    df = simulate_completion_times(config.workers, config.arrival_interval_s, phases)
    df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()