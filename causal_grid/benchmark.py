"""Small headless benchmark for simulation throughput."""

from __future__ import annotations

from time import perf_counter

from .constants import GRID_HEIGHT, GRID_WIDTH
from .world import World


def run(steps: int = 1000) -> None:
    world = World(width=GRID_WIDTH, height=GRID_HEIGHT, seed=23)
    start = perf_counter()
    for _ in range(steps):
        world.step(autonomy=True)
    elapsed = perf_counter() - start
    steps_per_second = steps / elapsed if elapsed else 0.0
    cells_per_second = world.width * world.height * steps_per_second
    print(
        "benchmark: "
        f"steps={steps} "
        f"elapsed={elapsed:.3f}s "
        f"steps_per_second={steps_per_second:.1f} "
        f"cells_per_second={cells_per_second:,.0f} "
        f"chunks={world.simulated_chunk_count}/{world.total_chunks} "
        f"sleeping_chunks={world.sleeping_chunks} "
        f"formations={len(world.worlds)} "
        f"entities={len(world.entities)} "
        f"drift={abs(world.conservation_error()):.3e}"
    )


if __name__ == "__main__":
    run()
