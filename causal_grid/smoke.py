"""Headless smoke checks for the Causal Grid simulation core."""

from __future__ import annotations

import numpy as np

from .world import World


def run() -> None:
    world = World(seed=0)
    if world.entities:
        raise SystemExit("chaotic genesis started with prebuilt entities")
    if world.worlds:
        raise SystemExit("chaotic genesis started with prebuilt formations")
    if float(np.mean(world.control_memory)) > 1e-12:
        raise SystemExit("chaotic genesis started with seeded memory")

    initial_charge = world.total_charge()
    for _ in range(512):
        world.step(autonomy=True)
    final_charge = world.total_charge()
    drift = abs(final_charge - initial_charge)
    metrics = world.genesis_metrics()
    if drift > 1e-7:
        raise SystemExit(f"charge conservation drifted by {drift:.3e}")
    if not (0.0 <= float(metrics["viability"]) <= 1.0):
        raise SystemExit("genesis viability escaped the normalized range")
    if not world.event_log:
        raise SystemExit("world did not record genesis events")
    if len(world.entities) > 0 and not world.worlds:
        raise SystemExit("entities appeared before formations")
    if world.entities and not all(entity.name and entity.state and len(entity.accent) == 3 for entity in world.entities):
        raise SystemExit("entities are missing persistent identity metadata")

    stable_world = World(seed=23)
    for _ in range(512):
        stable_world.step(autonomy=True)
    if float(np.mean(stable_world.c)) > 3.0:
        raise SystemExit("space substrate collapsed into high-capacity chaos")
    if stable_world.sleeping_chunks <= 0:
        raise SystemExit("chunk isolation did not put any chunks to sleep")
    stable_world.add_balanced_charge(8, 8, 0.5)
    persisted_value = float(stable_world.s[8, 8])
    region_mean = float(np.mean(stable_world.substrate))
    stable_world.load_region(stable_world.chunk_cols, 0)
    distant_mean = float(np.mean(stable_world.substrate))
    stable_world.load_region(-stable_world.chunk_cols, 0)
    returned_mean = float(np.mean(stable_world.substrate))
    if abs(region_mean - returned_mean) > 1e-12:
        raise SystemExit("semi-infinite region generation is not deterministic")
    if abs(region_mean - distant_mean) < 1e-4:
        raise SystemExit("neighboring infinite regions lack terrain variation")
    if abs(float(stable_world.s[8, 8]) - persisted_value) > 1e-12:
        raise SystemExit("visited chunk simulation state was not restored")

    seam_world = World(seed=31)
    neighbor_world = World(seed=31)
    neighbor_world.reseed(origin_chunk=(1, 0))
    seam = seam_world.chunk_size
    if seam_world.width >= seam * 2 and not np.allclose(seam_world.substrate[:, seam : seam * 2], neighbor_world.substrate[:, :seam]):
        raise SystemExit("global field is not deterministic across chunk windows")
    seam_jump = float(np.mean(np.abs(seam_world.substrate[:, seam - 1] - seam_world.substrate[:, seam])))
    typical_jump = float(np.mean(np.abs(np.diff(seam_world.substrate, axis=1))))
    if seam_jump > typical_jump * 2.5 + 0.35:
        raise SystemExit("chunk boundary is visibly discontinuous")

    wave_world = World(width=32, height=24, seed=5)
    wave_world.waves.clear()
    wave_world.wave_magnitude[:, :] = 0.0
    origin = (16, 12)
    wave_world.emit_wave(*origin, strength=1.0)
    for distance in range(1, 7):
        wave_world.step(autonomy=False)
        if wave_world.waves:
            max_distance = max(
                max(abs(wave.x - origin[0]), abs(wave.y - origin[1]))
                for wave in wave_world.waves
            )
            if max_distance > distance:
                raise SystemExit("wave propagation exceeded one cell per timestep")

    aged_window = World(seed=17)
    for _ in range(384):
        aged_window.step(autonomy=True)
    aged_window.load_region(aged_window.chunk_cols, 0)
    if float(np.max(aged_window.control_memory)) <= 0.08:
        raise SystemExit("surrounding world did not show ambient offscreen history")

    best_text = "none"
    if world.worlds:
        best = world.worlds[0]
        best_text = f"{best.kind} score={best.score:.3f}"
    print(
        "ok: "
        f"tick={world.tick} "
        f"formations={len(world.worlds)} "
        f"entities={len(world.entities)} "
        f"chunks={stable_world.simulated_chunk_count}/{stable_world.total_chunks} "
        f"waves={len(world.waves)} "
        f"best={best_text} "
        f"stage={metrics['stage']} "
        f"viability={float(metrics['viability']):.3f} "
        f"events={len(world.event_log)} "
        f"ambient_memory={float(np.max(aged_window.control_memory)):.3f} "
        f"drift={drift:.3e}"
    )


if __name__ == "__main__":
    run()
