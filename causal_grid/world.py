"""Deterministic local simulation for the Causal Grid."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin, sqrt

import numpy as np

from .constants import (
    GRID_HEIGHT,
    GRID_WIDTH,
    CHUNK_SIZE,
    MAX_CAPACITY,
    MIN_CAPACITY,
    MOORE_NEIGHBORS,
    MOTIVATIONS,
    PHASE_COUNT,
    UNIQUE_NEIGHBOR_LINKS,
)
from .entities import ControlPoint, Entity, detect_entities
from .math_utils import clamp, disc_cells, in_bounds
from .worlds import WorldRegion, detect_worlds


@dataclass
class Signal:
    x: int
    y: int
    kind: str
    strength: float
    delay: int = 0
    direction: tuple[int, int] = (0, 0)


@dataclass
class WavePacket:
    x: int
    y: int
    phase: int
    amplitude: float
    ttl: int
    direction: tuple[int, int] = (0, 0)
    bit: int = 1


@dataclass(frozen=True)
class LocalGoal:
    kind: str
    title: str
    progress: float
    target: str
    anchor: tuple[int, int] | None = None
    status: str = "active"


@dataclass(frozen=True)
class WorldEvent:
    tick: int
    kind: str
    title: str
    detail: str = ""
    anchor: tuple[int, int] | None = None
    importance: float = 0.5


@dataclass
class EntityTrack:
    id: int
    name: str
    accent: tuple[int, int, int]
    first_seen: int
    last_seen: int
    last_score: float
    best_score: float
    center: tuple[float, float]
    state: str = "emerging"


class World:
    """A finite 2D universe of patterned charges, capacities, and phases."""

    def __init__(
        self,
        width: int = GRID_WIDTH,
        height: int = GRID_HEIGHT,
        seed: int | None = None,
        phase_count: int = PHASE_COUNT,
    ) -> None:
        self.width = width
        self.height = height
        self.phase_count = phase_count
        initial_seed = seed if seed is not None else int(np.random.default_rng().integers(0, 2**31 - 1))
        self.seed = initial_seed
        self.world_seed = initial_seed
        self.origin_chunk_x = 0
        self.origin_chunk_y = 0
        self.rng = np.random.default_rng(initial_seed)
        self.tick = 0
        self.base_flow_rate = 0.085
        self.capacity_flow_scale = 0.052
        self.entity_scan_interval = 24
        self.world_scan_interval = 24
        self.chunk_scan_interval = 8
        self.genesis_entity_delay = 144
        self.control_memory_decay = 0.996
        self.max_waves = 768
        self.signals: list[Signal] = []
        self.waves: list[WavePacket] = []
        self.messages: list[int] = []
        self.worlds: list[WorldRegion] = []
        self.entities: list[Entity] = []
        self.goals: list[LocalGoal] = []
        self.event_log: list[WorldEvent] = []
        self.entity_tracks: dict[int, EntityTrack] = {}
        self.next_entity_id = 1
        self._event_keys: dict[str, int] = {}
        self._last_best_world_score = 0.0
        self._last_best_entity_score = 0.0
        self._last_genesis_stage = "chaos"
        self.history_index = 0
        self.target_charge = 0.0

        shape = (height, width)
        self.s = np.zeros(shape, dtype=np.float64)
        self.c = np.zeros(shape, dtype=np.float64)
        self.p = np.zeros(shape, dtype=np.int16)
        self.flow_boost = np.ones(shape, dtype=np.float64)
        self.phase_kick = np.zeros(shape, dtype=np.int16)
        self.wave_magnitude = np.zeros(shape, dtype=np.float64)
        self.control_memory = np.zeros(shape, dtype=np.float64)
        self.history_s = np.zeros((4, height, width), dtype=np.float64)
        self.history_c = np.zeros((4, height, width), dtype=np.float64)
        self.history_p = np.zeros((4, height, width), dtype=np.int16)
        self.substrate = np.zeros(shape, dtype=np.float64)
        self.active_cell_mask = np.ones(shape, dtype=np.bool_)

        self._delta_s = np.zeros(shape, dtype=np.float64)
        self._throughput = np.zeros(shape, dtype=np.float64)
        self._excess = np.zeros(shape, dtype=np.float64)
        self.flow_x = np.zeros(shape, dtype=np.float64)
        self.flow_y = np.zeros(shape, dtype=np.float64)
        self._pulse = np.zeros(shape, dtype=np.float64)
        self._wave_real = np.zeros(shape, dtype=np.float64)
        self._wave_imag = np.zeros(shape, dtype=np.float64)
        self._neighbor_count = self._build_neighbor_count()
        self._flow_slices = [self._slices_for_offset(dx, dy) for dx, dy in UNIQUE_NEIGHBOR_LINKS]
        self._moore_slices = [self._slices_for_offset(dx, dy) for dx, dy in MOORE_NEIGHBORS]
        self._cardinal_slices = [
            self._slices_for_offset(1, 0),
            self._slices_for_offset(-1, 0),
            self._slices_for_offset(0, 1),
            self._slices_for_offset(0, -1),
        ]
        self._neighbor_map = self._build_neighbor_map()
        self.chunk_size = CHUNK_SIZE
        self.chunk_cols = (self.width + self.chunk_size - 1) // self.chunk_size
        self.chunk_rows = (self.height + self.chunk_size - 1) // self.chunk_size
        self.chunk_activity = np.zeros((self.chunk_rows, self.chunk_cols), dtype=np.float64)
        self.active_chunks = np.ones((self.chunk_rows, self.chunk_cols), dtype=np.bool_)
        self.simulated_chunks = np.ones((self.chunk_rows, self.chunk_cols), dtype=np.bool_)
        self.chunk_last_active = np.zeros((self.chunk_rows, self.chunk_cols), dtype=np.int64)
        self.sleeping_chunks = 0
        self.chunk_cache: dict[tuple[int, int], dict[str, np.ndarray | float | int | bool]] = {}
        self.max_cached_chunks = 768

        self.reseed(initial_seed)

    @property
    def origin_x(self) -> int:
        return self.origin_chunk_x * self.chunk_size

    @property
    def origin_y(self) -> int:
        return self.origin_chunk_y * self.chunk_size

    @property
    def region_label(self) -> str:
        return f"origin ({self.origin_x},{self.origin_y})"

    def reseed(
        self,
        seed: int | None = None,
        origin_chunk: tuple[int, int] | None = None,
        clear_cache: bool = True,
    ) -> None:
        if seed is None and origin_chunk is None:
            seed = int(np.random.default_rng().integers(0, 2**31 - 1))
        if seed is not None:
            self.seed = seed
            self.world_seed = seed
            self.rng = np.random.default_rng(seed)
            if clear_cache:
                self.chunk_cache.clear()
        if origin_chunk is not None:
            self.origin_chunk_x, self.origin_chunk_y = origin_chunk

        if clear_cache and seed is None and origin_chunk is None:
            self.chunk_cache.clear()

        region_seed = self._region_seed(self.origin_chunk_x, self.origin_chunk_y)
        self.rng = np.random.default_rng(region_seed)

        self.tick = 0
        self.signals.clear()
        self.waves.clear()
        self.messages.clear()
        self.worlds.clear()
        self.entities.clear()
        self.goals.clear()
        self.event_log.clear()
        self.entity_tracks.clear()
        self.next_entity_id = 1
        self._event_keys.clear()
        self._last_best_world_score = 0.0
        self._last_best_entity_score = 0.0
        self._last_genesis_stage = "chaos"
        self.s[:, :] = 0.0
        self.c[:, :] = 0.0
        self.substrate[:, :] = 0.0
        self.p[:, :] = self.rng.integers(0, self.phase_count, self.p.shape, dtype=np.int16)
        self.flow_boost[:, :] = 1.0
        self.phase_kick[:, :] = 0
        self.wave_magnitude[:, :] = 0.0
        self.flow_x[:, :] = 0.0
        self.flow_y[:, :] = 0.0
        self.control_memory[:, :] = 0.0
        self.chunk_activity[:, :] = 0.0
        self.active_chunks[:, :] = False
        self.simulated_chunks[:, :] = False
        self.chunk_last_active[:, :] = -1_000_000
        self.active_cell_mask[:, :] = False
        self.sleeping_chunks = self.chunk_rows * self.chunk_cols

        self._seed_chaos()
        self._record_event(
            "genesis",
            "Chaotic seed initialized",
            f"seed {self.world_seed}, origin ({self.origin_x},{self.origin_y})",
            importance=0.35,
            key="seed-start",
        )
        self.target_charge = 0.0
        self._restore_total_charge()
        self.history_s[:, :, :] = self.s
        self.history_c[:, :, :] = self.c
        self.history_p[:, :, :] = self.p
        self._refresh_chunks(force=True)
        self.update_structures()

    def use_shared_chunk_cache(
        self,
        cache: dict[tuple[int, int], dict[str, np.ndarray | float | int | bool]],
        max_cached_chunks: int | None = None,
    ) -> None:
        self._save_window_chunks()
        self.chunk_cache = cache
        if max_cached_chunks is not None:
            self.max_cached_chunks = max_cached_chunks
        self._load_window_chunks()
        self._refresh_chunks(force=True)
        self.update_structures()

    def save_active_window(self) -> None:
        self._save_window_chunks()

    def estimated_memory_bytes(self) -> int:
        arrays = (
            self.s,
            self.c,
            self.p,
            self.flow_boost,
            self.phase_kick,
            self.wave_magnitude,
            self.control_memory,
            self.history_s,
            self.history_c,
            self.history_p,
            self.substrate,
            self.active_cell_mask,
            self._delta_s,
            self._throughput,
            self._excess,
            self.flow_x,
            self.flow_y,
            self._pulse,
            self._wave_real,
            self._wave_imag,
            self.chunk_activity,
            self.active_chunks,
            self.simulated_chunks,
            self.chunk_last_active,
        )
        return int(sum(array.nbytes for array in arrays))

    def load_region(self, chunk_dx: int = 0, chunk_dy: int = 0) -> None:
        self.shift_window(chunk_dx, chunk_dy)

    def jump_to_region(self, chunk_x: int, chunk_y: int) -> None:
        self.shift_window(chunk_x - self.origin_chunk_x, chunk_y - self.origin_chunk_y)

    def shift_window(self, chunk_dx: int, chunk_dy: int) -> None:
        if chunk_dx == 0 and chunk_dy == 0:
            return
        self._save_window_chunks()
        self.origin_chunk_x += chunk_dx
        self.origin_chunk_y += chunk_dy
        self.signals.clear()
        self.waves.clear()
        self.wave_magnitude[:, :] = 0.0
        self._load_window_chunks()
        self.target_charge = self.total_charge()
        self.flow_x[:, :] = 0.0
        self.flow_y[:, :] = 0.0
        self._refresh_chunks(force=True)
        self.update_structures()

    def total_charge(self) -> float:
        return float(np.sum(self.s, dtype=np.float64))

    def conservation_error(self) -> float:
        return self.total_charge() - self.target_charge

    @property
    def total_chunks(self) -> int:
        return self.chunk_rows * self.chunk_cols

    @property
    def active_chunk_count(self) -> int:
        return int(np.count_nonzero(self.active_chunks))

    @property
    def simulated_chunk_count(self) -> int:
        return int(np.count_nonzero(self.simulated_chunks))

    def update_structures(self) -> None:
        previous_entity_ids = {entity.id for entity in self.entities}
        self.worlds = detect_worlds(
            self.s,
            self.c,
            self.p,
            self.wave_magnitude,
            self.control_memory,
            self.phase_count,
        )
        if self.tick < self.genesis_entity_delay or not self.worlds:
            new_entities: list[Entity] = []
        else:
            new_entities = detect_entities(self.s, self.c, self.p, self.phase_count, self.control_memory)
        self.entities = self._assign_entity_identities(new_entities)
        self._stabilize_control_points()
        self._record_structure_events(previous_entity_ids)
        self._update_local_goals()

    def update_entities(self) -> None:
        self.update_structures()

    def genesis_metrics(self) -> dict[str, float | int | str]:
        """Compact readout used by the UI and smoke tests."""

        best_world_score = max((region.score for region in self.worlds), default=0.0)
        best_world_order = max((region.order for region in self.worlds), default=0.0)
        best_entity_score = max((entity.score for entity in self.entities), default=0.0)
        best_entity_memory = max((entity.memory for entity in self.entities), default=0.0)
        max_memory = float(np.max(self.control_memory)) if self.control_memory.size else 0.0
        mean_memory = float(np.mean(self.control_memory)) if self.control_memory.size else 0.0
        activity = float(np.mean(self.chunk_activity)) if self.chunk_activity.size else 0.0
        active_ratio = self.simulated_chunk_count / max(1, self.total_chunks)
        viability = float(
            clamp(
                activity * 0.18
                + best_world_score * 0.30
                + best_world_order * 0.12
                + best_entity_score * 0.26
                + best_entity_memory * 0.08
                + max_memory * 0.06,
                0.0,
                1.0,
            )
        )
        if any(entity.conscious for entity in self.entities):
            stage = "conscious"
        elif self.entities:
            stage = "entities"
        elif self.worlds:
            stage = "formations"
        elif max_memory >= 0.08 or activity >= 0.10:
            stage = "recurrence"
        else:
            stage = "chaos"
        return {
            "stage": stage,
            "viability": viability,
            "activity": activity,
            "active_ratio": active_ratio,
            "best_world_score": best_world_score,
            "best_world_order": best_world_order,
            "best_entity_score": best_entity_score,
            "best_entity_memory": best_entity_memory,
            "max_memory": max_memory,
            "mean_memory": mean_memory,
            "formations": len(self.worlds),
            "entities": len(self.entities),
        }

    def _record_event(
        self,
        kind: str,
        title: str,
        detail: str = "",
        anchor: tuple[int, int] | None = None,
        importance: float = 0.5,
        key: str | None = None,
        cooldown: int = 0,
    ) -> None:
        if key is not None:
            last_tick = self._event_keys.get(key)
            if last_tick is not None and (cooldown <= 0 or self.tick - last_tick < cooldown):
                return
            self._event_keys[key] = self.tick
        self.event_log.append(
            WorldEvent(
                tick=self.tick,
                kind=kind,
                title=title,
                detail=detail,
                anchor=anchor,
                importance=float(clamp(importance, 0.0, 1.0)),
            )
        )
        if len(self.event_log) > 180:
            self.event_log = self.event_log[-180:]

    def _assign_entity_identities(self, entities: list[Entity]) -> list[Entity]:
        if not entities:
            self._prune_entity_tracks()
            return []

        open_tracks = {
            track_id: track
            for track_id, track in self.entity_tracks.items()
            if self.tick - track.last_seen <= 192
        }
        used_tracks: set[int] = set()
        for entity in sorted(entities, key=lambda item: item.size, reverse=True):
            track = self._match_entity_track(entity, open_tracks, used_tracks)
            if track is None:
                track = self._new_entity_track(entity)
                self.entity_tracks[track.id] = track
            used_tracks.add(track.id)

            trend = entity.score - track.last_score
            track.last_score = entity.score
            track.best_score = max(track.best_score, entity.score)
            track.center = entity.center
            track.last_seen = self.tick
            track.state = self._entity_state(entity, trend)

            entity.id = track.id
            entity.name = track.name
            entity.accent = track.accent
            entity.age = max(0, self.tick - track.first_seen)
            entity.trend = trend
            entity.best_score = track.best_score
            entity.state = track.state

        self._prune_entity_tracks()
        entities.sort(key=lambda item: (item.conscious, item.score, item.size), reverse=True)
        return entities

    def _match_entity_track(
        self,
        entity: Entity,
        tracks: dict[int, EntityTrack],
        used_tracks: set[int],
    ) -> EntityTrack | None:
        best_track: EntityTrack | None = None
        best_distance = float("inf")
        threshold = max(8.0, sqrt(max(1, entity.size)) * 1.9 + 4.0)
        for track_id, track in tracks.items():
            if track_id in used_tracks:
                continue
            dx = entity.center[0] - track.center[0]
            dy = entity.center[1] - track.center[1]
            distance = sqrt(dx * dx + dy * dy)
            if distance < threshold and distance < best_distance:
                best_track = track
                best_distance = distance
        return best_track

    def _new_entity_track(self, entity: Entity) -> EntityTrack:
        track_id = self.next_entity_id
        self.next_entity_id += 1
        return EntityTrack(
            id=track_id,
            name=self._entity_name(track_id),
            accent=self._entity_accent(track_id),
            first_seen=self.tick,
            last_seen=self.tick,
            last_score=entity.score,
            best_score=entity.score,
            center=entity.center,
            state=self._entity_state(entity, 0.0),
        )

    def _entity_name(self, track_id: int) -> str:
        prefixes = (
            "Aster",
            "Braid",
            "Flux",
            "Halo",
            "Ion",
            "Lumen",
            "Nodal",
            "Pulse",
            "Quanta",
            "Relay",
            "Vector",
            "Vireo",
        )
        suffixes = ("Arc", "Bloom", "Core", "Drift", "Echo", "Fold", "Knot", "Seed", "Trace", "Wake")
        index = self._mix_seed(self.world_seed, track_id, self.tick // max(1, self.world_scan_interval), 0xE17A)
        prefix = prefixes[index % len(prefixes)]
        suffix = suffixes[(index // len(prefixes)) % len(suffixes)]
        return f"{prefix}-{suffix}-{track_id:02d}"

    def _entity_accent(self, track_id: int) -> tuple[int, int, int]:
        palette = (
            (255, 186, 112),
            (118, 202, 255),
            (124, 224, 171),
            (208, 176, 255),
            (255, 126, 146),
            (106, 236, 212),
            (255, 226, 108),
            (146, 184, 255),
            (180, 228, 132),
            (255, 164, 214),
        )
        index = self._mix_seed(self.world_seed, track_id, 0, 0xACC3)
        return palette[index % len(palette)]

    def _entity_state(self, entity: Entity, trend: float) -> str:
        if entity.conscious:
            return "aware"
        if entity.memory >= 0.62 and len(entity.control_points) >= 3:
            return "anchored"
        if trend >= 0.045:
            return "growing"
        if trend <= -0.055 or entity.score < 0.42:
            return "fragile"
        if entity.coherence >= 0.78 and entity.stability >= 0.70:
            return "stable"
        if entity.plasticity >= 0.70:
            return "adaptive"
        return "forming"

    def _prune_entity_tracks(self) -> None:
        stale = [
            track_id
            for track_id, track in self.entity_tracks.items()
            if self.tick - track.last_seen > 512
        ]
        for track_id in stale:
            self.entity_tracks.pop(track_id, None)

    def _record_structure_events(self, previous_entity_ids: set[int]) -> None:
        metrics = self.genesis_metrics()
        stage = str(metrics["stage"])
        if self.tick > 0 and stage != self._last_genesis_stage:
            self._record_event(
                "stage",
                f"Genesis reached {stage}",
                f"viability {float(metrics['viability']):.2f}",
                importance=0.48 if stage in ("recurrence", "formations") else 0.72,
                key=f"stage-{stage}",
            )
            self._last_genesis_stage = stage

        if self.worlds:
            best = max(self.worlds, key=lambda region: region.score)
            anchor = (int(best.center[0]), int(best.center[1]))
            if "first-formation" not in self._event_keys:
                self._record_event(
                    "formation",
                    "First formation appeared",
                    f"{best.kind}, cells {best.size}, order {best.order:.2f}",
                    anchor=anchor,
                    importance=0.70,
                    key="first-formation",
                )
            for threshold in (0.45, 0.60, 0.75):
                if best.score >= threshold and self._last_best_world_score < threshold:
                    self._record_event(
                        "formation",
                        f"Formation score crossed {threshold:.2f}",
                        f"{best.kind}: order {best.order:.2f}, leak {best.leakage:.2f}",
                        anchor=anchor,
                        importance=0.55 + threshold * 0.30,
                        key=f"formation-score-{threshold:.2f}",
                    )
            if best.order >= 0.70 and best.leakage <= 0.24:
                bucket = (int(best.center[0]) // 6, int(best.center[1]) // 6)
                self._record_event(
                    "formation",
                    "Stable boundary locked",
                    f"order {best.order:.2f}, leak {best.leakage:.2f}",
                    anchor=anchor,
                    importance=0.76,
                    key=f"stable-formation-{bucket[0]}-{bucket[1]}",
                    cooldown=240,
                )
            self._last_best_world_score = max(self._last_best_world_score, best.score)

        current_entity_ids = {entity.id for entity in self.entities}
        new_entity_ids = current_entity_ids - previous_entity_ids
        lost_entity_ids = previous_entity_ids - current_entity_ids
        for entity in self.entities:
            anchor = (int(entity.center[0]), int(entity.center[1]))
            if entity.id in new_entity_ids:
                self._record_event(
                    "entity",
                    f"{entity.name} emerged",
                    f"{entity.kind}, score {entity.score:.2f}, cells {entity.size}",
                    anchor=anchor,
                    importance=0.78,
                    key=f"entity-born-{entity.id}",
                )
            if entity.conscious:
                self._record_event(
                    "entity",
                    f"{entity.name} became aware",
                    f"S {entity.stability:.2f}, K {entity.coherence:.2f}, M {entity.memory:.2f}",
                    anchor=anchor,
                    importance=0.92,
                    key=f"entity-aware-{entity.id}",
                )
            if entity.score >= 0.70 and entity.best_score - entity.trend < 0.70:
                self._record_event(
                    "entity",
                    f"{entity.name} stabilized",
                    f"state {entity.state}, score {entity.score:.2f}",
                    anchor=anchor,
                    importance=0.70,
                    key=f"entity-stable-{entity.id}",
                )

        for track_id in sorted(lost_entity_ids):
            track = self.entity_tracks.get(track_id)
            if track is None:
                continue
            self._record_event(
                "entity",
                f"{track.name} faded",
                f"last state {track.state}, survived {track.last_seen - track.first_seen} ticks",
                anchor=(int(track.center[0]), int(track.center[1])),
                importance=0.58,
                key=f"entity-lost-{track_id}-{self.tick // 96}",
            )

        if self.entities:
            best_entity = max(self.entities, key=lambda entity: entity.score)
            self._last_best_entity_score = max(self._last_best_entity_score, best_entity.score)

        max_memory = float(metrics["max_memory"])
        for threshold in (0.25, 0.50, 0.75):
            if max_memory >= threshold:
                y, x = np.unravel_index(int(np.argmax(self.control_memory)), self.control_memory.shape)
                self._record_event(
                    "memory",
                    f"Memory reached {threshold:.2f}",
                    f"max memory {max_memory:.2f}",
                    anchor=(int(x), int(y)),
                    importance=0.50 + threshold * 0.35,
                    key=f"memory-{threshold:.2f}",
                )

    def step(self, count: int = 1, autonomy: bool = True) -> None:
        for _ in range(count):
            self._apply_due_signals()
            self._propagate_waves()
            if self.tick % self.chunk_scan_interval == 0:
                self._refresh_chunks()
            self._flow_step()
            self._local_pulses()
            self._memory_adaptation()
            self._update_control_memory()
            self._growth_and_recovery()
            self._restore_total_charge()
            self.tick += 1
            self._push_history()
            if self.tick % self.world_scan_interval == 0:
                self.update_structures()
            if self.tick % 96 == 32:
                self._mitosis()
            if autonomy and self.tick % 40 == 0:
                self._autonomous_entities()

    def entity_at(self, x: int, y: int) -> Entity | None:
        for entity in self.entities:
            if entity.contains(x, y):
                return entity
        return None

    def world_at(self, x: int, y: int) -> WorldRegion | None:
        for region in self.worlds:
            if region.contains(x, y):
                return region
        return None

    def cell_diagnostics(self, x: int, y: int) -> dict[str, float | int | str]:
        if not in_bounds(x, y, self.width, self.height):
            return {"cause": "outside", "risk": 0.0}
        neighbors = self._neighbor_map[y][x]
        if neighbors:
            neighbor_phases = np.array([self.p[ny, nx] % self.phase_count for nx, ny in neighbors])
            angles = 2.0 * pi * neighbor_phases / self.phase_count
            phase_coherence = float(np.hypot(np.mean(np.cos(angles)), np.mean(np.sin(angles))))
            neighbor_capacity = float(np.mean([self.c[ny, nx] for nx, ny in neighbors]))
        else:
            phase_coherence = 1.0
            neighbor_capacity = float(self.c[y, x])

        flow_strength = float(np.hypot(self.flow_x[y, x], self.flow_y[y, x]))
        capacity_gap = float(self.substrate[y, x] - self.c[y, x])
        wave = float(self.wave_magnitude[y, x])
        memory = float(self.control_memory[y, x])
        charge_abs = float(abs(self.s[y, x]))
        cause = "quiet substrate"
        risk = 0.10
        if wave >= 0.25:
            cause = "wave interference"
            risk = min(1.0, 0.25 + wave * 0.55)
        elif flow_strength >= 0.018:
            cause = "dominant charge flow"
            risk = min(1.0, 0.22 + flow_strength * 8.0)
        elif phase_coherence <= 0.42:
            cause = "phase mismatch"
            risk = 0.62
        elif capacity_gap >= 1.4 or self.c[y, x] <= 1.5:
            cause = "low capacity"
            risk = 0.48
        elif memory >= 0.35:
            cause = "recurring attractor"
            risk = 0.22
        elif charge_abs >= 0.85:
            cause = "charge imbalance"
            risk = min(1.0, 0.30 + charge_abs * 0.18)

        return {
            "x": x,
            "y": y,
            "s": float(self.s[y, x]),
            "c": float(self.c[y, x]),
            "p": int(self.p[y, x] % self.phase_count),
            "substrate": float(self.substrate[y, x]),
            "memory": memory,
            "wave": wave,
            "throughput": float(self._throughput[y, x]),
            "flow_x": float(self.flow_x[y, x]),
            "flow_y": float(self.flow_y[y, x]),
            "flow_strength": flow_strength,
            "phase_coherence": phase_coherence,
            "neighbor_capacity": neighbor_capacity,
            "capacity_gap": capacity_gap,
            "cause": cause,
            "risk": risk,
        }

    def _refresh_chunks(self, force: bool = False) -> None:
        cell_activity = (
            np.abs(self.s) * 0.22
            + np.maximum(0.0, self.c - self.substrate) * 0.18
            + self.wave_magnitude * 0.62
            + self.control_memory * 0.54
            + np.maximum(0.0, self.substrate - 1.8) * 0.10
            + np.maximum(0.0, self.c - 6.2) * 0.08
        )
        cell_active = (
            (self.substrate >= 2.55)
            | (self.c >= 5.85)
            | (np.abs(self.s) >= 0.92)
            | (self.wave_magnitude >= 0.12)
            | (self.control_memory >= 0.045)
            | (cell_activity >= 0.24)
        )
        cell_active = self._expand_cell_mask(cell_active, passes=2)
        active = np.zeros_like(self.active_chunks)
        for cy in range(self.chunk_rows):
            y0 = cy * self.chunk_size
            y1 = min(self.height, y0 + self.chunk_size)
            for cx in range(self.chunk_cols):
                x0 = cx * self.chunk_size
                x1 = min(self.width, x0 + self.chunk_size)
                region = (slice(y0, y1), slice(x0, x1))
                substrate = self.substrate[region]
                capacity = self.c[region]
                charge = self.s[region]
                memory = self.control_memory[region]
                waves = self.wave_magnitude[region]
                substrate_mean = float(np.mean(substrate))
                excess_capacity = float(np.mean(np.maximum(0.0, capacity - substrate)))
                activity = float(np.max(cell_activity[region]))
                activity += float(np.mean(cell_activity[region])) * 0.25
                activity += excess_capacity * 0.05
                activity += float(np.max(waves)) * 0.20
                activity += float(np.mean(memory)) * 0.12
                self.chunk_activity[cy, cx] = activity
                if np.any(cell_active[region]) or substrate_mean >= 2.75 or activity >= 0.22:
                    active[cy, cx] = True

        for wave in self.waves:
            self._mark_chunk(active, wave.x, wave.y)
        for signal in self.signals:
            self._mark_chunk(active, signal.x, signal.y)

        self.chunk_last_active[active] = self.tick
        grace = 56
        active |= (self.tick - self.chunk_last_active) <= grace
        if force:
            active |= self.chunk_activity >= 0.14

        simulated = active.copy()

        self.active_chunks[:, :] = active
        self.simulated_chunks[:, :] = simulated
        self.active_cell_mask[:, :] = cell_active
        self.sleeping_chunks = self.total_chunks - int(np.count_nonzero(simulated))

    def _expand_cell_mask(self, mask: np.ndarray, passes: int = 1) -> np.ndarray:
        expanded = mask.copy()
        for _ in range(max(0, passes)):
            previous = expanded.copy()
            for source, target in self._moore_slices:
                expanded[target] |= previous[source]
        return expanded

    def _mark_chunk(self, chunk_mask: np.ndarray, x: int, y: int) -> None:
        if not in_bounds(x, y, self.width, self.height):
            return
        cx = min(self.chunk_cols - 1, max(0, x // self.chunk_size))
        cy = min(self.chunk_rows - 1, max(0, y // self.chunk_size))
        y0 = max(0, cy - 1)
        y1 = min(self.chunk_rows, cy + 2)
        x0 = max(0, cx - 1)
        x1 = min(self.chunk_cols, cx + 2)
        chunk_mask[y0:y1, x0:x1] = True

    def _wake_cell(self, x: int, y: int, radius: int = 0) -> None:
        if not in_bounds(x, y, self.width, self.height):
            return
        x0 = max(0, (x - radius) // self.chunk_size - 1)
        x1 = min(self.chunk_cols, (x + radius) // self.chunk_size + 2)
        y0 = max(0, (y - radius) // self.chunk_size - 1)
        y1 = min(self.chunk_rows, (y + radius) // self.chunk_size + 2)
        self.chunk_last_active[y0:y1, x0:x1] = self.tick
        self.active_chunks[y0:y1, x0:x1] = True
        self.simulated_chunks[y0:y1, x0:x1] = True
        for cy in range(y0, y1):
            sy0 = cy * self.chunk_size
            sy1 = min(self.height, sy0 + self.chunk_size)
            for cx in range(x0, x1):
                sx0 = cx * self.chunk_size
                sx1 = min(self.width, sx0 + self.chunk_size)
                self.active_cell_mask[sy0:sy1, sx0:sx1] |= self._local_wake_mask(
                    sx0,
                    sx1,
                    sy0,
                    sy1,
                    x,
                    y,
                    radius + 3,
                )
        self.sleeping_chunks = self.total_chunks - int(np.count_nonzero(self.simulated_chunks))

    def _local_wake_mask(
        self,
        x0: int,
        x1: int,
        y0: int,
        y1: int,
        x: int,
        y: int,
        radius: int,
    ) -> np.ndarray:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        return (xx - x) ** 2 + (yy - y) ** 2 <= max(1, radius) ** 2

    def _save_window_chunks(self) -> None:
        for cy in range(self.chunk_rows):
            for cx in range(self.chunk_cols):
                y0, y1, x0, x1 = self._local_chunk_bounds(cy, cx)
                key = (self.origin_chunk_x + cx, self.origin_chunk_y + cy)
                region = (slice(y0, y1), slice(x0, x1))
                self.chunk_cache[key] = {
                    "s": self.s[region].copy(),
                    "c": self.c[region].copy(),
                    "p": self.p[region].copy(),
                    "flow_boost": self.flow_boost[region].copy(),
                    "phase_kick": self.phase_kick[region].copy(),
                    "wave_magnitude": self.wave_magnitude[region].copy(),
                    "control_memory": self.control_memory[region].copy(),
                    "substrate": self.substrate[region].copy(),
                    "history_s": self.history_s[:, y0:y1, x0:x1].copy(),
                    "history_c": self.history_c[:, y0:y1, x0:x1].copy(),
                    "history_p": self.history_p[:, y0:y1, x0:x1].copy(),
                    "chunk_activity": float(self.chunk_activity[cy, cx]),
                    "active_chunk": bool(self.active_chunks[cy, cx]),
                    "simulated_chunk": bool(self.simulated_chunks[cy, cx]),
                    "chunk_last_active": int(self.chunk_last_active[cy, cx]),
                    "saved_tick": int(self.tick),
                }
        self._trim_chunk_cache()

    def _load_window_chunks(self) -> None:
        self.s[:, :] = 0.0
        self.c[:, :] = 0.0
        self.p[:, :] = 0
        self.flow_boost[:, :] = 1.0
        self.phase_kick[:, :] = 0
        self.wave_magnitude[:, :] = 0.0
        self.flow_x[:, :] = 0.0
        self.flow_y[:, :] = 0.0
        self.control_memory[:, :] = 0.0
        self.substrate[:, :] = 0.0
        self.history_s[:, :, :] = 0.0
        self.history_c[:, :, :] = 0.0
        self.history_p[:, :, :] = 0
        self.chunk_activity[:, :] = 0.0
        self.active_chunks[:, :] = False
        self.simulated_chunks[:, :] = False
        self.chunk_last_active[:, :] = -1_000_000

        for cy in range(self.chunk_rows):
            for cx in range(self.chunk_cols):
                key = (self.origin_chunk_x + cx, self.origin_chunk_y + cy)
                cached = self.chunk_cache.get(key)
                if cached is None:
                    self._generate_chunk(cy, cx, key[0], key[1])
                else:
                    self._restore_chunk(cy, cx, cached)

    def _restore_chunk(
        self,
        cy: int,
        cx: int,
        cached: dict[str, np.ndarray | float | int | bool],
    ) -> None:
        y0, y1, x0, x1 = self._local_chunk_bounds(cy, cx)
        region = (slice(y0, y1), slice(x0, x1))
        self.s[region] = cached["s"]  # type: ignore[index]
        self.c[region] = cached["c"]  # type: ignore[index]
        self.p[region] = cached["p"]  # type: ignore[index]
        self.flow_boost[region] = cached["flow_boost"]  # type: ignore[index]
        self.phase_kick[region] = cached["phase_kick"]  # type: ignore[index]
        self.wave_magnitude[region] = cached["wave_magnitude"]  # type: ignore[index]
        self.control_memory[region] = cached["control_memory"]  # type: ignore[index]
        self.substrate[region] = cached["substrate"]  # type: ignore[index]
        self.history_s[:, y0:y1, x0:x1] = cached["history_s"]  # type: ignore[index]
        self.history_c[:, y0:y1, x0:x1] = cached["history_c"]  # type: ignore[index]
        self.history_p[:, y0:y1, x0:x1] = cached["history_p"]  # type: ignore[index]
        self.chunk_activity[cy, cx] = float(cached["chunk_activity"])
        self.active_chunks[cy, cx] = bool(cached["active_chunk"])
        self.simulated_chunks[cy, cx] = bool(cached["simulated_chunk"])
        self.chunk_last_active[cy, cx] = int(cached["chunk_last_active"])
        saved_tick = int(cached.get("saved_tick", self.tick))  # type: ignore[attr-defined]
        elapsed = max(0, self.tick - saved_tick)
        self._ambient_evolve_region(y0, y1, x0, x1, elapsed, preserve_existing=True)

    def _trim_chunk_cache(self) -> None:
        overflow = len(self.chunk_cache) - self.max_cached_chunks
        if overflow <= 0:
            return
        center_x = self.origin_chunk_x + self.chunk_cols / 2.0
        center_y = self.origin_chunk_y + self.chunk_rows / 2.0
        ranked = sorted(
            self.chunk_cache,
            key=lambda key: (key[0] - center_x) ** 2 + (key[1] - center_y) ** 2,
            reverse=True,
        )
        for key in ranked[:overflow]:
            self.chunk_cache.pop(key, None)

    def _local_chunk_bounds(self, cy: int, cx: int) -> tuple[int, int, int, int]:
        y0 = cy * self.chunk_size
        y1 = min(self.height, y0 + self.chunk_size)
        x0 = cx * self.chunk_size
        x1 = min(self.width, x0 + self.chunk_size)
        return y0, y1, x0, x1

    def _region_seed(self, chunk_x: int, chunk_y: int) -> int:
        return self._mix_seed(self.world_seed, chunk_x, chunk_y, 0xC0A5A1)

    def _chunk_seed(self, global_chunk_x: int, global_chunk_y: int, salt: int = 0) -> int:
        return self._mix_seed(self.world_seed, global_chunk_x, global_chunk_y, salt)

    @staticmethod
    def _mix_seed(seed: int, x: int, y: int, salt: int) -> int:
        value = (seed + 0x9E3779B97F4A7C15 + salt) & 0xFFFFFFFFFFFFFFFF
        value ^= (x & 0xFFFFFFFFFFFFFFFF) * 0xBF58476D1CE4E5B9
        value &= 0xFFFFFFFFFFFFFFFF
        value ^= (y & 0xFFFFFFFFFFFFFFFF) * 0x94D049BB133111EB
        value &= 0xFFFFFFFFFFFFFFFF
        value ^= value >> 30
        value = (value * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        value ^= value >> 27
        value = (value * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        value ^= value >> 31
        return value & 0xFFFFFFFF

    def queue_signal(
        self,
        x: int,
        y: int,
        kind: str,
        strength: float = 1.0,
        delay: int = 0,
        direction: tuple[int, int] = (0, 0),
    ) -> None:
        if not in_bounds(x, y, self.width, self.height):
            return
        self._wake_cell(x, y, radius=2)
        if len(self.signals) > 256:
            self.signals = self.signals[-192:]
        self.signals.append(
            Signal(
                x=x,
                y=y,
                kind=kind,
                strength=clamp(strength, 0.0, 1.5),
                delay=max(0, delay),
                direction=direction,
            )
        )

    def apply_direct_push(self, entity: Entity | None, dx: int, dy: int) -> None:
        if entity is None or not entity.cells or (dx == 0 and dy == 0):
            return
        dx = int(np.sign(dx))
        dy = int(np.sign(dy))
        if dx == 0 and dy == 0:
            return
        cx, cy = entity.center
        projection = lambda cell: (cell[0] - cx) * dx + (cell[1] - cy) * dy
        front = max(entity.cells, key=projection)
        back = min(entity.cells, key=projection)
        self.transfer_charge(back[0], back[1], front[0], front[1], 0.72)
        self._nudge_cell(front[0], front[1], phase_delta=1, capacity_delta=0.45)
        self._nudge_cell(back[0], back[1], phase_delta=-1, capacity_delta=0.2)
        self._wake_cell(int(round(cx)), int(round(cy)), radius=4)

        cell_set = entity.cell_set
        ranked_front = sorted(entity.cells, key=projection, reverse=True)
        ranked_back = sorted(entity.cells, key=projection)
        front_edges = [
            cell
            for cell in ranked_front
            if in_bounds(cell[0] + dx, cell[1] + dy, self.width, self.height)
            and (cell[0] + dx, cell[1] + dy) not in cell_set
        ]
        if not front_edges:
            front_edges = [front]
        moved_cells = 0
        max_edges = max(3, min(10, len(entity.cells) // 3 + 2))
        for index, (fx, fy) in enumerate(front_edges[:max_edges]):
            tx = fx + dx
            ty = fy + dy
            if not in_bounds(tx, ty, self.width, self.height):
                continue
            bx, by = ranked_back[index % len(ranked_back)]
            charge_shift = clamp(float(self.s[by, bx]) * 0.24, -0.55, 0.55)
            if abs(charge_shift) < 0.08:
                charge_shift = 0.12 if self.s[fy, fx] >= 0.0 else -0.12
            self.s[by, bx] -= charge_shift
            self.s[ty, tx] += charge_shift

            capacity_room = MAX_CAPACITY - float(self.c[ty, tx])
            capacity_available = max(0.0, float(self.c[by, bx]) - MIN_CAPACITY)
            capacity_shift = min(0.72, capacity_room, capacity_available * 0.20 + 0.12)
            if capacity_shift > 0.0:
                self.c[by, bx] = max(MIN_CAPACITY, self.c[by, bx] - capacity_shift * 0.55)
                self.c[ty, tx] = min(MAX_CAPACITY, self.c[ty, tx] + capacity_shift)

            memory_shift = min(
                0.22,
                float(self.control_memory[by, bx]) * 0.16 + float(self.control_memory[fy, fx]) * 0.10,
            )
            self.control_memory[ty, tx] = min(1.0, max(float(self.control_memory[ty, tx]), memory_shift))
            self.control_memory[by, bx] *= 0.96
            self.p[ty, tx] = self.p[fy, fx]
            self.phase_kick[ty, tx] += 1
            self.flow_boost[ty, tx] = min(2.7, self.flow_boost[ty, tx] + 0.62)
            self.flow_boost[by, bx] = min(2.0, self.flow_boost[by, bx] + 0.18)
            moved_cells += 1

        if moved_cells:
            self.queue_signal(front[0], front[1], "redirect", 0.85, delay=1, direction=(dx, dy))
            self.emit_wave(front[0], front[1], 0.58, direction=(dx, dy))
            self._record_event(
                "intervention",
                "Entity pushed",
                f"{entity.name or f'entity #{entity.id}'} direction ({dx},{dy}), edge cells {moved_cells}",
                anchor=(front[0], front[1]),
                importance=0.46,
                key=f"entity-push-{entity.id}",
                cooldown=24,
            )

    def rotate_entity_phase(self, entity: Entity | None, amount: int) -> None:
        if entity is None:
            return
        for x, y in self._control_coordinates(entity)[:3]:
            self._nudge_cell(x, y, phase_delta=amount, capacity_delta=0.1)

    def emit_entity_wave(self, entity: Entity | None, strength: float = 1.0) -> None:
        if entity is None:
            return
        x, y = self._control_coordinates(entity)[0]
        self.emit_wave(x, y, strength)

    def rotate_control_point(self, x: int, y: int, amount: int, capacity_delta: float = 0.12) -> None:
        self._nudge_cell(x, y, phase_delta=amount, capacity_delta=capacity_delta)

    def accelerate_control_point(self, x: int, y: int, strength: float = 1.0, delay: int = 2) -> None:
        self.queue_signal(x, y, "accelerate", strength, delay=delay)

    def decelerate_control_point(self, x: int, y: int, strength: float = 0.8, delay: int = 2) -> None:
        self.queue_signal(x, y, "decelerate", strength, delay=delay)

    def apply_motivation(self, entity: Entity | None, motivation: str, record_event: bool = True) -> None:
        if entity is None:
            return
        points = self._control_coordinates(entity)

        motivation = motivation.upper()
        if record_event:
            self._record_event(
                "intervention",
                f"{motivation.title()} applied",
                f"target {entity.name or f'entity #{entity.id}'}",
                anchor=(int(entity.center[0]), int(entity.center[1])),
                importance=0.42,
                key=f"user-motivation-{entity.id}-{motivation}",
                cooldown=48,
            )
        if motivation == "GROWTH":
            for index, (x, y) in enumerate(points[:4]):
                self.queue_signal(x, y, "accelerate", 0.9, delay=2 + index)
                self.queue_signal(x, y, "emit_wave", 0.55, delay=5 + index)
        elif motivation == "COMMUNICATION":
            pattern = (1, 0, 1, 1)
            for index, (x, y) in enumerate(points[:5]):
                bit = pattern[index % len(pattern)]
                self.queue_signal(x, y, "emit_wave", 0.45 + bit * 0.35, delay=index * 2)
        elif motivation == "EXPLORATION":
            directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
            direction = directions[(self.tick // 40 + entity.id) % len(directions)]
            for index, (x, y) in enumerate(points[:3]):
                self.queue_signal(x, y, "redirect", 0.8, delay=index * 2, direction=direction)
                self.queue_signal(x, y, "accelerate", 0.5, delay=3 + index)
        elif motivation == "EVASION":
            cx, cy = entity.center
            dx = 1 if cx < self.width / 2 else -1
            dy = 1 if cy < self.height / 2 else -1
            self.apply_direct_push(entity, dx, dy)
            for x, y in points[:3]:
                self.queue_signal(x, y, "redirect", 0.6, delay=2, direction=(dx, dy))
        elif motivation == "HARMONY":
            self.balance_entity(entity)
            for index, (x, y) in enumerate(points[:4]):
                self.queue_signal(x, y, "balance", 0.9, delay=index)

    def transfer_charge(self, sx: int, sy: int, tx: int, ty: int, amount: float) -> None:
        if not in_bounds(sx, sy, self.width, self.height):
            return
        if not in_bounds(tx, ty, self.width, self.height):
            return
        amount = clamp(amount, -1.0, 1.0)
        self.s[sy, sx] -= amount
        self.s[ty, tx] += amount

    def add_balanced_charge(self, x: int, y: int, amount: float, radius: int = 0) -> None:
        targets = set(disc_cells(x, y, radius, self.width, self.height))
        if not targets:
            return
        self._wake_cell(x, y, radius=radius + 2)
        balancing: set[tuple[int, int]] = set()
        for tx, ty in targets:
            for nx, ny in self._neighbor_map[ty][tx]:
                if (nx, ny) not in targets:
                    balancing.add((nx, ny))
        if not balancing:
            return

        per_target = amount / len(targets)
        per_balance = amount / len(balancing)
        for tx, ty in targets:
            self.s[ty, tx] += per_target
            self.c[ty, tx] = min(MAX_CAPACITY, self.c[ty, tx] + abs(per_target) * 0.35)
        for bx, by in balancing:
            self.s[by, bx] -= per_balance

    def emit_wave(
        self,
        x: int,
        y: int,
        strength: float = 1.0,
        direction: tuple[int, int] = (0, 0),
    ) -> None:
        if not in_bounds(x, y, self.width, self.height):
            return
        self._wake_cell(x, y, radius=3)
        strength = clamp(strength, 0.0, 1.5)
        phase = int(self.p[y, x])
        bit = 1 if strength >= 0.65 else 0
        self._add_wave_packet(x, y, phase, strength, ttl=18, direction=direction, bit=bit)
        self.add_balanced_charge(x, y, 0.16 * strength, radius=0)
        self.c[y, x] = min(MAX_CAPACITY, self.c[y, x] + 0.42 * strength)
        self.flow_boost[y, x] = min(2.4, self.flow_boost[y, x] + 0.35 * strength)
        self.phase_kick[y, x] += 1

    def balance_entity(self, entity: Entity | None) -> None:
        if entity is None or not entity.cells:
            return
        ys = np.array([y for _, y in entity.cells], dtype=np.intp)
        xs = np.array([x for x, _ in entity.cells], dtype=np.intp)
        charge_avg = float(np.mean(self.s[ys, xs]))
        capacity_avg = float(np.mean(self.c[ys, xs]))
        phase_values = self.p[ys, xs] % self.phase_count
        target_phase = int(np.bincount(phase_values, minlength=self.phase_count).argmax())
        self.s[ys, xs] = self.s[ys, xs] * 0.76 + charge_avg * 0.24
        self.c[ys, xs] = np.clip(self.c[ys, xs] * 0.84 + capacity_avg * 0.16, 0.0, MAX_CAPACITY)
        phase_distance = (self.p[ys, xs] - target_phase) % self.phase_count
        needs_step = phase_distance != 0
        self.p[ys[needs_step], xs[needs_step]] = (
            self.p[ys[needs_step], xs[needs_step]] + 1
        ) % self.phase_count

    def _seed_chaos(self) -> None:
        self._load_window_chunks()
        self.control_memory[:, :] = 0.0
        self.flow_boost[:, :] = 1.0
        self.phase_kick[:, :] = 0
        self.substrate[:, :] = np.clip(self.substrate, MIN_CAPACITY, MAX_CAPACITY)
        self.c[:, :] = np.clip(self.c, MIN_CAPACITY, MAX_CAPACITY)

    def _generate_chunk(self, cy: int, cx: int, gcx: int, gcy: int) -> None:
        y0 = cy * self.chunk_size
        y1 = min(self.height, y0 + self.chunk_size)
        x0 = cx * self.chunk_size
        x1 = min(self.width, x0 + self.chunk_size)
        h = y1 - y0
        w = x1 - x0
        yy, xx = np.mgrid[0:h, 0:w]
        gx = self.origin_x + x0 + xx
        gy = self.origin_y + y0 + yy
        region = (slice(y0, y1), slice(x0, x1))

        substrate, capacity, charge, phase = self.sample_global_fields(gx, gy)
        self.substrate[region] = substrate
        self.c[region] = capacity
        self.s[region] = charge
        self.p[region] = phase
        self._ambient_evolve_region(y0, y1, x0, x1, self.tick, preserve_existing=False)

        self.history_s[:, y0:y1, x0:x1] = self.s[region]
        self.history_c[:, y0:y1, x0:x1] = self.c[region]
        self.history_p[:, y0:y1, x0:x1] = self.p[region]

    def sample_global_fields(
        self,
        gx: np.ndarray,
        gy: np.ndarray,
        include_features: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample the deterministic continuous space at global cell coordinates."""

        continent = self._value_noise(gx, gy, 128.0, 0xA11CE)
        basin = self._value_noise(gx, gy, 72.0, 0xB451)
        energy = self._value_noise(gx, gy, 45.0, 0xE771)
        fold = self._value_noise(gx, gy, 31.0, 0xF01D)
        grain = self._value_noise(gx, gy, 11.0, 0xF11E)
        dust = self._value_noise(gx, gy, 5.0, 0xD057)
        micro = self._hash01(gx.astype(np.int64), gy.astype(np.int64), 0xC311)

        void = 1.0 - self._smoothstep(0.26, 0.55, continent * 0.82 + basin * 0.22)
        latent = self._smoothstep(0.50, 0.82, continent * 0.45 + basin * 0.35 + energy * 0.20)
        storm = self._smoothstep(0.74, 0.94, energy) * (1.0 - void * 0.55)
        ridge_noise = self._value_noise(gx + fold * 9.0, gy - fold * 9.0, 21.0, 0xD1D6E)
        ridge = 1.0 - np.abs(2.0 * ridge_noise - 1.0)
        spark = self._smoothstep(0.945, 0.998, micro) * (1.0 - void * 0.35)

        wave_a = np.sin(gx * 0.31 + gy * 0.17 + continent * 5.1)
        wave_b = np.cos(gx * 0.19 - gy * 0.29 + basin * 4.3)
        jitter = (grain - 0.5) * 1.1 + (dust - 0.5) * 0.9 + (micro - 0.5) * 0.8
        substrate = 0.20 + latent * 2.15 + ridge * 0.62 + storm * 0.52 + jitter * 0.34
        substrate *= 1.0 - void * 0.82
        substrate = np.clip(substrate, MIN_CAPACITY, 5.85)

        capacity_noise = (micro - 0.5) * 3.7 + (dust - 0.5) * 1.25 + (wave_a + wave_b) * 0.26
        capacity = substrate + capacity_noise + spark * 1.55
        capacity = np.clip(capacity, MIN_CAPACITY, 6.65)

        charge_scale = 0.78 + latent * 0.70 + storm * 0.85 + spark * 0.65
        charge_texture = self._hash01(gx.astype(np.int64), gy.astype(np.int64), 0x5A6E) - 0.5
        charge = charge_texture * charge_scale * 2.0 + (dust - 0.5) * charge_scale * 0.62
        phase_field = np.floor(
            self._hash01(gx.astype(np.int64), gy.astype(np.int64), 0xFA53) * self.phase_count
        ).astype(np.int16)
        phase_field += np.floor((grain > 0.72).astype(np.float64) * micro * 3.0).astype(np.int16)
        phase = phase_field % self.phase_count
        if include_features:
            latent_burst = self._smoothstep(0.988, 0.9995, self._hash01(gx.astype(np.int64), gy.astype(np.int64), 0xB012))
            polarity = np.where(self._hash01(gx.astype(np.int64), gy.astype(np.int64), 0xB013) >= 0.5, 1.0, -1.0)
            capacity[:, :] = np.clip(capacity + latent_burst * 0.75, MIN_CAPACITY, 6.85)
            charge[:, :] += polarity * latent_burst * 0.55
            phase[:, :] = np.where(latent_burst > 0.0, (phase + (polarity > 0).astype(np.int16)) % self.phase_count, phase)
        return (
            np.clip(substrate, MIN_CAPACITY, MAX_CAPACITY),
            np.clip(capacity, MIN_CAPACITY, MAX_CAPACITY),
            charge,
            phase.astype(np.int16) % self.phase_count,
        )

    def sample_ambient_fields(
        self,
        gx: np.ndarray,
        gy: np.ndarray,
        elapsed_ticks: int | float,
        include_features: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        substrate, capacity, charge, phase = self.sample_global_fields(gx, gy, include_features)
        capacity, charge, phase, memory = self._ambient_fields_from_base(
            gx,
            gy,
            substrate,
            capacity,
            charge,
            phase,
            elapsed_ticks,
        )
        return substrate, capacity, charge, phase, memory

    def _ambient_evolve_region(
        self,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        elapsed_ticks: int | float,
        preserve_existing: bool,
    ) -> None:
        if elapsed_ticks <= 0:
            return
        h = y1 - y0
        w = x1 - x0
        yy, xx = np.mgrid[0:h, 0:w]
        gx = self.origin_x + x0 + xx
        gy = self.origin_y + y0 + yy
        region = (slice(y0, y1), slice(x0, x1))
        substrate = self.substrate[region]
        capacity, charge, phase, memory = self._ambient_fields_from_base(
            gx,
            gy,
            substrate,
            self.c[region],
            self.s[region],
            self.p[region],
            self.tick,
        )
        if preserve_existing:
            mix = clamp(np.log1p(float(elapsed_ticks)) / np.log1p(768.0), 0.0, 0.58)
            old_memory = self.control_memory[region] * max(0.0, 1.0 - 0.00075 * float(elapsed_ticks))
            merged_memory = np.maximum(old_memory, memory * mix)
            self.control_memory[region] = np.clip(merged_memory, 0.0, 1.0)
            self.c[region] = np.clip(
                self.c[region] * (1.0 - mix) + np.maximum(self.c[region], capacity) * mix,
                MIN_CAPACITY,
                MAX_CAPACITY,
            )
            self.s[region] = self.s[region] * (1.0 - mix * 0.36) + charge * (mix * 0.36)
            self.p[region] = np.where(memory > old_memory, phase, self.p[region])
        else:
            self.control_memory[region] = np.maximum(self.control_memory[region], memory)
            self.c[region] = capacity
            self.s[region] = charge
            self.p[region] = phase
        self.flow_boost[region] = np.maximum(self.flow_boost[region], 1.0 + self.control_memory[region] * 0.75)
        local_charge = float(np.mean(self.s[region]))
        self.s[region] -= local_charge * 0.35
        self.history_s[:, y0:y1, x0:x1] = self.s[region]
        self.history_c[:, y0:y1, x0:x1] = self.c[region]
        self.history_p[:, y0:y1, x0:x1] = self.p[region]

    def _ambient_fields_from_base(
        self,
        gx: np.ndarray,
        gy: np.ndarray,
        substrate: np.ndarray,
        capacity: np.ndarray,
        charge: np.ndarray,
        phase: np.ndarray,
        elapsed_ticks: int | float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        elapsed = max(0.0, float(elapsed_ticks))
        if elapsed <= 0.0:
            return capacity, charge, phase.astype(np.int16) % self.phase_count, np.zeros_like(capacity)

        age = min(elapsed, 4096.0)
        age01 = clamp(np.log1p(age) / np.log1p(1024.0), 0.0, 1.0)
        slow = self._value_noise(gx + age * 0.019, gy - age * 0.013, 25.0, 0xA6ED)
        braid = self._value_noise(gx - age * 0.007, gy + age * 0.021, 11.0, 0xB9A1D)
        pulse = self._hash01(
            np.floor(gx / 7.0).astype(np.int64) + int(age // 96),
            np.floor(gy / 7.0).astype(np.int64) - int(age // 128),
            0xE0A7,
        )
        support = self._smoothstep(0.35, 2.20, substrate) * (
            0.35 + 0.65 * self._smoothstep(0.20, 4.60, capacity)
        )
        recurrence = self._smoothstep(0.56, 0.88, slow * 0.52 + braid * 0.34 + pulse * 0.14)
        event = self._smoothstep(0.985, 0.999, pulse) * support
        memory = np.clip((recurrence * 0.84 + event * 0.34) * support * age01 * 1.35, 0.0, 1.0)
        target_capacity = np.clip(substrate + memory * 3.65 + event * 1.85, MIN_CAPACITY, MAX_CAPACITY)
        aged_capacity = np.clip(
            capacity * (1.0 - 0.32 * age01) + np.maximum(capacity, target_capacity) * (0.32 * age01),
            MIN_CAPACITY,
            MAX_CAPACITY,
        )
        polarity = np.where(braid >= 0.5, 1.0, -1.0)
        aged_charge = charge * (1.0 - 0.18 * age01) + polarity * (memory * 0.46 + event * 0.82)
        aged_charge = aged_charge - float(np.mean(aged_charge - charge))
        phase_shift = np.floor((memory * 5.0 + event * 3.0 + age01 * 2.0) % self.phase_count).astype(np.int16)
        aged_phase = (phase.astype(np.int16) + phase_shift) % self.phase_count
        return aged_capacity, aged_charge, aged_phase, memory

    def _apply_global_features_to_fields(
        self,
        gx: np.ndarray,
        gy: np.ndarray,
        substrate: np.ndarray,
        capacity: np.ndarray,
        charge: np.ndarray,
        phase: np.ndarray,
    ) -> None:
        feature_size = 64
        max_radius = 34
        fx0 = int(np.floor((float(np.min(gx)) - max_radius) / feature_size))
        fx1 = int(np.floor((float(np.max(gx)) + max_radius) / feature_size))
        fy0 = int(np.floor((float(np.min(gy)) - max_radius) / feature_size))
        fy1 = int(np.floor((float(np.max(gy)) + max_radius) / feature_size))

        for fy in range(fy0, fy1 + 1):
            for fx in range(fx0, fx1 + 1):
                rng = np.random.default_rng(self._mix_seed(self.world_seed, fx, fy, 0xFEA7))
                roll = float(rng.random())
                if roll < 0.42:
                    self._apply_proto_feature(gx, gy, substrate, capacity, charge, phase, fx, fy, feature_size, rng)
                elif roll < 0.56:
                    self._apply_scar_feature(gx, gy, substrate, capacity, charge, phase, fx, fy, feature_size, rng)
                elif roll < 0.67:
                    self._apply_knot_feature(gx, gy, substrate, capacity, charge, phase, fx, fy, feature_size, rng)

    def _feature_center(
        self,
        fx: int,
        fy: int,
        feature_size: int,
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        cx = fx * feature_size + float(rng.uniform(0.15, 0.85) * feature_size)
        cy = fy * feature_size + float(rng.uniform(0.15, 0.85) * feature_size)
        return cx, cy

    def _apply_proto_feature(
        self,
        gx: np.ndarray,
        gy: np.ndarray,
        substrate: np.ndarray,
        capacity: np.ndarray,
        charge: np.ndarray,
        phase_field: np.ndarray,
        fx: int,
        fy: int,
        feature_size: int,
        rng: np.random.Generator,
    ) -> None:
        cx, cy = self._feature_center(fx, fy, feature_size, rng)
        radius = float(rng.uniform(10.0, 28.0))
        dist = np.hypot(gx - cx, gy - cy)
        mask = dist <= radius
        if not np.any(mask):
            return

        edge = dist / max(1.0, radius)
        core = np.maximum(0.0, 1.0 - edge)
        ring = np.maximum(0.0, 1.0 - np.abs(edge - 0.66) * 4.8)
        angle = np.arctan2(gy - cy, gx - cx)
        spokes = int(rng.integers(4, 9))
        vein = self._smoothstep(0.86, 0.98, 1.0 - np.abs(np.sin(angle * spokes + float(rng.uniform(0.0, 6.28)))))
        vein *= np.maximum(0.0, 1.0 - edge)
        terrain = 1.2 + core * 4.1 + ring * 2.4 + vein * 3.2

        polarity = 1.0 if rng.random() < 0.5 else -1.0
        substrate[:, :] = np.where(mask, np.maximum(substrate, terrain), substrate)
        capacity[:, :] = np.where(mask, np.maximum(capacity, substrate + core * 0.65 + vein * 0.85), capacity)
        charge[:, :] += np.where(mask, polarity * (core * 0.48 - ring * 0.14 + vein * 0.08), 0.0)
        phase = int(rng.integers(0, self.phase_count))
        phase_values = (phase + np.floor(edge * 4.0).astype(np.int16) + (vein > 0.35).astype(np.int16)) % self.phase_count
        phase_field[:, :] = np.where(mask, phase_values, phase_field)

    def _apply_scar_feature(
        self,
        gx: np.ndarray,
        gy: np.ndarray,
        substrate: np.ndarray,
        capacity: np.ndarray,
        charge: np.ndarray,
        phase_field: np.ndarray,
        fx: int,
        fy: int,
        feature_size: int,
        rng: np.random.Generator,
    ) -> None:
        cx, cy = self._feature_center(fx, fy, feature_size, rng)
        length = float(rng.uniform(22.0, 68.0))
        angle = float(rng.uniform(0.0, 6.28318))
        x0 = cx - cos(angle) * length * 0.5
        y0 = cy - sin(angle) * length * 0.5
        x1 = cx + cos(angle) * length * 0.5
        y1 = cy + sin(angle) * length * 0.5
        vx = x1 - x0
        vy = y1 - y0
        denom = max(1.0, vx * vx + vy * vy)
        t = np.clip(((gx - x0) * vx + (gy - y0) * vy) / denom, 0.0, 1.0)
        px = x0 + t * vx
        py = y0 + t * vy
        dist = np.hypot(gx - px, gy - py)
        width = float(rng.uniform(1.4, 3.2))
        strength = 1.0 - self._smoothstep(width * 0.45, width, dist)
        mask = strength > 0.0
        if not np.any(mask):
            return

        substrate[:, :] = np.where(mask, np.maximum(substrate, 3.1 + strength * 3.4), substrate)
        capacity[:, :] = np.where(mask, np.maximum(capacity, substrate + strength * 0.8), capacity)
        charge[:, :] += np.where(mask, (self._value_noise(gx, gy, 4.0, 0x5CA1) - 0.5) * strength * 0.32, 0.0)
        phase = int(rng.integers(0, self.phase_count))
        phase_field[:, :] = np.where(mask, (phase + np.floor(strength * 3.0).astype(np.int16)) % self.phase_count, phase_field)

    def _apply_knot_feature(
        self,
        gx: np.ndarray,
        gy: np.ndarray,
        substrate: np.ndarray,
        capacity: np.ndarray,
        charge: np.ndarray,
        phase_field: np.ndarray,
        fx: int,
        fy: int,
        feature_size: int,
        rng: np.random.Generator,
    ) -> None:
        cx, cy = self._feature_center(fx, fy, feature_size, rng)
        radius = float(rng.uniform(4.0, 9.0))
        dist = np.hypot(gx - cx, gy - cy)
        mask = dist <= radius
        if not np.any(mask):
            return

        envelope = np.maximum(0.0, 1.0 - dist / radius)
        polarity = 1.0 if rng.random() < 0.5 else -1.0
        substrate[:, :] = np.where(mask, np.maximum(substrate, 3.0 + envelope * 3.7), substrate)
        capacity[:, :] = np.where(mask, np.maximum(capacity, substrate + envelope * 1.9), capacity)
        charge[:, :] += np.where(mask, polarity * (0.48 + envelope * 1.45), 0.0)
        phase = int(rng.integers(0, self.phase_count))
        phase_field[:, :] = np.where(mask, (phase + np.floor(envelope * 5.0).astype(np.int16)) % self.phase_count, phase_field)

    def _value_noise(
        self,
        gx: np.ndarray,
        gy: np.ndarray,
        scale: float,
        salt: int,
    ) -> np.ndarray:
        x = gx / scale
        y = gy / scale
        x0 = np.floor(x).astype(np.int64)
        y0 = np.floor(y).astype(np.int64)
        tx = x - x0
        ty = y - y0
        u = self._smoothstep(0.0, 1.0, tx)
        v = self._smoothstep(0.0, 1.0, ty)
        n00 = self._hash01(x0, y0, salt)
        n10 = self._hash01(x0 + 1, y0, salt)
        n01 = self._hash01(x0, y0 + 1, salt)
        n11 = self._hash01(x0 + 1, y0 + 1, salt)
        nx0 = n00 * (1.0 - u) + n10 * u
        nx1 = n01 * (1.0 - u) + n11 * u
        return nx0 * (1.0 - v) + nx1 * v

    def _hash01(self, x: np.ndarray, y: np.ndarray, salt: int) -> np.ndarray:
        value = np.full(x.shape, np.uint64((self.world_seed + salt) & 0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        value ^= x.astype(np.int64).astype(np.uint64) * np.uint64(0x9E3779B185EBCA87)
        value ^= y.astype(np.int64).astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
        value ^= value >> np.uint64(30)
        value *= np.uint64(0xBF58476D1CE4E5B9)
        value ^= value >> np.uint64(27)
        value *= np.uint64(0x94D049BB133111EB)
        value ^= value >> np.uint64(31)
        return (value >> np.uint64(11)).astype(np.float64) / float(1 << 53)

    @staticmethod
    def _smoothstep(edge0: float, edge1: float, value: np.ndarray | float) -> np.ndarray:
        t = np.clip((value - edge0) / (edge1 - edge0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    def _flow_step(self) -> None:
        self._delta_s.fill(0.0)
        self._throughput.fill(0.0)
        self._excess.fill(0.0)
        self.flow_x.fill(0.0)
        self.flow_y.fill(0.0)

        regions = self._active_update_regions()
        if not regions:
            return
        for region in regions:
            self._flow_region(*region)
        for region in regions:
            self._commit_flow_region(*region)

    def _flow_region(self, y0: int, y1: int, x0: int, x1: int) -> None:
        for dx, dy in UNIQUE_NEIGHBOR_LINKS:
            sx0 = x0 + max(0, -dx)
            sx1 = x1 - max(0, dx)
            sy0 = y0 + max(0, -dy)
            sy1 = y1 - max(0, dy)
            if sx0 >= sx1 or sy0 >= sy1:
                continue
            tx0 = sx0 + dx
            tx1 = sx1 + dx
            ty0 = sy0 + dy
            ty1 = sy1 + dy
            source = (slice(sy0, sy1), slice(sx0, sx1))
            target = (slice(ty0, ty1), slice(tx0, tx1))
            pair_active = self.active_cell_mask[source] & self.active_cell_mask[target]
            source_charge = self.s[source]
            target_charge = self.s[target]
            voltage = target_charge - source_charge
            gate = (
                1.0 - (self.p[source] % self.phase_count) / self.phase_count
                + 1.0 - (self.p[target] % self.phase_count) / self.phase_count
            ) * 0.5
            boost = (self.flow_boost[source] + self.flow_boost[target]) * 0.5
            raw_flow = voltage * gate * self.base_flow_rate * boost
            raw_flow = np.where(pair_active, raw_flow, 0.0)
            cap_limit = np.minimum(self.c[source], self.c[target]) * 0.25 * self.capacity_flow_scale
            actual_flow = np.clip(raw_flow, -cap_limit, cap_limit)

            self._delta_s[source] += actual_flow
            self._delta_s[target] -= actual_flow
            flow_to_target = -actual_flow
            self.flow_x[source] += dx * flow_to_target
            self.flow_y[source] += dy * flow_to_target
            self.flow_x[target] += dx * flow_to_target
            self.flow_y[target] += dy * flow_to_target
            flow_abs = np.abs(actual_flow)
            self._throughput[source] += flow_abs
            self._throughput[target] += flow_abs
            overflow = np.maximum(0.0, np.abs(raw_flow) - flow_abs)
            self._excess[source] += overflow
            self._excess[target] += overflow

    def _commit_flow_region(self, y0: int, y1: int, x0: int, x1: int) -> None:
        region = (slice(y0, y1), slice(x0, x1))
        next_s = self.s[region] + self._delta_s[region]
        capacity_home = np.clip(
            self.substrate[region]
            + np.minimum(3.6, self.control_memory[region] * 4.1)
            + np.minimum(0.75, self.wave_magnitude[region] * 0.35),
            MIN_CAPACITY,
            MAX_CAPACITY,
        )
        active = self.active_cell_mask[region]
        relax = np.where(active, 0.020, 0.002)
        stress = 0.012 * self._throughput[region]
        stimulation = np.minimum(0.105, 0.18 * self._throughput[region])
        next_c = np.clip(
            self.c[region] + (capacity_home - self.c[region]) * relax - stress + stimulation,
            MIN_CAPACITY,
            MAX_CAPACITY,
        )
        phase_jump = (self._excess[region] / 0.16).astype(np.int16)
        phase_jump += (self._throughput[region] > 0.42).astype(np.int16)
        next_p = (self.p[region] + 1 + phase_jump + self.phase_kick[region]) % self.phase_count
        self.p[region] = np.where(active, next_p, self.p[region])
        self.s[region] = next_s
        self.c[region] = next_c
        boost_decay = np.where(active, 0.86, 0.96)
        self.flow_boost[region] = 1.0 + (self.flow_boost[region] - 1.0) * boost_decay
        self.phase_kick[region] = 0

    def _active_update_regions(self) -> list[tuple[int, int, int, int]]:
        if self.simulated_chunk_count >= int(self.total_chunks * 0.86):
            return [(0, self.height, 0, self.width)]

        seen = np.zeros_like(self.simulated_chunks)
        regions: list[tuple[int, int, int, int]] = []
        for cy in range(self.chunk_rows):
            for cx in range(self.chunk_cols):
                if seen[cy, cx] or not self.simulated_chunks[cy, cx]:
                    continue
                stack = [(cy, cx)]
                seen[cy, cx] = True
                min_cx = max_cx = cx
                min_cy = max_cy = cy
                while stack:
                    py, px = stack.pop()
                    min_cx = min(min_cx, px)
                    max_cx = max(max_cx, px)
                    min_cy = min(min_cy, py)
                    max_cy = max(max_cy, py)
                    for ny, nx in ((py - 1, px), (py + 1, px), (py, px - 1), (py, px + 1)):
                        if not (0 <= nx < self.chunk_cols and 0 <= ny < self.chunk_rows):
                            continue
                        if seen[ny, nx] or not self.simulated_chunks[ny, nx]:
                            continue
                        seen[ny, nx] = True
                        stack.append((ny, nx))

                x0 = max(0, min_cx * self.chunk_size - 1)
                x1 = min(self.width, (max_cx + 1) * self.chunk_size + 1)
                y0 = max(0, min_cy * self.chunk_size - 1)
                y1 = min(self.height, (max_cy + 1) * self.chunk_size + 1)
                regions.append((y0, y1, x0, x1))
        return regions

    def _propagate_waves(self) -> None:
        self._wave_real.fill(0.0)
        self._wave_imag.fill(0.0)
        if not self.waves:
            self.wave_magnitude.fill(0.0)
            return

        next_waves: list[WavePacket] = []
        received_bit = 0
        for wave in self.waves:
            if wave.ttl <= 0 or not in_bounds(wave.x, wave.y, self.width, self.height):
                continue
            angle = 2.0 * pi * (wave.phase % self.phase_count) / self.phase_count
            self._wave_real[wave.y, wave.x] += wave.amplitude * cos(angle)
            self._wave_imag[wave.y, wave.x] += wave.amplitude * sin(angle)
            received_bit = (received_bit << 1) | wave.bit

            neighbors = self._wave_neighbors(wave)
            if not neighbors:
                continue
            conductor = clamp(float(self.c[wave.y, wave.x]) / MAX_CAPACITY, 0.0, 1.0)
            decay = 0.56 + 0.28 * conductor
            branch_scale = sqrt(len(neighbors))
            next_amplitude = wave.amplitude * decay / branch_scale
            if next_amplitude < 0.055:
                continue
            for nx, ny in neighbors:
                phase = int(self.p[ny, nx]) if self.c[ny, nx] > 7.0 else wave.phase
                next_waves.append(
                    WavePacket(
                        x=nx,
                        y=ny,
                        phase=phase,
                        amplitude=next_amplitude,
                        ttl=wave.ttl - 1,
                        direction=wave.direction,
                        bit=wave.bit,
                    )
                )

        self.wave_magnitude[:, :] = np.hypot(self._wave_real, self._wave_imag)
        signed_charge = np.clip(self._wave_real * 0.08, -0.10, 0.10)
        signed_charge[np.abs(signed_charge) < 0.003] = 0.0
        self._apply_balanced_field(signed_charge)
        self.c[:, :] = np.clip(self.c + np.minimum(0.16, self.wave_magnitude * 0.12), 0.0, MAX_CAPACITY)
        self.flow_boost[:, :] = np.minimum(2.5, self.flow_boost + np.minimum(0.24, self.wave_magnitude * 0.18))
        self.phase_kick[:, :] += np.where(self.wave_magnitude > 0.85, np.sign(self._wave_real), 0).astype(np.int16)

        if received_bit:
            self.messages.append(received_bit & 0xFF)
            self.messages = self.messages[-8:]
        if len(next_waves) > self.max_waves:
            next_waves.sort(key=lambda item: abs(item.amplitude), reverse=True)
            next_waves = next_waves[: self.max_waves]
        self.waves = next_waves

    def _local_pulses(self) -> None:
        amount = np.minimum(0.045, np.maximum(0.0, (self.c - 6.85) * 0.014))
        phase = self.p % self.phase_count
        signed = np.zeros_like(self.s)
        signed[(self.c >= 6.9) & ((phase == 0) | (phase == 1))] = amount[
            (self.c >= 6.9) & ((phase == 0) | (phase == 1))
        ]
        signed[(self.c >= 6.9) & ((phase == 4) | (phase == 5))] = -0.72 * amount[
            (self.c >= 6.9) & ((phase == 4) | (phase == 5))
        ]
        signed = np.where(self.active_cell_mask, signed, 0.0)
        self._apply_balanced_field(signed)

    def _growth_and_recovery(self) -> None:
        sync = np.zeros_like(self.p, dtype=np.int16)
        for source, target in self._moore_slices:
            diff = np.abs(self.p[source] - self.p[target]) % self.phase_count
            sync[source] += ((diff == 0) | (diff == 1) | (diff == self.phase_count - 1)).astype(np.int16)

        support = self.active_cell_mask & (self.substrate >= 0.95)
        additions = np.where(
            support & (self.c > 4.9) & (sync >= 4),
            0.010 * (sync.astype(np.float64) - 3.0) + self.control_memory * 0.014,
            0.0,
        )
        additions += np.where(
            support & (self.control_memory >= 0.08) & (sync >= 2),
            0.006 + self.control_memory * 0.018,
            0.0,
        )

        for source, target in self._cardinal_slices:
            source_growth = (
                self.active_cell_mask[source]
                & self.active_cell_mask[target]
                & (self.substrate[target] >= 0.85)
                & (self.s[source] > 0.85)
                & (self.c[source] > 5.8)
                & (self.c[target] < 7.0)
            )
            push = np.minimum(0.032, np.maximum(0.0, (self.s[source] - 0.85) * 0.010))
            additions[target] += np.where(source_growth, push, 0.0)

        active = additions > 0.0
        self.c[:, :] = np.where(active, np.minimum(MAX_CAPACITY, self.c + additions), self.c)
        self.flow_boost[:, :] = np.where(active, np.minimum(1.8, self.flow_boost + additions * 1.5), self.flow_boost)
        attractor = (
            self.active_cell_mask
            & (self.substrate >= 1.15)
            & (self.c >= np.maximum(4.8, self.substrate * 0.90))
            & (sync >= 3)
        )
        homeward = np.minimum(MAX_CAPACITY, self.substrate + self.control_memory * 3.2)
        self.c[:, :] = np.where(attractor, self.c * 0.988 + homeward * 0.012, self.c)
        self.flow_boost[:, :] = np.where(attractor, np.minimum(2.0, self.flow_boost + 0.008), self.flow_boost)
        self.c[self.c <= 0.02] = 0.0

    def _memory_adaptation(self) -> None:
        oldest = (self.history_index + 1) % 4
        charge_trend = self.s - self.history_s[oldest]
        capacity_trend = self.c - self.history_c[oldest]
        active = self.active_cell_mask
        recurring_charge = np.abs(charge_trend) <= (0.09 + np.abs(self.s) * 0.035)
        recurring_capacity = np.abs(capacity_trend) <= 0.14
        recurring_phase = self.p == self.history_p[oldest]
        recurrence_score = (
            recurring_charge.astype(np.int16)
            + recurring_capacity.astype(np.int16)
            + recurring_phase.astype(np.int16)
            + (self._throughput > 0.005).astype(np.int16)
        )
        self.flow_boost[:, :] = np.where(
            active & (recurrence_score >= 3) & (self.c > 4.8),
            np.minimum(2.0, self.flow_boost + 0.014 + self.control_memory * 0.006),
            self.flow_boost,
        )
        erratic = active & (recurrence_score <= 1) & (np.abs(charge_trend) > 0.42) & (self.c > 4.0)
        self.c[:, :] = np.where(erratic, np.maximum(0.0, self.c - 0.014), self.c)

    def _update_control_memory(self) -> None:
        active = self.active_cell_mask
        oldest = (self.history_index + 1) % 4
        recurring_charge = np.abs(self.s - self.history_s[oldest]) <= (0.10 + np.abs(self.s) * 0.04)
        recurring_capacity = np.abs(self.c - self.history_c[oldest]) <= 0.16
        recurring_phase = self.p == self.history_p[oldest]
        recurrence_score = (
            recurring_charge.astype(np.int16)
            + recurring_capacity.astype(np.int16)
            + recurring_phase.astype(np.int16)
            + (self._throughput >= 0.004).astype(np.int16)
        )
        candidate = (
            active
            & (self.substrate >= 0.75)
            & (self.c >= 4.7)
            & (self.flow_boost >= 1.005)
            & (recurrence_score >= 2)
            & ((self._throughput >= 0.004) | (self.c >= 5.55))
        )
        lawful_anchor = (
            active
            & (self.substrate >= 1.10)
            & (self.c >= self.substrate * 0.88)
            & (self.flow_boost >= 1.004)
            & (recurrence_score >= 3)
        )
        reinforced = np.where(candidate, 0.014 + np.maximum(0.0, self.c - 4.7) * 0.005, 0.0)
        reinforced += np.where(lawful_anchor, 0.008 + np.minimum(0.014, self.substrate * 0.0024), 0.0)
        penalty = np.where(active & ((recurrence_score <= 1) | (self.c < 2.7)), 0.005, 0.0)
        updated_memory = np.clip(
            self.control_memory * 0.9985 + reinforced - penalty,
            0.0,
            1.0,
        )
        memory_spread = np.zeros_like(updated_memory)
        for source, target in self._moore_slices:
            memory_spread[target] = np.maximum(memory_spread[target], updated_memory[source] * 0.36)
        spread_target = active & (self.substrate >= 0.65) & (self.c >= 3.8)
        self.control_memory[:, :] = np.where(
            spread_target,
            np.maximum(updated_memory, memory_spread),
            updated_memory,
        )

    def _mitosis(self) -> None:
        for entity in self.entities[:4]:
            if entity.size <= 60 or entity.stability <= 0.80:
                continue
            xs = np.array([x for x, _ in entity.cells], dtype=np.intp)
            ys = np.array([y for _, y in entity.cells], dtype=np.intp)
            if xs.size == 0:
                continue
            split_by_x = np.ptp(xs) >= np.ptp(ys)
            coord = xs if split_by_x else ys
            median = int(np.median(coord))
            seam = np.abs(coord - median) <= 1
            if np.count_nonzero(seam) < 3:
                continue
            sx = xs[seam]
            sy = ys[seam]
            self.c[sy, sx] *= 0.82
            self.flow_boost[sy, sx] = np.minimum(2.0, self.flow_boost[sy, sx] + 0.22)
            self.p[sy, sx] = (self.p[sy, sx] + self.phase_count // 2) % self.phase_count

    def _apply_due_signals(self) -> None:
        remaining: list[Signal] = []
        for signal in self.signals:
            if signal.delay > 0:
                signal.delay -= 1
                remaining.append(signal)
                continue
            self._apply_signal(signal)
        self.signals = remaining

    def _apply_signal(self, signal: Signal) -> None:
        if signal.kind == "accelerate":
            for x, y in disc_cells(signal.x, signal.y, 1, self.width, self.height):
                self.c[y, x] = min(MAX_CAPACITY, self.c[y, x] + 0.75 * signal.strength)
                self.flow_boost[y, x] = min(2.6, self.flow_boost[y, x] + 0.45 * signal.strength)
        elif signal.kind == "decelerate":
            for x, y in disc_cells(signal.x, signal.y, 1, self.width, self.height):
                self.c[y, x] = max(MIN_CAPACITY, self.c[y, x] - 0.55 * signal.strength)
                self.flow_boost[y, x] = max(0.55, self.flow_boost[y, x] - 0.35 * signal.strength)
        elif signal.kind == "emit_wave":
            self.emit_wave(signal.x, signal.y, signal.strength, signal.direction)
        elif signal.kind == "redirect":
            phase_delta = -1 if signal.direction[0] < 0 or signal.direction[1] < 0 else 1
            for x, y in disc_cells(signal.x, signal.y, 1, self.width, self.height):
                self._nudge_cell(x, y, phase_delta=phase_delta, capacity_delta=0.12 * signal.strength)
        elif signal.kind == "balance":
            cells = list(disc_cells(signal.x, signal.y, 2, self.width, self.height))
            if cells:
                ys = np.array([y for _, y in cells], dtype=np.intp)
                xs = np.array([x for x, _ in cells], dtype=np.intp)
                charge_avg = float(np.mean(self.s[ys, xs]))
                capacity_avg = float(np.mean(self.c[ys, xs]))
                self.s[ys, xs] = self.s[ys, xs] * 0.82 + charge_avg * 0.18
                self.c[ys, xs] = np.clip(self.c[ys, xs] * 0.86 + capacity_avg * 0.14, 0.0, 10.0)

    def _nudge_cell(self, x: int, y: int, phase_delta: int = 0, capacity_delta: float = 0.0) -> None:
        if not in_bounds(x, y, self.width, self.height):
            return
        self._wake_cell(x, y, radius=1)
        self.p[y, x] = (self.p[y, x] + phase_delta) % self.phase_count
        self.phase_kick[y, x] += phase_delta
        self.c[y, x] = clamp(self.c[y, x] + capacity_delta, MIN_CAPACITY, MAX_CAPACITY)
        self.flow_boost[y, x] = min(2.2, self.flow_boost[y, x] + abs(phase_delta) * 0.08)

    def _autonomous_entities(self) -> None:
        for entity in self.entities[:5]:
            motivation = MOTIVATIONS[(self.tick // 40 + entity.id) % len(MOTIVATIONS)]
            if motivation == "HARMONY" and entity.score > 0.78:
                continue
            self.apply_motivation(entity, motivation, record_event=False)

    def _update_local_goals(self) -> None:
        goals: list[LocalGoal] = []
        metrics = self.genesis_metrics()
        if not self.worlds:
            activity = float(np.mean(self.chunk_activity)) if self.chunk_activity.size else 0.0
            goals.append(
                LocalGoal(
                    kind="genesis",
                    title="Watch for the first self-organized formation",
                    progress=clamp(float(metrics["viability"]) * 1.8 + activity * 0.6, 0.0, 1.0),
                    target=f"stage {metrics['stage']}, memory {float(metrics['max_memory']):.2f}",
                    status="watching",
                )
            )
            self.goals = goals
            return

        best = max(self.worlds, key=lambda region: region.score)
        goals.append(
            LocalGoal(
                kind="stabilize",
                title=f"Stabilize formation #{best.id}",
                progress=clamp(best.order * 0.62 + (1.0 - best.leakage) * 0.38, 0.0, 1.0),
                target=f"O {best.order:.2f}, leak {best.leakage:.2f}",
                anchor=(int(best.center[0]), int(best.center[1])),
                status="stable" if best.order >= 0.70 and best.leakage <= 0.24 else "active",
            )
        )

        leaky = max(self.worlds, key=lambda region: region.leakage)
        if leaky.leakage >= 0.24:
            goals.append(
                LocalGoal(
                    kind="leak",
                    title=f"Reduce leakage in formation #{leaky.id}",
                    progress=clamp(1.0 - leaky.leakage, 0.0, 1.0),
                    target=f"leak <= 0.24, now {leaky.leakage:.2f}",
                    anchor=(int(leaky.center[0]), int(leaky.center[1])),
                )
            )

        if self.tick < self.genesis_entity_delay:
            goals.append(
                LocalGoal(
                    kind="observe",
                    title="Let genesis mature before entity control",
                    progress=clamp(self.tick / max(1.0, float(self.genesis_entity_delay)), 0.0, 1.0),
                    target=f"entity scan unlocks at tick {self.genesis_entity_delay}",
                    status="waiting",
                )
            )
        elif not self.entities:
            active = float(np.count_nonzero(self.c >= 6.15)) / max(1, self.width * self.height)
            goals.append(
                LocalGoal(
                    kind="entity",
                    title="Coax a coherent entity from a formation",
                    progress=clamp(active * 6.0 + float(metrics["max_memory"]) * 0.65, 0.0, 1.0),
                    target=f"raise memory above 0.35, now {float(metrics['max_memory']):.2f}",
                    anchor=(int(best.center[0]), int(best.center[1])),
                )
            )
        else:
            fragile = min(self.entities, key=lambda entity: entity.score)
            goals.append(
                LocalGoal(
                    kind="recover",
                    title=f"Recover entity #{fragile.id}",
                    progress=clamp(fragile.score, 0.0, 1.0),
                    target=(
                        f"S {fragile.stability:.2f}, K {fragile.coherence:.2f}, "
                        f"P {fragile.plasticity:.2f}"
                    ),
                    anchor=(int(fragile.center[0]), int(fragile.center[1])),
                    status="stable" if fragile.score >= 0.72 else "active",
                )
            )
            oldest = max(self.entities, key=lambda entity: entity.age)
            goals.append(
                LocalGoal(
                    kind="lineage",
                    title=f"Keep {oldest.name or f'entity #{oldest.id}'} alive",
                    progress=clamp(oldest.age / 960.0 + max(0.0, oldest.trend) * 1.6, 0.0, 1.0),
                    target=f"age {oldest.age} ticks, trend {oldest.trend:+.2f}",
                    anchor=(int(oldest.center[0]), int(oldest.center[1])),
                    status="stable" if oldest.age >= 960 and oldest.trend >= -0.03 else "active",
                )
            )
            communicator = max(self.entities, key=lambda entity: len(entity.control_points))
            if len(communicator.control_points) >= 2:
                goals.append(
                    LocalGoal(
                        kind="communicate",
                        title=f"Send a wave through entity #{communicator.id}",
                        progress=clamp(float(len(self.waves)) / 24.0 + float(len(self.messages)) / 8.0, 0.0, 1.0),
                        target=f"{len(communicator.control_points)} control points available",
                        anchor=(int(communicator.center[0]), int(communicator.center[1])),
                    )
                )
            if len(self.entities) >= 2:
                goals.append(
                    LocalGoal(
                        kind="network",
                        title="Build a multi-entity ecosystem",
                        progress=clamp(len(self.entities) / 6.0 + len(self.messages) / 24.0, 0.0, 1.0),
                        target=f"{len(self.entities)} entities, {len(self.messages)} decoded wave messages",
                        anchor=(int(best.center[0]), int(best.center[1])),
                        status="stable" if len(self.entities) >= 5 else "active",
                    )
                )

        self.goals = goals[:5]

    def _control_coordinates(self, entity: Entity) -> list[tuple[int, int]]:
        points = [(point.x, point.y) for point in entity.control_points]
        if points:
            return points
        return [(int(entity.center[0]), int(entity.center[1]))]

    def _stabilize_control_points(self) -> None:
        for entity in self.entities:
            chosen: list[ControlPoint] = []
            for point in entity.control_points:
                memory = float(self.control_memory[point.y, point.x])
                chosen.append(
                    ControlPoint(
                        x=point.x,
                        y=point.y,
                        kind=point.kind,
                        score=point.score + memory * 3.0,
                    )
                )

            for x, y in entity.cells:
                memory = float(self.control_memory[y, x])
                if memory < 0.34 or self.c[y, x] < 6.65:
                    continue
                kind = "stable" if self.c[y, x] < 8.0 else "relay"
                score = 6.0 + memory * 6.0 + float(self.c[y, x]) * 0.45
                chosen.append(ControlPoint(x=x, y=y, kind=kind, score=score))

            chosen.sort(key=lambda point: point.score, reverse=True)
            stable_points: list[ControlPoint] = []
            for point in chosen:
                if any((point.x - other.x) ** 2 + (point.y - other.y) ** 2 < 9 for other in stable_points):
                    continue
                stable_points.append(point)
                if len(stable_points) >= 8:
                    break
            self._ensure_control_anchors(entity, stable_points)
            entity.control_points = stable_points

    def _ensure_control_anchors(self, entity: Entity, points: list[ControlPoint]) -> None:
        minimum = 1
        if entity.size >= 15:
            minimum = 2
        if entity.size >= 40:
            minimum = 3
        if len(points) >= minimum:
            return

        cx, cy = entity.center
        ranked_cells = sorted(
            entity.cells,
            key=lambda cell: (
                float(self.control_memory[cell[1], cell[0]]) * 6.0
                + float(self.c[cell[1], cell[0]]) * 0.65
                - (((cell[0] - cx) ** 2 + (cell[1] - cy) ** 2) ** 0.5) * 0.10
            ),
            reverse=True,
        )
        for x, y in ranked_cells:
            if any((x - other.x) ** 2 + (y - other.y) ** 2 < 9 for other in points):
                continue
            memory = float(self.control_memory[y, x])
            kind = "anchor" if len(points) == 0 else "stable"
            score = 5.0 + memory * 5.0 + float(self.c[y, x]) * 0.5
            points.append(ControlPoint(x=x, y=y, kind=kind, score=score))
            if len(points) >= minimum:
                break

    def _add_wave_packet(
        self,
        x: int,
        y: int,
        phase: int,
        amplitude: float,
        ttl: int,
        direction: tuple[int, int] = (0, 0),
        bit: int = 1,
    ) -> None:
        self.waves.append(
            WavePacket(
                x=x,
                y=y,
                phase=phase,
                amplitude=amplitude,
                ttl=ttl,
                direction=direction,
                bit=bit,
            )
        )
        if len(self.waves) > self.max_waves:
            self.waves = sorted(self.waves, key=lambda item: abs(item.amplitude), reverse=True)[: self.max_waves]

    def _wave_neighbors(self, wave: WavePacket) -> list[tuple[int, int]]:
        neighbors = self._neighbor_map[wave.y][wave.x]
        dx, dy = wave.direction
        if dx or dy:
            directional = [
                (nx, ny)
                for nx, ny in neighbors
                if (nx - wave.x) * dx + (ny - wave.y) * dy >= 0
            ]
            neighbors = directional or neighbors

        conductive = [
            (nx, ny)
            for nx, ny in neighbors
            if self.c[ny, nx] >= 5.8 or self.c[wave.y, wave.x] >= 7.4
        ]
        if conductive:
            return conductive[:4]
        return sorted(neighbors, key=lambda cell: self.c[cell[1], cell[0]], reverse=True)[:2]

    def _apply_balanced_field(self, field: np.ndarray) -> None:
        if not np.any(field):
            return
        self._pulse[:, :] = field
        share = np.divide(field, self._neighbor_count, out=np.zeros_like(field), where=self._neighbor_count > 0)
        for source, target in self._moore_slices:
            self._pulse[target] -= share[source]
        self.s[:, :] += self._pulse

    def _restore_total_charge(self) -> None:
        error = self.total_charge() - self.target_charge
        if abs(error) < 1e-10:
            return
        self.s[:, :] -= error / (self.width * self.height)

    def _push_history(self) -> None:
        self.history_index = (self.history_index + 1) % 4
        self.history_s[self.history_index, :, :] = self.s
        self.history_c[self.history_index, :, :] = self.c
        self.history_p[self.history_index, :, :] = self.p

    def _build_neighbor_count(self) -> np.ndarray:
        counts = np.zeros((self.height, self.width), dtype=np.float64)
        for y in range(self.height):
            for x in range(self.width):
                counts[y, x] = sum(
                    1
                    for dx, dy in MOORE_NEIGHBORS
                    if in_bounds(x + dx, y + dy, self.width, self.height)
                )
        return counts

    def _build_neighbor_map(self) -> list[list[list[tuple[int, int]]]]:
        rows: list[list[list[tuple[int, int]]]] = []
        for y in range(self.height):
            row: list[list[tuple[int, int]]] = []
            for x in range(self.width):
                row.append(
                    [
                        (x + dx, y + dy)
                        for dx, dy in MOORE_NEIGHBORS
                        if in_bounds(x + dx, y + dy, self.width, self.height)
                    ]
                )
            rows.append(row)
        return rows

    def _slices_for_offset(self, dx: int, dy: int) -> tuple[tuple[slice, slice], tuple[slice, slice]]:
        if dx >= 0:
            source_x = slice(0, self.width - dx)
            target_x = slice(dx, self.width)
        else:
            source_x = slice(-dx, self.width)
            target_x = slice(0, self.width + dx)
        if dy >= 0:
            source_y = slice(0, self.height - dy)
            target_y = slice(dy, self.height)
        else:
            source_y = slice(-dy, self.height)
            target_y = slice(0, self.height + dy)
        return (source_y, source_x), (target_y, target_x)
