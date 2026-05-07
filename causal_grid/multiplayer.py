"""Server-ready multiplayer session layer for Causal Grid.

This module does not open sockets. It prepares the simulation core for many
players, tools, or AI agents by giving each participant a stable global
position, routing them into active simulation windows, and exposing a small
command/snapshot API that a future WebSocket, HTTP, or AI layer can wrap.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import ceil
from typing import Any

import numpy as np

from .constants import CHUNK_SIZE, GRID_HEIGHT, GRID_WIDTH, MOTIVATIONS
from .world import World

ChunkCache = dict[tuple[int, int], dict[str, np.ndarray | float | int | bool]]


@dataclass
class PlayerRef:
    player_id: str
    name: str
    global_x: int
    global_y: int
    window_origin: tuple[int, int]
    selected_entity_id: int | None = None
    selected_control_id: str | None = None


@dataclass
class ActiveWindow:
    origin_chunk: tuple[int, int]
    world: World
    players: set[str] = field(default_factory=set)
    steps_run: int = 0


@dataclass(frozen=True)
class PlayerCommand:
    kind: str
    control_id: str | None = None
    global_x: int | None = None
    global_y: int | None = None
    strength: float = 1.0
    radius: int = 0
    phase_delta: int = 0
    direction: tuple[int, int] = (0, 0)
    motivation: str = "HARMONY"


@dataclass(frozen=True)
class CommandResult:
    ok: bool
    message: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PlayerSnapshot:
    player_id: str
    name: str
    global_x: int
    global_y: int
    local_x: int
    local_y: int
    window_origin: tuple[int, int]
    tick: int
    stage: str
    viability: float
    formations: int
    entities: int
    recent_events: tuple[str, ...]


class MultiplayerSession:
    """Coordinate many players across tiled active simulation windows."""

    def __init__(
        self,
        seed: int = 0,
        width: int = GRID_WIDTH,
        height: int = GRID_HEIGHT,
        chunk_size: int = CHUNK_SIZE,
        max_cached_chunks: int = 8192,
    ) -> None:
        self.seed = seed
        self.chunk_size = max(4, int(chunk_size))
        self.width = self._round_up(max(32, int(width)), self.chunk_size)
        self.height = self._round_up(max(24, int(height)), self.chunk_size)
        self.window_chunk_cols = self.width // self.chunk_size
        self.window_chunk_rows = self.height // self.chunk_size
        self.max_cached_chunks = max_cached_chunks
        self.chunk_cache: ChunkCache = {}
        self.windows: dict[tuple[int, int], ActiveWindow] = {}
        self.players: dict[str, PlayerRef] = {}

    @staticmethod
    def _round_up(value: int, unit: int) -> int:
        return int(ceil(value / unit) * unit)

    def add_player(
        self,
        player_id: str,
        name: str | None = None,
        global_x: int = 0,
        global_y: int = 0,
    ) -> PlayerSnapshot:
        if player_id in self.players:
            self.move_player(player_id, global_x, global_y)
            player = self.players[player_id]
            if name is not None:
                player.name = name
            return self.snapshot_for_player(player_id)

        window_origin = self.window_origin_for_cell(global_x, global_y)
        player = PlayerRef(
            player_id=player_id,
            name=name or player_id,
            global_x=global_x,
            global_y=global_y,
            window_origin=window_origin,
        )
        self.players[player_id] = player
        self._ensure_window(window_origin).players.add(player_id)
        return self.snapshot_for_player(player_id)

    def remove_player(self, player_id: str) -> None:
        player = self.players.pop(player_id, None)
        if player is None:
            return
        runtime = self.windows.get(player.window_origin)
        if runtime is not None:
            runtime.players.discard(player_id)
            runtime.world.save_active_window()

    def move_player(self, player_id: str, global_x: int, global_y: int) -> PlayerSnapshot:
        player = self._player(player_id)
        old_origin = player.window_origin
        new_origin = self.window_origin_for_cell(global_x, global_y)
        player.global_x = global_x
        player.global_y = global_y
        player.window_origin = new_origin

        if old_origin != new_origin:
            old_window = self.windows.get(old_origin)
            if old_window is not None:
                old_window.players.discard(player_id)
                old_window.world.save_active_window()
            self._ensure_window(new_origin).players.add(player_id)
        return self.snapshot_for_player(player_id)

    def step(
        self,
        steps: int = 1,
        autonomy: bool = True,
        max_active_windows: int | None = None,
    ) -> None:
        active = [window for window in self.windows.values() if window.players]
        active.sort(key=lambda window: (-len(window.players), window.origin_chunk))
        if max_active_windows is not None:
            active = active[: max(0, max_active_windows)]
        for window in active:
            window.world.step(max(0, steps), autonomy=autonomy)
            window.steps_run += max(0, steps)

    def control_snapshot_for_player(self, player_id: str, max_controls: int = 80) -> dict[str, Any]:
        player = self._player(player_id)
        window = self._ensure_window(player.window_origin)
        metrics = window.world.genesis_metrics()
        return {
            "player": asdict(self.snapshot_for_player(player_id)),
            "selected_control_id": player.selected_control_id,
            "metrics": dict(metrics),
            "controls": self._controls_for_player(player, window, max_controls),
            "goals": [asdict(goal) for goal in window.world.goals[:8]],
            "events": [asdict(event) for event in window.world.event_log[-12:]],
            "allowed_actions": (
                "select",
                "move",
                "probe",
                "pulse",
                "wave",
                "accelerate",
                "decelerate",
                "phase",
                "balance",
                "motivation",
                "push",
            ),
        }

    def apply_command(self, player_id: str, command: PlayerCommand) -> CommandResult:
        if command.kind == "move":
            if command.global_x is None or command.global_y is None:
                return CommandResult(False, "move requires global_x and global_y")
            snapshot = self.move_player(player_id, command.global_x, command.global_y)
            return CommandResult(True, "player moved", {"snapshot": asdict(snapshot)})

        player = self._player(player_id)
        if command.kind == "select":
            if command.control_id is None:
                return CommandResult(False, "select requires control_id")
            resolved = self.resolve_control(player_id, command.control_id)
            if resolved is None:
                return CommandResult(False, f"unknown control_id {command.control_id}")
            player.selected_control_id = command.control_id
            return CommandResult(True, "control selected", {"control": resolved})

        window = self._ensure_window(player.window_origin)
        if command.control_id is not None and (command.global_x is None or command.global_y is None):
            resolved = self.resolve_control(player_id, command.control_id)
            if resolved is None:
                return CommandResult(False, f"unknown control_id {command.control_id}")
            x = int(resolved["local_x"])
            y = int(resolved["local_y"])
        else:
            x, y = self._command_local_cell(player, command)
        if not (0 <= x < window.world.width and 0 <= y < window.world.height):
            return CommandResult(False, "target is outside the player's active window")

        kind = command.kind.lower()
        if kind == "pulse":
            window.world.add_balanced_charge(x, y, command.strength, radius=command.radius)
            return CommandResult(True, "balanced pulse applied", {"local": (x, y)})
        if kind == "wave":
            window.world.emit_wave(x, y, command.strength, direction=command.direction)
            return CommandResult(True, "wave emitted", {"local": (x, y)})
        if kind == "accelerate":
            window.world.accelerate_control_point(x, y, command.strength, delay=2)
            return CommandResult(True, "accelerate queued", {"local": (x, y)})
        if kind == "decelerate":
            window.world.decelerate_control_point(x, y, command.strength, delay=2)
            return CommandResult(True, "decelerate queued", {"local": (x, y)})
        if kind == "phase":
            delta = command.phase_delta if command.phase_delta else 1
            window.world.rotate_control_point(x, y, delta)
            return CommandResult(True, "phase rotated", {"local": (x, y), "delta": delta})
        if kind == "balance":
            entity = window.world.entity_at(x, y) or self._nearest_entity(window.world, x, y)
            window.world.balance_entity(entity)
            return CommandResult(entity is not None, "entity balanced" if entity else "no entity nearby")
        if kind == "push":
            entity = window.world.entity_at(x, y) or self._nearest_entity(window.world, x, y)
            dx, dy = command.direction
            dx = int(np.sign(dx))
            dy = int(np.sign(dy))
            if dx == 0 and dy == 0:
                return CommandResult(False, "push requires a non-zero direction")
            window.world.apply_direct_push(entity, dx, dy)
            return CommandResult(
                entity is not None,
                "entity pushed" if entity else "no entity nearby",
                {"local": (x, y), "direction": (dx, dy), "entity_id": entity.id if entity else None},
            )
        if kind == "motivation":
            entity = window.world.entity_at(x, y) or self._nearest_entity(window.world, x, y)
            motivation = command.motivation.upper()
            if motivation not in MOTIVATIONS:
                return CommandResult(False, f"unknown motivation {command.motivation}")
            window.world.apply_motivation(entity, motivation)
            return CommandResult(entity is not None, f"{motivation} applied" if entity else "no entity nearby")
        if kind == "probe":
            diagnostics = window.world.cell_diagnostics(x, y)
            return CommandResult(True, "probe diagnostics", {"diagnostics": diagnostics})

        return CommandResult(False, f"unknown command kind {command.kind}")

    def resolve_control(self, player_id: str, control_id: str) -> dict[str, Any] | None:
        player = self._player(player_id)
        window = self._ensure_window(player.window_origin)
        local_x, local_y = self.local_cell(player)
        if control_id == f"player:{player_id}":
            return self._control_dict(
                control_id,
                "player",
                "Player position",
                player.global_x,
                player.global_y,
                local_x,
                local_y,
                ("move", "probe", "pulse", "wave"),
            )

        parts = control_id.split(":")
        if len(parts) < 2:
            return None
        kind = parts[0]
        try:
            if kind == "cp" and len(parts) == 3:
                entity_id = int(parts[1])
                point_index = int(parts[2])
                entity = self._entity_by_id(window.world, entity_id)
                if entity is None or not (0 <= point_index < len(entity.control_points[:8])):
                    return None
                point = entity.control_points[point_index]
                gx, gy = self._global_from_local(player.window_origin, point.x, point.y)
                data = self._control_dict(
                    control_id,
                    "control_point",
                    f"{entity.name} {point.kind} #{point_index + 1}",
                    gx,
                    gy,
                    point.x,
                    point.y,
                    ("select", "probe", "wave", "accelerate", "decelerate", "phase"),
                    {
                        "entity_id": entity.id,
                        "entity_name": entity.name,
                        "entity_state": entity.state,
                        "point_kind": point.kind,
                        "score": point.score,
                    },
                )
                return data
            if kind == "entity" and len(parts) == 2:
                entity = self._entity_by_id(window.world, int(parts[1]))
                if entity is None:
                    return None
                x = int(round(entity.center[0]))
                y = int(round(entity.center[1]))
                gx, gy = self._global_from_local(player.window_origin, x, y)
                return self._control_dict(
                    control_id,
                    "entity",
                    entity.name or f"Entity {entity.id}",
                    gx,
                    gy,
                    x,
                    y,
                    ("select", "probe", "balance", "motivation", "push"),
                    {
                        "entity_id": entity.id,
                        "kind": entity.kind,
                        "state": entity.state,
                        "score": entity.score,
                        "stability": entity.stability,
                        "coherence": entity.coherence,
                        "plasticity": entity.plasticity,
                        "memory": entity.memory,
                    },
                )
            if kind == "formation" and len(parts) == 2:
                formation_id = int(parts[1])
                region = next((candidate for candidate in window.world.worlds if candidate.id == formation_id), None)
                if region is None:
                    return None
                x = int(round(region.center[0]))
                y = int(round(region.center[1]))
                gx, gy = self._global_from_local(player.window_origin, x, y)
                return self._control_dict(
                    control_id,
                    "formation",
                    f"{region.kind} #{region.id}",
                    gx,
                    gy,
                    x,
                    y,
                    ("select", "probe", "pulse", "wave"),
                    {
                        "formation_id": region.id,
                        "order": region.order,
                        "leakage": region.leakage,
                        "activity": region.activity,
                    },
                )
            if kind == "goal" and len(parts) >= 2:
                index = int(parts[1])
                if not (0 <= index < len(window.world.goals)):
                    return None
                goal = window.world.goals[index]
                if goal.anchor is None:
                    return None
                x, y = goal.anchor
                gx, gy = self._global_from_local(player.window_origin, x, y)
                return self._control_dict(
                    control_id,
                    "goal",
                    goal.title,
                    gx,
                    gy,
                    x,
                    y,
                    ("select", "probe", "pulse"),
                    {"goal_kind": goal.kind, "progress": goal.progress, "status": goal.status},
                )
            if kind == "cell" and len(parts) == 3:
                gx = int(parts[1])
                gy = int(parts[2])
                lx, ly = self._global_to_local(player.window_origin, gx, gy)
                if not (0 <= lx < window.world.width and 0 <= ly < window.world.height):
                    return None
                return self._control_dict(
                    control_id,
                    "cell",
                    f"Cell ({gx},{gy})",
                    gx,
                    gy,
                    lx,
                    ly,
                    ("probe", "pulse", "wave"),
                )
        except ValueError:
            return None
        return None

    def snapshot_for_player(self, player_id: str) -> PlayerSnapshot:
        player = self._player(player_id)
        window = self._ensure_window(player.window_origin)
        local_x, local_y = self.local_cell(player)
        metrics = window.world.genesis_metrics()
        recent_events = tuple(f"{event.tick}:{event.kind}:{event.title}" for event in window.world.event_log[-6:])
        return PlayerSnapshot(
            player_id=player.player_id,
            name=player.name,
            global_x=player.global_x,
            global_y=player.global_y,
            local_x=local_x,
            local_y=local_y,
            window_origin=player.window_origin,
            tick=window.world.tick,
            stage=str(metrics["stage"]),
            viability=float(metrics["viability"]),
            formations=len(window.world.worlds),
            entities=len(window.world.entities),
            recent_events=recent_events,
        )

    def session_snapshot(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "window_size": (self.width, self.height),
            "window_chunks": (self.window_chunk_cols, self.window_chunk_rows),
            "players": {player_id: asdict(self.snapshot_for_player(player_id)) for player_id in self.players},
            "active_windows": self.active_window_count,
            "loaded_windows": len(self.windows),
            "cached_chunks": len(self.chunk_cache),
            "estimated_live_memory_bytes": self.estimated_live_memory_bytes(),
        }

    def save_all(self) -> None:
        for window in self.windows.values():
            window.world.save_active_window()

    def estimated_live_memory_bytes(self) -> int:
        return int(sum(window.world.estimated_memory_bytes() for window in self.windows.values()))

    @property
    def active_window_count(self) -> int:
        return sum(1 for window in self.windows.values() if window.players)

    def window_origin_for_cell(self, global_x: int, global_y: int) -> tuple[int, int]:
        chunk_x = global_x // self.chunk_size
        chunk_y = global_y // self.chunk_size
        origin_x = (chunk_x // self.window_chunk_cols) * self.window_chunk_cols
        origin_y = (chunk_y // self.window_chunk_rows) * self.window_chunk_rows
        return origin_x, origin_y

    def local_cell(self, player: PlayerRef) -> tuple[int, int]:
        origin_x, origin_y = player.window_origin
        return (
            player.global_x - origin_x * self.chunk_size,
            player.global_y - origin_y * self.chunk_size,
        )

    def _command_local_cell(self, player: PlayerRef, command: PlayerCommand) -> tuple[int, int]:
        if command.global_x is None or command.global_y is None:
            return self.local_cell(player)
        origin_x, origin_y = player.window_origin
        return (
            command.global_x - origin_x * self.chunk_size,
            command.global_y - origin_y * self.chunk_size,
        )

    def _controls_for_player(
        self,
        player: PlayerRef,
        window: ActiveWindow,
        max_controls: int,
    ) -> list[dict[str, Any]]:
        controls: list[dict[str, Any]] = []
        local_x, local_y = self.local_cell(player)
        controls.append(
            self._control_dict(
                f"player:{player.player_id}",
                "player",
                "Player position",
                player.global_x,
                player.global_y,
                local_x,
                local_y,
                ("move", "probe", "pulse", "wave"),
            )
        )
        for entity in window.world.entities[:24]:
            x = int(round(entity.center[0]))
            y = int(round(entity.center[1]))
            gx, gy = self._global_from_local(player.window_origin, x, y)
            controls.append(
                self._control_dict(
                    f"entity:{entity.id}",
                    "entity",
                    entity.name or f"Entity {entity.id}",
                    gx,
                    gy,
                    x,
                    y,
                    ("select", "probe", "balance", "motivation", "push"),
                    {
                        "entity_id": entity.id,
                        "kind": entity.kind,
                        "state": entity.state,
                        "score": entity.score,
                        "stability": entity.stability,
                        "coherence": entity.coherence,
                        "plasticity": entity.plasticity,
                        "memory": entity.memory,
                    },
                )
            )
            for index, point in enumerate(entity.control_points[:8]):
                gx, gy = self._global_from_local(player.window_origin, point.x, point.y)
                diagnostics = window.world.cell_diagnostics(point.x, point.y)
                controls.append(
                    self._control_dict(
                        f"cp:{entity.id}:{index}",
                        "control_point",
                        f"{entity.name} {point.kind} #{index + 1}",
                        gx,
                        gy,
                        point.x,
                        point.y,
                        ("select", "probe", "wave", "accelerate", "decelerate", "phase"),
                        {
                            "entity_id": entity.id,
                            "entity_name": entity.name,
                            "entity_state": entity.state,
                            "point_kind": point.kind,
                            "score": point.score,
                            "risk": diagnostics.get("risk", 0.0),
                            "cause": diagnostics.get("cause", "unknown"),
                            "memory": diagnostics.get("memory", 0.0),
                        },
                    )
                )
        for region in window.world.worlds[:16]:
            x = int(round(region.center[0]))
            y = int(round(region.center[1]))
            gx, gy = self._global_from_local(player.window_origin, x, y)
            controls.append(
                self._control_dict(
                    f"formation:{region.id}",
                    "formation",
                    f"{region.kind} #{region.id}",
                    gx,
                    gy,
                    x,
                    y,
                    ("select", "probe", "pulse", "wave"),
                    {
                        "formation_id": region.id,
                        "order": region.order,
                        "leakage": region.leakage,
                        "activity": region.activity,
                        "size": region.size,
                    },
                )
            )
        for index, goal in enumerate(window.world.goals[:8]):
            if goal.anchor is None:
                continue
            x, y = goal.anchor
            gx, gy = self._global_from_local(player.window_origin, x, y)
            controls.append(
                self._control_dict(
                    f"goal:{index}:{goal.kind}",
                    "goal",
                    goal.title,
                    gx,
                    gy,
                    x,
                    y,
                    ("select", "probe", "pulse"),
                    {"goal_kind": goal.kind, "progress": goal.progress, "status": goal.status},
                )
            )
        controls.sort(key=lambda item: ((item["local_x"] - local_x) ** 2 + (item["local_y"] - local_y) ** 2, item["id"]))
        return controls[: max(1, max_controls)]

    def _control_dict(
        self,
        control_id: str,
        control_type: str,
        label: str,
        global_x: int,
        global_y: int,
        local_x: int,
        local_y: int,
        actions: tuple[str, ...],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": control_id,
            "type": control_type,
            "label": label,
            "global_x": int(global_x),
            "global_y": int(global_y),
            "local_x": int(local_x),
            "local_y": int(local_y),
            "actions": list(actions),
        }
        if extra:
            data.update(extra)
        return data

    def _global_from_local(self, origin_chunk: tuple[int, int], x: int, y: int) -> tuple[int, int]:
        return (
            origin_chunk[0] * self.chunk_size + int(x),
            origin_chunk[1] * self.chunk_size + int(y),
        )

    def _global_to_local(self, origin_chunk: tuple[int, int], global_x: int, global_y: int) -> tuple[int, int]:
        return (
            int(global_x) - origin_chunk[0] * self.chunk_size,
            int(global_y) - origin_chunk[1] * self.chunk_size,
        )

    def _ensure_window(self, origin_chunk: tuple[int, int]) -> ActiveWindow:
        existing = self.windows.get(origin_chunk)
        if existing is not None:
            return existing
        world = World(width=self.width, height=self.height, seed=self.seed)
        world.chunk_cache = self.chunk_cache
        world.max_cached_chunks = self.max_cached_chunks
        world.reseed(self.seed, origin_chunk=origin_chunk, clear_cache=False)
        runtime = ActiveWindow(origin_chunk=origin_chunk, world=world)
        self.windows[origin_chunk] = runtime
        return runtime

    def _player(self, player_id: str) -> PlayerRef:
        try:
            return self.players[player_id]
        except KeyError as exc:
            raise KeyError(f"unknown player {player_id}") from exc

    @staticmethod
    def _nearest_entity(world: World, x: int, y: int):
        if not world.entities:
            return None
        return min(
            world.entities,
            key=lambda entity: (entity.center[0] - x) ** 2 + (entity.center[1] - y) ** 2,
        )

    @staticmethod
    def _entity_by_id(world: World, entity_id: int):
        return next((entity for entity in world.entities if entity.id == entity_id), None)
