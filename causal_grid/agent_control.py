"""JSON-friendly control surface for human tools and AI agents."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .multiplayer import CommandResult, MultiplayerSession, PlayerCommand


@dataclass(frozen=True)
class AgentAction:
    kind: str
    control_id: str | None = None
    global_x: int | None = None
    global_y: int | None = None
    strength: float = 1.0
    radius: int = 0
    phase_delta: int = 0
    direction: tuple[int, int] = (0, 0)
    motivation: str = "HARMONY"


class AgentControlPlane:
    """A narrow, serializable API for players, bots, and LLM agents."""

    def __init__(self, session: MultiplayerSession) -> None:
        self.session = session

    def observe(self, player_id: str, max_controls: int = 80) -> dict[str, Any]:
        """Return an observation that can be sent to an AI model."""

        return self.session.control_snapshot_for_player(player_id, max_controls=max_controls)

    def act(self, player_id: str, action: Mapping[str, Any] | AgentAction) -> dict[str, Any]:
        """Validate and apply one action, returning a JSON-ready result."""

        parsed = action if isinstance(action, AgentAction) else self.parse_action(action)
        result = self.session.apply_command(
            player_id,
            PlayerCommand(
                kind=parsed.kind,
                control_id=parsed.control_id,
                global_x=parsed.global_x,
                global_y=parsed.global_y,
                strength=parsed.strength,
                radius=parsed.radius,
                phase_delta=parsed.phase_delta,
                direction=parsed.direction,
                motivation=parsed.motivation,
            ),
        )
        return self._result_dict(result)

    def parse_action(self, payload: Mapping[str, Any]) -> AgentAction:
        kind = str(payload.get("kind", "")).strip().lower()
        if not kind:
            raise ValueError("action payload requires a non-empty kind")
        direction_value = payload.get("direction", (0, 0))
        direction = self._parse_direction(direction_value)
        return AgentAction(
            kind=kind,
            control_id=self._optional_str(payload.get("control_id")),
            global_x=self._optional_int(payload.get("global_x")),
            global_y=self._optional_int(payload.get("global_y")),
            strength=float(payload.get("strength", 1.0)),
            radius=max(0, int(payload.get("radius", 0))),
            phase_delta=int(payload.get("phase_delta", 0)),
            direction=direction,
            motivation=str(payload.get("motivation", "HARMONY")).upper(),
        )

    def action_schema(self) -> dict[str, Any]:
        """Return a compact schema suitable for prompting or validation."""

        return {
            "type": "object",
            "required": ["kind"],
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": [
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
                    ],
                },
                "control_id": {
                    "type": "string",
                    "description": "Use an id from observation.controls, such as cp:3:0 or entity:3.",
                },
                "global_x": {"type": "integer"},
                "global_y": {"type": "integer"},
                "strength": {"type": "number", "minimum": 0.0, "maximum": 1.5},
                "radius": {"type": "integer", "minimum": 0, "maximum": 6},
                "phase_delta": {"type": "integer", "minimum": -7, "maximum": 7},
                "direction": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "motivation": {
                    "type": "string",
                    "enum": ["GROWTH", "COMMUNICATION", "EXPLORATION", "EVASION", "HARMONY"],
                },
                "rationale": {
                    "type": "string",
                    "description": "Short reason for the decision, shown in the in-app AI monitor.",
                },
                "expected_effect": {
                    "type": "string",
                    "description": "Short description of what the agent expects this action to change.",
                },
            },
        }

    def prompt_contract(self) -> str:
        return (
            "You control one Causal Grid player. Return exactly one JSON object "
            "matching the action schema. Prefer control_id values from observation.controls. "
            "Use probe before risky actions. Use one action at a time. Include short "
            "rationale and expected_effect fields so the player can inspect your decision. "
            "Keep those explanations concise."
        )

    @staticmethod
    def _result_dict(result: CommandResult) -> dict[str, Any]:
        return {
            "ok": result.ok,
            "message": result.message,
            "data": result.data,
        }

    @staticmethod
    def _optional_str(value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @staticmethod
    def _optional_int(value: Any) -> int | None:
        if value is None or value == "":
            return None
        return int(value)

    @staticmethod
    def _parse_direction(value: Any) -> tuple[int, int]:
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            return int(value[0]), int(value[1])
        return 0, 0


def action_to_dict(action: AgentAction) -> dict[str, Any]:
    return asdict(action)
