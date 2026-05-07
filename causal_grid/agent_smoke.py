"""Smoke check for programmatic agent controls and Gemini adapter seams."""

from __future__ import annotations

from .agent_control import AgentControlPlane
from .ai.gemini_adapter import GeminiAgentAdapter
from .multiplayer import MultiplayerSession


def run() -> None:
    session = MultiplayerSession(seed=0)
    session.add_player("ai-1", "Gemini Candidate", 32, 32)
    plane = AgentControlPlane(session)

    observation = plane.observe("ai-1")
    controls = observation["controls"]
    if not controls:
        raise SystemExit("agent observation did not expose any controls")
    player_control = controls[0]["id"]
    result = plane.act("ai-1", {"kind": "probe", "control_id": player_control})
    if not result["ok"]:
        raise SystemExit("agent probe action failed")
    pulse = plane.act("ai-1", {"kind": "pulse", "control_id": player_control, "strength": 0.4, "radius": 1})
    if not pulse["ok"]:
        raise SystemExit("agent pulse action failed")
    session.step(256)
    evolved = plane.observe("ai-1")
    typed_controls = {control["type"] for control in evolved["controls"]}
    if "control_point" not in typed_controls:
        raise SystemExit("agent observation did not expose entity control points after genesis")

    adapter = GeminiAgentAdapter(plane, "ai-1")
    request = adapter.build_request()
    if "action_schema" not in request or "observation" not in request:
        raise SystemExit("Gemini request is missing required control fields")
    parsed_result = adapter.apply_action('{"kind":"probe","control_id":"player:ai-1"}')
    if not parsed_result["ok"]:
        raise SystemExit("Gemini adapter did not apply parsed JSON action")

    print(
        "agent controls ok: "
        f"controls={len(evolved['controls'])} "
        f"types={','.join(sorted(typed_controls))} "
        f"schema_actions={len(request['action_schema']['properties']['kind']['enum'])} "
        f"events={len(session._ensure_window(session.players['ai-1'].window_origin).world.event_log)}"
    )


if __name__ == "__main__":
    run()
