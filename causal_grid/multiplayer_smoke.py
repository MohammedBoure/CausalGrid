"""Smoke check for the multiplayer/session orchestration layer."""

from __future__ import annotations

from .multiplayer import MultiplayerSession, PlayerCommand


def run() -> None:
    session = MultiplayerSession(seed=0)
    first = session.add_player("human-1", "Human", 32, 32)
    second = session.add_player("ai-1", "AI One", 4096, -2048)
    if session.active_window_count != 2:
        raise SystemExit("players in distant regions did not create separate active windows")
    if first.window_origin == second.window_origin:
        raise SystemExit("distant players were assigned to the same active window")

    session.step(96)
    pulse = session.apply_command("human-1", PlayerCommand(kind="pulse", strength=0.5, radius=1))
    wave = session.apply_command("ai-1", PlayerCommand(kind="wave", strength=0.8))
    if not pulse.ok or not wave.ok:
        raise SystemExit("basic player commands failed")
    controls = session.control_snapshot_for_player("ai-1")["controls"]
    if not controls:
        raise SystemExit("player control snapshot did not expose control ids")
    selected = session.apply_command("ai-1", PlayerCommand(kind="select", control_id=controls[0]["id"]))
    if not selected.ok:
        raise SystemExit("selecting a control id failed")

    moved = session.apply_command("human-1", PlayerCommand(kind="move", global_x=8192, global_y=0))
    if not moved.ok:
        raise SystemExit("player move command failed")
    if session.active_window_count != 2:
        raise SystemExit("moving a player did not update active window ownership")

    session.step(32, max_active_windows=1)
    session.save_all()
    snapshot = session.session_snapshot()
    if snapshot["cached_chunks"] <= 0:
        raise SystemExit("session did not persist active chunks to the shared cache")
    if len(snapshot["players"]) != 2:
        raise SystemExit("session snapshot lost a player")

    print(
        "multiplayer ok: "
        f"players={len(snapshot['players'])} "
        f"active_windows={snapshot['active_windows']} "
        f"loaded_windows={snapshot['loaded_windows']} "
        f"cached_chunks={snapshot['cached_chunks']} "
        f"window_size={snapshot['window_size']} "
        f"memory={snapshot['estimated_live_memory_bytes']:,}"
    )


if __name__ == "__main__":
    run()
