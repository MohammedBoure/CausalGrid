# Causal Grid Technical Details

This document is the implementation companion to the main [README](../README.md).
For the full mathematical model, see
[README_MATHEMATICAL_FRAMEWORK.md](README_MATHEMATICAL_FRAMEWORK.md). For player
instructions, see [PLAYER_GUIDE.md](../PLAYER_GUIDE.md).

## Runtime

The project starts from [main.py](../main.py). It imports
[causal_grid/qt_app.py](../causal_grid/qt_app.py) for the full PySide6 interface
and falls back to [causal_grid/app.py](../causal_grid/app.py) if Qt is not
available.

Required packages are listed in [requirements.txt](../requirements.txt):

```text
pygame>=2.6
numpy>=1.26
PySide6>=6.6
```

## Core Modules

- [world.py](../causal_grid/world.py): owns the simulation arrays, local update rules, event generation, goals, chunk streaming, and stage transitions.
- [worlds.py](../causal_grid/worlds.py): detects and scores formations from local capacity, order, leak, activity, and boundary structure.
- [entities.py](../causal_grid/entities.py): detects persistent entities and their control points after formations become stable enough.
- [math_utils.py](../causal_grid/math_utils.py): small geometry and numerical helpers.
- [palette.py](../causal_grid/palette.py): maps simulation fields into display colors.
- [constants.py](../causal_grid/constants.py): shared configuration defaults.

## Interface Modules

- [qt_app.py](../causal_grid/qt_app.py): primary desktop interface, rendering modes, tabs, controls, selection, zoom, pan, AI monitor, session panel, and Gemini worker thread.
- [app.py](../causal_grid/app.py): Pygame fallback interface.

The Qt interface exposes these major views: `Overview`, `Formations`,
`Entities`, `Controls`, `Goals`, `Events`, `Probe`, `Metrics`, `Session`, and
`AI Monitor`.

## AI And Agent Control

- [multiplayer.py](../causal_grid/multiplayer.py): maintains players, active simulation windows, commands, snapshots, and global-to-local coordinates.
- [agent_control.py](../causal_grid/agent_control.py): exposes serializable observations, action schema, action parsing, and action application.
- [ai/gemini_adapter.py](../causal_grid/ai/gemini_adapter.py): builds Gemini-ready requests and parses a JSON action from model output.
- [gemini_smoke.py](../causal_grid/gemini_smoke.py): checks Gemini connectivity using the first Gemini entry in `ai_players.local.json`.

Local AI does not require network access. Gemini AI needs an API key and can
fall back to local behavior when quota, server load, or timeout errors occur.
AI monitor traces can be written under `analysis_outputs`.

## Checks

Use these commands from the repository root:

```bash
python -m causal_grid.smoke
python -m causal_grid.agent_smoke
python -m causal_grid.multiplayer_smoke
python -m causal_grid.benchmark
```

The smoke checks cover core world evolution, agent action parsing/application,
and multiplayer session behavior. The benchmark gives a quick throughput signal
for the simulation loop.

## Generated And Local Files

- `analysis_outputs/`: generated monitor logs, screenshots, and analysis artifacts.
- `ai_players.local.json`: local AI configuration, including provider, model, goal, and optional API key fields.
- `__pycache__/`: Python bytecode cache.

Keep local secrets out of committed docs and screenshots. The UI should display
Gemini API key fields as configuration inputs, not as permanent project data.
