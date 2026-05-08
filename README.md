# Causal Grid

Causal Grid is an experimental simulation game about chaotic genesis: a world
begins as high disorder, then local rules produce spaces, formations, flows,
entities, control points, player interventions, and AI-controlled actors.

The main interface is a PySide6 command surface with multiple diagnostic views.
The project also keeps the mathematical model and implementation details in
separate README files so the front page can stay readable.

## Documentation

- [Player Guide](PLAYER_GUIDE.md): practical guide for playing, reading the UI, and using interventions.
- [Mathematical Framework](docs/README_MATHEMATICAL_FRAMEWORK.md): full design contract for the chaotic genesis model.
- [Technical Details](docs/README_TECHNICAL_DETAILS.md): module map, runtime architecture, AI control plane, and smoke checks.
- [Main entry point](main.py): starts the Qt interface when available and falls back to the Pygame interface.

## Quick Start

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
python main.py
```

Run headless checks:

```bash
python -m causal_grid.smoke
python -m causal_grid.agent_smoke
python -m causal_grid.multiplayer_smoke
```

Run a small benchmark:

```bash
python -m causal_grid.benchmark
```

Local AI works without an API key. Gemini actors can be configured from the UI
or `ai_players.local.json`; remote Gemini calls require a valid key and may fall
back to local behavior when quota, load, or timeout errors occur.

## Screenshot Walkthrough

All screenshots are stored in [images](images). The filenames are intentionally
descriptive so they can be understood even outside this README.

### 01. World Canvas Only

![World canvas only with emergent formations, entities, numbered control points, and local bot push](images/01-world-canvas-only-emergent-formations-entities-numbered-control-points-local-bot-push.png)

This capture shows the simulation area without the right command panel. The
world contains emergent formations, entity outlines, numbered control points,
and a visible `local-bot-1` actor applying a `push` intervention.

### 02. Overview Tab, Capacity View

![Overview tab in capacity view with conscious world-space state, minimap, Pulse-Wake-33, and balance intervention](images/02-overview-tab-capacity-view-conscious-world-space-minimap-pulse-wake-33-balance-intervention.png)

The `Overview` tab summarizes the current world-space state while the canvas is
rendered in `capacity` mode. It shows the simulation stage, selected formation,
selected entity `Pulse-Wake-33`, selected control point, recent events, and a
world-space minimap.

### 03. Formations Tab, Charge View

![Formations tab in charge view with structured and forming formations and selected formation metrics](images/03-formations-tab-charge-view-structured-and-forming-formations-selected-formation-local-bot-push.png)

The `Formations` tab lists detected regions with metrics such as cell count,
order, leak, activity, and space. The canvas is in `charge` view, and a selected
formation is highlighted while the bot targets another region with `push`.

### 04. Entities Tab, Substrate View

![Entities tab in substrate view with anchored and adaptive entities and Pulse-Wake-33 selected](images/04-entities-tab-substrate-view-anchored-and-adaptive-entities-pulse-wake-33-selected-local-bot.png)

The `Entities` tab shows emerged organisms with persistent names, states, kinds,
cell counts, stability, coherence, and plasticity. `Pulse-Wake-33` is selected,
and the `substrate` view exposes the medium that supports or weakens structures.

### 05. Controls Tab, Phase View

![Controls tab in phase view with sensor and relay control point table for the selected entity](images/05-controls-tab-phase-view-sensor-and-relay-control-points-table-selected-entity-s-c-p-memory-values.png)

The `Controls` tab lists the selected entity's control points. Each row shows
whether the point behaves as a `sensor` or `relay`, its grid position, local
charge `S`, capacity `C`, phase `P`, and memory value.

### 06. Goals Tab, Waves View

![Goals tab in waves view with stabilize, leak, recover, lineage, and communicate goals](images/06-goals-tab-waves-view-local-goals-stabilize-leak-recover-lineage-communicate-progress-push.png)

The `Goals` tab converts the world state into local objectives such as
stabilizing formations, reducing leak, recovering weak entities, preserving a
lineage, or sending a wave through an entity. The progress and target columns
show what the system is trying to improve.

### 07. Events Tab, Control View

![Events tab in control view with entity faded, entity pushed, and stable boundary locked events](images/07-events-tab-control-view-event-log-entity-faded-entity-pushed-stable-boundary-locked.png)

The `Events` tab is the chronological log of important simulation changes. It
records entity emergence or fading, intervention events such as `Entity pushed`,
and formation events such as `Stable boundary locked`.

### 08. Probe Tab, Composite View

![Probe tab in composite view with recurring attractor cell analysis and low risk result](images/08-probe-tab-composite-view-cell-analysis-recurring-attractor-low-risk-s-c-m-w-history.png)

The `Probe` tab explains a clicked cell. It reports the main cause, risk level,
local `S`, `C`, phase, substrate, memory, wave, flow, phase coherence, neighbor
capacity, and compact history traces for `S`, `C`, `M`, and `W`.

### 09. Metrics Tab, Composite View

![Metrics tab in composite view with selected entity cell statistics](images/09-metrics-tab-composite-view-selected-entity-cell-statistics-charge-capacity-phase-memory.png)

The `Metrics` tab summarizes the selected entity's cells with mean, minimum,
and maximum values for charge, capacity, phase, memory, and wave activity. This
helps compare the entity's internal state against the surrounding field.

### 10. AI Monitor Tab

![AI Monitor tab in composite view with Local Utility Bot decisions and balance detail for Relay-Fold-109](images/10-ai-monitor-tab-composite-view-local-utility-bot-decisions-balance-relay-fold-109-detail.png)

The `AI Monitor` tab records AI decisions by tick. The table shows provider,
action, target, result, and reason; the lower detail pane expands the selected
decision, including the action payload, target, expected effect, result, and
observation summary.

### 11. Session Tab At Startup, Zoomed Out

![Session tab at startup with zoomed-out runtime space, local bot, Auto AI, and active window frame](images/11-session-tab-startup-zoom-out-runtime-space-local-bot-auto-ai-on-active-window.png)

The `Session` tab controls runtime space size, seed, player focus, and AI player
configuration. This capture shows the active simulation window inside the larger
world-space, a `local-bot-1` player, and `Auto AI ON`.

### 12. Early Emergent System Overview

![Overview tab in an early emergent system with entities stage, fragile Pulse-Wake-33, and world-space map](images/12-overview-tab-early-emergent-system-stage-entities-pulse-wake-33-fragile-world-space-map.png)

This `Overview` capture shows an early world after entities have appeared. The
selected entity is `Pulse-Wake-33` in a fragile state, with world origin, active
chunks, recent messages, selected formation and control point, and a minimap.

### 13. Gemini Quota Error Detail

![AI Monitor Gemini error detail showing HTTP 429 quota exceeded for gemini-2.0-flash](images/13-ai-monitor-gemini-error-detail-http-429-quota-exceeded-gemini-2-0-flash.png)

This detail pane shows a Gemini AI turn that failed with `Gemini HTTP 429`
because the configured model quota was exceeded. The monitor keeps the failed
decision visible, marks the result as not OK, and preserves the provider,
model, goal, error message, and target fields for debugging.

## Project Layout

- [causal_grid/world.py](causal_grid/world.py): core simulation state, local rules, events, goals, and stepping.
- [causal_grid/worlds.py](causal_grid/worlds.py): formation detection and scoring.
- [causal_grid/entities.py](causal_grid/entities.py): entity and control-point detection.
- [causal_grid/qt_app.py](causal_grid/qt_app.py): primary PySide6 interface and AI monitor.
- [causal_grid/multiplayer.py](causal_grid/multiplayer.py): server-ready player/session layer.
- [causal_grid/agent_control.py](causal_grid/agent_control.py): JSON-friendly agent action API.
- [causal_grid/ai/gemini_adapter.py](causal_grid/ai/gemini_adapter.py): Gemini request building, parsing, and action application.

## Core Idea

The simulation should not spawn finished organisms at startup. It starts from
disorder, then lets local conservation, capacity, phase, memory, recurrence,
and boundary conditions produce readable structures:

```text
chaos -> recurrence -> formations -> entities -> control/waves
```

The player and AI agents do not directly author the world. They observe,
probe, nudge, balance, accelerate, decelerate, and send waves into structures
that the simulation has already made possible.
