# Causal Grid: Chaotic Genesis Mathematical Framework

This document is the design contract for the next version of the game. The core
goal is:

> The world-space must begin as high disorder, then produce spaces, formations, flows,
> entities, and control points through local laws only.

For the project hub, see [README.md](../README.md). For a practical play
manual, see [PLAYER_GUIDE.md](../PLAYER_GUIDE.md).

No playable organism should be hand-authored as a finished object at startup.
The simulation may choose a random seed and initial field distribution, but the
recognizable structures must arise from the update rules.

---

## Part One: State Space

### 1.1 Grid

The universe is a finite two-dimensional lattice:

$$G = \{(x,y) \mid 0 \leq x < W,\; 0 \leq y < H\}$$

Each cell carries the following fields.

### 1.2 Patterned Charge

$$S(x,y,t) \in \mathbb{R}$$

Meaning: signed local impact density.

Total charge is conserved:

$$\sum_{x,y} S(x,y,t) = K \quad \forall t$$

For a chaotic genesis run, normally:

$$K = 0$$

This makes the universe begin with positive and negative charge in balance,
without deciding ahead of time which side will become meaningful.

### 1.3 Capacity

$$C(x,y,t) \in [0, C_{max}]$$

Capacity is the cell's ability to transmit, store, and react to local changes.
Low capacity creates empty-looking space. High capacity creates active matter.

Typical:

$$C_{max}=10$$

### 1.4 Phase

$$P(x,y,t) \in \{0,1,\dots,N-1\}$$

Phase controls timing. Nearby phase synchronization is the main route from
noise to coherent structure.

Typical:

$$N=8$$

### 1.5 Local Memory

Each cell keeps a short history:

$$M_{S,C,P}(x,y,t) = \{v(t-1),v(t-2),v(t-3),v(t-4)\}$$

Memory does not add hidden forces. It only lets a cell respond differently to
recurring local patterns.

---

## Part Two: Chaotic Genesis

### 2.1 Initial Condition

At startup, the universe should be initialized as disorder, not as completed
organisms:

$$S_0(x,y) \sim noise,\quad \sum S_0 = K$$

$$C_0(x,y) \sim noise_C$$

$$P_0(x,y) \sim Uniform(0,N-1)$$

The initial charge field must be balanced after sampling:

$$S_0'(x,y)=S_0(x,y)-\frac{1}{WH}\sum_{i,j}S_0(i,j)$$

### 2.2 Spatial Emptiness

The world should contain large spaces. This means capacity is not uniformly
high. A good initial distribution is mixed:

$$C_0 =
\begin{cases}
low & \text{large empty regions}\\
medium & \text{unstable dust}\\
high & \text{rare energetic knots}
\end{cases}
$$

These knots are not entities. They are merely local concentrations from which
formations may or may not emerge.

### 2.3 Chaos Level

Initial disorder should be measurable:

$$D(t)=w_S\sigma(S)+w_C\sigma(C)+w_P(1-\Phi_P)$$

where phase coherence is:

$$\Phi_P=\left|\frac{1}{|R|}\sum_{(x,y)\in R} e^{2\pi iP(x,y)/N}\right|$$

At genesis:

$$D(0) \text{ should be high}$$

During evolution, local regions may reduce disorder even if the whole universe
remains dynamic.

---

## Part Three: Local Laws

### 3.1 Conservation Law

All charge movement is pairwise and local. If charge moves from cell `a` to
cell `b`, the exact opposite change occurs at `a`.

$$\Delta S_a = -f,\quad \Delta S_b = +f$$

Therefore:

$$\Delta S_a+\Delta S_b=0$$

### 3.2 Local Interaction Law

Only Moore-neighborhood cells may interact:

$$b \in N_8(a)$$

Voltage difference:

$$\Delta S_{a\to b}=S_b-S_a$$

Phase gate:

$$g(P_a,P_b)=\frac{1}{2}\left(1-\frac{P_a}{N}+1-\frac{P_b}{N}\right)$$

Raw flow:

$$F_{raw}=\Delta S_{a\to b}\cdot g(P_a,P_b)\cdot r$$

Capacity limit:

$$F_{max}=\lambda \min(C_a,C_b)$$

Actual flow:

$$F=clip(F_{raw},-F_{max},F_{max})$$

### 3.3 Phase Update

Large blocked flows create phase jumps:

$$excess=|F_{raw}|-|F|$$

$$P_{new}=(P+1+\lfloor excess/k \rfloor+\delta_P)\bmod N$$

### 3.4 Capacity Update

Capacity must create a far-from-equilibrium system: it decays, recovers, and is
reinforced by successful recurring patterns.

$$C_{new}=clip(C-decay+recovery-stress+reinforcement,0,C_{max})$$

where:

$$decay=\alpha C$$

$$recovery=\beta(C_{max}-C)$$

$$stress=\gamma |flow|$$

$$reinforcement=\rho \cdot recurrence(M)$$

This is how order can appear without being placed by hand.

### 3.5 No Long-Range Transmission

No state, signal, wave, or control effect may jump farther than one cell per
timestep.

$$distance_{max}=1$$

Any large movement must be a chain of local steps.

---

## Part Four: Order From Chaos

### 4.1 Local Order Parameter

For a region `R`, define:

$$O(R)=w_1(1-\sigma_R(S))+w_2\Phi_P(R)+w_3\overline{C_R}+w_4B(R)$$

where `B(R)` measures balanced charge structure:

$$B(R)=1-\frac{|\sum_{R}S|}{\sum_R|S|+\epsilon}$$

Order is not global stillness. A region is ordered when it has:
- coherent phase,
- usable capacity,
- balanced charge,
- stable recurring flows.

### 4.2 Emergence Sequence

The expected hierarchy is:

$$Chaos \rightarrow Knots \rightarrow Spaces/Formations \rightarrow Conductors \rightarrow Waves \rightarrow Entities$$

The game should not spawn finished entities at step 0. It may run a hidden or
visible genesis phase until detectable formations exist.

### 4.3 Attractors

An attractor is a region whose pattern repeats enough to reinforce capacity and
phase coherence:

$$A(R,t)=similarity(R,t,R,t-\tau)$$

If:

$$A(R,t)>\theta_A$$

then local memory increases responsiveness there.

---

## Part Five: Space And Formations

The world is not a visible body in the camera. It is the continuous coordinate
space in which the player already exists:

$$WorldSpace = \mathbb{Z}^2 \rightarrow (S,C,P,M,substrate)$$

The implementation may stream and cache chunks, but chunks are not separate
worlds. They are computational pages of one continuous field.

### 5.1 Empty Space

Space is not a separate object. It is a region with low activity:

$$Space(x,y) \iff C(x,y)<\theta_C \land |S(x,y)|<\theta_S \land wave(x,y)<\theta_W$$

Spaces are important because they separate formations and make navigation readable.

### 5.2 Active Matter

Active cells are:

$$Active(x,y) \iff C(x,y)\geq\theta_C \lor |S(x,y)|\geq\theta_S \lor wave(x,y)\geq\theta_W$$

### 5.3 Formation Definition

A formation is a connected component of active cells with a partially stable
boundary inside the continuous world-space:

$$Formation_i = ConnectedComponent(Active)$$

Boundary:

$$\partial Formation_i = \{a \in Formation_i \mid \exists b\in N_8(a), b\notin Formation_i\}$$

A stable formation has low leakage:

$$Leak(Formation_i)=\frac{\sum_{a\in \partial Formation_i}|flow_{a\to outside}|}{\sum_{a\in Formation_i}|flow_a|+\epsilon}$$

Formation stability:

$$StableFormation \iff size>\theta_{size} \land Leak<\theta_{leak} \land O(Formation)>\theta_O$$

### 5.4 Formation Lifecycle

Formations may:
- appear from chaotic knots,
- merge when boundaries touch,
- split when a low-capacity seam forms,
- collapse into space,
- host entities later.

This creates the feeling of a living universe with territories inside one shared
space instead of disconnected blocks.

---

## Part Six: Conductors, Waves, And Messages

### 6.1 Conductors

A conductor is a narrow region inside a formation where:

$$C \text{ high},\quad S \approx 0,\quad \Phi_P \text{ high}$$

Conductors should emerge from repeated successful flows.

### 6.2 Waves

A wave is a phase/amplitude packet moving locally:

$$Wave=(x,y,phase,amplitude,ttl,bit)$$

At each timestep:

$$Wave(t+1)\in N_8(Wave(t))$$

Amplitude decays unless the medium supports it:

$$amp_{new}=amp\cdot d(C,P,coherence)$$

### 6.3 Interference

When waves overlap:

$$W_{result}=\sum_i amp_i e^{2\pi i phase_i/N}$$

Constructive interference increases local responsiveness. Destructive
interference reduces it or cancels the wave.

---

## Part Seven: Entities And Consciousness

### 7.1 Entity Definition

An entity is not any active formation. It is a substructure inside a formation with:
- internal charge balance,
- coherent phase,
- responsive capacity,
- recurring self-maintaining flows.

### 7.2 Metrics

Stability:

$$E_{stability}=1-\frac{\sigma(S)}{\max(|S|)+\epsilon}-\frac{\sigma(C)}{C_{max}}$$

Coherence:

$$E_{coherence}=\left|\frac{1}{|E|}\sum_{(x,y)\in E}e^{2\pi iP/N}\right|$$

Plasticity:

$$E_{plasticity}=\frac{count(C>\theta_{plastic})}{|E|}$$

Memory:

$$E_{memory}=mean(recurrence(M))$$

Consciousness estimate:

$$E_{conscious}=F(E_{stability},E_{coherence},E_{plasticity},E_{memory})$$

### 7.3 Selection

The player can select entities only after they emerge from formations. Before that,
the player observes genesis and may perturb the universe.

---

## Part Eight: Control Points

### 8.1 Discovery

A control point is a stable interface cell:

$$ControlPoint(x,y)\iff C>\theta_C \land memory>\theta_M \land strategic(x,y)$$

It should use hysteresis:

$$confidence_{new}=decay\cdot confidence + reinforcement - penalty$$

A point appears only if:

$$confidence>\theta_{appear}$$

It disappears only if:

$$confidence<\theta_{disappear}$$

with:

$$\theta_{disappear}<\theta_{appear}$$

This prevents flickering.

### 8.2 Control Modes

Direct control affects the selected control point:

$$P_{new}=(P+\delta P)\bmod N$$

Indirect control queues a signal at the selected point:

$$Signal=(point,type,strength,delay)$$

Motivational control chooses a goal and lets the entity translate it into
several signals.

---

## Part Nine: Gameplay Flow

### 9.1 Genesis Phase

The player sees a chaotic field. No finished entities are guaranteed yet.

The game may offer:
- pause,
- step,
- speed control,
- zoom/minimap,
- optional perturbation.

### 9.2 Formation Phase

The first task is to observe where formations emerge and which spaces separate them.

Useful UI:
- world-space map,
- active components,
- leakage metric,
- order metric.

### 9.3 Entity Phase

Once entities appear, the player chooses one and learns its control points.

The entity is a product of history. It should feel discovered, not spawned.

---

## Part Ten: Computational Efficiency Contract

The math above must be implemented with performance constraints from the start.

### 10.1 Data Layout

Use dense numerical arrays for core fields:

$$S,C,P,M,wave,controlMemory$$

Preferred implementation:
- NumPy arrays or equivalent contiguous memory,
- no Python per-cell loop in the main flow update,
- vectorized pairwise neighbor operations.

### 10.2 Active Region Optimization

The world may be large, but not all cells are active.

Define active mask:

$$A = Active \cup boundary(Active) \cup wavefronts$$

Expensive work should run on:

$$A_{expanded}=A \oplus N_8$$

instead of the entire grid when possible.

### 10.3 Component Scans

World/entity detection is expensive. It should not run every render frame.

Recommended:

$$scanInterval \in [16,64]\;ticks$$

and only rescan dirty chunks.

### 10.4 Waves

Waves should be packet/frontier based, not a full-grid object per wave.

Limits:
- maximum active wave packets,
- amplitude threshold,
- TTL,
- merge packets in the same cell by phase.

### 10.5 Chunking

For large maps divide the grid into chunks:

$$chunk = 16\times16 \text{ or } 32\times32$$

Each chunk tracks:
- active count,
- average capacity,
- average order,
- dirty flag,
- connected component labels.

The current Python implementation uses `16x16` chunks. Chunks with low
substrate, low charge, no waves, and no queued signals become sleeping chunks.
Flow, phase, and capacity updates are committed only inside simulated chunk
regions, so large empty spaces can remain computationally isolated until a wave,
signal, or player perturbation wakes them.

### 10.6 Rendering Efficiency

Rendering should use:
- one image buffer for the grid,
- camera source rectangle for zoom,
- minimap generated at lower frequency,
- optional overlays for labels and selected entities only.

### 10.7 Complexity Target

Naive full update:

$$O(W\cdot H)$$

Preferred update:

$$O(|A_{expanded}| + |wavePackets| + |dirtyChunks|)$$

The implementation may fall back to full-grid vectorization for small maps, but
the design must allow active-region optimization later.

---

## Part Eleven: Playability And Study Roadmap

The simulation is not enough by itself. The game becomes worth playing and
studying only when the player can form a clear loop:

1. partially understand what is happening,
2. make an intervention,
3. see a readable consequence,
4. try again with a better hypothesis.

The next design layer should turn the mathematical depth into learnable play
without flattening the system.

### 11.1 Local Goals

The game should provide small, contextual goals instead of a single fixed win
condition. Good goals are observable, reversible, and tied to local laws:

- stabilize a formation for `300` ticks,
- deliver a wave from one control point to another region,
- prevent an entity from collapsing,
- grow an entity without losing coherence,
- discover why a formation leaks charge,
- create a conductor between two unstable knots.

These goals should not spawn artificial puzzles. They should be selected from
real situations already present in the field.

### 11.2 Causal Readability

The player must be able to ask "why did this happen?" and receive local,
inspectable evidence.

Required study aids:

- flow arrows showing dominant charge movement,
- ghost trails for the last `N` ticks,
- cell inspection explaining the strongest current factor,
- visual marks for phase mismatch, low capacity, wave interference, and leakage,
- before/after highlighting when an input changed a formation.

The UI should avoid explaining everything at once. It should reveal the most
important cause first, then let the player inspect deeper layers.

### 11.3 Probe And History Tools

The player needs scientific tools, not only control buttons.

Recommended tools:

- a probe mode for any cell, control point, entity, or formation,
- history graphs for `S`, `C`, `P`, memory, wave magnitude, and flow,
- comparison between two selected regions,
- seed saving and replay,
- rewind or replay of the last `500` ticks,
- snapshots that can be named and compared.

These tools make the system studyable because they turn hidden temporal patterns
into visible evidence.

### 11.4 Entity Identity

Entities should not be only metrics. They should become recognizable subjects
inside the simulation.

Each entity should have:

- a stable generated name,
- a persistent color accent,
- a readable behavioral state such as `unstable`, `recovering`, `communicating`,
  `hungry`, `exploring`, or `dormant`,
- a compact timeline of recent important events,
- control points whose roles and risks are visible.

The goal is not to fake personality. The goal is to expose real simulated
tendencies in a memorable form.

### 11.5 Knowledge Progression

The player should not start with every analysis layer unlocked. The first
experience should be readable, then gradually become deeper.

Suggested progression:

- Level 1: composite view, pause, step, simple perturbation,
- Level 2: charge and capacity views,
- Level 3: phase, waves, and control point roles,
- Level 4: memory, recurrence, leakage, and flow diagnostics,
- Level 5: replay, comparison, and hypothesis testing tools.

Unlocking should mean gaining a better instrument of understanding, not gaining
an arbitrary power.

### 11.6 Meaningful Tradeoffs

Every intervention should have a cost or risk. Otherwise the simulation becomes
a panel of buttons instead of a game.

Examples:

- accelerate can grow an entity but reduce stability,
- decelerate can protect coherence but slow adaptation,
- balance can save a structure but reduce plasticity,
- emit wave can communicate or create destructive interference,
- rotate phase can open a conductor or break synchronization,
- adding charge can wake space but also increase leakage.

The UI should show expected risk in simple terms before the player applies a
strong action.

### 11.7 Success Signals

The game needs readable moments of success. These should be visual and
measurable:

- a formation stabilized,
- a new attractor formed,
- a conductor opened,
- a wave reached a target,
- a control point became reliable,
- an entity recovered from instability,
- coherence improved after the player's intervention.

These moments are important because they tell the player: "your hypothesis had
an effect."

### 11.8 Immediate Priority

The next implementation pass should focus on this order:

1. local goals generated from current world state,
2. probe tool with history graphs,
3. flow arrows and causal overlays,
4. clearer control point roles and expected risks,
5. replay/snapshot support,
6. entity identity and event timelines.

This order keeps the core simulation intact while making the experience more
playable and more worth studying.

The Python implementation now covers most of this first playability pass:
local goals, probe history, flow arrows, risk hints, stable entity identity,
event timelines, and explicit stage/viability readouts. Replay, named
snapshots, and deeper comparison tools remain future work.

---

## Implementation Status

The current implementation already contains:
- PySide command interface,
- Pygame fallback,
- conservation-preserving local flow,
- chaotic genesis with no prebuilt formations, entities, memory, or control points,
- order/entity scoring that uses charge, capacity, phase, and emergent memory,
- substrate/terrain capacity so empty space does not recover into chaos,
- 16x16 chunk activity and sleeping chunks for large isolated spaces,
- cell-level active masks inside chunks so chunk borders do not become visual simulation blocks,
- deterministic ambient offscreen evolution so neighboring regions can look as if history happened there,
- continuous semi-infinite streaming from global chunk coordinates,
- persistent visited chunks while the session is running,
- a continuous global substrate field with ridges, basins, reefs, storms, scars, and knots,
- formation detection before entity detection,
- entities and control points,
- persistent generated entity identities with name, color accent, age, state, trend, and best score,
- control point selection,
- generated local goals, including lineage and multi-entity ecosystem goals,
- genesis-stage and viability readouts,
- event log for stage changes, formations, memory thresholds, entities, and player interventions,
- probe mode with cell diagnostics and history traces,
- flow-arrow overlay for causal readability,
- control point role and risk hints,
- optional emergence-memory glow, kept off by default so the composite view stays close to the raw charge/capacity/phase field,
- zoom, pan, and minimap,
- zoom-out active-window frame showing the simulated window inside the larger ambient world,
- zoomed-out world-space preview with LOD aggregation, so dense cells collapse into stable far-view squares,
- configurable active-window size through `CAUSAL_GRID_WIDTH`, `CAUSAL_GRID_HEIGHT`, and `CAUSAL_GRID_CHUNK_SIZE`,
- server-ready multiplayer session orchestration in `causal_grid.multiplayer`, with global player positions, tiled active windows, shared chunk persistence, command routing, and snapshots,
- JSON-friendly agent control plane in `causal_grid.agent_control`, exposing stable `control_id` handles for player position, formations, entities, entity control points, goals, probes, and interventions,
- Gemini integration seam in `causal_grid.ai.gemini_adapter`, including an in-app HTTP transport path while still allowing custom SDK/server transports,
- benchmarks and smoke checks.

The simulation now runs as a sliding active window inside a much larger
deterministic world-space. Panning the map streams chunks behind the camera: chunks
leaving the window are cached with their current simulated state, and chunks
entering the window are restored from cache or generated from the global seed.
The player moves through one continuous map instead of choosing discrete regions.

The substrate is generated from global coordinates, not from independent chunk
rules. Chunks are only computational cells for caching and sleeping. The initial
field is high-disorder charge/capacity/phase noise over a latent substrate, and
it deliberately starts with no detected formations or entities. Formations are
detected only after recurring local patterns create enough memory and boundary
stability; entities and stable control points can appear only after formations,
the genesis delay, and subsequent local organization.

Chunk boundaries are not intended to be visible in the simulation. The current
implementation keeps chunks for cache bookkeeping, but flow, memory, and active
simulation masks are expanded at cell resolution. When the camera streams into
an unseen region, the region is generated from global coordinates and aged by a
deterministic ambient-history estimate based on world time, so surrounding areas
can contain traces of events instead of appearing newly born only when viewed.

### Run

```bash
python -m pip install -r requirements.txt
python main.py
```

### Headless Smoke Check

```bash
python -m causal_grid.smoke
```

### Benchmark

```bash
python -m causal_grid.benchmark
```

### Larger Active Window

The default active simulation window is `192x128` cells. For larger entities or
heavier local experiments, use the in-app `Session` tab and change `Width`,
`Height`, and `Seed`, then press `Apply Space`.

Environment variables still work for startup defaults:

```bash
CAUSAL_GRID_WIDTH=384 CAUSAL_GRID_HEIGHT=256 python main.py
```

On Windows PowerShell:

```powershell
$env:CAUSAL_GRID_WIDTH = "384"
$env:CAUSAL_GRID_HEIGHT = "256"
python main.py
```

The cost grows roughly with active cells, so doubling width and height is about
four times more cell work per tick. The chunk size can also be changed with
`CAUSAL_GRID_CHUNK_SIZE`, but `16` is the safest default.

### Multiplayer Session Smoke Check

The multiplayer layer is intentionally headless for now. It does not open a
network port yet; it prepares the simulation for a future server or AI-control
layer:

```bash
python -m causal_grid.multiplayer_smoke
```

The core API is in [causal_grid/multiplayer.py](../causal_grid/multiplayer.py). It
supports multiple players or agents at global coordinates, assigns them to
non-overlapping active simulation windows, routes commands such as `pulse`,
`wave`, `accelerate`, `decelerate`, `phase`, `balance`, `motivation`, and
`probe`, and produces JSON-ready snapshots that a later WebSocket or AI layer
can wrap.

### Programmatic Agent Controls And Gemini Seam

The normal way to add and manage AI players from the running program is the
in-app `Session` tab:

- set an AI name and global `X/Y`,
- choose `Local` or `Gemini`,
- for `Gemini`, paste the API key, model name, and goal in the same form,
- press `Add AI`,
- select an AI row and press `View` to inspect its active simulation window,
- press `Step AI` for one internal decision,
- enable `Auto AI` to let internal agents act while the simulation runs. Gemini
  players use a local fallback during auto mode by default, so API quota is not
  spent every few ticks. Put `"auto_remote": true` in `ai_players.local.json`
  only if you intentionally want remote Gemini calls during auto mode,
- open `AI Monitor` to inspect each decision, target, reason, result, nearby
  events, observation summary, and raw model output when available,
- every AI decision is also written to `analysis_outputs/ai_monitor_last.txt`,
  with an append-only JSONL log at `analysis_outputs/ai_monitor_log.jsonl`,
- the in-app `AI Monitor` keeps only recent decisions in memory and lets you
  filter visible rows, while the full long-run history stays in the JSONL log,
- change `Width`, `Height`, and `Seed` in `Runtime Space`, then press
  `Apply Space` to recreate the runtime from inside the app.
- predefined AIs can also be loaded from `ai_players.local.json` in the project
  root. This file is ignored by git and may contain local API keys. Press
  `Load AI File` in `Session` after editing it.

Example `ai_players.local.json` shape:

```json
{
  "ais": [
    {
      "id": "gemini-1",
      "name": "Gemini Player 1",
      "provider": "Gemini",
      "model": "gemini-2.5-flash",
      "api_key": "YOUR_LOCAL_KEY",
      "goal": "Study the world and protect stable entities.",
      "auto_remote": false,
      "remote_interval_seconds": 300,
      "x": 96,
      "y": 64
    }
  ]
}
```

The code-level API remains available for servers and model providers.

What an AI means here: an AI is a full player record in the same session as the
human. It has a global position, an active simulation window, a goal, and a list
of `control_id` handles for visible/selectable objects. It does not get special
physics powers; it chooses actions from the same action set exposed to players
and tools.

For fast bots, prefer `provider: "Local"`. The local utility bot needs no API
key, has no quota, and chooses from the same control handles using goals,
entity state, control-point risk, and recent world state. Gemini is best kept
for occasional language-heavy decisions through `Step AI`. The local bot can
also issue `push` actions on entities, so it can physically nudge organisms
toward goal anchors instead of only probing, balancing, or sending waves.

API keys entered in the `Session` tab are kept in memory for the running
process. They are not written to project files by the current implementation.

For AI players, use the provider-neutral control plane:

```python
from causal_grid.agent_control import AgentControlPlane
from causal_grid.multiplayer import MultiplayerSession

session = MultiplayerSession(seed=0)
session.add_player("ai-1", "Gemini Candidate", 32, 32)
control = AgentControlPlane(session)

observation = control.observe("ai-1")
result = control.act("ai-1", {
    "kind": "probe",
    "control_id": observation["controls"][0]["id"],
})
```

The observation contains stable `control_id` handles such as:

- `player:ai-1`
- `formation:4`
- `entity:3`
- `cp:3:0`
- `goal:0:stabilize`
- `cell:120:88`

The Gemini-specific integration point is
[causal_grid/ai/gemini_adapter.py](../causal_grid/ai/gemini_adapter.py). It builds
a Gemini-ready request containing the observation and action schema, parses one
JSON action from the model, and applies it through `AgentControlPlane`. The UI
can use the built-in HTTP transport when a Gemini API key is entered in
`Session`; custom SDK or server transports can still be added by implementing
`GeminiTransport`.

Smoke check:

```bash
python -m causal_grid.agent_smoke
```

Independent Gemini connectivity check, using the first Gemini entry in
`ai_players.local.json` without printing the API key:

```bash
python -m causal_grid.gemini_smoke
```

### Current Controls

- `Space`: pause or resume
- `N` or `.`: advance one tick while paused
- `R`: reseed the world
- `Tab`: cycle selected entity
- `1`-`8`: select the active control point
- `[`/`]`: cycle active control point
- `V`: switch visualization mode
- `F11`: toggle fullscreen
- `F9` or `Panel`: show or hide the side panel for a larger map
- `Shortcuts` button: open the keyboard/mouse shortcuts dialog
- `L`: show or hide labels
- `P` or `Probe`: toggle probe mode
- `Alt` + left click: inspect a cell without perturbing it
- `X` or `Flows`: show or hide flow arrows
- `G` or `Glow`: show or hide the optional emergence-memory glow in composite view
- `+`/`-`: change simulation speed in ticks/second
- Mouse wheel or `Ctrl` + `+`/`-`: zoom in or out
- Middle-drag or `Shift` + left-drag: pan the camera
- `Ctrl+0`: reset the camera to the active space view
- UI text labels are selectable with the mouse; table rows/cells can be copied
  with `Ctrl+C`.
- Gemini AI calls run in a background Qt thread, so the interface should remain
  responsive while the model is answering.
- `H` or `Focus`: center and zoom on the selected entity or formation
- World-space map click or drag: move the camera through the active window
- Arrow keys: direct push on the selected entity
- `Q`/`E`: rotate the selected control point phase
- `W`: emit a wave from the selected control point
- `A`/`D`: queue accelerate/decelerate signals on the selected control point
- `B`: balance the selected entity
- `M`: cycle motivation
- `Enter`: apply the selected motivation
- Left click: select a formation, entity, or control point; empty space adds a balanced charge pulse
- `Ctrl` + left click: force a balanced charge pulse on the clicked cell
- Right click: emit a wave at a cell
