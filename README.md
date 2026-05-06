# Causal Grid: Chaotic Genesis Mathematical Framework

This document is the design contract for the next version of the game. The core
goal is:

> The world-space must begin as high disorder, then produce spaces, formations, flows,
> entities, and control points through local laws only.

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

## Implementation Status

The current implementation already contains:
- PySide command interface,
- Pygame fallback,
- conservation-preserving local flow,
- chaotic genesis with no prebuilt entities,
- substrate/terrain capacity so empty space does not recover into chaos,
- 16x16 chunk activity and sleeping chunks for large isolated spaces,
- continuous semi-infinite streaming from global chunk coordinates,
- persistent visited chunks while the session is running,
- a continuous global substrate field with ridges, basins, reefs, storms, scars, and knots,
- formation detection before entity detection,
- entities and control points,
- control point selection,
- zoom, pan, and minimap,
- zoomed-out world-space preview with LOD aggregation, so dense cells collapse into stable far-view squares,
- benchmarks and smoke checks.

The simulation now runs as a sliding active window inside a much larger
deterministic world-space. Panning the map streams chunks behind the camera: chunks
leaving the window are cached with their current simulated state, and chunks
entering the window are restored from cache or generated from the global seed.
The player moves through one continuous map instead of choosing discrete regions.

The substrate is generated from global coordinates, not from independent chunk
rules. Chunks are only computational cells for caching and sleeping; ridges,
basins, proto-formations, internal veins, pockets, scars, storms, and energetic
knots can cross chunk borders. These knots are not finished entities. Formations
are detected first; entities and stable control points can appear only after the
genesis delay and subsequent local organization.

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
- `+`/`-`: change simulation speed in ticks/second
- Mouse wheel or `Ctrl` + `+`/`-`: zoom in or out
- Middle-drag or `Shift` + left-drag: pan the camera
- `Ctrl+0`: reset the camera to the active space view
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
