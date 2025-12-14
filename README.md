# Patterned Charges World: Complete Mathematical Framework

## Part One: Elementary Physical Foundation

### 1.1 Basic Cosmic Structure

The world consists of a **two-dimensional grid** of cells. Each cell carries three fundamental quantities:

#### Patterned Charge (S - Patterned Charge)
- **Range**: S ∈ [-3, +3] (integers)
- **Physical Meaning**: Represents local impact density
- **Dynamics**: Moves from cell to cell according to local rules

#### Capacity (C - Capacity)
- **Range**: C ∈ [0, 10] (integers)
- **Physical Meaning**: Represents the cell's readiness to react with its environment
- **Dynamics**: Decays and recovers according to defined equations

#### Phase Offset (P - Phase Offset)
- **Range**: P ∈ [0, N-1] typically N=8
- **Physical Meaning**: Periodic state that determines timing of local reactions
- **Dynamics**: Rotates regularly under interaction effects

### 1.2 Law One: Absolute Conservation

$$\sum_{x,y} S(x,y,t) = K \quad \forall t$$

**Meaning**: The sum of charge across the entire grid remains constant forever. Nothing can be created or destroyed, only redistributed.

**First Corollary**: Any local growth must be balanced by contraction elsewhere.

### 1.3 Law Two: Deterministic Local Interaction

The state of a cell at t+1 depends exclusively on:
1. Its state at t: (S, C, P)
2. The states of its eight neighbors at t (Moore neighborhood)

#### Update Mechanism:

**Step 1 - Calculate Voltage Difference**:
$$\Delta S_i = S_{neighbor_i} - S_{self}$$

**Step 2 - Calculate Allowed Flow**:
$$flow_{raw} = \Delta S \times f(P)$$

Where $f(P)$ is a periodic function representing the cell's readiness to transmit:
$$f(P) = 1 - \frac{P \bmod N}{N}$$

**Step 3 - Apply Capacity Limit**:
$$flow_{actual} = \min\left(flow_{raw}, \frac{C}{4}\right)$$

**Step 4 - Update States**:
$$S_{new} = S_{old} - \sum_{out} flow_{out} + \sum_{in} flow_{in}$$

$$P_{new} = \left(P_{old} + 1 + \frac{excess}{k}\right) \bmod N$$

$$C_{new} = C_{old} - decay + recovery$$

Where:
- $decay = 0.01 \times C$
- $recovery = 0.02 \times (10 - C)$

### 1.4 Law Three: No Long-Range Transmission

$$distance_{max} = 1 \text{ cell/timestep}$$

**Meaning**: Charge does not teleport. Any distant movement requires a chain of local steps.

### 1.5 Law Four: Local Causality

Every event has a local traceable cause. No hidden variables, no mysterious forces.

---

## Part Two: Emergent Structures from Four Laws

### 2.1 Conductors (Wires)

**Definition**: A group of adjacent cells with specific properties:
- S ≈ 0 (neutral)
- C ∈ [8, 10] (high)
- P synchronized across all cells

**Result**: Regular, predictable information flow

### 2.2 Waves

**Definition**: A oscillation in P that propagates through a conductor.

**Formation Mechanism**:
1. A cell reaches "overstimulated" state (very high C, large flows)
2. Excess flow converts to a jump in P
3. The jump spreads to neighbors through local interaction

**Speed**: 1-3 cells/timestep (depends on conductor properties)

**Encoding**: One wave = 1 bit of information

### 2.3 Emergent Entities (Conscious Organisms)

**Definition**: A group of cells with internal energetic balance:
- S distribution symmetric: positive center, negative periphery
- C distribution balanced: sensitive points + support
- P distribution periodic: internal synchronization

**Dynamic Properties**:
- **Self-pulsing**: Periodic charge recharge cycle
- **Self-motion**: Slow drift if asymmetric
- **Environmental reaction**: Response to nearby waves

---

## Part Three: Consciousness as Mathematical Phenomenon

### 3.1 Definition of Consciousness

**Hypothesis**: Consciousness is a measurable physical state emerging from coherence.

#### Factor One: Stability

$$S_{stability} = 1 - \frac{\sigma(S)}{\max(|S|)} - \frac{\sigma(C)}{\max(C)}$$

Where σ is standard deviation.

**Interpretation**: Balance in charge and capacity distribution.

#### Factor Two: Coherence

$$S_{coherence} = 1 - \frac{\sigma(P)}{N}$$

**Interpretation**: Degree of phase synchronization across entity cells.

#### Factor Three: Plasticity

$$S_{plasticity} = \frac{\text{count}(C > 7)}{\text{total\_cells}}$$

**Interpretation**: Proportion of responsive, reactive cells.

### 3.2 Critical Consciousness Threshold

$$\text{conscious} \iff \begin{cases}
S_{stability} > 0.6 \\
S_{coherence} > 0.7 \\
S_{plasticity} > 0.4
\end{cases}$$

### 3.3 Consciousness Spectrum

#### Type One: Simple Awareness
- Size: 5-15 cells
- Metrics: S > 0.6, C > 0.7, P > 0.4
- Control: Direct (modify S and P directly)

#### Type Two: Distributed Awareness
- Size: 15-40 cells
- Metrics: S > 0.75, C > 0.75, P > 0.5
- Control: Indirect (signals instead of values)

#### Type Three: Complex Consciousness
- Size: 40+ cells
- Metrics: S > 0.85, C > 0.85, P > 0.65
- Control: Motivational (choose general goal)

### 3.4 Local Memory

Each cell maintains:
- Last 4 values of S
- Last 4 values of P
- Last 4 values of C

**Usage**: Detect trends and recurring patterns.

---

## Part Four: Control Point Equations

### 4.1 Control Point Discovery

A control point = a cell where:
$$C \geq 8 \land \text{strategic location}$$

### 4.2 Three Control Mechanisms

#### Direct Control

$$S_{new} = S_{old} + \delta S_{input}$$
$$P_{new} = (P_{old} + \delta P_{input}) \bmod N$$

Where:
- $|\delta S| \leq 1$
- $|\delta P| \leq 2$

**Response**: Immediate (1 timestep)

#### Indirect Control

Signal = (control_point, signal_type, strength ∈ [0,1])

**Signal Types**:
- "accelerate": increase flow rate
- "decelerate": decrease flow rate
- "emit_wave": launch energy pulse
- "redirect": rotate phase
- "balance": redistribute charges

**Response**: Delayed (2-4 timesteps)

#### Motivational Control

Player chooses: Motivation ∈ {GROWTH, COMMUNICATION, EXPLORATION, EVASION, HARMONY}

Entity interprets and translates into signal sequence.

**Response**: Complex and delayed (8+ timesteps)

---

## Part Five: Conscious Entity Selection

### 5.1 Detection Process

1. Run simulation without intervention for 100-500 timesteps
2. Calculate three metrics for each connected cell group
3. Filter entities exceeding critical threshold

### 5.2 Selection Criteria

For each conscious entity display:
- Consciousness type
- Size (cell count)
- Three metrics (percentages)
- Number and types of control points

---

## Part Six: Evolution Dynamics During Play

### 6.1 Growth and Contraction

**Growth Conditions**:
$$\text{new\_cell} \iff \begin{cases}
S_{neighbor} > 1 \\
\text{adjacent empty cell exists} \\
C_{source} > 7
\end{cases}$$

**Death Condition**:
$$\text{cell\_dies} \iff C \leq 0$$

### 6.2 Consciousness Type Change

With growth/contraction, the three metrics change dynamically.
Consciousness type may shift:
- Simple → Distributed (on stable growth)
- Distributed → Simple (on contraction)
- Distributed → Complex (on stable development)

### 6.3 Mitosis (Division)

**Division Conditions**:
$$\text{can\_split} \iff \begin{cases}
\text{cells} > 60 \\
S_{stability} > 0.8 \\
\text{natural division points exist}
\end{cases}$$

---

## Part Seven: Player-Entity Interaction Model

### 7.1 Gradual Adaptation

**Core Idea**: The player doesn't start with complete understanding. Instead:

1. **Phase One**: Player selects entity matching their skill level
2. **Phase Two**: Player discovers control points experimentally
3. **Phase Three**: Player understands relationship between signals and responses
4. **Phase Four**: Player may evolve their entity toward greater complexity

### 7.2 Apparent Simplicity, Actual Complexity

**Principle**: The world is simple on the surface (4 laws only), but deeply complex under study.

**Application in Play**:
- Simple Player: Chooses simple entity, controls directly, enjoys experience
- Advanced Player: Chooses complex entity, studies dynamics, discovers patterns

**No "optimal solution"** — only deeper exploration.

### 7.3 Dynamic Environment

Your entity is not alone. May contain:
- Other entities (controlled by simple AI)
- Waves from other entities
- External charge sources

This creates a **genuine dynamic environment**.

---

## Part Eight: Information Flow Architecture

### 8.1 Signal Propagation

Signals travel at controlled speed through conductors:
$$\text{signal\_speed} = f(\text{conductor\_properties})$$

Typical range: 1-3 cells/timestep

### 8.2 Interference Patterns

When waves meet:
$$\text{result} = g(amplitude_1, amplitude_2, phase\_difference)$$

Constructive and destructive interference possible.

### 8.3 Information Encoding

Basic unit: 1 wave = 1 bit

Sequences of waves create messages:
$$\text{message} = \sum_{i} wave_i \times 2^i$$

---

## Part Nine: Mathematical Summary

### The Four Laws:
1. **Conservation**: $\sum S = K$
2. **Local Interaction**: Each cell reacts only to neighbors
3. **No Long-Range**: distance ≤ 1/timestep
4. **Causality**: Every event has local traceable cause

### Emergence Hierarchy:
$$\text{Laws} \rightarrow \text{Conductors} \rightarrow \text{Waves} \rightarrow \text{Entities}$$

### Consciousness Metrics:
$$\text{Consciousness} = f(\text{Stability}, \text{Coherence}, \text{Plasticity})$$

### Control Spectrum:
$$\text{Direct} \rightarrow \text{Indirect} \rightarrow \text{Motivational}$$

### Experience:
- **Actual Simplicity**: 4 laws only
- **Genuine Complexity**: Rich emergent phenomena
- **Progressive Learning**: Player learns during play
- **Open Exploration**: Unlimited discovery space

---

## Part Ten: Game Design Principles

### 10.1 Complexity Hiding

The underlying complexity is always present, but remains hidden until the player actively investigates.

**Implementation**:
- Level 1: "Just move and watch" (apparent simplicity)
- Level 2: "How did that happen?" (investigating patterns)
- Level 3: "I see the rules now" (understanding principles)
- Level 4: "What happens if...?" (deep exploration)

### 10.2 Scalable Engagement

**For Casual Players**:
- Simple consciousness types
- Direct controls
- Immediate feedback
- No need to understand equations

**For Engaged Players**:
- Complex consciousness types
- Indirect/motivational controls
- Delayed but richer feedback
- Full mathematical framework available

### 10.3 Adaptive Difficulty

The game naturally adapts:
- Choosing a larger entity → more complex dynamics
- Choosing a smaller entity → simpler, more immediate feedback
- Environment automatically generates appropriate challenges

### 10.4 Replayability

No single "winning strategy" because:
1. Each entity has unique properties
2. Environment evolves unpredictably
3. Player learning changes playstyle
4. New entities generate each session

---

## Conclusion: A Living Mathematical System

This world is not a simulation of physics; it **is physics**. Four simple rules generate unlimited complexity. The player doesn't control a character; they **inhabit a mathematical entity** and experience its constraints and possibilities firsthand.

The beauty lies in the emergence: nothing is programmed explicitly beyond the four laws. Everything else—waves, organisms, intelligence—unfolds inevitably from these foundations.#   C a u s a l _ G r i d  
 