# Analog Autonomous Car — Project Plan (v3)

> Living reference for the whole project. Update it when a decision is made or changes.
> Last updated: 2026-12-17 · Target finish: May–June 2027

Every item in this plan is tagged:

- **[DECIDED]** — agreed with Anay. Change only by explicit decision.
- **[RECOMMENDED]** — Claude's proposal, with reasons and alternatives. It is the default until Anay accepts, changes or rejects it.
- **[DISCUSS]** — a genuine design choice that Claude doesn't have a strong lean on yet, or that should be decided with data.

Prices are rough, from memory and quick searches in Dec 2026. Check them before buying.

---

## 1. Goal and success criteria

**Goal [DECIDED].** A modified brushed RC car drives autonomously through a maze made of cardboard boxes,
including layouts it has never seen. **Every driving decision is made by a custom analog neural-network PCBA.**
The only digital part is an MCU that loads the trained weights.

**Why.** To learn analog computing for AI inference end to end (ML, circuit design, PCB, sim-to-real),
and to produce a flagship resume project.

**Success criteria [RECOMMENDED].**

| # | Criterion | Target |
|---|-----------|--------|
| S1 | Completes unseen physical maze layouts (long bends, sharp turns, 90° corners) without touching a wall | ≥ 8 of 10 runs across ≥ 3 layouts never used in tuning |
| S2 | The sensor → network → actuator path is analog while driving | MCU unplugged after weights load, car still drives (show this in the demo) |
| S3 | The network is trained with Anay's own PyTorch code | Anay can derive backprop and the PPO loss on a whiteboard |
| S4 | The board matches the model | Every neuron output within ±3% of full scale of the PyTorch prediction after calibration |
| S5 | It can be reproduced | Training, LTspice and KiCad files in the repo, plus a write-up and a demo video |

**Ground rules [DECIDED]:** nothing is ruled out because it is hard. No purchases until the sim proves the idea
(the Viability Gate). Budget under about $2,000. Anay approves every important step; premade tool setup can be fast-tracked.

---

## 2. Where Claude would change the current plan

These are places where Claude thinks the plan as stated could be better. Each needs Anay's call.

### 2.1 Keep the brushed motor, but rethink the steering servo
**Brushed is the right call.** A brushless motor needs commutation, meaning three phases switched in step with
rotor position. Doing that in analog is possible but is a separate project. A brushed motor runs straight from an analog H-bridge or a linear amp.

**The steering servo is the weak point.** A hobby servo is controlled by a 1–2 ms pulse every 20 ms and has
its own controller chip inside. Feeding it an analog-generated pulse is legal under "everything analog",
but the servo's internal chip then closes the position loop digitally (most modern servos are digital).
**Recommendation:** open the servo, keep its motor, gearbox and feedback pot, remove its board, and build
an **analog position loop** on our PCB: network output voltage → error amplifier (PD) → H-bridge → motor, with the pot as feedback.
That makes the steering truly analog and teaches control loop design, and it costs about $15 plus a spare servo. See D4 for the options.

### 2.2 Spread the 8 sensors from side to side, not just across the front
Wall-following and taking corners depend on seeing the side walls. If all 8 sensors point roughly forward, the car
is blind to a wall beside it until the turn is too late. **Recommendation:** a fan of sensors at
about ±90°, ±55°, ±25°, ±8°. The exact angles get tuned in the sim in Phase 1, and the network gets to "choose" them that way.

### 2.3 Consider writing our own simulator alongside F1Tenth Gym
F1Tenth Gym is a good, quick start for the baseline [DECIDED for Phase 0]. Two concerns for later:
- **RL needs millions of steps.** F1Tenth Gym steps one car at a time in Python/Numba. A small 2D sim written in
  PyTorch (kinematic bicycle model + ray casting against wall segments) can step **thousands of cars in parallel**,
  which could make RL training minutes instead of hours.
- **Understanding.** Anay wants to understand every detail. Our own sim is about 300 lines of code Anay writes and owns, including the IR sensor model.

**Recommendation:** Phase 0 uses F1Tenth Gym as planned. In Phase 1, write a vectorized sim and check that it matches F1Tenth Gym on the same maps (same car, same controller, similar paths). Then use our sim for training and keep F1Tenth Gym as an independent check. (D9)

### 2.4 Give the network a little memory
A pure feed-forward MLP reacts only to what it sees this instant. That is enough for a corridor, but it can
oscillate in tight S-bends and can't tell "I'm turning into a corner" from "I'm leaving one". **Recommendation:** test in the sim
whether adding **analog memory** helps. Two cheap options:
(a) feed the network a low-pass-filtered copy of 2–4 of the inputs (an RC filter, so no extra digipots), or
(b) one leaky-integrator hidden neuron fed back into itself (a tiny analog RNN).
If it helps, this is a strong extra result for the write-up: an analog recurrent network. (D11)

### 2.5 Re-check digipots against multiplying DACs before buying
Digipots were chosen [DECIDED], and they remain the default. A **multiplying DAC** (MDAC: an R-2R ladder you feed an analog
voltage into) is the other standard way to build a digitally set analog gain. It has much better ratio accuracy (8–12 bits)
and gives **signed weights directly** in a bipolar setup, at a higher cost per weight. Both are still "digital loads the weight,
analog does the multiply". **Recommendation:** breadboard one neuron with each in Phase 6 (about $30 of parts) and choose using measured data. (D5)

---

## 3. System overview

```
 8 × distance sensors ──► conditioning ──► Layer 1 ──► activation ──► Layer 2 ──► steering position loop ──► steering motor
  (fan ±90°)              (filter, offset,  (weights +   (precision    (weights +   speed stage ──────────────► drive motor
                           gain, inverter)   summing)     rectifier)    summing)
                                  ▲
                  MCU ─ SPI ─► weight elements   (loads weights at power-up, then can be unplugged)
```

**Not in v1 scope [DECIDED]:** memristors (cost), neuromorphic hardware (after this project), optical computing,
"drive to a point" (v2).

---

## 4. Design decisions with options

Status after Anay's review on 2026-12-17: decided items are marked, and the explanations Anay asked for are inline.

### D1 — Which RC car? [DECIDED: not D (differential drive); choice among A–C deferred to purchase time]
The exact car doesn't matter for proving viability. **[RECOMMENDED] The sim uses a generic small brushed car
(about 1/16 scale) and randomizes wheelbase, max steering angle and speed across the 1/16–1/10 range**, so the
trained policy isn't tied to one model. **Before buying (Phase 6):** compare A–C on availability (in stock at a US
retailer, spare parts, servo size, how easy the ESC is to remove) and pick.

| Option | Scale / approx. price | Pros | Cons |
|--------|----------------------|------|------|
| A. 1/16 brushed "Donkey Car"-class truck (e.g. Exceed Magnet / HSP 94186-type) | 1/16, ~$100–150 | Small turning circle (~1 m); room-sized maze; standard servo; big autonomy community | Build quality and parts vary by seller |
| B. Tamiya TT-02 kit | 1/10, ~$120–200 + servo/radio | You build every part; standard servo; 540 brushed motor; long parts availability | 1/10 needs wider corridors (~80–100 cm) |
| C. Traxxas Slash 2WD brushed | 1/10, ~$300 | Very durable | Large turning circle (~1.5–2 m) |
| ~~D. Differential-drive chassis~~ | — | — | Ruled out by Anay |

### D2 — Distance sensors [DECIDED for planning: Sharp GP2Y0A60SZ (10–150 cm) forward and diagonal, Sharp GP2Y0A41SK0F (4–30 cm) on the ±90° sides]
The exact parts may change at purchase time; the sim models these two curves for now. DIY analog IR stays a stretch goal.

| Option | Range / speed / price | Pros | Cons |
|--------|----------------------|------|------|
| A. Sharp GP2Y0A21YK0F | 10–80 cm, ~26 Hz, ~$13 | Classic, cheap | Slow; output spikes need filtering |
| **B. Sharp GP2Y0A60SZ** | 10–150 cm, ~60 Hz, ~$15–20 | Fast, long range | Internal digital processing |
| **C. Sharp GP2Y0A41SK0F** | 4–30 cm, ~$13 | Short minimum range, good for side walls | Short reach |
| D. MaxBotix LV-EZ ultrasonic | up to ~6 m, ~20 Hz, ~$30 | Color-blind | Wide beam; crosstalk needs sequencing |
| E. DIY analog IR (modulated LED + photodiode + lock-in) | 5–60 cm, ~$5/ch | Fully analog, no black box | Reads brightness, so it depends on surface color; a project of its own |

### D3 — Network outputs [DECIDED: steering + speed]
Speed is clamped to a safe range in hardware.

### D4 — Steering actuator [DECIDED direction: B, pending a look at C]

All three options answer one question: **how does the network's steering voltage become a wheel angle?**
A steering mechanism needs (1) something that produces force, and (2) some way of making the angle match the command.

**A. Stock servo, driven by an analog-generated pulse.** A hobby servo expects a pulse every 20 ms whose width
(1–2 ms) encodes the angle. Our board makes that pulse in analog: an op-amp oscillator produces a 50 Hz sawtooth,
and a comparator outputs "high" while the sawtooth is below the network's steering voltage, so the pulse width is
proportional to the voltage. Inside the servo, its own controller chip reads the pulse, compares it to its feedback
pot and drives the motor. *Our part is analog, but the actual control loop is a sealed box that, in most modern servos,
is a microcontroller.* Least effort, least learning.

**B. Servo motor + gears + pot, with our own analog control loop.** Open the servo and remove its board. Keep the small
DC motor, the gearbox and the potentiometer on the output shaft (the pot is the angle sensor). On our PCB:
`error = V_command − V_pot` → a **PD controller** made of op-amps (P: amplify the error; D: an RC differentiator that
damps overshoot) → an H-bridge or linear push-pull stage → motor. You design and tune stability, overshoot, deadband and
speed in LTspice, then on the bench. This is what was inside old analog servos, built by you. Cost ~$15 + a spare servo.

**C. A direct actuator with no feedback loop**, most realistically a **voice coil** (like a loudspeaker coil) pushing
the steering link against a centering spring. Force ∝ coil current, and the spring turns force into position, so a
voltage-to-current amplifier from the network output sets the angle directly, open-loop.
- *Appeal:* no gears, no backlash, very fast; the electronics are just one transconductance amp.
- *Problems:* (1) holding any angle other than center needs continuous current, so it drains the battery and heats the coil;
  (2) the angle depends on the load: tire scrub while turning pushes back, so the same voltage gives different angles at
  different speeds/surfaces, and fixing that means adding a position sensor and feedback, which is B again with a weaker
  actuator; (3) you'd have to source or wind a coil with enough force and ~10 mm stroke, and build a custom mount. That makes it
  mostly a **mechanical** project rather than an analog-electronics one.
- *A cheaper C variant:* a toy-car style DC motor + return spring. This only does full-left / center / full-right, which
  is too coarse for smooth driving.

**Recommendation:** B. C could become a small side experiment (a voice-coil test rig on the bench) if you want to compare open-loop vs
closed-loop actuation, but Claude would not put it on the car. Use A briefly on the breadboard in Phase 6 to get the car moving early.

### D5 — Weight element [DECIDED: digipots now; digipot vs MDAC revisited at purchase time]
It doesn't affect the sims (weights are modeled as 256-step values with tolerance either way).

| Option | Resolution | Accuracy | Signed weights | Cost / weight |
|--------|-----------|----------|----------------|---------------|
| Digipot, 8-bit multi-channel (AD5204/AD5206) | 256 | Ratio good, end-to-end R ±20–30% | Needs D7-A | ~$2 |
| Digipot, 10-bit high-voltage (AD5292-class) | 1024 | Better | Same | ~$4–6 |
| Digipot, non-volatile (MCP4361-class) | 256 | Similar | Same | ~$2 |
| MDAC (AD5426/AD5443, DAC8043-class) | 8–12 bit | ±1 LSB | Native (bipolar) | ~$4–8 + op-amp |

### D6 — Activation circuit [DECIDED for now: ReLU via op-amp precision rectifier; tanh (BJT differential pair) kept as an alternative]
The measured activation curve goes into training (Phase 3).

### D7 — Signed weights [DECIDED: A, inverted input + divider]

**The problem.** A digipot is a resistor with a sliding tap (the wiper). Used as a divider between two voltages, the wiper
outputs a point between them. Between `x` and ground it can only make `x·(0…1)`: it can shrink a signal but never flip its sign.
A neural network needs negative weights too.

**A. Inverted input + divider (recommended).**
- For every input `x`, one inverting op-amp (gain −1) makes `−x`. This pair is shared by every neuron that reads that input.
- Each weight is one digipot channel with one end on `+x` and the other on `−x`. With wiper code `k` (0–255):
  `V_wiper = −x + (k/255)·2x = x·(2k/255 − 1)`, so **w runs from −1 to +1 in 256 even steps, with 0 at mid-scale**.
- The neuron is a summing amp that adds the wiper voltages (plus a bias weight fed from a fixed reference voltage). Its
  gain sets the maximum weight size, e.g. ±4.
- Why it's good: the weight depends only on the wiper **ratio**, which digipots get right, not on the absolute
  resistance (the ±20–30% spec). Cost: one channel per weight, plus one inverter per input (8 for layer 1, 8 for layer 2).
- What to watch: the wiper's source resistance changes with position (worst at mid-scale, R/4). The summing resistors must be
  much larger (e.g. 10 kΩ pot into 100 kΩ summing resistors gives about 2.5% error at worst). That error is systematic, so it's modeled in training and
  removed by calibration (D14). Signals must also stay within the digipot's terminal voltage limits.

**B. Separate positive and negative sums.**
- Each weight uses **two** digipot channels, used as variable resistors (rheostats) feeding two summing nodes: one collects
  everything that should add, the other everything that should subtract. A difference amp computes (positive sum − negative sum).
- Why it's worse: (1) twice the channels; (2) the gain of each path is `R_f / R_digipot`, so it depends on the **absolute**
  resistance (the poor ±20–30% spec); (3) gain ∝ 1/R makes the 256 steps uneven: very fine at small weights, very coarse at large ones;
  (4) two values for one number (w = w⁺ − w⁻) wastes range. Its only advantages are no inverters and large gains are easy.

So A is better on accuracy, step uniformity and part count.

### D8 — Network size [DECIDED: start at 8 → 8 → 2 (90 weights), grow only if the sim shows it's too small]
Note: memory (D11) adds a few weights.

### D9 — Simulator [DECIDED: F1Tenth Gym first, then our own vectorized sim that Anay writes, fully understands and owns]

### D10 — Imitation expert [DECIDED: start with A to build the pipeline, then switch to B (pure pursuit, look-ahead capped at sensor range) and compare]

| Expert | Pros | Cons |
|--------|------|------|
| A. Hand-written `A*(R−L)` controller | Simplest; already exists | The student can never be better than its teacher |
| B. Pure pursuit on the centerline (the maze generator knows it) | Near-ideal, smooth driving; slows and turns early for corners | Uses information the sensors don't have |
| C. Human with a gamepad | Natural | Noisy, slow |

**How B works.** The maze generator knows the corridor's centerline. Pure pursuit picks a point on that line a fixed
distance ahead (the "look-ahead") and steers along the arc that reaches it. It is a standard robotics path-tracking algorithm.

**Is "the expert sees the map" a big problem?** Mostly not, for three reasons, with one real failure case.
- The student does not learn "follow the centerline". It learns a function `8 sensor voltages → (steering, speed)` that copies
  what the expert *did* in each situation. In a corridor, "centered and pointing along the corridor" is fully visible to
  the sensors (left ≈ right, diagonals symmetric), so most of the expert's behavior can be learned from what the sensors see.
- We **limit the look-ahead to about the sensor range** (~1–1.5 m), so the expert never reacts to something the car
  could not possibly sense.
- The real failure case is **ambiguity** (called *perceptual aliasing*): two places look identical to the sensors but the expert does
  different things, e.g. a T-junction where the path goes left in one maze and right in another. Trained with average-error (MSE) loss,
  the network averages the two answers and drives straight into the wall. In maze type A (D12: no branches) this
  almost never happens. That is also exactly where memory (D11) and RL (which only ever sees sensors) help.
- This "privileged teacher → sensor-only student" setup is a known technique in autonomous-driving research
  (*Learning by Cheating*, Chen et al., 2019).

**Why it still works on a new maze.** The expert is only a teacher during training; it never runs on the car. The network
never sees or memorizes a map: it is trained on hundreds of random layouts, so the only thing it can learn is
**local rules** that hold in every maze, e.g. "wall close on the left → steer right", "front-right opening while
front is closing → start turning right and slow down". On a new maze, the trained network applies those rules on its own.
The held-out test mazes measure exactly this.

**Why B over A.** With A, the best possible student is a copy of `A*(R−L)`, which can't slow for corners or take a
smooth line. B shows the network better driving than any simple rule, and DAgger and RL then fix what can't be copied.
**Proposal:** use A in week 1 of Phase 2 to get data collection and training working, then switch to B. The
comparison A vs B is itself a result for the write-up.

### D11 — Memory in the network [DECIDED: include memory to prevent oscillation]
Phase 2 compares (a) low-pass-filtered copies of some inputs (RC filters, no extra digipots) vs (b) one leaky-integrator
recurrent neuron, and picks one.

### D12 — Maze rules [DECIDED: A, a single continuous path, for the main goal; grow into B (branches) later]

| Maze type | Car must | Reactive network OK? |
|-----------|----------|----------------------|
| **A. One continuous path** | Not hit walls | Yes |
| B. Branches and dead ends | Choose branches, escape dead ends | Needs wall-following + wide dead ends |
| C. Open room with boxes | Wander safely | Yes, but overlaps with v2 |

### D13 — How "from scratch" [DECIDED 2026-12-18: step 3 by videos/reading, not hand-coded; step 1 replaced by a one-evening gradient check (pending Anay's OK); step 5a dropped, PPO built up incrementally; steps 2, 4, 5b as written]

The idea: write by hand anything whose understanding matters, and use a library only after you could have written it yourself.

| Step | What you'd actually do | Rough size | Why |
|------|------------------------|-----------|-----|
| 1. MLP in NumPy, by hand | Write the forward pass `y = W2·ReLU(W1·x + b1) + b2` and the MSE loss. Derive `∂loss/∂W` with the chain rule on paper, code it, and check it against a numerical gradient (nudge each weight by ε and see how the loss changes) | ~100 lines, 2–4 evenings | The forward pass is exactly what the circuit computes; backprop is what makes training work. This is where the deep understanding comes from |
| 2. Same MLP in PyTorch | Use tensors with `requires_grad` so autograd computes gradients, and **check they match your NumPy ones**. Write your own layer class instead of `nn.Linear` | ~60 lines, 1–2 evenings | The hardware-aware layer (Phase 3: quantization, ±1 range, noise) has to be a custom layer anyway, so this is practice for it |
| 3. Optimizer | Write plain SGD (`w -= lr·grad`, one line) and momentum once. Then use PyTorch's Adam after reading how it works (momentum + a per-weight step size). No need to hand-write Adam | ~20 lines | Know what the optimizer is doing to your weights |
| 4. Imitation + DAgger | Your own loops: collect expert data → train → let the student drive → ask the expert for the correct action at the states the student visited → add those to the data → retrain | ~200 lines | Learn supervised learning and distribution shift |
| 5a. REINFORCE | Drive whole episodes, compute the return, and raise the probability of actions in proportion to how well the episode went | ~100 lines | The simplest policy-gradient method: the core idea of RL |
| 5b. PPO | Add a value network (critic) to estimate how much better than expected an action was (GAE), a clipped objective that keeps each update small, and minibatch epochs. Debug against **CleanRL's single-file PPO** (~300 readable lines) as a reference, not by copying it | ~300–400 lines | The standard modern method; a robust policy needs it |

**Step 5a dropped [DECIDED 2026-12-18].** PPO is written directly, but built in stages so each part is tested alone: (1) policy network + plain policy-gradient loss, with no critic and no clipping, on a trivial task (e.g. drive straight down an empty corridor); (2) add the value network and advantages (GAE); (3) add the clipped objective and minibatch epochs; (4) switch to the full maze sim.

**Step 1 replacement [RECOMMENDED]:** instead of a full NumPy MLP, one evening: on paper, derive the gradients of a tiny network (2 inputs → 1 ReLU neuron → 1 output, MSE loss), then check your numbers against PyTorch autograd for the same values. Why it's worth keeping even this much: Phase 3 needs custom layers where the math breaks on purpose. A 256-step quantizer has zero gradient almost everywhere, so training only works with a *straight-through estimator* (pretend the step function is a straight line during backprop). Rail clipping kills gradients the same way. Debugging those is far easier if you have traced a gradient by hand once.

**Total ML learning effort:** about 3–4 weeks spread across Phases 0, 2 and 5, which is already in the timeline.
**If it's too much, cut in this order:** (1) skip the NumPy step and verify a single gradient by hand instead; (2) hand-write
REINFORCE only and use Stable-Baselines3's PPO (a library: a few lines to use, but a black box).

### D14 — Calibration [DECIDED: board-in-the-loop fine-tuning; MCU ADC used only during calibration]
---

## 5. Phase map and timeline

About 26 weeks, mid-December 2026 to mid-June 2027. Targets, not promises.

| Phase | Dates (target) | Output |
|-------|----------------|--------|
| 0. Foundations | Dec 17 – Dec 31 | F1Tenth Gym running; baseline controller; MLP from scratch |
| 1. Realistic simulator | Jan 1 – Jan 21 | IR model, maze generator, our vectorized sim validated against F1Tenth, eval harness |
| 2. Imitation learning | Jan 22 – Feb 4 | First MLP beating the baseline on held-out mazes; size study (D8); memory study (D11) |
| 3. Hardware-aware network | Feb 5 – Feb 18 | Policy that survives quantization, tolerances, clipping, real activation curve |
| 4. Circuit design + **Viability Gate** | Feb 19 – Mar 11 | LTspice network matching PyTorch; go/no-go to buy |
| 5. RL (PPO) | Mar 12 – Apr 1 (parallel with 6) | Policy that beats imitation |
| 6. Breadboard + real sensors + car | Mar 12 – Apr 1 | One neuron per weight-element type, one full layer; real sensor and car data in the sim |
| 7. PCB design, fab, bring-up | Apr 2 – Apr 29 | Assembled, calibrated board (plan for 2 revisions) |
| 8. Car integration + real tuning | Apr 30 – May 27 | Car driving real mazes |
| 9. Demo + write-up | May 28 – Jun 15 | Video, write-up, clean repo |

If a phase slips more than a week, re-plan here instead of silently squeezing later phases.

---

## 6. Phase details

### Phase 0 — Foundations (Dec 17 – Dec 31)
- Repo layout: `sim/`, `learn/`, `hw/` (KiCad, LTspice, BOM), `firmware/`, `analysis/`, `docs/`.
- F1Tenth Gym, pinned commit. Pick 8 lidar beams at the angles from 2.2.
- Baseline `steering = A*(R − L)` [DECIDED], constant speed. Tune A, record scores.
- MLP from scratch (D13, steps 1–2) on a toy regression problem.
- **Exit:** baseline drives a simple track; Anay can explain every line of the MLP code.

### Phase 1 — Realistic simulator (Jan 1 – Jan 21)
- **IR sensor model** from the chosen datasheet (D2): voltage-vs-distance curve, fold-back below the minimum range,
  max-range clip, beam cone (average several rays), update latency, noise, part-to-part curve spread.
  Inject datasheet errors [DECIDED].
- **Maze generator**: grid-based mazes of box-sized wall segments with long bends and 90° corners (D12), with the centerline saved
  for the expert (D10). Separate **training** and **held-out test** layouts [DECIDED: must generalize].
- **Vehicle model** scaled to the chosen car (D1); remeasured on the real car in Phase 6.
- **Our vectorized sim** (D9), checked against F1Tenth Gym.
- **Domain randomization**: per-episode sensor curves, noise, latency, friction, speed.
- **Eval harness**: completion rate, collisions, mean speed, minimum clearance on N held-out mazes × M seeds.

### Phase 2 — Imitation learning (Jan 22 – Feb 4)
**Why keep imitation [DECIDED: imitation then RL].** Anay's reason was exposure to two methods, and RL is preferred if imitation adds nothing
significant. It does add something:
it teaches supervised learning (the basis of most ML), it shows **distribution shift** (the cloned car drifts into
states the expert never visited) and its fix, **DAgger**, it produces a working network weeks earlier so hardware design isn't waiting on RL, and it gives PPO a good starting point.
It is time-boxed to two weeks.
- Expert = pure pursuit (D10). Record (sensor voltages → steering, speed).
- Behavior cloning → evaluate → DAgger → evaluate.
- Size study (D8) and memory study (D11).
- **Exit:** beats the baseline on held-out mazes; network size chosen.

### Phase 3 — Hardware-aware network (Feb 5 – Feb 18)
- Quantized weights (256 or 1024 levels) with a straight-through estimator.
- Signed-weight scheme (D7) with its real range.
- Rail clipping on every neuron; op-amp offsets; the measured/simulated activation curve (D6).
- Tolerance noise injected on every forward pass during training.
- **Exit:** across 100 Monte Carlo "virtual boards", held-out score stays within an agreed margin of the ideal network.

### Phase 4 — Circuit design and the Viability Gate (Feb 19 – Mar 11)
- Choose parts on paper (D5, D6, D7) and check terminal voltage limits, wiper resistance, supplies and op-amp offset.
- LTspice: one neuron → full network with the trained weights → Monte Carlo → (stretch) replay sim sensor traces through
  the LTspice net and drive the sim car with its outputs.
- Steering position loop (D4-B) and motor speed stage in LTspice are **not** gate items; they move to Phase 6.
- **Viability Gate checklist:**
  - [ ] Hardware-aware policy completes ≥ 90% of held-out sim mazes under Monte Carlo tolerances
  - [ ] LTspice network matches PyTorch within ±5% of full scale
  - [ ] Every chosen part has a datasheet-based error model in the sim
  - [ ] BOM estimated and under budget
  - [ ] Anay reviews and approves the design

### Phase 5 — RL (Mar 12 – Apr 1)
- REINFORCE, then PPO, by hand (D13). Start from the imitation weights, with hardware-aware layers and randomization on.
- Reward: progress along the centerline, a collision penalty, a near-wall clearance penalty, and a small penalty for jerky steering.
- **Exit:** beats imitation on the held-out set, or a written analysis of why not.

### Phase 6 — Breadboard, real sensors, real car (Mar 12 – Apr 1)
- Buy: car, sensors + spares, weight elements (both types for D5), op-amps, MCU board, spare servo.
- Characterize sensors on cardboard at known distances and angles; measure crosstalk between neighbors; update the sim.
- Breadboard: one neuron with a digipot vs one with an MDAC, then one full layer. Analog PWM steering (D4-A) to get the car moving early.
- Measure the car: wheelbase, steering range, speed vs. voltage. Update the sim and retrain if needed.
- (Stretch) prototype the DIY analog IR sensor (D2-E).

### Phase 7 — PCB (Apr 2 – Apr 29)
- KiCad: power rails, sensor conditioning, network, steering loop, motor stage, MCU header, **a test point on every neuron**.
- Two revisions planned. Bring-up order: power → weight load → each neuron → full board vs. PyTorch.
- Calibration (D14).

### Phase 8 — Car integration and real tuning (Apr 30 – May 27)
- Mount sensors at the sim angles and the board on the car; build mazes including never-seen layouts.
- Failure → reproduce in the sim → retrain → reload. Real data can be used to fine-tune [DECIDED: real data after viability].
- Measure S1–S5.

### Phase 9 — Demo and write-up (May 28 – Jun 15)
- Video: unseen layouts, an oscilloscope on the neuron outputs, the MCU unplugged.
- Write-up: architecture, training, hardware-aware methods, sim-to-real results, lessons learned.

---

## 7. Budget (rough)

| Item | Estimate |
|------|----------|
| RC car (D1-A or B) | $100 – 200 |
| Sensors, 8 + 4 spares (D2-B/C) | $180 – 250 |
| DIY IR parts (stretch) | $30 |
| Weight elements, both types for comparison + board quantity | $200 – 500 |
| Op-amps, passives, H-bridges, MCU board, spare servos | $100 – 200 |
| PCB fab + assembly, 2 revisions | $150 – 400 |
| Batteries, mounts, cardboard, misc. | $50 – 150 |
| **Total** | **~$800 – 1,700**, under $2,000 |

---

## 8. Risks

| # | Risk | Mitigation |
|---|------|-----------|
| R1 | Weight-element tolerance and limits | Divider/ratio circuits (D7), tolerance-aware training, calibration (D14) |
| R2 | Op-amp offsets add up across layers | Low-offset op-amps, bias trim, offsets modeled in training |
| R3 | IR fold-back: very close walls read as far | Recess sensors behind the bumper; short-range sensors on the sides (D2-C); model it |
| R4 | IR sensors interfere with each other | Measure in Phase 6; angle and shield them; model it |
| R5 | Sim-to-real gap | Datasheet noise, domain randomization, real characterization, real-data fine-tune |
| R6 | Reactive network fails in complex mazes | Maze rules (D12), memory study (D11) |
| R7 | RL doesn't converge | Start from imitation weights; imitation policy is the fallback |
| R8 | Schedule slips | Viability Gate checkpoint; re-plan here |

---

## 9. Decision log

| Date | Decision |
|------|----------|
| 2026-12-17 | Analog MLP; MCU only loads weights; digipots (no memristors, for cost) |
| 2026-12-17 | ~8 IR distance sensors; everything analog including conditioning and motor drive; brushed RC car |
| 2026-12-17 | Neuromorphic deferred; optical ruled out |
| 2026-12-17 | Sim first (F1Tenth Gym, 8 beams); real data after viability |
| 2026-12-17 | Imitation learning, then RL |
| 2026-12-17 | Must generalize to unseen cardboard layouts; budget < $2,000; target May–June 2027 |
| 2026-12-17 | Sensors fanned to ±90°; GP2Y0A60SZ front/diagonal + GP2Y0A41SK0F sides (for planning) |
| 2026-12-17 | No differential-drive chassis; exact car chosen at purchase time; sim randomizes 1/16–1/10 car parameters |
| 2026-12-17 | Outputs: steering + speed. Steering: own analog PD loop (D4-B), pending a look at C |
| 2026-12-17 | ReLU (precision rectifier) for now; 8→8→2 start, grow only if needed; network includes memory |
| 2026-12-17 | Own vectorized sim after F1Tenth, written and owned by Anay; maze type A first, then B |
| 2026-12-17 | Board-in-the-loop calibration with MCU ADC (calibration only) |

---

## 10. After this project
- **v2:** drive to a commanded point in a room while avoiding boxes. This needs a bearing-to-goal input. A fully analog
  option: an IR beacon at the goal plus two angled photodiodes give a left/right difference voltage, so it stays analog.
- A neuromorphic/spiking comparison board.

---

## 10b. What viability needs vs. what can wait

The Viability Gate (Phase 4) asks one question: does a network that is constrained like the real circuit still drive unseen mazes in the sim, and does an LTspice model of that circuit match it?

**Needed before or during the sim phases (0–4):**
| Decision | Needed by | Status |
|---|---|---|
| D13 "from scratch" scope | Phase 0 (now) | Decided (step 1 pending) |
| D2 sensor curves, ranges, latency, fan angles (models only, not final parts) | Phase 1 | Decided for planning |
| D1 car parameters (randomized 1/16–1/10, not a model) | Phase 1 | Decided |
| D12 maze type A | Phase 1 | Decided |
| D3 outputs: steering + speed | Phase 2 | Decided |
| D10 imitation expert | Phase 2 (late Jan) | Decided |
| D8 starting size, D11 memory | Phase 2 | Decided (the type of memory is chosen in the sim) |
| D6 activation curve (ReLU) | Phase 3 | Decided |
| D7 signed-weight scheme (sets weight range and step pattern in training) | Phase 3 (early Feb) | Decided: A |
| D5 only as "256 steps ± tolerance" | Phase 3 | Decided as a model |
| Gate thresholds (Phase 4 checklist) | Phase 4 | Proposed |

**Can wait until after the gate:** final car model and availability (D1), exact sensor parts and DIY IR (D2), digipot vs MDAC and the specific part (D5), the steering circuit design (D4; the sim only needs a randomized steering lag), calibration (D14), final S1–S5 numbers, PCB.

---

## 11. Still open

2. **D4**: confirm B after reading about option C.
4. **D13 step 1**: OK the one-evening gradient check instead of the NumPy MLP.
5. **S1–S5** success numbers (Section 1).
6. **At purchase time:** D1 car (compare availability), D5 digipot vs MDAC, final sensor parts.

---

## 12. Key references
- F1Tenth Gym: https://github.com/f1tenth/f1tenth_gym
- Sharp GP2Y0A21YK0F datasheet: https://cdn.sparkfun.com/assets/6/3/5/0/4/GP2Y0A21YK.pdf
- Sharp GP2Y0A60SZ (Pololu): https://www.pololu.com/product/2467
- Sharp GP2Y0A41SK0F (Pololu): https://www.pololu.com/product/2464
- AD5204/AD5206 digipot datasheet: https://www.analog.com/media/en/technical-documentation/data-sheets/ad5204_5206.pdf
- ADI, Choosing the Correct Digipot: https://www.analog.com/media/jp/training-seminars/design-handbooks/Choosing_the_Correct_Digipot.pdf
- ADI AN-1497, bipolar MDAC configuration: https://www.analog.com/en/resources/app-notes/an-1497.html
- ADI AN-1498, MDAC as a programmable gain element: https://www.analog.com/en/resources/app-notes/an-1498.html
