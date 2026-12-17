# Analog Autonomous Car — Project Plan (v2)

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

### D1 — Which RC car? [RECOMMENDED: 1/16 brushed with a standard-size servo, or a Tamiya TT-02 kit]

Car size sets everything else: maze size, corridor width, sensor range and turning radius. A smaller car means a maze
you can actually build in a room and sensors that work at their best range.

| Option | Scale / approx. price | Pros | Cons |
|--------|----------------------|------|------|
| **A. 1/16 brushed "Donkey Car"-class truck** (e.g. Exceed Magnet / HSP 94186-type) | 1/16, ~$100–150 | Small turning circle (~1 m); maze fits a living room; standard 3-wire servo and plain brushed ESC; big hobby community uses these for autonomy | Cheaper build quality; parts vary by seller |
| **B. Tamiya TT-02 kit** | 1/10 touring, ~$120–200 + servo/radio | You build it yourself, so you know every part; separate standard servo; 540 brushed motor; parts available for decades | 1/10 needs wider corridors (~80–100 cm); low ground clearance (fine indoors) |
| **C. Traxxas Slash 2WD brushed** | 1/10, ~$300 | Very durable; brushed XL-5 ESC | Large turning circle (~1.5–2 m), so the maze gets big; ESC is digital (you'd replace it anyway) |
| **D. Differential-drive robot chassis** (two DC motors, no steering) | ~$50–100 | Simplest fully analog actuation: two network outputs drive two motors directly; turns in place | Not a "car", so it loses some of the story; easier problem |

**Claude's pick: A.** Tighter turns and a buildable maze matter more than build quality here. Pick B if you want the
build to be part of the learning. Avoid C because of the turning circle. D is a fallback only.

### D2 — Which distance sensor? [RECOMMENDED: Sharp GP2Y0A60SZ for v1, DIY analog IR as the stretch goal]

| Option | Range / speed / price | Pros | Cons |
|--------|----------------------|------|------|
| **A. Sharp GP2Y0A21YK0F** | 10–80 cm, ~26 Hz (38 ± 10 ms), ~$13 | Classic, well documented, cheap | Slow: at 1 m/s the car moves ~4 cm per reading; output spikes from internal pulsing need filtering |
| **B. Sharp GP2Y0A60SZ** (Pololu carrier) | 10–150 cm, ~60 Hz, ~$15–20 | Over twice as fast, longer range, smaller | Same internal-processing "black box" as A |
| **C. Sharp GP2Y0A41SK0F** | 4–30 cm, ~$13 | Short minimum range: good for the ±90° side sensors close to walls | Too short to see far ahead |
| **D. MaxBotix LV-EZ ultrasonic (analog out)** | up to ~6 m, ~20 Hz, ~$30 | Not affected by color | Wide beam; several sensors interfere unless triggered in sequence (a timing scheme); slow; costly |
| **E. DIY analog IR rangefinder** (modulated IR LED + photodiode + analog lock-in demodulator) | 5–60 cm (tunable), fast, ~$5/ch | **Truly analog with no black box.** Rejects room light by design. The network learns the curve itself. Strong talking point | Measures reflected brightness, so dark tape or printing on a box reads as "farther"; a real design project of its own |

**About "everything analog":** Sharp modules output an analog voltage, but inside they have an oscillator and a
signal-processing chip. Claude suggests treating a sensor module as a sensor (like a photodiode), but it's your call.
If you want purity, E answers it.

**Claude's pick: B (forward and diagonal) plus C on the ±90° sides for v1.** Then design E in parallel
during Phase 6 and swap it in if it works. Using cardboard boxes of one kind helps E a lot.

### D3 — Network outputs [RECOMMENDED: steering + speed]
- **Steering only, fixed speed.** Simplest; the network can't slow down for a sharp corner.
- **Steering + speed (recommended).** The network learns to brake into corners. It costs one more output neuron (~9 more weights).
  Clamp the speed range in hardware so the car can't run away.
- **Left and right motor voltages.** Only with a differential-drive chassis (D1-D).

### D4 — Steering actuator [RECOMMENDED: analog position loop]
| Option | Truly analog? | Effort | Notes |
|--------|---------------|--------|-------|
| A. Stock servo + analog PWM (ramp + comparator) | Mostly; the servo's own chip is digital | Low | Quickest path to driving |
| **B. Servo motor + pot, own analog PD loop** | **Yes** | Medium | Recommended. A classic control problem, and LTspice-simulatable |
| C. Voice-coil / direct DC steering | Yes | High | Not worth it |

Plan: build A first on the breadboard so the car can move early, then replace it with B on the PCB.

### D5 — Weight element [DECIDED: digipots; RECOMMENDED: compare with MDACs on the breadboard]
| Option | Resolution | Accuracy | Signed weights | Cost / weight | Notes |
|--------|-----------|----------|----------------|---------------|-------|
| **Digipot, 8-bit, multi-channel** (e.g. AD5204/AD5206, 4–6 ch) | 256 | End-to-end R ±20–30%, but ratio good | Needs inverted input (D7) | ~$2 | Dual ±2.5 V supply limits the signal swing |
| **Digipot, 10-bit, high voltage** (e.g. AD5292-class) | 1024 | Better tolerance; ±15 V swing | Same | ~$4–6 | Fewer channels per chip, so more chips |
| **Digipot, non-volatile** (e.g. MCP4361-class) | 256 | Similar | Same | ~$2 | Keeps weights with no MCU at all after programming. **Great for S2** |
| **MDAC** (e.g. AD5426/AD5443, DAC8043-class) | 8–12 bit | Ratio ±1 LSB | **Native, with bipolar config** | ~$4–8 + an op-amp | Most accurate; more op-amps |

**Claude's lean:** non-volatile digipots would let you physically remove the MCU after programming, which is a
powerful demo for S2. Decide after the breadboard comparison.

### D6 — Activation circuit [DISCUSS: decide in LTspice]
| Option | Shape | Pros | Cons |
|--------|-------|------|------|
| **Precision rectifier (op-amp + diode)** | Clean ReLU | Accurate; temperature effects mostly cancelled | One more op-amp per neuron |
| Plain diode clamp | Soft knee | Cheapest | Knee drifts ~−2 mV/°C; soft and temperature dependent |
| BJT differential pair | tanh | Elegant and "physics does the math"; gives negative outputs | Gain depends on temperature (kT/q); needs matched transistors |
| Op-amp saturation | Hard tanh | Free | Slow recovery from saturation; rails vary with battery |

Claude leans to the **precision rectifier for v1** and the **differential pair as an experiment**, because it is the
more impressive "physics computes" story. Whatever is chosen, its **measured** curve goes into training (Phase 3).

### D7 — Signed weights [RECOMMENDED: inverted input + divider]
- **A (recommended): one inverting buffer per input, so ±x both exist; a digipot as a divider between +x and −x gives the weight w ∈ [−1, +1]
  in 256 steps.** One digipot channel per weight, plus 8 inverters total. Uses the digipot ratio, which is accurate, not the absolute resistance.
- B: separate positive and negative branches subtracted by a difference amp. Uses 2 channels per weight. Worse.
- C: MDAC in bipolar mode (if D5 goes that way).

### D8 — Network size [DISCUSS: decide with the Phase 2 size study]
Every weight is a physical part, so size directly sets cost, board area and calibration effort.

| Network | Weights + biases | Notes |
|---------|------------------|-------|
| 8 → 4 → 2 | 46 | Probably too small for corners; test it |
| **8 → 8 → 2** | **90** | Claude's starting guess |
| 8 → 16 → 2 | 178 | Upper bound; board gets large |
| 8 → 8 → 8 → 2 | 162 | Only if one hidden layer clearly fails |

### D9 — Simulator [DECIDED: F1Tenth Gym first; RECOMMENDED: add our own vectorized sim]
See 2.3. F1Tenth Gym (pin one commit; its API changed across versions) for Phase 0, then our own PyTorch sim
validated against it for training.

### D10 — Imitation expert [RECOMMENDED: pure pursuit on the maze's known centerline]
| Expert | Pros | Cons |
|--------|------|------|
| Hand-written `A*(R−L)` controller | Already exists | The student can never beat its teacher; it inherits its flaws |
| **Pure pursuit on the centerline** (the maze generator knows the true path) | Smooth, near-ideal driving; easy since the generator produces the centerline; it's a real robotics algorithm to learn | The expert sees "the future" the sensors can't, so some behavior can't be copied (this is fine and is exactly what RL then improves) |
| Human driving with a gamepad in the sim | Fun; natural behavior | Noisy, slow to collect |

### D11 — Memory in the network [DISCUSS: test in sim]
See 2.4. Compare the MLP against MLP + low-pass inputs against MLP + one leaky recurrent neuron on the same held-out mazes.

### D12 — Maze rules [RECOMMENDED: a single path with no dead ends for S1; branches as a stretch]
| Maze type | What the car must do | Feasible with a reactive network? |
|-----------|----------------------|-----------------------------------|
| **A. One continuous path (like a track with bends and 90° corners)** | Never hit a wall | Yes. Recommended for S1 |
| B. Branches and dead ends, goal = reach the exit | Choose a branch, escape dead ends | Only with a wall-following rule (e.g. always keep the left wall); dead ends need a U-turn, which a car with a 1 m turning circle can't do in a narrow corridor |
| C. Open room with scattered boxes | Wander without crashing | Yes, but it is less impressive than a maze and overlaps with v2 |

**Recommendation:** A for the main goal, with corridor width about 2.5× the car's width. If time allows, add B with
a learned left-wall-following preference and **wide dead ends** the car can turn around in.

### D13 — How "from scratch" [RECOMMENDED]
| Part | Plan |
|------|------|
| MLP + backprop | NumPy with hand-derived gradients first, then PyTorch tensors + autograd with your own layer class (no `nn.Linear`) |
| Optimizer | Write SGD with momentum by hand once, then use `torch.optim.Adam` (understanding it fully) |
| Imitation + DAgger | Own code |
| RL | REINFORCE by hand, then PPO by hand. No Stable-Baselines. Use CleanRL's single-file PPO only as a reference to check against |

### D14 — Calibration [RECOMMENDED: board-in-the-loop fine-tuning]
After the PCB is built, sweep known test inputs, measure every neuron output, fit a per-board model
(gain error, offset, activation curve per neuron) and fine-tune the weights in PyTorch against that model.
The measurement needs something to read voltages: **either the MCU's ADC (used only during calibration, then disconnected) or
a USB oscilloscope/DAQ**. Claude recommends the MCU ADC because it can be automated; it is never in the loop while driving.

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
- Steering position loop (D4-B) in LTspice; motor speed stage.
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

---

## 10. After this project
- **v2:** drive to a commanded point in a room while avoiding boxes. This needs a bearing-to-goal input. A fully analog
  option: an IR beacon at the goal plus two angled photodiodes give a left/right difference voltage, so it stays analog.
- A neuromorphic/spiking comparison board.

---

## 11. Decisions needed first (for Phases 0–1)

1. **D1 Car**: Claude suggests a 1/16 Donkey-Car-class truck (or a TT-02 kit if you want to build it).
2. **D2 Sensors + the "analog purity" question**: Claude suggests GP2Y0A60SZ forward with GP2Y0A41 on the sides, with the DIY analog IR as a stretch.
3. **D12 Maze rules**: Claude suggests a single continuous path for S1.
4. **2.2 Sensor fan**: ±90° coverage instead of front-only.
5. **2.3 Own vectorized sim** alongside F1Tenth Gym.
6. **S1–S5** success numbers.

The other decisions (D3–D11, D13, D14) can wait until their phase.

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
