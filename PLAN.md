# Analog Autonomous Car — Project Plan

> Living reference for the whole project. Update it when a decision is made or changes.
> Last updated: 2026-12-17 · Target finish: May–June 2027

Every item in this plan is tagged:

- **[DECIDED]** — agreed with Anay. Change only by explicit decision.
- **[PROPOSED]** — a suggestion Anay has not rejected. Treat as the default until reviewed.
- **[OPEN]** — needs Anay's answer. Collected in [Section 11](#11-open-questions).

---

## 1. Goal and success criteria

**Goal [DECIDED].** A modified brushed RC car drives autonomously through a maze made of cardboard boxes,
including layouts it has never seen, and **every decision is made by a custom analog neural-network PCBA**.
The only digital part is an MCU that loads the trained weights into digital potentiometers.

**Why.** Learn analog computing for AI inference end to end (ML, circuit design, PCB, sim-to-real),
and produce a flagship resume project.

**Success criteria [PROPOSED — Anay to confirm the numbers]:**

| # | Criterion | Target |
|---|-----------|--------|
| S1 | Completes unseen physical maze layouts (long bends, sharp turns) without touching a wall | ≥ 8 of 10 runs, ≥ 3 different layouts |
| S2 | Signal path sensor → network → actuators is fully analog during driving | MCU idle or unplugged while driving |
| S3 | Network trained by Anay with own PyTorch code, every line understood | Code walkthrough possible without notes |
| S4 | Sim policy and hardware board agree | Board output within ±5% of full scale of PyTorch output across test inputs |
| S5 | Documented and demoable | README, write-up, demo video, schematics, training code |

**Ground rules [DECIDED]:** no part is ruled out for being hard; no purchases until the simulator shows the
idea is viable (Viability Gate, Phase 4); budget under ~$2,000; Anay approves every important design step,
while premade tool setup can be skipped.

---

## 2. System overview

```
 8 × IR distance sensors ──► analog conditioning ──► Layer 1 ──► activation ──► Layer 2 ──► steering actuator
  (analog voltage out)       (filter, offset,       (digipot     (diode /      (digipot      drive motor
                              gain, buffer)          weights +    transistor)   weights +
                                                     summing                    summing
                                                     op-amps)                   op-amps)
                                    ▲
                    MCU ─ SPI ─► digipots   (loads weights once at power-up, then idle)
```

| Block | Implementation | Status |
|-------|----------------|--------|
| Sensors | ~8 front-facing IR distance sensors (e.g. Sharp GP2Y0A21YK0F, 10–80 cm, analog out) | ~8 IR [DECIDED]; part [OPEN Q2] |
| Conditioning | Op-amp RC filters, offset and gain, buffers | All analog [DECIDED] |
| Weights | Digital potentiometers, 256 taps, loaded over SPI | Digipots, no memristors [DECIDED] |
| Neurons | Op-amp summing amplifiers | Analog MLP [DECIDED] |
| Activation | Diode or transistor nonlinearity | [OPEN Q6] |
| Outputs | Steering, and possibly speed | [OPEN Q3] |
| Actuators | Analog drive of steering and brushed motor | All analog [DECIDED]; method [OPEN Q4] |
| Training | Own PyTorch code, imitation learning then RL | [DECIDED] |

**Not in scope for v1 [DECIDED]:** memristors (cost), neuromorphic/spiking hardware (after this project),
optical computing (impractical), "drive to a point" navigation (v2).

---

## 3. Phase map and timeline

Roughly 26 weeks from mid-December 2026 to mid-June 2027. Dates are targets, not promises.

| Phase | Weeks | Dates (target) | Output |
|-------|-------|----------------|--------|
| 0. Foundations | 2 | Dec 17 – Dec 31 | F1Tenth Gym running, 8-beam baseline controller, NN-from-scratch exercises |
| 1. Realistic simulator | 3 | Jan 1 – Jan 21 | IR sensor model, random maze generator, rescaled car, evaluation harness |
| 2. Imitation learning | 2 | Jan 22 – Feb 4 | First trained MLP that drives held-out mazes in sim |
| 3. Hardware-aware network | 2 | Feb 5 – Feb 18 | Network that survives quantization, tolerances, clipping, analog activation |
| 4. Circuit design + **Viability Gate** | 3 | Feb 19 – Mar 11 | LTspice network matching PyTorch; go/no-go to buy parts |
| 5. RL fine-tuning | 3 | Mar 12 – Apr 1 (parallel with 6) | PPO-trained policy that beats the imitation policy |
| 6. Breadboard + real sensors | 3 | Mar 12 – Apr 1 | One working analog neuron/layer, real sensor data fed back into sim |
| 7. PCB design, fab, bring-up | 4 | Apr 2 – Apr 29 | Assembled, calibrated network PCBA |
| 8. Car integration + real-world tuning | 4 | Apr 30 – May 27 | Car driving real cardboard mazes |
| 9. Demo + write-up | 2–3 | May 28 – Jun 15 | Video, write-up, repo cleanup |

Slack is built into Phases 8–9. If a phase slips by more than a week, re-plan here rather than silently
compressing later phases.

---

## 4. Phase details

### Phase 0 — Foundations (Dec 17 – Dec 31)

**0.1 Repo structure [PROPOSED]**

```
sim/        simulator wrapper, IR model, maze generator, vehicle params
learn/      PyTorch models, imitation, RL, hardware-aware layers
hw/         KiCad projects, LTspice files, BOM, datasheets/ notes
firmware/   MCU weight loader
analysis/   notebooks, plots, Monte Carlo results
docs/       design notes, decision log, write-up
```

**0.2 F1Tenth Gym setup [DECIDED: use F1Tenth Gym].** Premade tool setup, can be fast-tracked.
- The upstream repo (`f1tenth/f1tenth_gym`) has had API changes (old `gym` vs newer `gymnasium` interface,
  v1.0 development branch). **Pin one exact commit** in `requirements.txt` and record it here.
- Default lidar: 1080 beams over ~270°. We pick 8 beam indices whose angles match the planned IR sensor
  mounting angles, then pass them through the IR sensor model (Phase 1).

**0.3 Baseline controller [DECIDED].** Hand-written policy, e.g. `steering = A * (d_right − d_left)` using the
8 beams, with constant speed. Purpose: confirm the sim, the beam selection and the evaluation loop work,
and give a baseline score that every learned policy must beat.

**0.4 Neural-network fundamentals [PROPOSED].** Anay wants to build the network from scratch and understand
every detail. Suggested ladder, each step small:
1. A 2-layer MLP in **NumPy with hand-derived backprop** on a toy regression (understand gradients).
2. The same in **PyTorch tensors + autograd**, without `nn.Linear` (own weight tensors, own layer class).
3. Training loop, loss, optimizer (write SGD by hand once, then use `torch.optim.Adam`).
4. Later phases add custom hardware-aware layers on top of this same code.

**Exit criteria:** sim runs; baseline drives a simple track; MLP-from-scratch fits a toy function and Anay can
explain every line.

### Phase 1 — Realistic simulator (Jan 1 – Jan 21)

The sim is only useful if it lies in the same ways the hardware will. [PROPOSED unless marked]

**1.1 IR sensor model.** Replace ideal lidar distance with what an IR sensor actually outputs:
- **Nonlinear voltage curve** (roughly inverse of distance; for the GP2Y0A21: ~0.4 V at 80 cm to ~3.1 V at 10 cm).
  The network sees voltage, not distance, exactly as the hardware will.
- **Fold-back below minimum range**: below ~10 cm the output voltage *drops* again, so a very close wall looks
  far away. Model it, and handle it physically (mount sensors ≥ 10 cm behind the bumper) — see Risk R3.
- **Max range clipping**, **beam cone** (several lidar rays averaged per sensor), **update latency**
  (~38 ms ± 10 ms per datasheet), **noise**, and **part-to-part spread** of the curve.
- **[DECIDED]** Error numbers come from datasheets of the chosen parts (sensor, op-amps, digipots, resistors),
  injected into the sim, and the network is trained in that noisy environment.

**1.2 Random maze generator.** Produce F1Tenth-compatible map images (PNG + YAML) of box-like walls with long
bends, sharp turns, varying corridor widths. Split into **training layouts** and **held-out test layouts** that
are never trained on — the measure of generalization to unseen mazes **[DECIDED requirement]**.
Maze topology depends on [OPEN Q9].

**1.3 Vehicle model.** Rescale F1Tenth's 1/10-scale single-track model (wheelbase, max steer, max speed, mass)
to the chosen RC car [OPEN Q1]. Measure real values once the car is bought and update.

**1.4 Domain randomization.** Each episode samples sensor curves, noise, latency, friction and speed within
datasheet ranges, so the policy does not overfit to one "perfect" car.

**1.5 Evaluation harness.** One script that runs any policy on N held-out mazes × M random seeds and reports:
completion rate, collisions, mean speed, minimum wall clearance. Every later result is reported with it.

**Exit criteria:** baseline controller re-evaluated with the realistic sensor model; numbers logged.

### Phase 2 — Imitation learning (Jan 22 – Feb 4)

**Why imitation first, honestly assessed [DECIDED: imitation then RL].** Anay's reason is exposure to two ML
methods; if that were the only benefit, RL alone would be preferred. It is more than that:
- It is **supervised learning** (the foundation of most ML): datasets, train/val split, loss, overfitting.
- It teaches **distribution shift**: a cloned policy drifts into states the expert never visited and crashes.
  Fixing it with **DAgger** is a real, distinct concept.
- It gives a **working network weeks earlier**, which unblocks hardware design (Phases 3–4) while RL is still
  being tuned.
- It gives RL a **good starting point**; PPO from random weights on a tiny, noisy network can be slow and finicky.

So both stay. Imitation is time-boxed to two weeks so it does not delay RL.

**Steps:**
1. Choose the **expert** [OPEN Q10]: the hand-written controller, or a "privileged" planner that sees the whole
   map (better driving than any 8-sensor policy, so the student learns behavior it can't derive itself).
2. Record (8 sensor voltages → steering [, speed]) pairs over many training mazes.
3. Train the from-scratch MLP (behavior cloning, MSE loss).
4. Evaluate on held-out mazes; observe failures from distribution shift.
5. Implement **DAgger**; re-evaluate.
6. **Network size study**: find the smallest hidden layer that still works (e.g. 8→4→1 up to 8→16→2).
   Every weight is a physical digipot channel, so smaller is cheaper and easier to calibrate.

**Exit criteria:** an MLP beats the baseline controller on held-out mazes; chosen network size recorded here.

### Phase 3 — Hardware-aware network (Feb 5 – Feb 18)

Make the PyTorch model behave like the circuit, so the trained weights still work on the board. [PROPOSED]
- **Weight quantization**: 256 levels (or 1024 if 10-bit digipots are chosen) using a straight-through estimator.
- **Signed weights**: model whatever circuit trick is used (see Phase 4.2) including its range limits.
- **Rail clipping**: hidden and output voltages saturate at the op-amp rails.
- **Analog activation**: replace ReLU with the measured/simulated curve of the diode or transistor circuit.
- **Component tolerance noise**: at each forward pass, perturb weights/gains by datasheet tolerances
  (noise-aware training), so the network is robust to the parts actually soldered.
- **Offsets**: per-neuron op-amp input offset voltage.

**Exit criteria:** under 100 Monte Carlo "virtual boards" (random tolerances), the policy still meets its
held-out maze score within an agreed margin.

### Phase 4 — Circuit design and the Viability Gate (Feb 19 – Mar 11)

**4.1 Part selection [OPEN Q5, Q7].** Key constraints to check against datasheets:
- Digipot **terminal voltage limits** (many only allow 0–5 V, or ±2.5 V on dual supply); signals must stay
  inside them. Higher-voltage parts exist (e.g. ±15 V, 10-bit) at higher cost.
- Digipot **end-to-end resistance tolerance** is poor (often ±20–30%), but **ratio** (wiper position) accuracy is
  good, so prefer circuits that use the digipot as a **voltage divider**, not as an absolute resistor.
- Wiper resistance, bandwidth (plenty here: the car needs only ~10–100 Hz), and whether settings survive power-off.
- Op-amps: rail-to-rail, low offset, enough channels per package.

**4.2 Neuron circuit.** Each neuron = weighted sum + bias + activation. Candidate signed-weight approaches
(choose with Anay):
- Digipot divider between +x and −x (inverted copy of each input) → weight from −1 to +1 in 256 steps.
- Separate positive and negative summing branches subtracted by a difference amplifier.

**4.3 LTspice verification.**
1. Simulate one neuron; sweep inputs; compare to PyTorch.
2. Simulate the full network with the trained weights; compare outputs to PyTorch over the test-input set.
3. **Monte Carlo** with real tolerances.
4. **Closed loop (stretch)**: feed recorded sim sensor traces through the LTspice net and replay outputs in
   the sim to confirm the car still drives.

**4.4 Actuator interface [OPEN Q4].** Hobby steering servos expect a pulse-width signal. Analog options:
(a) generate the pulse width with a ramp + comparator (analog PWM), or
(b) remove the servo electronics and close an analog position loop around the steering motor + pot (more work,
more impressive). Drive motor: comparator-based PWM into an H-bridge or a linear stage.

**4.5 Viability Gate — go/no-go to buy parts [PROPOSED criteria]:**
- [ ] Hardware-aware network completes ≥ 90% of held-out sim mazes under Monte Carlo tolerances.
- [ ] LTspice full-network output matches PyTorch within ±5% of full scale.
- [ ] Every chosen part has a datasheet-backed error model in the sim.
- [ ] BOM estimated and under budget.
- [ ] Anay reviews and approves the full design.

If the gate fails: fix the weakest link (bigger net, better parts, more robust training) and repeat Phases 3–4.

### Phase 5 — RL fine-tuning (Mar 12 – Apr 1, parallel with Phase 6)

**[DECIDED: RL after imitation.]** [PROPOSED details]
1. Implement **REINFORCE** by hand to understand policy gradients.
2. Implement **PPO** by hand (own code, not Stable-Baselines) — the standard method for this kind of task.
3. Reward design: progress along the corridor, penalty for collision and near-wall clearance, small penalty
   for jerky steering.
4. Start from the imitation weights; keep all hardware-aware layers and domain randomization on.
5. Compare against the imitation policy on the same held-out mazes.

**Exit criteria:** RL policy beats the imitation policy, or a written explanation of why not (also a valid result).

### Phase 6 — Breadboard and real sensors (Mar 12 – Apr 1)

Parts are bought only after the Viability Gate.
- Buy the RC car, sensors (+ spares), digipots, op-amps, an MCU board.
- **Characterize real sensors** on cardboard at known distances; compare to the datasheet; update the sim.
- Measure crosstalk between adjacent IR sensors (Risk R4).
- Breadboard one neuron, then one full layer; compare to LTspice and PyTorch.
- Measure the real car: wheelbase, steering limits, speed vs. throttle; update the sim and retrain if needed.

### Phase 7 — PCB design, fab, bring-up (Apr 2 – Apr 29)

- KiCad schematic + layout: power (split rails if needed), sensor conditioning, network, actuator drivers,
  MCU header for weight loading, **test points on every neuron output**.
- Plan for **two board revisions**.
- Bring-up: power → MCU loads weights → verify each neuron → full board vs. PyTorch.
- **Calibration [OPEN Q8]**: measure the real board's transfer function and fine-tune the weights in PyTorch to
  match this specific board ("hardware-in-the-loop" correction). This is a highly impressive step and fixes
  tolerance errors that training alone can't.

### Phase 8 — Car integration and real-world tuning (Apr 30 – May 27)

- Mount sensors at the sim angles; mount the board; wire actuators.
- Build cardboard mazes, including layouts never used in tuning.
- Log failures, reproduce them in the sim, retrain, reload weights. Real data collected here can be used to
  fine-tune (Anay's plan: real data after viability).
- Measure success criteria S1–S5.

### Phase 9 — Demo and write-up (May 28 – Jun 15)

- Demo video: unseen layouts, oscilloscope on neuron outputs, MCU visibly idle.
- Write-up: architecture, training, hardware-aware methods, sim-to-real results, lessons.
- Clean repo with reproducible training and LTspice files.

---

## 5. Budget (rough, verify prices at purchase time)

| Item | Estimate |
|------|----------|
| Brushed RC car (1/10 or 1/16 scale) | $100 – 300 |
| IR sensors (8 + spares) | $100 – 200 |
| Digipots (depends on network size and channel count) | $100 – 400 |
| Op-amps, passives, connectors, MCU board | $100 – 200 |
| PCB fab + assembly, 2 revisions | $150 – 400 |
| Batteries, mounts, cardboard, misc | $50 – 150 |
| **Total** | **~$600 – 1,650** (under the ~$2,000 limit) |

---

## 6. Risks and mitigations

| # | Risk | Mitigation |
|---|------|-----------|
| R1 | Digipot tolerance/limits break weight accuracy | Divider-mode circuits, tolerance-aware training, board calibration |
| R2 | Op-amp offsets accumulate across layers | Low-offset parts, bias trims, offsets modeled in training |
| R3 | IR fold-back below min range makes close walls look far | Recess sensors, model fold-back in sim, consider short-range sensors on the sides |
| R4 | IR sensors interfere with each other | Measure in Phase 6; angle/shield sensors; model it in sim |
| R5 | Sim-to-real gap | Datasheet-based noise, domain randomization, real sensor/car characterization, real-data fine-tune |
| R6 | Reactive network can't solve mazes with dead ends | Define maze rules (Q9); train wall-following behavior |
| R7 | RL doesn't converge on tiny noisy net | Start from imitation weights; imitation policy is a fallback |
| R8 | Schedule slip | Viability Gate is the main checkpoint; re-plan here if a phase slips > 1 week |

---

## 7. Decision log

| Date | Decision |
|------|----------|
| 2026-12-17 | Analog MLP with digipot weights; MCU only loads weights |
| 2026-12-17 | ~8 front IR distance sensors; everything analog including conditioning and motor drive |
| 2026-12-17 | No memristors (cost); neuromorphic deferred until after this project; optical ruled out |
| 2026-12-17 | Simulator first (F1Tenth Gym, 8 lidar beams as IR sensors); real data after viability |
| 2026-12-17 | Imitation learning, then RL (exposure to two methods; RL preferred if imitation adds nothing) |
| 2026-12-17 | Must generalize to unseen cardboard maze layouts |
| 2026-12-17 | Budget < ~$2,000, no purchases before viability; target May–June 2027 |

---

## 8. v2 (after this project)

Drive to a commanded point in a room while avoiding boxes. Needs a sense of "where the point is"
(e.g. odometry, a beacon, or a bearing sensor) as an extra network input. Neuromorphic/spiking comparison
board is also a candidate follow-up.

---

## 9. How we work

- Anay must understand every important step. Claude explains, Anay approves; premade tool setup can be fast-tracked.
- No silent assumptions: anything not agreed goes into Section 11 first.
- Every phase ends with its exit criteria checked and results logged in `docs/`.

---

## 10. Key references

- F1Tenth Gym: https://github.com/f1tenth/f1tenth_gym
- Sharp GP2Y0A21YK0F datasheet: https://cdn.sparkfun.com/assets/6/3/5/0/4/GP2Y0A21YK.pdf
- AD5204/AD5206 digipot datasheet: https://www.analog.com/media/en/technical-documentation/data-sheets/ad5204_5206.pdf
- ADI "Choosing the Correct Digipot": https://www.analog.com/media/jp/training-seminars/design-handbooks/Choosing_the_Correct_Digipot.pdf

---

## 11. Open questions

Each needs Anay's answer. Defaults are suggestions only.

| # | Question | Suggested default | Needed by |
|---|----------|-------------------|-----------|
| Q1 | Which RC car / scale? (sets maze size, speed, sensor range) | 1/10 or 1/16 brushed car with a separate steering servo | Phase 1 |
| Q2 | Which IR sensor part? Is a sensor module with internal electronics but analog output acceptable as "analog"? | GP2Y0A21YK0F (10–80 cm); yes, treat as sensor | Phase 1 |
| Q3 | Network outputs: steering only (fixed analog throttle) or steering + speed? | Steering + speed (more impressive); steering-only as fallback | Phase 2 |
| Q4 | Steering: keep stock servo with analog-generated PWM, or replace with an analog position loop? | Analog PWM first; position loop as stretch | Phase 4 |
| Q5 | Network size/topology | Decided by Phase 2 size study | Phase 2 |
| Q6 | Activation circuit: diode ReLU-like, or transistor differential-pair tanh-like? | Compare in LTspice | Phase 3 |
| Q7 | Digipot family (8-bit vs 10-bit, voltage range, volatile vs non-volatile) | Choose after Q5 | Phase 4 |
| Q8 | During calibration only (not driving), may the MCU read board outputs with its ADC? | Yes, as test equipment only | Phase 7 |
| Q9 | Maze rules: one continuous path (no dead ends), or real maze with branches the car must solve? | Continuous path with branches handled by wall-following | Phase 1 |
| Q10 | Imitation expert: hand-written controller or privileged full-map planner? | Privileged planner | Phase 2 |
| Q11 | Confirm the success-criteria numbers in Section 1 | As written | Phase 0 |
| Q12 | Corridor width / maze size you can physically build | ~2–3× car width | Phase 1 |
