# AnalogAutonomousCar
A completely autonomous car which uses an analog neural network for obstacle avoidance and path planning.

The network runs as an analog circuit on a custom PCB. The only digital part is an MCU that loads the
trained weights into digital potentiometers. The master plan is `PLAN.md` (pull request #1).

## Repository layout

| Folder | What goes there |
|--------|-----------------|
| `sim/` | Simulation: F1Tenth Gym setup with 8 IR-style beams (Phase 0), later the IR sensor model, maze generator and our own vectorized sim (Phase 1) |
| `learn/` | Training code: MLP from scratch, imitation learning, PPO |
| `hw/` | KiCad (`kicad/`), LTspice (`ltspice/`), bill of materials (`bom/`) |
| `firmware/` | MCU code that loads weights and runs calibration |
| `analysis/` | Scripts and notebooks that study results |
| `docs/` | Write-ups and figures |
| `tests/` | `pytest` checks for the sim code |

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # installs F1Tenth Gym at the pinned commit too
pytest                             # quick checks of the sensor setup and scoring helpers
python -m sim.examples.drive_baseline --A 1.6   # one run, saved to its own outputs/runs/<date-time>_.../ folder
python -m sim.examples.sweep_gain               # sweep A, saved to outputs/sweeps/<date-time>/
```

See `sim/README.md` for how the 8 beams are picked and what is still left for Phase 1.
