# warp-spacetime-stability-controller

Research code for a control-and-simulation model of "field stability" in a warp-bubble setting. It contains a polymer-corrected controller, a digital-twin layer (state vector, sensor fusion, uncertainty propagation), a causality-check module, and validation scripts.

**Status: simulation prototype.** The controller runs against simulated plants and simulated sensors. It has not been connected to hardware, and the physics it models (warp-bubble metrics and their stability) is theoretical. The performance figures in the older README and the status reports (response times, coherence percentages, amplification factors) are outputs of the author's simulations under chosen parameters. They have not been independently verified.

## Layout

| Area | Location | Notes |
|---|---|---|
| Controller | `src/control/polymer_corrected_controller.py` | `PolymerCorrectedController` and `ControllerParameters` |
| Digital twin | `src/digital_twin/` | State vector, sensor fusion, stochastic evolution, UQ propagation, sensitivity analysis |
| Coupling | `src/coupling/` | Gauge-coupling model |
| Causality | `src/causality/`, `src/causality_preservation.py` | Causality-preservation checks |
| Casimir sensing | `src/casimir_sensor_array.py` | Sensor-array model |
| Validation | `validate_frameworks.py`, `multi_physics_coupling_validation.py`, `benchmark_production_readiness.py` | The last is a benchmark script; its name does not mean the code is production-ready |
| Demo | `examples/stability_control_demo.py` | Simulated control run |
| Tests | `tests/` | Pytest suite |

## Setup

No dependency file is included in this repo. The code uses `numpy` and `scipy`; install them with:

```bash
pip install numpy scipy pytest
```

## Running

```bash
# Simulated control demo
python examples/stability_control_demo.py

# Framework validation
python validate_frameworks.py

# Tests
python -m pytest tests/ -v
```

## Limitations

- The controller is tuned against the simulated plant. Behaviour on a real system would differ and is not characterised here.
- The digital-twin and sensor models use assumed noise levels and correlation structures. UQ results depend on those assumptions.
- Causality checks test the model's own equations. They do not test physical causality.
- Several JSON and Markdown files in the repo are status summaries. Re-run the scripts to check any number you plan to use.

## Licence

This repository does not include a LICENSE file. Ask the author before reusing the code.
