# Submarine navigation in simulation

A submarine crosses a 100 m arena with currents, a charted map and three obstacles that are not on the chart.
It builds a sonar map, corrects its position drift against the chart, plans a route and picks each action
by simulating candidate manoeuvres (predictive control).

## Install and run

```bash
pip install -r requirements.txt
python scripts/evaluate.py --worlds 8     # quick check, not a result
python scripts/evaluate.py                # full evaluation
python scripts/plot_routes.py
pip install pytest && pytest              # tests
```

## Results

Success rate on 200 worlds per cell, chart + sonar, 95% bootstrap interval:

| Noise | Fresh worlds (seeds 400000+) | Phase 10 test worlds (seeds 300000+) |
|---|---|---|
| none | 96.0% (93.0–98.5) | 94.5% (91.0–97.5) |
| low  | 94.0% (90.5–97.0) | 94.0% (90.5–97.0) |
| high | 90.5% (86.0–94.5) | 86.5% (81.5–91.0) |

With the Phase 10 prediction network added (fresh worlds): 95.5% / 94.0% / 86.5%.
**The predictor did not improve success** with this controller. It was trained on trajectories from the
earlier evolved driver, which may be why; this has not been tested.

## Limitations

* Simulation only, 2-D, circular obstacles.
* The controller's sonar mapping and drift filter are given the true noise levels.
* Settings were tuned on seeds 50000–50191. Test-world scores had been seen before the last change,
  so prefer the fresh-world column.
* The controller is hand-designed; it replaces the evolved driver of earlier phases.
* Sensor noise is seeded per batch, so keep the batch size of 32 to reproduce the numbers.
* Predictor training code is not part of this repository.

## Layout

| Path | Content |
|---|---|
| `subnav/config.py` | world, noise and controller settings |
| `subnav/worlds.py` | seeded world generation |
| `subnav/sensors.py` | sonar, current, beam filter |
| `subnav/localization.py` | drift correction |
| `subnav/mapping.py` | occupancy and clearance maps |
| `subnav/planning.py` | global route |
| `subnav/controller.py` | predictive controller |
| `subnav/simulator.py` | closed loop |
| `subnav/predictor.py` | optional network (PyTorch) |
