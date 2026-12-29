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

## Pretrained models

| File | Content |
|---|---|
| `weights/predictor.pt` | pretrained obstacle predictor (132,393 parameters) |
| `weights/P9_oracle_finetuned.npy` | fine-tuned driver used in the Phase 10 setup |
| `weights/p9/P9_oracle_s*.npy` | Phase 9 driver weights, needed for retraining |

## Retraining the model

```bash
pip install -r requirements-train.txt
python training/train.py --quick --out results_quick   # check that it runs; results are meaningless
python training/train.py                               # full training, then the test
```

Needs the Phase 9 weights in `weights/p9/` (or pass `--p9-dir`). The script

1. picks the best Phase 9 driver on validation worlds (seeds 50000+),
2. fine-tunes a copy of it (CMA-ES, 150 generations),
3. trains the predictor with the driver frozen (10 iterations; data from seeds 1000000+),
4. tests on 200 unseen worlds (seeds 300000+).

Outputs go to `results_10/`: `predictor.pt`, `P9_oracle_finetuned.npy`, `results.csv`.
To use a new predictor, copy it to `weights/predictor.pt`.
Results may differ slightly between machines.

## Testing the model

**With the original evolved driver** (the setup it was trained in; also needs the Phase 9 weights in `weights/p9/`):

```bash
mkdir -p results_10
cp weights/predictor.pt weights/P9_oracle_finetuned.npy results_10/
python training/train.py --test-only
```

**With the new predictive controller**, with and without the predictor on the same worlds:

```bash
python scripts/evaluate.py --weights weights/predictor.pt
```

This prints success rates with 95% intervals and the paired difference, and writes `results/results.csv`.
Add `--worlds 8` for a quick check.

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

## Saved results

* `docs/phase10/`: results table and figures for the evolved driver.
* `docs/phase11/`: results table and route plot for the predictive controller (without predictor).

![Routes with the predictive controller](docs/phase11/routes.png)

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
| `training/train.py` | original Phase 10 training and test |
