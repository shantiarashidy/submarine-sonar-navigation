"""Success rates with 95% bootstrap intervals; optional paired comparison with the predictor.

    python scripts/evaluate.py
    python scripts/evaluate.py --weights weights/predictor.pt
    python scripts/evaluate.py --worlds 8          # quick check, not a result
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from subnav import evaluate  # noqa: E402

SETS = {"fresh": 400_000, "phase10_test": 300_000}


def interval(x):
    idx = np.random.default_rng(0).integers(0, len(x), (4000, len(x)))
    return x.mean(), *np.quantile(x[idx].mean(1), [.025, .975])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worlds", type=int, default=200)
    ap.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    ap.add_argument("--noise", nargs="+", choices=["none", "low", "high"], default=["none", "low", "high"])
    ap.add_argument("--weights", help="predictor weights; adds the 'net' arm (needs PyTorch)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    predict = None
    if args.weights:
        from subnav.predictor import load_predictor
        predict = load_predictor(args.weights)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.sets:
        seeds = list(range(SETS[name], SETS[name] + args.worlds))
        for noise in args.noise:
            wins = {}
            for source in ["sensed"] + (["net"] if predict else []):
                r = evaluate(seeds, source=source, noise=noise, predict=predict)
                wins[source] = r["success"].astype(float)
                m, lo, hi = interval(wins[source])
                rows.append(dict(worlds=name, noise=noise, source=source, success=m,
                                 ci_low=lo, ci_high=hi, crash=r["crash"].mean()))
                print(f"{name:13s} {noise:5s} {source:7s} success {m:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)
            if predict:
                m, lo, hi = interval(wins["net"] - wins["sensed"])
                print(f"{name:13s} {noise:5s} paired net - sensed: {100*m:+.1f} points [{100*lo:+.1f}, {100*hi:+.1f}]")
            with open(out / "results.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
