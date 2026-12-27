"""Plot the routes of the first six fresh worlds."""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from subnav import simulate  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--noise", choices=["none", "low", "high"], default="low")
    ap.add_argument("--out", default="results/routes.png")
    args = ap.parse_args()

    seeds, trace = list(range(400_000, 400_006)), {}
    res = simulate(seeds, noise=args.noise, trace=trace)
    fig, axes = plt.subplots(2, 3, figsize=(16, 11))
    for k, ax in enumerate(axes.ravel()):
        w = trace["W"][k]
        for o in w["prior"]:
            ax.add_patch(Circle(o[:2], o[2], color="0.6"))
        for o in w["hidden"]:
            ax.add_patch(Circle(o[:2], o[2], color="tab:red", alpha=.8))
        ax.plot(*np.stack(trace["pos"])[:, k].T, color="tab:blue")
        ax.plot(*w["start"], "ko")
        ax.plot(*w["goal"], "*", color="gold", mec="k", ms=15)
        ax.set(xlim=(0, 100), ylim=(0, 100), aspect="equal")
        outcome = "goal" if res["success"][k] else "collision" if res["crash"][k] else "timeout"
        ax.set_title(f"world {seeds[k]}: {outcome}")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)


if __name__ == "__main__":
    main()
