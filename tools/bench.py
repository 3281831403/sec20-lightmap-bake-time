"""Benchmark the shipped bake record on a small and a large job family.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
    python tools/bench.py --scale both
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bakecost import deserialize, fit, score, serialize  # noqa: E402

ACC_MIN = 0.90
SIZE_MAX = 128
TOL = 0.15

SCENES = {
    "small": {"rows": 120, "queries": 90, "bounce_low": 1, "bounce_high": 1, "light_low": 12, "light_high": 12},
    "large": {"rows": 280, "queries": 200, "bounce_low": 1, "bounce_high": 6, "light_low": 2, "light_high": 40},
}


def make_jobs(seed, rows=240, queries=180, bounce_low=1, bounce_high=6, light_low=2, light_high=40):
    """Deterministic bake jobs: area, bounces and light count, plus honest wall time."""
    rng = random.Random(seed)

    def millis(texels, bounces, lights):
        return round(9.0 * texels * bounces * (1.0 + lights / 20.0), 2)

    samples = []
    for index in range(rows):
        texels = rng.randrange(8, 65)
        bounces = rng.randrange(bounce_low, bounce_high + 1)
        lights = rng.randrange(light_low, light_high + 1)
        samples.append((index + 1, texels, bounces, lights, millis(texels, bounces, lights)))
    probes = []
    for index in range(queries):
        texels = rng.randrange(8, 65)
        bounces = rng.randrange(bounce_low, bounce_high + 1)
        lights = rng.randrange(light_low, light_high + 1)
        probes.append((index + 1, texels, bounces, lights))
    truth = [millis(texels, bounces, lights) for _job, texels, bounces, lights in probes]
    return samples, probes, truth


def within_tolerance(preds, truth, tol=TOL):
    if len(preds) != len(truth) or not truth:
        return 0.0
    hits = 0
    for pred, real in zip(preds, truth):
        if abs(float(pred) - float(real)) <= tol * float(real):
            hits += 1
    return hits / len(truth)


def run(scale, seed):
    options = dict(SCENES[scale])
    samples, probes, truth = make_jobs(seed, **options)
    data = serialize(fit(samples))
    acc = within_tolerance(score(deserialize(data), probes), truth)
    passed = acc >= ACC_MIN and len(data) <= SIZE_MAX
    print(
        "scale=%-5s jobs=%3d probes=%3d accuracy=%.4f (min %.2f) size=%3d bytes (max %d) pass=%s"
        % (scale, options["rows"], options["queries"], acc, ACC_MIN, len(data), SIZE_MAX, passed)
    )
    return passed


def main(argv=None):
    parser = argparse.ArgumentParser(description="bake time benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    return 0 if all(run(scale, args.seed) for scale in scales) else 1


if __name__ == "__main__":
    sys.exit(main())