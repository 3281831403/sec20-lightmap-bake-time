"""Public acceptance tests for sec20-lightmap-bake-time (multi-objective)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
for _candidate in (
    _HERE.parents[1] / "src",
    _HERE.parents[2] / "sec20-lightmap-bake-time" / "src",
):
    if (_candidate / "bakecost" / "__init__.py").is_file():
        sys.path.insert(0, str(_candidate))
        break

import bakecost as mod  # noqa: E402

ACC_MIN = 0.90
SIZE_MAX = 128
TOL = 0.15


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


def _evaluate(seed, **kwargs):
    samples, probes, truth = make_jobs(seed, **kwargs)
    model = mod.fit(samples)
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, probes)
    assert len(preds) == len(probes)
    assert all(int(value) > 0 for value in preds)
    assert mod.score(restored, probes) == preds
    return within_tolerance(preds, truth), len(data), samples, probes, truth, model, restored


def _check(seed, **kwargs):
    acc, size, samples, probes, truth = _evaluate(seed, **kwargs)[:5]
    assert acc >= ACC_MIN
    assert size <= SIZE_MAX
    return acc, size


def test_public_multi_bounce_jobs():
    acc, size = _check(101, rows=260, queries=190)
    assert acc >= ACC_MIN
    assert size <= SIZE_MAX


def test_public_roundtrip_keeps_estimates():
    acc, size, samples, probes, truth, model, restored = _evaluate(113, rows=240, queries=180)
    assert acc >= ACC_MIN
    assert size <= SIZE_MAX
    assert mod.score(restored, probes) == mod.score(model, probes)


def test_public_bytes_are_stable():
    acc, size, samples, probes, truth, model, restored = _evaluate(127, rows=300, queries=200)
    assert acc >= ACC_MIN
    assert size <= SIZE_MAX
    assert mod.serialize(restored) == mod.serialize(model)


def test_public_two_families():
    for seed, kwargs in (
        (139, {"rows": 200, "queries": 160, "bounce_high": 4, "light_high": 24}),
        (149, {"rows": 320, "queries": 220, "bounce_high": 6, "light_high": 48}),
    ):
        acc, size = _evaluate(seed, **kwargs)[:2]
        assert acc >= ACC_MIN
        assert size <= SIZE_MAX


def test_public_many_lights():
    acc, size = _check(157, rows=280, queries=200, light_low=8, light_high=60)
    assert acc >= ACC_MIN
    assert size <= SIZE_MAX