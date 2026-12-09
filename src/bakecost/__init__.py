"""Compact bake-time model that uses area, bounce count and light count.

The original table stored one scalar -- the average millis per texel -- and
scaled every estimate with texture area alone.  That is exact for the small
acceptance family (one bounce and a fixed light count, where every job differs
by a single constant factor), but once bounces scatter over 1..6 and lights
over 2..40 the single rate averages over the wrong mix: the share of estimates
inside the +/-15% band collapses to 0.185 while the record stays at 7 bytes.

Honest bake wall time follows the separable shape used by the job generator::

    millis = k * texels * bounces * (1 + lights / C)
           = c1 * x1 + c2 * x2

with the two linear features

    x1 = texels * bounces
    x2 = texels * bounces * lights.

``fit`` recovers ``c1`` and ``c2`` from the measured jobs by solving the 2x2
normal equations (ordinary least squares through the origin, which is the
right origin because a zero-area job costs zero).  The constants ``k`` and
``C`` are learned from data rather than hard-coded, so the same estimator
covers whatever bounce/light spread the schedule produces.

The coefficients are quantized to fixed-point integers and packed as
``BK2`` + two big-endian uint32 words: 3 + 8 = 11 bytes, comfortably under
the 128-byte cap.  Because the stored model is already integer-valued,
``serialize``/``deserialize`` round trips are byte-exact and
``score(deserialize(model), queries) == score(model, queries)``.
"""

from __future__ import annotations

import struct

HEADER = b"BK2"
SCALE = 10_000
_RECORD_LEN = len(HEADER) + 2 * 4
_U32_MAX = (1 << 32) - 1
# Relative determinant floor for declaring the two features independent.
_RANK_EPS = 1e-12


def _to_u32(value):
    """Coerce a quantized coefficient into the packed uint32 range."""
    value = int(value)
    if value <= 0:
        return 0
    if value >= _U32_MAX:
        return _U32_MAX
    return value


def fit(samples):
    """Fit ``millis ~= c1*texels*bounces + c2*texels*bounces*lights``.

    Each sample is ``(job_id, texels, bounces, lights, millis)``.  Returns
    the quantized coefficient dict consumed by :func:`score` and
    :func:`serialize`.

    When the two features are proportional (for example every measured job
    uses the same light count), the system is rank one; the code falls back
    to the single effective rate on ``texels * bounces`` with ``c2 = 0``.
    Empty or zero-area input yields a zero model instead of raising.
    """
    s11 = 0.0
    s12 = 0.0
    s22 = 0.0
    t1 = 0.0
    t2 = 0.0

    for _job, texels, bounces, lights, millis in samples:
        x1 = float(texels) * float(bounces)
        x2 = x1 * float(lights)
        y = float(millis)
        s11 += x1 * x1
        s12 += x1 * x2
        s22 += x2 * x2
        t1 += x1 * y
        t2 += x2 * y

    if s11 <= 0.0:
        return {"c1": 0, "c2": 0}

    determinant = s11 * s22 - s12 * s12
    if s22 > 0.0 and abs(determinant) > _RANK_EPS * s11 * s22:
        # 2x2 normal equations:
        #   | s11 s12 | |c1|   | t1 |
        #   | s12 s22 | |c2| = | t2 |
        c1 = (t1 * s22 - t2 * s12) / determinant
        c2 = (t2 * s11 - t1 * s12) / determinant
    else:
        # Rank-one family (constant lights, or otherwise collinear
        # features): one effective millis per (texel * bounce).
        c1 = t1 / s11
        c2 = 0.0

    return {
        "c1": _to_u32(int(round(max(0.0, c1) * SCALE))),
        "c2": _to_u32(int(round(max(0.0, c2) * SCALE))),
    }


def score(model, queries):
    """Estimate positive integer millis for each query job.

    Each query is ``(job_id, texels, bounces, lights)``; the returned list
    has one entry per query in the same order.
    """
    c1 = float(model["c1"]) / SCALE
    c2 = float(model["c2"]) / SCALE
    predictions = []
    for _job, texels, bounces, lights in queries:
        base = float(texels) * float(bounces)
        millis = base * (c1 + c2 * float(lights))
        # Scheduling estimates are whole milliseconds and must stay positive.
        predictions.append(max(1, int(round(millis))))
    return predictions


def serialize(model):
    """Encode the fitted coefficients as the compact ``BK2`` record."""
    return HEADER + struct.pack(">II", _to_u32(model["c1"]), _to_u32(model["c2"]))


def deserialize(data):
    """Decode a :func:`serialize` record back into a coefficient model."""
    data = bytes(data)
    if len(data) != _RECORD_LEN or not data.startswith(HEADER):
        raise ValueError("bad bake record")
    c1, c2 = struct.unpack(">II", data[len(HEADER):])
    return {"c1": c1, "c2": c2}
