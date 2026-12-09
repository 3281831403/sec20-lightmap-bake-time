"""Bake time per texture area, ignoring how the bake was configured.

The record keeps one scalar: the average time per thousand texels over the
measured jobs.  Wall time is then taken to scale with area alone, so resolution
counts and bounce counts do not enter the estimate.
"""

from __future__ import annotations

import struct

HEADER = b"BK1"
SCALE = 16


def fit(samples):
    total = 0.0
    weight = 0.0
    for _job, texels, _bounces, _lights, millis in samples:
        area = float(texels)
        total += float(millis)
        weight += area
    if weight <= 0.0:
        return {"rate": 0}
    return {"rate": int(round((total / weight) * SCALE))}


def score(model, queries):
    rate = model["rate"] / SCALE
    out = []
    for _job, texels, _bounces, _lights in queries:
        out.append(int(round(rate * float(texels))))
    return out


def serialize(model):
    return HEADER + struct.pack(">I", model["rate"])


def deserialize(data):
    data = bytes(data)
    if len(data) != len(HEADER) + 4 or not data.startswith(HEADER):
        raise ValueError("bad bake record")
    (rate,) = struct.unpack(">I", data[len(HEADER):])
    return {"rate": rate}