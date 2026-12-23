#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Geometry hygiene test: no customer lies inside a solid LOD1 building prism."""
from __future__ import annotations

import glob
import json
import os
import sys

from shapely.geometry import Point, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GIS = os.path.join(ROOT, "data", "instances")


def test_no_customer_inside_solid_building():
    files = sorted(glob.glob(os.path.join(GIS, "*nodes.json")))
    assert len(files) == 12
    for path in files:
        data = json.loads(open(path, encoding="utf-8").read())
        prisms = []
        for b in list(data.get("buildings", [])) + list(data.get("skybridges", [])):
            poly = b.get("polygon") or b.get("vertices")
            if not poly:
                continue
            p = Polygon(poly)
            if p.is_valid and not p.is_empty:
                prisms.append((p, float(b.get("z_max", b.get("height", 0.0)))))
        for c in data["customers"]:
            x, y, z = (float(v) for v in c["pos"])
            pt = Point(x, y)
            for p, h in prisms:
                assert not (p.covers(pt) and z < h - 1e-6), (
                    f"{os.path.basename(path)} customer {c['id']} at z={z} "
                    f"lies inside a solid prism of height {h}")


if __name__ == "__main__":
    test_no_customer_inside_solid_building()
    print("PASS test_no_customer_inside_solid_building")
