#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Snap customers that lie inside solid LOD1 building volumes to free airspace.

The benchmark customer coordinates were sampled from GIS footprints; a few
customers at low/high elevations fall strictly inside a solid building prism
(``z < building height``).  Such a point cannot be a physical vertiport and
would force a vertical endpoint maneuver through the solid.  This preprocessing
moves only those customers horizontally to the nearest point outside the
union of safety-margin-inflated footprints, preserving their altitude and all
other attributes.  A deterministic audit is written to
``results/logs/instance_geometry_audit.json``.
"""
import json
import math
from pathlib import Path

from shapely.geometry import Point, Polygon
from shapely.ops import nearest_points, unary_union

ROOT = Path(__file__).resolve().parents[1]
GIS = ROOT / "data" / "instances"
OUT = ROOT / "results" / "logs" / "instance_geometry_audit.json"
SAFETY_MARGIN_2D = 1.0
SNAP_EXTRA = 1.5


def _prisms(data):
    out = []
    for b in list(data.get("buildings", [])) + list(data.get("skybridges", [])):
        poly = b.get("polygon") or b.get("vertices")
        if poly is None:
            continue
        p = Polygon(poly)
        if p.is_empty or not p.is_valid:
            continue
        h = float(b.get("z_max", b.get("height", 0.0)))
        out.append((p, h, b.get("id", "?")))
    return out


def _snap_outside(pt: Point, inflated_union):
    """Move an interior point to the nearest point outside ``inflated_union``."""
    if not inflated_union.covers(pt):
        return pt
    # The exterior of a positive buffer is guaranteed outside the original union.
    outer = inflated_union.buffer(SNAP_EXTRA)
    nb = nearest_points(pt, outer.boundary)[1]
    if inflated_union.covers(nb):
        outer = inflated_union.buffer(2.0 * SNAP_EXTRA)
        nb = nearest_points(pt, outer.boundary)[1]
    if inflated_union.covers(nb):
        raise RuntimeError("snapping failed to leave inflated footprint union")
    return nb


def main():
    audit = {"margin_2d_m": SAFETY_MARGIN_2D, "instances": {}}
    total_moved = 0
    for path in sorted(GIS.glob("*nodes.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        prisms = _prisms(data)
        inflated = [p.buffer(SAFETY_MARGIN_2D, join_style="mitre",
                             mitre_limit=2.0) for p, _h, _id in prisms]
        union = unary_union(inflated)
        moved = []
        for c in data["customers"]:
            x, y, z = (float(v) for v in c["pos"])
            pt = Point(x, y)
            hosts = [(h, bid) for p, h, bid in prisms
                     if p.covers(pt) and z < h - 1e-6]
            if not hosts:
                continue
            h, bid = max(hosts)
            q = _snap_outside(pt, union)
            c["pos"] = [round(float(q.x), 4), round(float(q.y), 4), z]
            moved.append({
                "id": int(c["id"]), "old_xy": [round(x, 3), round(y, 3)],
                "new_xy": [round(float(q.x), 3), round(float(q.y), 3)],
                "z": round(z, 3), "host_building": bid,
                "host_height": h,
                "shift_m": round(math.dist((x, y), (q.x, q.y)), 2),
            })
        if moved:
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            total_moved += len(moved)
        audit["instances"][path.name] = {
            "customers": len(data["customers"]) - 1,
            "snapped": len(moved), "moves": moved,
        }
        print(f"{path.name}: snapped {len(moved)} customers")
    audit["total_snapped"] = total_moved
    OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"total snapped: {total_moved}; audit -> {OUT}")


if __name__ == "__main__":
    main()
