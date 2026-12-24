#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Release audit: verify a clean, unique, self-consistent project tree."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "logs"

REQUIRED_LOGS = [
    "ablation4_post.json",
    "replication_seeds.json",
    "instance_geometry_audit.json",
    "planner_ablation.json",
    "verify_online_sg10.json",
    "verify_online_sz10.json",
    "verify_online_sh10.json",
    "universal_lb_validation.json",
    "cut_generation_validation.json",
    "obstacle_cut_ablation.json",
    "continuous_oracle_validation.json",
    "innovation_model_ablation.json",
    "p4_energy_decomposition.json",
    "p5_lambda2_channels.json",
    "p3_2d3d_sg_60.json",
    "p6_matched_summary.json",
    "model_experiments_v2.json",
    "small10_ours.json",
]
REQUIRED_GUROBI = ["gurobi_sg_10_600s.json", "gurobi_sz_10_600s.json",
                   "gurobi_sh_10_600s.json", "gurobi_sg_60_500s.json",
                   "gurobi_sz_60_500s.json", "gurobi_sh_60_500s.json"]
FORBIDDEN_PATTERNS = ["*.npy", "arc_phys_table*", "*.tmp", "*.nbi", "*.nbc"]


def main():
    problems = []
    # 1) no forbidden data/offline artifacts anywhere outside .git
    for pat in FORBIDDEN_PATTERNS:
        hits = [p for p in ROOT.rglob(pat) if ".git" not in p.parts]
        if hits:
            problems.append(f"forbidden artifacts: {[str(p.relative_to(ROOT)) for p in hits[:5]]}")
    # 2) no temporary/legacy scripts or build caches
    for d in ("scripts/legacy", ".pytest_cache"):
        if (ROOT / d).exists():
            problems.append(f"stale directory present: {d}")
    for p in (ROOT / "scripts").glob("_*.py"):
        problems.append(f"temporary script present: {p.name}")
    caches = [p for p in ROOT.rglob("__pycache__") if ".git" not in p.parts]
    if caches:
        problems.append(f"__pycache__ present: {[str(p.relative_to(ROOT)) for p in caches[:3]]}")
    paper_art = []
    for pat in ("*.aux", "*.log", "*.out", "*.blg", "*.spl", "*.bbl"):
        paper_art.extend((ROOT / "paper").glob(pat))
    if paper_art:
        problems.append(f"LaTeX build artifacts present: {[p.name for p in paper_art[:5]]}")
    # 3) required logs
    for name in REQUIRED_LOGS + REQUIRED_GUROBI:
        if not (LOGS / name).exists():
            problems.append(f"missing required log: {name}")
    # 4) figures referenced by manuscript
    tex = (ROOT / "paper" / "manuscript.tex").read_text(encoding="utf-8")
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    for f in sorted(set(figs)):
        cand = ROOT / "paper" / "figures" / f
        if not cand.exists():
            problems.append(f"missing figure: {f}")
    # 5) PDFs present
    for pdf in ("manuscript.pdf", "supplementary_material.pdf", "cover_letter.pdf", "highlights.pdf"):
        if not (ROOT / "paper" / pdf).exists():
            problems.append(f"missing compiled PDF: {pdf}")
    # 6) no geometry-repair leftovers: no customer in a solid prism
    import json
    from shapely.geometry import Point, Polygon
    for path in sorted((ROOT / "data" / "instances").glob("*nodes.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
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
            if any(p.covers(pt) and z < h - 1e-6 for p, h in prisms):
                problems.append(f"{path.name}: customer {c['id']} inside solid prism")
                break
    # 7) obsolete legacy wording should be gone from the manuscript
    if "retain the legacy fixed-grid branch evaluator" in tex:
        problems.append("manuscript still labels the main tables as legacy fixed-grid")
    print(f"audited {ROOT}")
    if problems:
        for pr in problems:
            print("  FAIL:", pr)
        return 1
    print("release audit PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
