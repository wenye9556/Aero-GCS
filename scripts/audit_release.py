#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Release audit: verify a clean, unique, self-consistent project tree."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "logs"

REQUIRED_LOGS = [
    "large_instance_certificates.json",
    "ablation4_post.json",
    "ablation4_post_s43.json",
    "ablation4_post_s44.json",
    "replication_seeds.json",
    "instance_geometry_audit.json",
    "planner_ablation.json",
    "obstacle_cut_ablation.json",
    "verify_online_sg10.json",
    "verify_online_sz10.json",
    "verify_online_sh10.json",
    "continuous_oracle_validation.json",
    "p5_lambda2_channels.json",
    "p3_2d3d_sg_90.json",
    "p3_2d3d_sz_90.json",
    "p3_2d3d_sh_90.json",
    "small10_ours.json",
]
REQUIRED_GUROBI = ["gurobi_sg_10_600s.json", "gurobi_sz_10_600s.json",
                   "gurobi_sh_10_600s.json"]
FORBIDDEN_PATTERNS = ["*.npy", "arc_phys_table*", "*.tmp", "*.nbi", "*.nbc"]
EXCLUDED_PARTS = {".git", "supplementary_site", ".venv", "node_modules", "__pycache__", ".pytest_cache"}


def repo_files(pattern="*"):
    for p in ROOT.rglob(pattern):
        if any(part in EXCLUDED_PARTS for part in p.parts):
            continue
        yield p


def main():
    problems = []
    # 1) no forbidden data/offline artifacts anywhere outside .git
    for pat in FORBIDDEN_PATTERNS:
        hits = list(repo_files(pat))
        if hits:
            problems.append(f"forbidden artifacts: {[str(p.relative_to(ROOT)) for p in hits[:5]]}")
    # 2) no temporary/legacy scripts or build caches
    for d in ("scripts/legacy", ".pytest_cache", "_work"):
        if (ROOT / d).exists():
            problems.append(f"stale directory present: {d}")
    for p in (ROOT / "scripts").glob("_*.py"):
        problems.append(f"temporary script present: {p.name}")
    # __pycache__ / .pytest_cache are gitignored runtime caches, not release artifacts.
    paper_art = []
    for pat in ("*.aux", "*.log", "*.out", "*.blg", "*.spl", "*.bbl",
                "*.fls", "*.fdb_latexmk", "*.xdv", "*.toc", "*.synctex.gz"):
        for base in ("paper", "EJOR_submission"):
            paper_art.extend((ROOT / base).rglob(pat))
    if paper_art:
        problems.append(f"LaTeX build artifacts present: {[p.name for p in paper_art[:5]]}")
    # 3) required logs
    for name in REQUIRED_LOGS + REQUIRED_GUROBI:
        if not (LOGS / name).exists():
            problems.append(f"missing required log: {name}")
    if not (ROOT / "results" / "archive" / "legacy_best_routes.json").exists():
        problems.append("missing required warm-start archive: results/archive/legacy_best_routes.json")
    # 4) figures referenced by manuscript
    tex = (ROOT / "paper" / "manuscript.tex").read_text(encoding="utf-8")
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    for f in sorted(set(figs)):
        cand = ROOT / "paper" / "figures" / f
        if not cand.exists():
            problems.append(f"missing figure: {f}")
    # 5) PDFs present
    for pdf in ("manuscript.pdf", "manuscript_zh.pdf",
                "supplementary_material.pdf", "cover_letter.pdf",
                "highlights.pdf"):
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
    # 8) online certificate consistency
    cert_path = LOGS / "large_instance_certificates.json"
    if cert_path.exists():
        cert = json.loads(cert_path.read_text(encoding="utf-8"))
        inst = cert.get("instances", {})
        want = {f"{a}_{n}" for a in ("sg", "sz", "sh") for n in (60, 90, 120)}
        if set(inst) != want:
            problems.append(f"large_instance_certificates instances mismatch: {sorted(inst)}")
        for k, v in inst.items():
            if v.get("status") != "open_interval":
                problems.append(f"{k}: status is not open_interval")
            lb = float(v.get("lb_kJ", -1)); ub = float(v.get("ub_kJ", -1))
            if not (0.0 < lb <= ub):
                problems.append(f"{k}: invalid interval [{lb}, {ub}]")
            else:
                g = 100.0 * (ub - lb) / ub
                if abs(g - float(v.get("gap_pct", -1))) > 1e-4:
                    problems.append(f"{k}: gap_pct inconsistent with LB/UB")
            if not (v.get("ub_battery_ok") and v.get("ub_capacity_ok")
                    and v.get("ub_trajectories_feasible")):
                problems.append(f"{k}: online UB replay did not validate")
            if float(v.get("ub_max_route_kJ", 1e9)) > 360.0 + 1e-6:
                problems.append(f"{k}: route exceeds 360 kJ")
            if v.get("historical_eager_baseline", {}).get("status") != \
                    "historical_offline_planner_cost_model_reference_not_online_result":
                problems.append(f"{k}: historical baseline not clearly labelled")
            df = v.get("online", {}).get("depth_flow", {})
            for key in ("arc_queries", "cache_hits", "cvb_queries", "time_s"):
                if key not in df:
                    problems.append(f"{k}: depth-flow statistic missing: {key}")
            if not v.get("online", {}).get("oracle_arc_queries"):
                problems.append(f"{k}: no online oracle query count recorded")
            if float(v.get("gap_pct", 1e9)) > 8.0 + 1e-9:
                problems.append(f"{k}: gap exceeds 8% target")
            proto = cert.get("protocol", {})
            exp_wq = float(proto.get("w_quant_overrides", {}).get(
                k, proto.get("w_quant", 0.5)))
            if abs(float(v.get("lb_w_quant_N", -1.0)) - exp_wq) > 1e-9:
                problems.append(f"{k}: lb_w_quant_N mismatches protocol")
            if df.get("cvb_queries", 0) > df.get("cvb_attempts", 0):
                problems.append(f"{k}: cvb_queries exceeds cvb_attempts")
            if int(df.get("refine_rounds", -1)) != int(proto.get("refine_rounds", -2)):
                problems.append(f"{k}: refine_rounds mismatches protocol")
            if int(df.get("cvb_budget", -1)) != int(proto.get("cvb_budget", -2)):
                problems.append(f"{k}: cvb_budget mismatches protocol")
            if int(proto.get("refine_rounds", 0)) > 0 and int(proto.get("cvb_budget", 0)) > 0:
                if int(df.get("refine_rounds_run", 0)) < 1:
                    problems.append(f"{k}: refinement round did not run")
                if int(df.get("cvb_queries", 0)) <= 0:
                    problems.append(f"{k}: refinement reported no admissible raises")
                if int(df.get("cvb_arcs_refined", 0)) <= 0:
                    problems.append(f"{k}: refinement reported no refined arcs")
            # route coverage and depot structure
            nn = int(k.split("_")[1])
            routes = v.get("routes", [])
            if not routes:
                problems.append(f"{k}: no routes recorded")
            seen = []
            for route in routes:
                if len(route) < 3 or int(route[0]) != 0 or int(route[-1]) != 0:
                    problems.append(f"{k}: bad depot-ended route")
                    break
                seen.extend(int(x) for x in route[1:-1])
            if sorted(seen) != list(range(1, nn)):
                problems.append(f"{k}: routes do not cover customers 1..{nn - 1} once")
        vals = list(inst.values())
        gaps = sorted(float(v.get("gap_pct", -1)) for v in vals)
        if vals:
            summ = cert.get("summary", {})
            checks = {
                "n_instances": len(vals),
                "gap_min_pct": min(gaps),
                "gap_max_pct": max(gaps),
                "gap_mean_pct": sum(gaps) / len(gaps),
                "gap_median_pct": (gaps[len(gaps) // 2] if len(gaps) % 2
                                   else 0.5 * (gaps[len(gaps) // 2 - 1] + gaps[len(gaps) // 2])),
                "aggregate_oracle_arc_queries": sum(int(v["online"]["oracle_arc_queries"]) for v in vals),
                "aggregate_depth_flow_arc_queries": sum(int(v["online"]["depth_flow"]["arc_queries"]) for v in vals),
                "aggregate_cvb_queries": sum(int(v["online"]["depth_flow"]["cvb_queries"]) for v in vals),
                "aggregate_depth_flow_time_s": round(sum(float(v["times_s"]["depth_flow"]) for v in vals), 2),
                "aggregate_ub_replay_time_s": round(sum(float(v["times_s"]["ub_replay"]) for v in vals), 2),
                "cuts_total_min": min(int(v["online"]["cuts"]) for v in vals),
                "cuts_total_max": max(int(v["online"]["cuts"]) for v in vals),
            }
            for key, exp in checks.items():
                got = summ.get(key)
                if got is None or abs(float(got) - float(exp)) > 1e-4 * max(1.0, abs(float(exp))):
                    problems.append(f"summary {key} mismatch: got {got}, expected {exp}")

    # 9) production online modules must not call eager tensor/grid builders
    import ast
    forbidden = {"build_online_tensor", "build_online_lower_bound_tensor",
                 "build_obstacle_lower_bound_grid", "build_physical_tensor",
                 "_build_lower_bound_tensor", "build_planar_tensor"}
    for rel in ("src/aero_gcs/depth_flow_bounds.py",
                "scripts/certify_large_continuous.py"):
        p = ROOT / rel
        if not p.exists():
            problems.append(f"missing online production module: {rel}")
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        called = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                f = node.func
                called.add(f.id if isinstance(f, ast.Name) else
                           f.attr if isinstance(f, ast.Attribute) else "")
        bad = called & forbidden
        if bad:
            problems.append(f"{rel} calls forbidden precompute helpers: {sorted(bad)}")
    # 9b) source hygiene: no old paths/new naming leftovers, no control characters
    for rel in ("MANIFEST.md", "README.md", "docs/audit/gapfix_report.md",
                "EJOR_submission/submission_meta.json",
                "EJOR_submission/UPLOAD_PACKAGE/00_投稿清单_MANIFEST.md"):
        p = ROOT / rel
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            for bad in ("project_1", "E:\\project_1", "NEW_uav", "manuscript_new",
                        "supplementary_material_new", "manuscript_zh_new"):
                if bad in txt:
                    problems.append(f"{rel}: stale path/new token {bad}")
    for rel in ("paper/manuscript.tex", "paper/manuscript_zh.tex",
                "paper/supplementary_material.tex"):
        p = ROOT / rel
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            if any(ord(ch) < 32 and ch not in (chr(10), chr(13)) for ch in txt):
                problems.append(f"{rel}: literal control character in source")

    # 10) required audit reports and online evidence
    for rel in ("docs/audit/gapfix_report.md",):
        if not (ROOT / rel).exists():
            problems.append(f"missing audit evidence: {rel}")
    print(f"audited {ROOT}")
    if problems:
        for pr in problems:
            print("  FAIL:", pr)
        return 1
    print("release audit PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
