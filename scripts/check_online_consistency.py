#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check numerical consistency of the final manuscript with canonical JSON."""
from __future__ import annotations
import json
import math
import re
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
CERT = ROOT / "results/logs/large_instance_certificates.json"
MAIN = ROOT / "paper/manuscript.tex"
ZH = ROOT / "paper/manuscript_zh.tex"
SUP = ROOT / "paper/supplementary_material.tex"


def main() -> int:
    d = json.loads(CERT.read_text(encoding="utf-8"))
    I = d["instances"]
    assert len(I) == 9 and set(I) == {f"{a}_{n}" for a in ("sg", "sz", "sh")
                                    for n in (60, 90, 120)}
    gaps = [v["gap_pct"] for v in I.values()]
    lb = [v["lb_kJ"] for v in I.values()]
    ub = [v["ub_kJ"] for v in I.values()]
    problems = []
    if not all(v["status"] == "open_interval" for v in I.values()):
        problems.append("not all statuses open_interval")
    if max(gaps) > 8.0 + 1e-9:
        problems.append(f"max gap {max(gaps):.4f}% exceeds 8% target")
    if not all(v["ub_battery_ok"] and v["ub_capacity_ok"]
               and v["ub_trajectories_feasible"] for v in I.values()):
        problems.append("some online UB validation flags are false")
    tex = MAIN.read_text(encoding="utf-8")
    zht = ZH.read_text(encoding="utf-8") if ZH.exists() else ""
    def table_block(text, label):
        m = re.search(r'\\label\{' + label + r'\}.*?\\end\{tabular\*?\}', text, re.S)
        return m.group(0) if m else ""

    main_block = table_block(tex, "tab:main")
    zh_block = table_block(zht, "tab:main")
    if not main_block:
        problems.append("main result table not found")
    if zht and not zh_block:
        problems.append("Chinese result table not found")
    # Instance rows: formatted LB, UB, gap must occur together on one row.
    for key, v in I.items():
        ab, nn = key.split("_")
        name = {"sg": "SG", "sz": "SZ", "sh": "SH"}[ab] + nn
        # The printed table rounds endpoints conservatively outward (LB down,
        # UB up) to two decimals; the gap uses the exact JSON endpoints.
        lb_disp = math.floor(v["lb_kJ"] * 100.0) / 100.0
        ub_disp = math.ceil(v["ub_kJ"] * 100.0) / 100.0
        pat = re.compile(re.escape(name) + r"\s*&.*?" +
                         re.escape(f"{lb_disp:.2f}") + r".*?" +
                         re.escape(f"{ub_disp:.2f}") + r".*?" +
                         re.escape(f"{v['gap_pct']:.2f}"), re.S)
        if not pat.search(main_block):
            problems.append(f"main table row missing/mismatched for {key}")
        if zht and not pat.search(zh_block):
            problems.append(f"Chinese table row missing/mismatched for {key}")
    for label, text in (("main", tex), ("zh", zht)):
        if any(ord(ch) < 32 and ch not in (chr(10), chr(13)) for ch in text):
            problems.append(f"{label} source contains a literal control character")
    for bad in ("6.28", "12.08", "27-run", "27 runs", "63.6", "180.3", "213.2",
                "192.49", "233.90", "273.62", "18.98", "189.22", "227.65", "266.52",
                "15.45"):
        if bad in tex or bad in zht:
            problems.append(f"old claim/string present: {bad}")
    # Abstract word count (strip LaTeX commands).
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    if not m:
        problems.append("main abstract not found")
    else:
        words = len(re.sub(r"\\[a-zA-Z]+", " ", m.group(1)).split())
        if words > 250:
            problems.append(f"abstract too long: {words} words")
    # Highlights.
    htex = (ROOT / "paper/highlights.tex").read_text(encoding="utf-8")
    items = re.findall(r"\\item\s+(.*)", htex)
    items = [re.sub(r"\s+", " ", x).strip() for x in items if x.strip()]
    items = [x for x in items if not x.startswith("\\")]
    if not (3 <= len(items) <= 5):
        problems.append(f"highlights count {len(items)}")
    for h in items:
        if len(h) > 85:
            problems.append(f"highlight too long ({len(h)}): {h}")
    meta_path = ROOT / "EJOR_submission/submission_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("highlights") != items:
            problems.append("submission_meta highlights do not match paper/highlights.tex")
        for kw in ("Logistics", "Energy-aware routing"):
            if kw not in meta.get("keywords", []):
                problems.append(f"submission_meta missing keyword: {kw}")
    for label, p in (("main", MAIN), ("supp", SUP), ("zh", ZH)):
        if not p.exists():
            problems.append(f"missing {label}: {p}")
            continue
        pdf = p.with_suffix(".pdf")
        if not pdf.exists():
            problems.append(f"missing pdf: {pdf}")
            continue
        n = fitz.open(pdf).page_count
        lo, hi = (32, 38) if label in ("main", "zh") else (14, 20)
        if not (lo <= n <= hi):
            problems.append(f"{label} pages {n} outside {lo}-{hi}")
    print("online consistency:", "PASS" if not problems else "FAIL")
    lb_lo = math.floor(min(lb) * 100.0) / 100.0
    ub_hi = math.ceil(max(ub) * 100.0) / 100.0
    print(f"  intervals: LB>={lb_lo:.2f} kJ; UB<={ub_hi:.2f} kJ; "
          f"gap {min(gaps):.2f}-{max(gaps):.2f}% (mean {sum(gaps)/9:.2f}%)")
    print(f"  abstract words: {words if 'words' in dir() else '?'}; highlights: {len(items)}")
    for p in problems:
        print("  FAIL:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
