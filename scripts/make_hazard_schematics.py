# -*- coding: utf-8 -*-
"""Original schematic illustrations for the two documented collision hazards.

These replace third-party press/accident photographs in the manuscript with
author-created diagrams of the reported failure modes.  They are deliberately
schematic (not accident reconstructions).
"""
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
W, H = 1600, 900


def drone(d, cx, cy, s=1.0, col=(34, 44, 58)):
    # body, arms, rotors
    d.rounded_rectangle([cx - 42 * s, cy - 14 * s, cx + 42 * s, cy + 16 * s],
                        radius=12 * s, fill=col)
    for dx, dy in [(-82, -38), (82, -38), (-82, 38), (82, 38)]:
        d.line([cx, cy, cx + dx * s, cy + dy * s], fill=col, width=max(4, int(8 * s)))
        rx, ry = cx + dx * s, cy + dy * s
        d.ellipse([rx - 34 * s, ry - 9 * s, rx + 34 * s, ry + 9 * s], fill=(90, 110, 130))
        d.ellipse([rx - 5 * s, ry - 5 * s, rx + 5 * s, ry + 5 * s], fill=col)
    d.ellipse([cx - 9 * s, cy - 6 * s, cx + 9 * s, cy + 6 * s], fill=(240, 245, 250))


def burst(d, cx, cy, r=64, col=(214, 63, 69)):
    import math
    pts = []
    for k in range(24):
        ang = k * math.pi / 12
        rr = r if k % 2 == 0 else r * 0.45
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    d.polygon(pts, fill=col)
    d.ellipse([cx - r * 0.22, cy - r * 0.22, cx + r * 0.22, cy + r * 0.22],
              fill=(255, 222, 150))


def concrete_core():
    img = Image.new("RGB", (W, H), (244, 238, 228))
    d = ImageDraw.Draw(img)
    # sky/background bands
    d.rectangle([0, 0, W, 150], fill=(232, 221, 205))
    d.rectangle([0, 760, W, H], fill=(214, 197, 176))
    # building cross-section
    bx0, bx1, by0, by1 = 420, 1180, 90, 790
    d.rectangle([bx0, by0, bx1, by1], fill=(202, 184, 160), outline=(94, 78, 64), width=5)
    # central concrete core
    d.rectangle([735, by0 + 8, 865, by1 - 8], fill=(113, 96, 84), outline=(74, 61, 52), width=4)
    # floors & slabs
    for y in range(by0 + 70, by1 - 60, 78):
        d.line([bx0, y, bx1, y], fill=(140, 119, 98), width=4)
        for x in range(bx0 + 45, bx1 - 45, 86):
            if 715 < x < 885:
                continue
            d.rectangle([x, y + 18, x + 46, y + 58], fill=(239, 229, 212), outline=(160, 139, 116), width=2)
    # impact on core
    ix, iy = 860, 385
    burst(d, ix, iy, r=72)
    # damaged facade opening
    d.polygon([(770, 330), (900, 350), (890, 455), (785, 445)], fill=(44, 36, 32))
    drone(d, 1010, 350, s=1.1, col=(38, 45, 58))
    # debris
    for (x, y, w, h) in [(930, 470, 28, 16), (985, 520, 22, 14), (905, 555, 34, 18),
                         (1050, 590, 20, 12), (960, 620, 26, 14), (1130, 455, 18, 12)]:
        d.polygon([(x, y), (x + w, y + 4), (x + w - 6, y + h), (x - 4, y + h - 5)],
                  fill=(118, 102, 88))
    img.save(OUT / "drone_aaib_london.jpg", quality=93, subsampling=0)


def facade():
    img = Image.new("RGB", (W, H), (238, 233, 226))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 140], fill=(225, 213, 198))
    d.rectangle([0, 800, W, H], fill=(205, 189, 170))
    # high-rise facade
    bx0, bx1, by0, by1 = 250, 1350, 60, 820
    d.rectangle([bx0, by0, bx1, by1], fill=(196, 184, 170), outline=(82, 72, 62), width=5)
    cols = 9
    rows = 8
    cw = (bx1 - bx0 - 60) / cols
    ch = (by1 - by0 - 60) / rows
    for r in range(rows):
        for c in range(cols):
            x0 = bx0 + 30 + c * cw + 8
            y0 = by0 + 30 + r * ch + 8
            x1 = bx0 + 30 + (c + 1) * cw - 8
            y1 = by0 + 30 + (r + 1) * ch - 8
            centre = (r == 2 and c in (2, 3, 4)) or (r == 3 and c in (2, 3)) or (r == 1 and c == 3)
            if centre:
                d.rectangle([x0, y0, x1, y1], fill=(37, 35, 38), outline=(90, 74, 62), width=3)
                # jagged glass
                mid = (x0 + x1) / 2
                d.line([(x0, y0), (mid - 12, y0 + (y1 - y0) * 0.45), (x0 + 16, y1)],
                       fill=(185, 215, 228), width=4)
                d.line([(x1, y1), (mid + 16, y0 + (y1 - y0) * 0.6), (x1 - 12, y0)],
                       fill=(185, 215, 228), width=4)
            else:
                d.rectangle([x0, y0, x1, y1], fill=(226, 220, 211), outline=(128, 113, 98), width=2)
                d.line([(x0, y0 + (y1 - y0) * 0.5), (x1, y0 + (y1 - y0) * 0.5)],
                       fill=(176, 162, 146), width=2)
    # impact burst at the broken facade
    ix, iy = 850, 300
    burst(d, ix, iy, r=68)
    drone(d, 1120, 245, s=1.15, col=(40, 46, 58))
    # falling glass shards
    for (x, y, s) in [(720, 400, 20), (780, 470, 16), (850, 520, 22), (930, 430, 14),
                      (700, 545, 12), (800, 600, 18), (880, 645, 12), (970, 535, 16)]:
        d.polygon([(x, y), (x + s, y + s * 0.6), (x + s * 0.25, y + s * 1.4)],
                  fill=(160, 199, 213), outline=(228, 241, 246))
    img.save(OUT / "drone_yancheng_facade.jpg", quality=93, subsampling=0)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    concrete_core()
    facade()
    print("wrote schematics to", OUT)
