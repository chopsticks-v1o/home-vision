"""
build_walk_data.py - turns floorplan/house.json into 3D wall boxes for Walk mode.

    python3 tools/build_walk_data.py [--debug]   ->  web/data/walk.json
    (--debug also draws /workspace/hv-v5/walk_debug.png)

The plan's wall_lines are the OUTLINES of the walls (both faces + end caps). We
thicken every line a bit, merge them into a mask (a grid of 0.05 ft cells), and
turn the mask into a short list of rectangles. Then we look for gaps in the walls:
  * a gap near a door tag    -> "door"   (open, header above)
  * a gap in an outside wall -> "window" (sill + header + glass; blocks walking)
  * any other gap            -> "arch"   (open, header above)
If a piece of the outer outline has NO wall at all (tracing hole), a plain
outside wall is added there so the house is closed.
Everything is in feet, plan coordinates (x east, y south). Nothing else is read.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CELL = 0.05
HALF = 0.22          # wall line -> slab, half thickness (ft)
MIN_LINE = 0.15
DOOR_NEAR = 1.6


def rects_from_mask(m):
    """Greedy: runs per row, then merge identical runs on consecutive rows."""
    out, open_ = [], {}
    for r in range(m.shape[0] + 1):
        runs = set()
        if r < m.shape[0]:
            row = m[r].astype(np.int8)
            d = np.diff(np.concatenate(([0], row, [0])))
            starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
            runs = set(zip(starts.tolist(), ends.tolist()))
        for k in list(open_):
            if k not in runs:
                out.append((k[0], open_[k], k[1], r))
                del open_[k]
        for k in runs:
            open_.setdefault(k, r)
    return out


def main(debug=False):
    house = json.loads((ROOT / "floorplan" / "house.json").read_text(encoding="utf-8"))
    fp = house["footprint"]
    W = int((max(p[0] for p in fp) + 4) / CELL)
    H = int((max(p[1] for p in fp) + 4) / CELL)
    ox = oy = 0.0
    mask = np.zeros((H, W), bool)
    for x1, y1, x2, y2 in house["wall_lines"]:
        L = max(abs(x2 - x1), abs(y2 - y1))
        if L < MIN_LINE or (abs(x1 - x2) > 0.02 and abs(y1 - y2) > 0.02):
            continue                                   # tiny or diagonal bits: skip
        xa, xb = sorted((x1, x2)); ya, yb = sorted((y1, y2))
        xa -= HALF; xb += HALF; ya -= HALF; yb += HALF
        mask[int(max(ya, 0) / CELL):int(yb / CELL) + 1, int(max(xa, 0) / CELL):int(xb / CELL) + 1] = True

    # fill the hollow core between a wall's two face lines (free runs <= 0.5 ft between walls)
    K = 10
    for axis in (0, 1):
        m = mask if axis == 1 else mask.T
        add = np.zeros_like(m)
        for k in range(1, K + 1):
            add |= np.roll(m, k, 1) & np.roll(m, -(K - k + 1), 1)   # wall k cells left AND wall <=K right
        res = (m | add)
        if axis == 1:
            mask = res
        else:
            mask = res.T

    def C(v): return round(v * CELL, 2)
    walls = [[C(a), C(b), C(c), C(d)] for a, b, c, d in rects_from_mask(mask)]

    # ---- gaps -----------------------------------------------------------
    gaps = []
    for axis in ("x", "y"):
        m = mask if axis == "x" else mask.T          # scan along the wall direction
        rects = []
        open_ = {}
        for r in range(m.shape[0] + 1):
            runs = set()
            if r < m.shape[0]:
                row = m[r].astype(np.int8)
                d = np.diff(np.concatenate(([0], row, [0])))
                s, e = np.where(d == 1)[0], np.where(d == -1)[0]
                for i in range(len(s) - 1):
                    g0, g1 = e[i], s[i + 1]                # free cells between two wall runs
                    if 1.0 <= (g1 - g0) * CELL <= 12.0:
                        runs.add((int(g0), int(g1)))
            for k in list(open_):
                if k not in runs:
                    rects.append((k[0], open_[k], k[1], r)); del open_[k]
            for k in runs:
                open_.setdefault(k, r)
        for a0, b0, a1, b1 in rects:                    # a = along the wall, b = across
            thick = (b1 - b0) * CELL
            if 0.3 <= thick <= 1.2:
                gaps.append([C(a0), C(b0), C(a1), C(b1)] if axis == "x" else [C(b0), C(a0), C(b1), C(a1)])

    def inside_fp(x, y):
        n, ins = len(fp), False
        for i in range(n):
            (xa, ya), (xb, yb) = fp[i], fp[(i + 1) % n]
            if (ya > y) != (yb > y) and x < (xb - xa) * (y - ya) / (yb - ya) + xa:
                ins = not ins
        return ins

    doors = {(d["x"], d["y"]) for d in house.get("doors", [])}
    out_gaps = []
    for x0, y0, x1, y1 in gaps:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        horiz = (x1 - x0) > (y1 - y0)
        if horiz:
            outside = not inside_fp(cx, y0 - 1.2) or not inside_fp(cx, y1 + 1.2)
        else:
            outside = not inside_fp(x0 - 1.2, cy) or not inside_fp(x1 + 1.2, cy)
        near_door = any(x0 - DOOR_NEAR <= dx <= x1 + DOOR_NEAR and y0 - DOOR_NEAR <= dy <= y1 + DOOR_NEAR
                        for dx, dy in doors)
        kind = "door" if near_door else ("window" if outside else "arch")
        out_gaps.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "kind": kind})

    # ---- plug holes in the outer outline ------------------------------------
    shell = []
    n = len(fp)
    for i in range(n):
        (xa, ya), (xb, yb) = fp[i], fp[(i + 1) % n]
        L = max(abs(xb - xa), abs(yb - ya))
        steps = int(L / 0.5)
        horiz = abs(yb - ya) < 1e-6
        # inward = towards the inside of the house
        mx, my = (xa + xb) / 2, (ya + yb) / 2
        nx, ny = (0, 1) if horiz else (1, 0)
        if not inside_fp(mx + nx * 0.4, my + ny * 0.4):
            nx, ny = -nx, -ny
        bad = []
        for s in range(steps + 1):
            t = s / max(steps, 1)
            x, y = xa + (xb - xa) * t, ya + (yb - ya) * t
            hit = False
            for dd in (0.1, 0.3, 0.5):
                px, py = x + nx * dd, y + ny * dd
                if mask[int(py / CELL), int(px / CELL)]:
                    hit = True; break
            if not hit:
                hit = any(g["x0"] - 0.5 <= x <= g["x1"] + 0.5 and g["y0"] - 0.5 <= y <= g["y1"] + 0.5 for g in out_gaps)
            bad.append(not hit)
        s = 0
        while s <= steps:
            if bad[s]:
                e = s
                while e + 1 <= steps and bad[e + 1]:
                    e += 1
                t0, t1 = max(s - 0.5, 0) / max(steps, 1), min(e + 0.5, steps) / max(steps, 1)
                px0, py0 = xa + (xb - xa) * t0, ya + (yb - ya) * t0
                px1, py1 = xa + (xb - xa) * t1, ya + (yb - ya) * t1
                x0, x1 = sorted((px0, px1)); y0, y1 = sorted((py0, py1))
                if horiz:
                    y0, y1 = (y0, y0 + 0.55) if ny > 0 else (y0 - 0.55, y0)
                else:
                    x0, x1 = (x0, x0 + 0.55) if nx > 0 else (x0 - 0.55, x0)
                shell.append([round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)])
                s = e + 1
            else:
                s += 1

    data = {"walls": walls, "shell": shell, "gaps": out_gaps}
    out = ROOT / "web" / "data" / "walk.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    kinds = {}
    for g in out_gaps:
        kinds[g["kind"]] = kinds.get(g["kind"], 0) + 1
    print(f"walk.json: {len(walls)} wall boxes, {len(shell)} plug boxes, gaps {kinds}, {out.stat().st_size // 1024} KB")

    if not debug:
        return
    # debug picture (kept out of the repo): /workspace/hv-v5/walk_debug.png
    try:
        from PIL import Image, ImageDraw
        S = 10
        im = Image.new("RGB", (int(126 * S), int(47 * S)), "white")
        g = ImageDraw.Draw(im)
        for a, b, c, d in walls:
            g.rectangle([a * S, b * S, c * S, d * S], fill="black")
        for a, b, c, d in shell:
            g.rectangle([a * S, b * S, c * S, d * S], fill="purple")
        col = {"door": "limegreen", "window": "deepskyblue", "arch": "orange"}
        for q in out_gaps:
            g.rectangle([q["x0"] * S, q["y0"] * S, q["x1"] * S, q["y1"] * S], fill=col[q["kind"]])
        for r in house["rooms"]:
            g.rectangle([r["x"] * S, r["y"] * S, (r["x"] + r["w"]) * S, (r["y"] + r["h"]) * S], outline="red")
        Path("/workspace/hv-v5").mkdir(exist_ok=True)
        im.save("/workspace/hv-v5/walk_debug.png")
    except Exception as e:      # pragma: no cover
        print("no debug picture:", e)


if __name__ == "__main__":
    import sys
    main(debug="--debug" in sys.argv)
