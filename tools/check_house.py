"""
check_house.py - sanity-checks floorplan/house.json (the traced floor plan)

Run it:   python3 tools/check_house.py      (Windows: py -3.12 tools\\check_house.py)

It checks:
  * footprint is a real polygon, wall_height_ft makes sense
  * every room has a positive size and sits inside the house outline
  * rooms don't overlap much (a SMALL overlap is just a WARNING - the rooms are
    rectangles fit to a real drawing, so a few inches of overlap is normal)
  * every wall line has 4 numbers and stays near the house outline
  * every door tag has a position
and prints the square footage so you can compare it to the listing.

Exit code 1 = real PROBLEMS, 0 = OK (warnings are fine).
"""
import json
import sys
from pathlib import Path

HOUSE = Path(__file__).resolve().parent.parent / "floorplan" / "house.json"
EPS = 0.01              # feet - tiny wiggle room for rounding
SMALL_OVERLAP = 10.0    # sq ft - overlaps up to this size are only warnings
MARGIN = 1.0            # feet - how far outside the outline a wall line may stick out


def overlap_area(a, b):
    """How many sq ft rectangles a and b share (0 if they only touch)."""
    w = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
    h = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
    return w * h if w > EPS and h > EPS else 0.0


def polygon_area(pts):
    """Shoelace formula - area of a polygon from its corner points."""
    s = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def inside_polygon(x, y, pts):
    """Ray casting: count how many edges a line going right from (x, y) crosses. Odd = inside."""
    inside = False
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def main():
    house = json.loads(HOUSE.read_text(encoding="utf-8"))
    problems, warnings = [], []

    # --- outline + wall height ---
    fp = house.get("footprint") or []
    if len(fp) < 3 or not all(len(p) == 2 and is_num(p[0]) and is_num(p[1]) for p in fp):
        problems.append("footprint must be a list of 3+ [x, y] points")
        fp = []
    if not is_num(house.get("wall_height_ft")) or not 6 <= house["wall_height_ft"] <= 20:
        problems.append(f"wall_height_ft looks wrong: {house.get('wall_height_ft')!r}")
    if fp:
        min_x, max_x = min(p[0] for p in fp), max(p[0] for p in fp)
        min_y, max_y = min(p[1] for p in fp), max(p[1] for p in fp)

    # --- rooms ---
    rooms = house.get("rooms", [])
    seen = set()
    for r in rooms:
        if not all(is_num(r.get(k)) for k in ("x", "y", "w", "h")):
            problems.append(f"room {r.get('name')!r} is missing x / y / w / h")
            continue
        if r["name"] in seen:
            problems.append(f"two rooms are called {r['name']!r}")
        seen.add(r["name"])
        if r["w"] <= 0 or r["h"] <= 0:
            problems.append(f"{r['name']} has a zero/negative size")
        if fp and not inside_polygon(r["x"] + r["w"] / 2, r["y"] + r["h"] / 2, fp):
            warnings.append(f"the middle of {r['name']} is outside the footprint")
    rooms = [r for r in rooms if all(is_num(r.get(k)) for k in ("x", "y", "w", "h"))]
    for i, a in enumerate(rooms):
        for b in rooms[i + 1:]:
            area = overlap_area(a, b)
            if area > SMALL_OVERLAP:
                problems.append(f"BIG OVERLAP: {a['name']} and {b['name']} share {area:.1f} sq ft")
            elif area > 0:
                warnings.append(f"small overlap: {a['name']} and {b['name']} share {area:.1f} sq ft")

    # --- wall lines ---
    walls = house.get("wall_lines", [])
    if not walls:
        problems.append("no wall_lines")
    short = 0
    for i, s in enumerate(walls):
        if not (isinstance(s, list) and len(s) == 4 and all(is_num(v) for v in s)):
            problems.append(f"wall_lines[{i}] should be [x1, y1, x2, y2]: {s!r}")
            continue
        if abs(s[0] - s[2]) < EPS and abs(s[1] - s[3]) < EPS:
            short += 1
        if fp and not all(min_x - MARGIN <= x <= max_x + MARGIN for x in (s[0], s[2])) \
                or fp and not all(min_y - MARGIN <= y <= max_y + MARGIN for y in (s[1], s[3])):
            problems.append(f"wall_lines[{i}] is far outside the house: {s}")
    if short:
        warnings.append(f"{short} wall line(s) have zero length")

    # --- door tags ---
    doors = house.get("doors", [])
    for d in doors:
        if not d.get("tag") or not is_num(d.get("x")) or not is_num(d.get("y")):
            problems.append(f"door tag needs tag, x, y: {d!r}")
    unique = {(d.get("tag"), d.get("x"), d.get("y")) for d in doors}
    if len(unique) < len(doors):
        warnings.append(f"{len(doors) - len(unique)} door tag(s) are exact duplicates (the app skips them)")

    # --- the report ---
    print(f"{'ROOM':<22} {'W x H (ft)':>16} {'SQ FT':>7}  ON THE PLAN")
    total = living = 0.0
    for r in rooms:
        area = r["w"] * r["h"]
        total += area
        if r["name"] != "GARAGE":
            living += area
        print(f"{r['name']:<22} {r['w']:>7.2f} x {r['h']:<6.2f} {area:>7.0f}  {r.get('size_label', '(measured)')}")
    print("-" * 64)
    listed = house.get("listed_sqft")
    print(f"Living area (rooms, no garage): {living:,.0f} sq ft   (listing says {listed:,} - halls/walls aren't rooms)"
          if listed else f"Living area (rooms, no garage): {living:,.0f} sq ft")
    print(f"Garage:                         {total - living:,.0f} sq ft")
    if fp:
        print(f"Footprint polygon area:         {polygon_area(fp):,.0f} sq ft  ({max_x - min_x:.1f} x {max_y - min_y:.1f} ft)")
    print(f"Wall lines: {len(walls)}   Door tags: {len(doors)} ({len(unique)} unique)   Wall height: {house.get('wall_height_ft')} ft")

    if warnings:
        print("\nWARNINGS (OK to ignore):")
        for w in warnings:
            print("  -", w)
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("\nOK - house.json looks good.")


if __name__ == "__main__":
    main()
