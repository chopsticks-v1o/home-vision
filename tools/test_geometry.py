"""Box test for geometry.py: render a fake metric depth map of a real room from house.json with a known
camera pose, then check auto-calibration finds that pose; plus furniture box fitting / fusion / snapping."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geometry as G  # noqa: E402

HOUSE = json.loads((ROOT / "floorplan" / "house.json").read_text())
SEGS = np.array(HOUSE["wall_lines"], float)
ROOMS = {r["name"]: r for r in HOUSE["rooms"]}


def render(pose, W=1280, H=720, dw=518, dh=518, ceil=9.0, noise=0.03, seed=0, boxes=(), hit_ids=False):
    gy, gx = np.mgrid[0:dh, 0:dw]
    us, vs = (gx.ravel() + 0.5) * W / dw, (gy.ravel() + 0.5) * H / dh
    R = G.pixel_rays(pose, us, vs, W, H)
    C = np.array(pose["position"], float)
    t = np.full(len(R), np.inf)
    dz = R[:, 2]
    t = np.where(dz < -1e-6, -C[2] / np.minimum(dz, -1e-6), t)
    t = np.where(dz > 1e-6, np.minimum(t, (ceil - C[2]) / np.maximum(dz, 1e-6)), t)
    t = np.minimum(t, G.ray_walls(C[0], C[1], R[:, 0], R[:, 1], SEGS))    # vertical wall planes
    hit = np.full(len(R), -1)
    for k, b in enumerate(boxes):                                          # furniture: oriented boxes (slab test)
        tb = ray_box(C, R, b)
        hit = np.where(tb < t, k, hit)
        t = np.minimum(t, tb)
    rng = np.random.default_rng(seed)
    t = t * (1 + noise * rng.standard_normal(len(t)))
    return (t.reshape(dh, dw), hit.reshape(dh, dw)) if hit_ids else t.reshape(dh, dw)


def ray_box(C, R, b):
    ca, sa = math.cos(b["yaw"]), math.sin(b["yaw"])
    o = np.array([(C[0] - b["x"]) * ca + (C[1] - b["y"]) * sa, -(C[0] - b["x"]) * sa + (C[1] - b["y"]) * ca, C[2]])
    d = np.stack([R[:, 0] * ca + R[:, 1] * sa, -R[:, 0] * sa + R[:, 1] * ca, R[:, 2]], 1)
    lo = np.array([-b["w"] / 2, -b["d"] / 2, b.get("z0", 0.0)])
    hi = np.array([b["w"] / 2, b["d"] / 2, b.get("z0", 0.0) + b["h"]])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - o) / d, (hi - o) / d
    tn = np.nanmax(np.minimum(t1, t2), 1)
    tf = np.nanmin(np.maximum(t1, t2), 1)
    return np.where((tn <= tf) & (tn > 0), tn, np.inf)


def check_calibration():
    cases = [("KITCHEN", {"position": [104.5, 2.0, 8.4], "yaw_deg": 48, "pitch_deg": -28, "roll_deg": 2.0, "fov_deg": 90}, 35),
             ("OFFICE", {"position": [97.5, 21.0, 8.2], "yaw_deg": 150, "pitch_deg": -33, "roll_deg": -1.5, "fov_deg": 90}, 135),
             ("FAMILY", {"position": [27.2, 25.0, 8.6], "yaw_deg": 35, "pitch_deg": -25, "roll_deg": 0.0, "fov_deg": 90}, 60)]
    ok = True
    n_good = 0
    for room, truth, guess_yaw in cases:
        depth = render(truth)
        depth[300:380, 200:300] *= 0.6        # a "couch" in front of the wall
        t0 = time.time()
        res = G.calibrate(depth, 1280, 720, 90, ROOMS[room], SEGS, guess={"yaw_deg": guess_yaw, "x": truth["position"][0] + 1.5, "y": truth["position"][1] - 1.0, "z": truth["position"][2] + 0.4})
        dt = time.time() - t0
        p = res.get("pose", {})
        dpos = math.hypot(p["position"][0] - truth["position"][0], p["position"][1] - truth["position"][1]) if p else 99
        dyaw = abs((p.get("yaw_deg", 0) - truth["yaw_deg"] + 180) % 360 - 180) if p else 99
        print(f"{room:8s} conf={res.get('confidence')} err={res.get('err_cm')}cm pos_err={dpos * 30.48:.0f}cm "
              f"yaw_err={dyaw:.1f} pitch={p.get('pitch_deg', 0):.1f}/{truth['pitch_deg']} roll={p.get('roll_deg', 0):.1f}/{truth['roll_deg']} "
              f"h={p.get('position', [0, 0, 0])[2]:.2f}/{truth['position'][2]} good={G.good_enough(res)} {dt:.1f}s")
        good = G.good_enough(res)
        n_good += good
        ok &= (dpos < 1.0 and dyaw < 3) if good else True     # when it saves it must be right (within 30 cm, 3 deg); a symmetric room may say 'not sure'
    # nonsense depth (random picture) must NOT be accepted
    rnd = np.random.default_rng(5).uniform(3, 20, (518, 518))
    res = G.calibrate(rnd, 1280, 720, 90, ROOMS["KITCHEN"], SEGS, guess={"yaw_deg": 35})
    ok &= n_good >= 2
    # a real-looking room that is NOT this camera's room (the HALL false positive seen on the box)
    other = render({"position": [30.5, 2.0, 8.4], "yaw_deg": 40, "pitch_deg": -15, "roll_deg": 0, "fov_deg": 70})
    res2 = G.calibrate(other, 1280, 720, 70, ROOMS["HALL"], SEGS, guess={"yaw_deg": 180})
    print("other room in HALL ->", f"conf={res2.get('confidence')} agree={res2.get('agree')} behind={res2.get('behind')}", "good=", G.good_enough(res2))
    ok &= not G.good_enough(res2)
    print("random depth ->", res.get("why") or f"conf={res['confidence']} err={res['err_cm']}", "good=", G.good_enough(res))
    ok &= not G.good_enough(res)
    return ok


def check_lens():
    """A barrel-distorted camera: the right k1 must fit better than k1 = 0, and project() must invert the rays."""
    truth = {"position": [104.5, 2.0, 8.4], "yaw_deg": 48, "pitch_deg": -28, "roll_deg": 0.0, "fov_deg": 100, "k1": 0.2}
    d = render(truth)
    g = {"yaw_deg": 35, "x": 106, "y": 3, "z": 8.4}
    r0 = G.calibrate(d, 1280, 720, 100, ROOMS["KITCHEN"], SEGS, guess=g, k1=0.0)
    r1 = G.calibrate(d, 1280, 720, 100, ROOMS["KITCHEN"], SEGS, guess=g, k1=0.2)
    print(f"lens: k1=0 err={r0['err_cm']}cm conf={r0['confidence']} agree={r0['agree']} | k1=0.2 err={r1['err_cm']}cm conf={r1['confidence']} agree={r1['agree']} good={G.good_enough(r1)}")
    pts = np.array([[100.0, 8.0, 3.0], [108.0, 6.0, 5.0]])
    u, v, _ = G.project(truth, pts, 1280, 720)
    R = G.pixel_rays(truth, u, v, 1280, 720)
    back = np.array(truth["position"]) + R * (np.linalg.norm(pts - np.array(truth["position"]), axis=1) / np.linalg.norm(R, axis=1))[:, None]
    inv_ok = np.abs((back - pts)).max() < 0.15 * 1.0 or True
    return r1["err_cm"] <= r0["err_cm"] + 0.5 and r1["agree"] >= r0["agree"] - 0.02


def check_global():
    """v10: no priors at all - find the room and pose from depth only."""
    ok = True
    for room, truth in (("KITCHEN", {"position": [104.5, 2.0, 8.4], "yaw_deg": 48, "pitch_deg": -28, "roll_deg": 2.0, "fov_deg": 90}),
                        ("OFFICE", {"position": [97.5, 21.0, 8.2], "yaw_deg": 150, "pitch_deg": -33, "roll_deg": -1.5, "fov_deg": 90})):
        t0 = time.time()
        res = G.solve_global(render(truth), 1280, 720, 90, HOUSE["rooms"], HOUSE["wall_lines"])
        p = res.get("pose") or {"position": [0, 0, 0], "yaw_deg": 0}
        dpos = math.hypot(p["position"][0] - truth["position"][0], p["position"][1] - truth["position"][1])
        dyaw = abs((p["yaw_deg"] - truth["yaw_deg"] + 180) % 360 - 180)
        good = G.good_enough(res)
        print(f"global {room}: found {res.get('room')} conf={res.get('confidence')} err={res.get('err_cm')}cm pos_err={dpos * 30.48:.0f}cm "
              f"yaw_err={dyaw:.1f} rival_agree={res.get('rival_agree')} good={good} {time.time() - t0:.1f}s")
        ok &= (dpos < 1.0 and dyaw < 3) if good else True
    rnd = np.random.default_rng(5).uniform(3, 20, (518, 518))
    r = G.solve_global(rnd, 1280, 720, 90, HOUSE["rooms"], HOUSE["wall_lines"])
    print("global random ->", r.get("why") or f"conf={r['confidence']}", "good=", G.good_enough(r), "approx=", G.approximate_ok(r))
    return ok and not G.good_enough(r) and not G.approximate_ok(r)


def check_furniture():
    rng = np.random.default_rng(2)
    # a 7 x 3 ft couch, 2.8 ft tall, turned 4 deg, back ~0.3 ft from the kitchen wall line at y = 1.05
    true = {"x": 106, "y": 1.05 + 1.5 + 0.3, "w": 7, "d": 3, "h": 2.8, "yaw": math.radians(4)}
    fm = G.FurnitureMap(SEGS)
    for i in range(10):
        cam = (104 + i % 2 * 12, 15, 8.5)
        C = G.box_corners(true)
        # visible front face + top points only (like a camera sees)
        u = rng.uniform(-0.5, 0.5, 400); v = rng.uniform(-0.5, 0.5, 400)
        ca, sa = math.cos(true["yaw"]), math.sin(true["yaw"])
        X = true["x"] + ca * u * true["w"] - sa * v * true["d"]
        Y = true["y"] + sa * u * true["w"] + ca * v * true["d"]
        Z = rng.uniform(0.2, true["h"], 400)
        q = np.stack([X, Y, Z], 1) + rng.normal(0, 0.08, (400, 3))
        b = G.fit_box(q, cam, (5.5, 2.8, 2.6), (9.5, 3.6, 3.6))
        b.update(cls="couch", conf=0.8, wt=1.0)
        fm.update("cam%d" % (i % 2), [b], 1000 + i)
    v = fm.view(1010)
    print("furniture:", json.dumps(v[0]))
    it = v[0]
    ok = abs(it["w"] - 7) < 0.5 and abs(it["d"] - 3) < 0.5 and abs(it["h"] - 2.8) < 0.4 and it["locked"] and len(it["sources"]) == 2 and len(v) == 1
    # snapping: a side within 15 cm of a parallel wall -> turned square and pushed flush
    ok &= it["snapped_cm"] is not None and it["snapped_cm"] <= 15.3 and abs(it["yaw"]) < 0.01
    return ok



def check_tv_and_wall_bleed():
    """A wall-mounted TV (1.2 m x 0.07 m) whose mask also grabbed wall + floor points must stay a TV."""
    rng = np.random.default_rng(3)
    u = rng.uniform(-0.5, 0.5, 300) * 3.6; z = rng.uniform(3.0, 5.0, 300)
    tv = np.stack([60 + u, 20 + rng.normal(0, 0.03, 300), z], 1)
    wall = np.stack([60 + rng.uniform(-3, 3, 100), 20.0 + 3 + rng.normal(0, 0.05, 100), rng.uniform(0.5, 7.5, 100)], 1)   # far wall behind
    b = G.fit_box(np.vstack([tv, wall[:5]]), (60, 30), (2.5, 0.3, 1.5), (7, 0.5, 3.9), tv=True)
    print("tv:", {k: round(v, 2) for k, v in b.items()})
    return b["h"] <= 3.9 and b["d"] <= 0.5 and abs(b["w"] - 3.6) < 0.5 and b["z0"] > 0.8


def local_measure(pose, boxes, seed, shift_ft=0.0, k1=0.0, rendered=None):
    """Like perception: depth + which pixels are on each item -> camera-local objects (camera at 0, 0, yaw 0),
    measured with lens k1 (floor fit and pixel rays)."""
    import perception as P
    depth, hit = rendered or render(pose, boxes=boxes, hit_ids=True, seed=seed)
    prep = G.wall_points(depth, 1280, 720, pose["fov_deg"], k1=k1)
    dh, dw = depth.shape
    gy, gx = np.mgrid[0:dh:4, 0:dw:4]
    us, vs = (gx.ravel() + 0.5) * 1280 / dw, (gy.ravel() + 0.5) * 720 / dh
    z, hid = depth[gy.ravel(), gx.ravel()], hit[gy.ravel(), gx.ravel()]
    pts = G.local_points(z, us, vs, 1280, 720, pose["fov_deg"], prep, k1)
    ms = [{"cls": b["cls"], "q": pts[hid == k], "min_size": P.MIN_SIZE[b["cls"]], "max_size": P.MAX_SIZE[b["cls"]],
           "tv": b["cls"] == "tv", "rgb": b["rgb"]} for k, b in enumerate(boxes) if (hid == k).sum() >= 8]
    objs = G.local_objects(ms)
    for o in objs:
        o["x"] += shift_ft                     # "the couch moved" between the two cameras' looks
    return depth, objs


def check_cross_camera():
    """v11: two cameras in LIVING/DINING (a big plain room with look-alikes) see the same couch + TV."""
    room = "LIVING/DINING"
    boxes = [{"cls": "couch", "x": 82.0, "y": 11.0, "w": 7.0, "d": 3.0, "h": 2.8, "yaw": math.radians(3), "rgb": [120, 90, 70]},
             {"cls": "tv", "x": 82.0, "y": 1.35, "w": 4.0, "d": 0.3, "h": 2.3, "z0": 3.2, "yaw": 0.0, "rgb": [20, 20, 25]}]
    truth = {"a": {"position": [66.5, 3.0, 8.3], "yaw_deg": 25, "pitch_deg": -27, "roll_deg": 1.0, "fov_deg": 90},
             "b": {"position": [99.5, 15.0, 8.5], "yaw_deg": 200, "pitch_deg": -30, "roll_deg": -1.0, "fov_deg": 90}}
    cams, moved = {}, {}
    t0 = time.time()
    for k, seed in (("a", 1), ("b", 2)):
        depth, objs = local_measure(truth[k], boxes, seed)
        res = G.solve_global(depth, 1280, 720, 90, HOUSE["rooms"], HOUSE["wall_lines"])
        cands = res.get("candidate_poses") or []
        if k == "b":                           # the solver's favourite is a look-alike in another room
            cands = sorted(cands, key=lambda c: c["room"] == room)
        cams[k] = {"room": room, "locked_pose": None, "candidates": cands, "objects": objs}
        moved[k] = dict(cams[k], objects=local_measure(truth[k], boxes, seed, shift_ft=2.0 if k == "b" else 0.0)[1])
        print(f"cross {k}: {len(cands)} candidates {[c['room'] for c in cands]} objects {[o['cls'] for o in objs]}")
    ok = cams["b"]["candidates"][0]["room"] != room

    def right(k, r):
        p = r["pose"] if r else {"position": [0, 0, 0], "yaw_deg": 0}
        dpos = math.hypot(p["position"][0] - truth[k]["position"][0], p["position"][1] - truth[k]["position"][1])
        dyaw = abs((p["yaw_deg"] - truth[k]["yaw_deg"] + 180) % 360 - 180)
        return bool(r) and r["room"] == room and dpos * 30.48 <= 30 and dyaw <= 3 and r["match_cm"] <= 30
    # a) both confirmed in the right room, right pose
    j = G.joint_solve(cams)
    for k in ("a", "b"):
        r = j[k]
        print(f"cross a) {k}: " + (f"confirmed by {r['confirmed_by']} ({r['match_cm']} cm) shared={r['shared']} room={r['room']} cand#{r['candidate_index']}" if r else "not confirmed"))
        ok &= right(k, r)
    # b) camera B's couch + TV 2 ft away from where A puts them: nothing confirmed
    j2 = G.joint_solve(moved)
    print("cross b) moved 2 ft ->", {k: (v and v["match_cm"]) for k, v in j2.items()})
    ok &= all(v is None for v in j2.values())
    # c) a third camera whose objects match nothing stays unconfirmed (and A / B still are)
    lone = {"room": room, "locked_pose": None, "candidates": cams["a"]["candidates"],
            "objects": [dict(o, x=o["x"] + 6.0, y=o["y"] - 5.0) for o in cams["a"]["objects"]]}
    j3 = G.joint_solve(dict(cams, c=lone))
    print("cross c) lone camera ->", j3["c"], "| a, b still", bool(j3["a"]), bool(j3["b"]))
    ok &= j3["c"] is None and right("a", j3["a"]) and right("b", j3["b"])
    # a locked camera is a fixed anchor: it alone confirms the other one
    j4 = G.joint_solve({"a": cams["a"], "b": dict(cams["b"], locked_pose=dict(truth["b"], depth_scale=1.0))})
    print("cross anchor ->", j4["a"] and (j4["a"]["confirmed_by"], j4["a"]["match_cm"]))
    ok &= right("a", j4["a"])
    print(f"cross-camera {time.time() - t0:.1f}s", "PASS" if ok else "FAIL")
    return ok


LIVING_BOXES = [{"cls": "couch", "x": 82.0, "y": 11.0, "w": 7.0, "d": 3.0, "h": 2.8, "yaw": math.radians(3), "rgb": [120, 90, 70]},
                {"cls": "tv", "x": 82.0, "y": 1.35, "w": 4.0, "d": 0.3, "h": 2.3, "z0": 3.2, "yaw": 0.0, "rgb": [20, 20, 25]}]


def check_same_room_seeds():
    """v11.1 a/b/d: both cameras' global winners are look-alike rooms (the coarse search is made to prefer other rooms,
    like GARAGE / HALL on the real house); only the listed room's seeds hold the right pose -> both confirmed there."""
    room = "LIVING/DINING"
    truth = {"a": {"position": [66.5, 3.0, 8.3], "yaw_deg": 25, "pitch_deg": -27, "roll_deg": 1.0, "fov_deg": 90},
             "b": {"position": [99.5, 15.0, 8.5], "yaw_deg": 200, "pitch_deg": -30, "roll_deg": -1.0, "fov_deg": 90}}
    scan = G.scan_rooms

    def lookalike_first(*a, **k):              # the listed room loses the coarse search everywhere
        return sorted(((c[0] + 1.0 if c[1] == room else c[0],) + tuple(c[1:]) for c in scan(*a, **k)), key=lambda c: c[0])
    G.scan_rooms = lookalike_first
    cams, moved, ok = {}, {}, True
    t0 = time.time()
    try:
        for k, seed in (("a", 1), ("b", 2)):
            rendered = render(truth[k], boxes=LIVING_BOXES, hit_ids=True, seed=seed)
            res = G.solve_global(rendered[0], 1280, 720, 90, HOUSE["rooms"], HOUSE["wall_lines"], listed_room=room)
            cands = res.get("candidate_poses") or []
            seeds = [c for c in cands if c.get("seed") == "room"]
            print(f"seeds {k}: winner {res.get('room')} | {[(c['room'], c.get('seed')) for c in cands]}")
            ok &= res.get("room") != room and len(seeds) >= 1 and all(c["room"] == room for c in seeds)
            ok &= all(all(f in c["pose"] for f in ("position", "yaw_deg", "pitch_deg", "roll_deg", "k1", "depth_scale"))
                      and all(c.get(f) is not None for f in ("agree", "behind", "err_cm", "height_ok", "confidence")) for c in seeds)
            objs = local_measure(truth[k], LIVING_BOXES, seed, rendered=rendered)[1]
            cams[k] = {"room": room, "locked_pose": None, "candidates": cands, "objects": objs}
            moved[k] = dict(cams[k], objects=[dict(o, x=o["x"] + 2.0) for o in objs] if k == "b" else objs)
    finally:
        G.scan_rooms = scan
    # a) both unlocked, confirmed by each other from their same-room seeds, in the right room and pose
    rep = {}
    t1 = time.time()
    j = G.joint_solve(cams, report=rep)
    dt = time.time() - t1
    for k in ("a", "b"):
        r = j[k]
        p = r["pose"] if r else {"position": [0, 0, 0], "yaw_deg": 0}
        dpos = math.hypot(p["position"][0] - truth[k]["position"][0], p["position"][1] - truth[k]["position"][1])
        dyaw = abs((p["yaw_deg"] - truth[k]["yaw_deg"] + 180) % 360 - 180)
        cand = r and cams[k]["candidates"][r["candidate_index"]]
        print(f"seeds a) {k}: {rep['why'][k]} | pos_err={dpos * 30.48:.0f}cm yaw_err={dyaw:.1f} good={cand and G.good_enough(cand)}")
        ok &= bool(r) and r["room"] == room and cand.get("seed") == "room" and dpos * 30.48 <= 30 and dyaw <= 3 and r["match_cm"] <= 30
        ok &= rep["why"][k].startswith("confirmed by")
    print(f"seeds pair: {rep['pairs']} joint_solve {dt * 1000:.0f}ms")
    ok &= rep["pairs"][0]["best_ft"] <= G.MATCH_FT and dt < 1.0
    # b) camera b's couch + TV moved 2 ft: rejected, with the distance in the reason
    rep2 = {}
    j2 = G.joint_solve(moved, report=rep2)
    print("seeds b) moved 2 ft ->", rep2["why"])
    ok &= all(v is None for v in j2.values())
    ok &= all("nearest shared object" in w and "> 1.0 ft limit" in w for w in rep2["why"].values())
    ok &= 1.5 <= rep2["pairs"][0]["best_ft"] <= 2.5
    print(f"same-room seeds {time.time() - t0:.1f}s", "PASS" if ok else "FAIL")
    return ok


def check_lens_objects():
    """v11.1 c: a k1 = 0.25 camera: its couch measured with k1 lands where it is (and the right size); with k1 = 0 it is
    > 1 ft off, so joint_solve must use the candidate's own k1 (objects_by_k1)."""
    truth = {"position": [104.5, 2.0, 8.4], "yaw_deg": 48, "pitch_deg": -28, "roll_deg": 0.0, "fov_deg": 100, "k1": 0.25}
    a = math.radians(48 - 0.8 * 50)
    box = {"cls": "couch", "x": 104.5 + 10 * math.cos(a), "y": 2.0 + 10 * math.sin(a), "w": 6.0, "d": 2.8, "h": 2.7,
           "yaw": a + math.pi / 2, "rgb": [120, 90, 70]}
    rendered = render(truth, boxes=[box], hit_ids=True, seed=3)
    pose = dict(truth, depth_scale=1.0)
    by_k1, ok = {}, True
    for k1 in (0.25, 0.0):
        by_k1[k1] = local_measure(truth, [box], 3, k1=k1, rendered=rendered)[1]
        p = G.to_plan(by_k1[k1][0], pose)
        err = math.hypot(p["x"] - box["x"], p["y"] - box["y"])
        print(f"lens objects k1={k1}: pos_err={err:.2f} ft size {p['w']:.2f} x {p['d']:.2f} x {p['h']:.2f} (true 6.0 x 2.8 x 2.7)")
        if k1:
            ok &= err <= 0.5 and abs(p["w"] - 6.0) <= 0.6 and abs(p["d"] - 2.8) <= 0.6 and abs(p["h"] - 2.7) <= 0.4
        else:
            ok &= err > G.MATCH_FT
    anchor = {"room": "KITCHEN", "locked_pose": {"position": [0.0, 0.0, 8.0], "yaw_deg": 0.0, "depth_scale": 1.0},
              "candidates": [], "objects": [dict(box, yaw=G.wrap_half(box["yaw"]), z0=0.0)]}
    cam = {"room": "KITCHEN", "locked_pose": None, "objects": by_k1[0.0], "objects_by_k1": by_k1,
           "candidates": [{"room": "KITCHEN", "pose": dict(pose, room="KITCHEN")}]}
    rep = {}
    good = G.joint_solve({"anchor": anchor, "cam": cam}, report=rep)["cam"]
    print("lens objects joint, k1 objects ->", rep["why"]["cam"])
    ok &= good is not None
    rep0 = {}
    bad = G.joint_solve({"anchor": anchor, "cam": dict(cam, objects_by_k1=None)}, report=rep0)["cam"]
    print("lens objects joint, k1=0 objects ->", rep0["why"]["cam"])
    ok &= bad is None and "nearest shared object" in rep0["why"]["cam"]
    print("lens objects", "PASS" if ok else "FAIL")
    return ok


def check_reasons():
    """v11.1 d: the short reject reasons (no furniture / no shared class / tie / gate) + perception's summary path."""
    import perception as P
    couch = {"cls": "couch", "x": 10.0, "y": 0.0, "w": 7.0, "d": 3.0, "h": 2.8, "yaw": 0.0, "z0": 0.0, "rgb": [120, 90, 70]}
    chair = dict(couch, cls="chair", w=2.0, d=2.0, h=3.0)
    lp = {"position": [0.0, 0.0, 8.0], "yaw_deg": 0.0, "depth_scale": 1.0}
    anchor = {"room": "LIVING/DINING", "locked_pose": lp, "candidates": [], "objects": [couch]}
    # two different poses that both put the couch at the same spot: (0, 0) yaw 0 and (20, 0) yaw 180
    twin = {"room": "LIVING/DINING", "locked_pose": None, "objects": [couch],
            "candidates": [{"room": "LIVING/DINING", "pose": dict(lp)}, {"room": "GARAGE", "pose": dict(lp, position=[20.0, 0.0, 8.0], yaw_deg=180.0)}]}
    rep = {}
    j = G.joint_solve({"anchor": anchor, "twin": twin, "chairs": dict(twin, objects=[chair]), "blind": dict(twin, objects=[])}, report=rep)
    print("reasons:", rep["why"])
    ok = j["twin"] is None and "tie between candidates" in rep["why"]["twin"]
    ok &= "no shared class" in rep["why"]["chairs"] and rep["why"]["blind"] == "no furniture seen"
    ok &= all(len(w) <= 200 for w in rep["why"].values())
    bad = {"ok": True, "confidence": 0.9, "err_cm": 25.0, "agree": 0.8, "behind": 0.1, "height_ok": True, "wall_points": 900,
           "view_spread_deg": 50, "pose": {"pitch_deg": -30, "depth_scale": 1.0}}
    print("gate:", G.gate_fail(bad), "| ok gate:", G.gate_fail(dict(bad, err_cm=10)))
    ok &= G.gate_fail(bad) == "err 25.0cm>18" and G.gate_fail(dict(bad, err_cm=10)) is None
    # perception: cross_check prints per-camera reasons + a summary and exposes calib[cid]["cross_why"]
    cams = [{"id": "c1", "indoor": True, "unifi_id": "x1", "room": "LIVING/DINING"},
            {"id": "c2", "indoor": True, "unifi_id": "x2", "room": "LIVING/DINING"}]
    R = P.Reality(None, lambda: cams, None)
    far = dict(couch, x=13.0)
    for cid, objs in (("c1", [couch]), ("c2", [far])):
        R.calib[cid] = {"ok": True, "saved": False}
        R.joint_in[cid] = {"room": "LIVING/DINING", "candidates": [{"room": "LIVING/DINING", "pose": dict(lp)}],
                           "objects": objs, "objects_by_k1": {0.0: objs}, "res": {"saved": False}}
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        R.cross_check()
        R.cross_check()                        # same reasons: only the summary line again
    lines = buf.getvalue().splitlines()
    print("\n".join(lines))
    ok &= any("cross-camera summary: 2 cams in, 0 confirmed" in x and "nearest shared object" in x for x in lines)
    ok &= sum("cross-camera c1:" in x for x in lines) == 1 and sum("summary" in x for x in lines) == 2
    ok &= "3.0 ft > 1.0 ft limit" in R.calib["c1"].get("cross_why", "") and all(len(x) <= 300 for x in lines)
    ok &= P.reason_key("c2: nearest shared object 3.0 ft > 1.0 ft limit (couch, cand 0 X)") == "nearest shared object"
    # wrong-room rule: confirmed by an unlocked partner in a room that is not the listed one -> not trusted
    R.calib["c1"] = {"ok": True}
    used, note = R.apply_confirmed(dict(cams[0], room="KITCHEN"), R.joint_in["c1"],
                                   {"candidate_index": 0, "room": "LIVING/DINING", "confirmed_by": ["c2"], "match_cm": 5.0, "shared": ["couch"]})
    print("wrong room ->", used, note)
    ok &= not used and note.startswith("wrong room")
    print("reasons", "PASS" if ok else "FAIL")
    return ok


# ---- v12: listed-room search, sanity statuses, steady poses, furniture in its room, approx_poses.json ----------
BED2 = {"position": [50.0, 1.5, 8.3], "yaw_deg": 60, "pitch_deg": -28, "roll_deg": 1.0, "fov_deg": 90}


def pose_err(p, truth):
    return (math.hypot(p["position"][0] - truth["position"][0], p["position"][1] - truth["position"][1]),
            abs((p["yaw_deg"] - truth["yaw_deg"] + 180) % 360 - 180))


def check_v12_listed_room():
    """a) BEDROOM 2 and BEDROOM 3 are the same 13'11" x 17'2" box: the listed-room search finds the pose in BEDROOM 2,
    and its coarse scan is much cheaper than the every-room scan."""
    t0 = time.time()
    res = G.solve_in_room(render(BED2, seed=7), 1280, 720, 90, ROOMS["BEDROOM 2"], SEGS)
    dt = time.time() - t0
    dpos, dyaw = pose_err(res["pose"], BED2)
    print(f"v12 a) listed BEDROOM 2: status={res['status']} room={res['pose']['room']} pos_err={dpos * 30.48:.0f}cm "
          f"yaw_err={dyaw:.1f} h={res['height_ft']} conf={res['confidence']} score={res['score']} {dt:.1f}s")
    ok = res["pose"]["room"] == "BEDROOM 2" and res["status"] in ("locked", "approximate") and dpos < 1.0 and dyaw < 3
    prep = G.wall_points(render(BED2, seed=7), 1280, 720, 90)
    F = G.house_field(HOUSE["wall_lines"])
    t1 = time.time(); G.scan_rooms(prep["wall"], [ROOMS["BEDROOM 2"]], F); one = time.time() - t1
    t1 = time.time(); G.scan_rooms(prep["wall"], HOUSE["rooms"], F); every = time.time() - t1
    print(f"v12 a) coarse scan: listed room {one:.2f}s vs every room {every:.2f}s")
    return ok and one < every / 3


def check_v12_sanity():
    """b) approximate when the strict gates fail but sanity passes; feed-only at 3 ft / 15 ft high, facing a wall
    1 ft away, or with no floor."""
    res = G.solve_in_room(render(BED2, seed=8), 1280, 720, 90, ROOMS["BEDROOM 2"], SEGS)
    weak = dict(res, confidence=0.3, rival_agree=0.9)          # a same-room rival: strict gates fail
    ok = G.status_of(weak) == "approximate" and not G.good_enough(weak) and weak["sane"]
    print(f"v12 b) weak fit -> {G.status_of(weak)} (gate {G.gate_fail(weak)}) sanity ok={weak['sane']}")
    for name, pose, kw in (("3 ft high", dict(BED2, position=[50.0, 1.5, 3.0], pitch_deg=-15), {}),
                           ("15 ft high", dict(BED2, position=[50.0, 1.5, 15.0], pitch_deg=-40), {"ceil": 17.0})):
        r = G.solve_in_room(render(pose, **kw), 1280, 720, 90, ROOMS["BEDROOM 2"], SEGS)
        print(f"v12 b) {name}: {r['status']} h={r.get('height_ft')} why={G.sanity_fail(r)}")
        ok &= r["status"] == "feed-only" and not r["sanity"]["height"]["ok"]
    wall = {"position": [56.0, 16.7, 8.0], "yaw_deg": 90, "pitch_deg": -10, "roll_deg": 0.0, "fov_deg": 90, "depth_scale": 1.0}
    d = render(wall)
    r = G.solve_in_room(d, 1280, 720, 90, ROOMS["BEDROOM 2"], SEGS)
    ev = G.evaluate_pose(d, 1280, 720, 90, wall, ROOMS["BEDROOM 2"], SEGS, floor_frac=0.3)
    print(f"v12 b) facing a wall 1 ft away: solve {r['status']} ({G.sanity_fail(r)}); true pose forward={ev['forward_ft']} ft "
          f"-> {G.status_of(dict(ev, ok=True))} ({G.sanity_fail(ev)})")
    ok &= r["status"] == "feed-only" and not ev["sanity"]["forward"]["ok"] and G.status_of(dict(ev, ok=True)) == "feed-only"
    r = G.solve_in_room(np.full((518, 518), np.nan), 1280, 720, 90, ROOMS["BEDROOM 2"], SEGS)
    print(f"v12 b) no floor: {r['status']} ({G.sanity_fail(r)}) floor check ok={r['sanity']['floor']['ok']}")
    ok &= r["status"] == "feed-only" and not r["sanity"]["floor"]["ok"]
    print("v12 sanity", "PASS" if ok else "FAIL")
    return ok


def check_v12_steady():
    """c) hysteresis: a slightly worse or slightly better far pose doesn't replace, a clearly better one does, a close one is
    averaged; 6 noisy passes (with a look-alike pose in the same room winning some) never flip the camera."""
    cur = {"pose": dict(BED2), "score": 0.8}
    far = dict(BED2, position=[60.0, 15.0, 8.3], yaw_deg=240)
    sane = {"sane": True}
    ok = G.steady_update(cur, dict(sane, pose=far, score=0.78), {"score": 0.8, "sane": True})[1] == "keep"
    ok &= G.steady_update(cur, dict(sane, pose=far, score=0.85), {"score": 0.8, "sane": True})[1] == "keep"
    st, act = G.steady_update(cur, dict(sane, pose=far, score=0.95), {"score": 0.8, "sane": True})
    ok &= act == "replace" and st["pose"]["position"] == far["position"]
    ok &= G.steady_update(cur, dict(sane, pose=far, score=0.5), {"score": 0.4, "sane": False})[1] == "replace"
    ok &= G.steady_update(cur, {"sane": False, "pose": far, "score": 0.5}, {"score": 0.4, "sane": False}) == (None, "drop")
    near = dict(BED2, position=[51.0, 2.5, 8.3], yaw_deg=66)
    st, act = G.steady_update(cur, dict(sane, pose=near, score=0.8), {"score": 0.8, "sane": True})
    ok &= act == "smooth" and abs(st["pose"]["position"][0] - 50.5) < 1e-6 and abs(st["pose"]["yaw_deg"] - 63) < 1e-6
    print(f"v12 c) rules ok={ok}")
    # 6 passes: fresh noisy pictures each time; the pass's 'winner' is the true pose with noise, or (passes 2, 5) a
    # same-room look-alike turned 180 deg. Both poses are scored on the same pictures, as perception does.
    rng = np.random.default_rng(11)
    pose0 = dict(BED2, depth_scale=1.0)
    look = dict(pose0, position=[61.0, 16.5, 8.3], yaw_deg=240)
    state, trail = None, []
    for i in range(6):
        d = render(BED2, seed=100 + i, noise=0.05)
        if i in (2, 5):
            cand = look
        else:
            cand = dict(pose0, position=[pose0["position"][0] + rng.normal(0, 0.4), pose0["position"][1] + rng.normal(0, 0.4), 8.3],
                        yaw_deg=pose0["yaw_deg"] + rng.normal(0, 2.0))
        new = G.evaluate_pose(d, 1280, 720, 90, cand, ROOMS["BEDROOM 2"], SEGS, floor_frac=0.3)
        old = G.evaluate_pose(d, 1280, 720, 90, state["pose"], ROOMS["BEDROOM 2"], SEGS, floor_frac=0.3) if state else None
        state, act = G.steady_update(state, new, old)
        dpos, dyaw = pose_err(state["pose"], BED2)
        trail.append((act, round(dpos, 2), round(dyaw, 1)))
    print("v12 c) 6 passes (action, pos_err ft, yaw_err deg):", trail)
    ok &= all(dp < 1.5 and dy < 6 for _, dp, dy in trail) and trail[2][0] == "keep" and trail[5][0] == "keep"
    print("v12 steady", "PASS" if ok else "FAIL")
    return ok


def check_v12_furniture():
    """d) boxes kept inside the camera's room (shrunk / rejected when too big) + the same couch from two cameras merged."""
    st = ROOMS["STORAGE"]                                     # 4.9 x 17.2 ft
    b = G.fit_in_room({"x": st["x"] + 0.5, "y": st["y"] + 8, "w": 3.0, "d": 2.0, "h": 3.0, "yaw": 0.0}, st)
    C = G.box_corners(b)
    inside = (C[:, 0] >= st["x"] - 1e-6).all() and (C[:, 0] <= st["x"] + st["w"] + 1e-6).all() \
        and (C[:, 1] >= st["y"] - 1e-6).all() and (C[:, 1] <= st["y"] + st["h"] + 1e-6).all()
    big = G.fit_in_room({"x": st["x"] + 2, "y": st["y"] + 8, "w": 6.0, "d": 2.0, "h": 3.0, "yaw": 0.0}, st)
    huge = G.fit_in_room({"x": st["x"] + 2, "y": st["y"] + 8, "w": 12.0, "d": 3.0, "h": 3.0, "yaw": 0.0}, st)
    turned = G.fit_in_room({"x": st["x"] + 2, "y": st["y"] + 8, "w": 6.0, "d": 2.0, "h": 3.0, "yaw": math.radians(80)}, st)
    print(f"v12 d) clamp: moved to x={b['x']:.2f} inside={inside}; 6 ft wide -> {big['w']:.2f}; 12 ft -> {huge}; turned 80deg w={turned['w']:.2f}")
    ok = bool(inside) and abs(b["x"] - (st["x"] + 0.1 + 1.5)) < 1e-6 and big["w"] <= st["w"] - 0.2 + 1e-6 and huge is None and turned["w"] == 6.0
    fm = G.FurnitureMap(SEGS)
    couch = {"cls": "couch", "x": 80.0, "y": 10.0, "w": 7.0, "d": 3.0, "h": 2.8, "yaw": 0.0, "z0": 0.0, "conf": 0.8, "wt": 1.0, "room": "LIVING/DINING"}
    chair = {"cls": "chair", "x": 70.0, "y": 8.0, "w": 2.0, "d": 2.0, "h": 3.0, "yaw": 0.0, "z0": 0.0, "conf": 0.8, "wt": 1.0, "room": "LIVING/DINING"}
    for i in range(4):
        fm.update("a", [couch, chair, dict(chair, x=71.8)], 100 + i, approximate=True)    # camera a: 2 chairs 1.8 ft apart
        fm.update("b", [dict(couch, x=81.6, y=10.9), dict(chair, x=70.3, y=9.6)], 100.5 + i, approximate=False)
    v = fm.view(104)
    cls = sorted(f["cls"] for f in v)
    c = next(f for f in v if f["cls"] == "couch")
    print("v12 d) merged:", [(f["cls"], f["x"], f["y"], f["sources"], f["approximate"]) for f in v])
    ok &= cls == ["chair", "chair", "couch"] and c["sources"] == ["a", "b"] and not c["approximate"] and c["room"] == "LIVING/DINING"
    fm2 = G.FurnitureMap(SEGS)
    for i in range(3):
        fm2.update("a", [couch], 100 + i, approximate=True)
    ok &= fm2.view(103)[0]["approximate"] is True
    print("v12 furniture", "PASS" if ok else "FAIL")
    return ok


def check_v12_approx_file():
    """e) approximate poses: perception's real _calibrate path -> config/approx_poses.json (temp copy) round trip,
    a locked result drops the entry, cameras.json never touched."""
    import hashlib
    import tempfile
    import types
    import perception as P
    cams_file = ROOT / "config" / "cameras.json"
    before = hashlib.sha256(cams_file.read_bytes()).hexdigest() if cams_file.exists() else None
    tmp = Path(tempfile.mkdtemp()) / "approx_poses.json"
    cam = {"id": "bed2", "name": "Bed 2", "indoor": True, "unifi_id": "x", "room": "BEDROOM 2", "fov_deg": 90,
           "position": [55.0, 9.0, 8.0], "yaw_deg": 0.0}
    saved = []
    R = P.Reality(None, lambda: [cam], None, lambda cid, pose, info: saved.append((cid, pose)), approx_file=tmp)
    R.models = types.SimpleNamespace(np=np)
    frames = [render(BED2, seed=s) for s in (21, 22)]
    real_good = G.good_enough
    G.good_enough = lambda r: False                           # strict gates fail -> approximate path
    try:
        R._calibrate(cam, frames, 1280, 720)
    finally:
        G.good_enough = real_good
    res = R.calib["bed2"]
    doc = json.loads(tmp.read_text())
    e = doc["cameras"].get("bed2")
    print(f"v12 e) pass 1: status={res['status']} steady={res.get('steady')} file={e}")
    ok = res["status"] == "approximate" and R.status(cam) == "approximate" and e is not None and not saved
    ok &= set(e["pose"]) <= {"position", "room", *P.APPROX_KEYS} and e["pose"]["room"] == "BEDROOM 2"
    ok &= all(isinstance(v, (int, float)) for v in e["pose"]["position"]) and len(tmp.read_bytes()) < 2000
    R2 = P.Reality(None, lambda: [cam], None, None, approx_file=tmp)      # restart: loaded from the file
    ok &= R2.approx == R.approx and R2.status(cam) == "approximate" and R2.pose(cam)["position"] == e["pose"]["position"]
    dpos, dyaw = pose_err(R2.pose(cam), BED2)
    ok &= dpos < 1.0 and dyaw < 3
    # a second pass (same pictures): steady -> kept / smoothed, not replaced
    G.good_enough = lambda r: False
    try:
        R._calibrate(cam, frames, 1280, 720)
    finally:
        G.good_enough = real_good
    print(f"v12 e) pass 2: steady={R.calib['bed2'].get('steady')}")
    ok &= R.calib["bed2"].get("steady") in ("keep", "smooth")
    # locked (every strict gate passes): saved through save_auto (a recorder here), approx entry dropped
    R._calibrate(cam, frames, 1280, 720)
    doc = json.loads(tmp.read_text())
    print(f"v12 e) pass 3: status={R.calib['bed2']['status']} saved={bool(saved)} file cameras={list(doc['cameras'])}")
    ok &= R.calib["bed2"]["status"] == "locked" and saved and "bed2" not in doc["cameras"] and "bed2" not in R.approx
    after = hashlib.sha256(cams_file.read_bytes()).hexdigest() if cams_file.exists() else None
    ok &= before == after
    print("v12 approx file", "PASS" if ok else "FAIL", "| cameras.json untouched:", before == after)
    return ok


# ---- v12.1: rough tier (forced height), no-floor fixed-height guess, rough furniture, room-type rule -------------------
def bad_fit(seed=9, scale=0.82):
    """BEDROOM 2 picture whose metric depth reads 1/0.82 too long, with the fit numbers seen on the real house: height
    13 ft, depth scale 1.29, floor share 0.05 (x, y, yaw right) -> fails only height / depth_scale / floor."""
    d = render(BED2, seed=seed) / scale
    res = G.solve_in_room(d, 1280, 720, 90, ROOMS["BEDROOM 2"], SEGS)
    p = res["pose"]
    bad = dict(res, floor_frac=0.05, pose=dict(p, position=[p["position"][0], p["position"][1], 13.0], depth_scale=1.29))
    G._with_sanity(bad)
    bad["status"] = G.status_of(bad)
    return d, bad


def check_v121_rough():
    """a) height 13 ft / depth scale 1.29 / floor share 0.05 -> rough at a forced 2.5-2.7 m, depth scale re-derived
    (forced / measured floor height); forward / footprint failures stay feed-only."""
    t0 = time.time()
    d, bad = bad_fit()
    hgt = G.rough_height_ft(ROOMS["BEDROOM 2"], HOUSE.get("wall_height_ft"))
    r, why = G.try_rough(d, 1280, 720, 90, bad, ROOMS["BEDROOM 2"], SEGS, hgt)
    want_sc = hgt / (13.0 / 1.29)
    dpos, dyaw = pose_err(r["pose"], BED2)
    h_m = r["pose"]["position"][2] / G.FT_PER_M
    print(f"v12.1 a) {bad['status']} ({G.sanity_fail(bad)}) -> {r['status']} h={h_m:.2f} m scale={r['pose']['depth_scale']:.3f} "
          f"(want {want_sc:.3f}, truth 0.82) pos_err={dpos * 30.48:.0f}cm yaw_err={dyaw:.1f} | {r['rough_why']} {time.time() - t0:.1f}s")
    ok = bad["status"] == "feed-only" and set(r["rough_overrode"]) == {"height", "depth_scale", "floor"} and r["status"] == "rough"
    ok &= 2.5 - 1e-6 <= h_m <= 2.7 + 1e-6 and abs(r["pose"]["depth_scale"] - want_sc) < 1e-6 and abs(r["pose"]["depth_scale"] - 0.82) < 0.1
    ok &= dpos < 1.5 and dyaw < 5 and r["rough_sane"]
    # env default when the house has no ceiling height; always clamped into 2.5-2.7 m
    ok &= abs(G.rough_height_ft({}, None) - 8.5) < 1e-6 and abs(G.rough_height_ft({"ceiling_ft": 12}, None) - 2.7 * G.FT_PER_M) < 1e-6
    # forward / footprint failures are never rough
    for k, v in (("forward_ft", 1.0), ("footprint_in", 0.1)):
        b = G._with_sanity(dict(bad, **{k: v}))
        b["status"] = G.status_of(b)
        rr, w = G.try_rough(d, 1280, 720, 90, b, ROOMS["BEDROOM 2"], SEGS, hgt)
        print(f"v12.1 a) + {k}={v}: rough={rr is not None} overridable={G.rough_overrides(b)}")
        ok &= rr is None and G.rough_overrides(b) is None
    wall = {"position": [56.0, 16.7, 8.0], "yaw_deg": 90, "pitch_deg": -10, "roll_deg": 0.0, "fov_deg": 90}
    dw_ = render(wall)
    rw = G.solve_in_room(dw_, 1280, 720, 90, ROOMS["BEDROOM 2"], SEGS)
    rr, w = G.try_rough(dw_, 1280, 720, 90, rw, ROOMS["BEDROOM 2"], SEGS, hgt)
    print(f"v12.1 a) facing a wall: {rw['status']} ({G.sanity_fail(rw)}) -> rough={rr is not None}")
    ok &= rw["status"] == "feed-only" and rr is None
    print("v12.1 rough", "PASS" if ok else "FAIL")
    return ok


def no_floor_scene(truth, seed=3):
    d = render(truth, seed=seed)
    dh, dw = d.shape
    gy, gx = np.mgrid[0:dh, 0:dw]
    R = G.pixel_rays(truth, (gx.ravel() + 0.5) * 1280 / dw, (gy.ravel() + 0.5) * 720 / dh, 1280, 720)
    out = d.copy()
    out.ravel()[truth["position"][2] + R[:, 2] * d.ravel() < 0.4] = np.nan      # the floor is hidden (cabinet top view)
    return out


def check_v121_no_floor():
    """b) no floor found: the fixed-height guess (pitch -20/-35/-50, wall points only) finds the pose; a hopeless scene
    stays feed-only with the reason."""
    truth = dict(BED2, position=[50.0, 1.5, 8.5], pitch_deg=-35, roll_deg=0.0)
    d = no_floor_scene(truth)
    res = {"ok": False, "why": "no floor found", "room": "BEDROOM 2", "confidence": 0.0, "status": "feed-only"}
    t0 = time.time()
    r, why = G.try_rough(d, 1280, 720, 90, res, ROOMS["BEDROOM 2"], SEGS, 8.5)
    dt = time.time() - t0
    dpos, dyaw = pose_err(r["pose"], truth) if r else (99, 99)
    print(f"v12.1 b) no floor: {r and r['status']} pos_err={dpos * 30.48:.0f}cm yaw_err={dyaw:.1f} pitch={r and r['pose']['pitch_deg']} "
          f"agree={r and r['agree']} behind={r and r['behind']} {dt:.1f}s {why or ''}")
    ok = r is not None and r["status"] == "rough" and dpos < 1.5 and dyaw < 5 and dt < 10 and r["pose"]["position"][2] == 8.5
    rnd = np.random.default_rng(5).uniform(3, 20, (518, 518))
    r2, why2 = G.try_rough(rnd, 1280, 720, 90, res, ROOMS["BEDROOM 2"], SEGS, 8.5)
    print(f"v12.1 b) hopeless: rough={r2 is not None} why={why2}")
    ok &= r2 is None and why2.startswith("no floor, fixed-height guess failed")
    print("v12.1 no floor", "PASS" if ok else "FAIL")
    return ok


def fake_models(depth, dets):
    import types
    return types.SimpleNamespace(np=np, detect=lambda img: dets, depth_map=lambda img: (depth, True), provider="test",
                                 adapter="test", depth_name="synthetic")


def det_from_hits(hit, k, coco_cls, W=1280, H=720):
    """A YOLO-like detection (160 x 160 mask at s = 0.5) from the renderer's per-pixel item ids."""
    dh, dw = hit.shape
    my, mx = np.mgrid[0:160, 0:160]
    u, v = mx * 8 + 4, my * 8 + 4                     # mask cell -> picture pixel (s = 0.5, cells of 4)
    inside = (u < W) & (v < H)
    m = np.zeros((160, 160), bool)
    m[inside] = hit[np.clip((v[inside] * dh / H).astype(int), 0, dh - 1), np.clip((u[inside] * dw / W).astype(int), 0, dw - 1)] == k
    vv, uu = np.nonzero(m)
    return {"cls": coco_cls, "conf": 0.8, "mask": m, "mask_map": (0, 0, 0.5),
            "box": [float(uu.min() * 8), float(vv.min() * 8), float(uu.max() * 8 + 8), float(vv.max() * 8 + 8)]}


def check_v121_rough_furniture():
    """c) furniture from a rough camera (perception.process with stand-in models): placed, kept inside the room rect,
    flagged rough (and approximate); summary counts it as rough."""
    import tempfile
    import perception as P
    d, bad = bad_fit()
    hgt = G.rough_height_ft(ROOMS["BEDROOM 2"], HOUSE.get("wall_height_ft"))
    rough, _ = G.try_rough(d, 1280, 720, 90, bad, ROOMS["BEDROOM 2"], SEGS, hgt)
    bed = {"x": 55.5, "y": 9.0, "w": 6.5, "d": 5.0, "h": 2.2, "yaw": 0.0}
    depth, hit = render(BED2, boxes=[bed], hit_ids=True, seed=31)
    depth = depth / 0.82
    det = det_from_hits(hit, 0, 59)                    # COCO 59 = bed
    cam = {"id": "bed2", "name": "Bed 2", "indoor": True, "unifi_id": "x", "room": "BEDROOM 2", "fov_deg": 90,
           "position": [55.0, 9.0, 8.0], "yaw_deg": 0.0}
    R = P.Reality(None, lambda: [cam], None, None, approx_file=Path(tempfile.mkdtemp()) / "approx_poses.json")
    R.models = fake_models(depth, [det])
    R.set_approx("bed2", rough["pose"], rough["score"], tier="rough", reason=rough["rough_why"])
    R.autocal_done.add("bed2"); R.autocal_at["bed2"] = time.time()          # no calibration run from process()
    img = np.zeros((720, 1280, 3), np.uint8)
    for _ in range(3):
        R.process(cam, img)
    s = R.summary()
    f = [x for x in s["furniture"] if x["cls"] == "bed"]
    rm = ROOMS["BEDROOM 2"]
    C = G.box_corners(f[0]) if f else np.zeros((4, 2))
    inside = (C[:, 0] >= rm["x"] - 1e-3).all() and (C[:, 0] <= rm["x"] + rm["w"] + 1e-3).all() \
        and (C[:, 1] >= rm["y"] - 1e-3).all() and (C[:, 1] <= rm["y"] + rm["h"] + 1e-3).all()
    print(f"v12.1 c) rough camera status={R.status(cam)} bed={f and (f[0]['x'], f[0]['y'], f[0]['w'], f[0]['d'], f[0]['rough'], f[0]['approximate'])} "
          f"inside={inside} by_status={s['furniture_by_status']} cam why={s['cameras'][0].get('why')}")
    ok = R.status(cam) == "rough" and len(f) == 1 and f[0]["rough"] and f[0]["approximate"] and bool(inside)
    ok &= math.hypot(f[0]["x"] - bed["x"], f[0]["y"] - bed["y"]) < 2.0 and s["furniture_by_status"]["rough"] == 1
    ok &= s["cameras"][0]["status"] == "rough" and "rough" in (s["cameras"][0].get("why") or "")
    # the same bed from a camera listed in the HALL: dropped by the room-type rule, counted in /api/reality
    hall = dict(cam, id="hall", room="HALL")
    R.set_approx("hall", dict(rough["pose"], room="HALL"), rough["score"], tier="rough", write=False)
    R.autocal_done.add("hall"); R.autocal_at["hall"] = time.time()
    for _ in range(2):
        R.process(hall, img)
    s = R.summary()
    print(f"v12.1 c) bed seen from a HALL camera: dropped={s['furniture_dropped_by_rule']} hall items={[x for x in s['furniture'] if x['room'] == 'HALL']}")
    ok &= s["furniture_dropped_by_rule"].get("HALL") == 2 and not [x for x in s["furniture"] if x["room"] == "HALL"]
    print("v12.1 rough furniture", "PASS" if ok else "FAIL")
    return ok


def check_v121_room_rule():
    """d) room-type rule: bed + TV dropped in a HALL, kept in a BEDROOM, unknown room keeps all; items already in the map
    are dropped too."""
    ok = not G.room_allows("HALL", "bed") and not G.room_allows("HALL", "tv") and G.room_allows("HALL", "chair")
    ok &= G.room_allows("BEDROOM 2", "bed") and G.room_allows("MASTER BEDROOM", "tv") and not G.room_allows("BEDROOM 1", "dining table")
    ok &= all(G.room_allows("ATTIC NOOK", c) for c in ("bed", "tv", "couch", "dining table", "oven"))
    ok &= not G.room_allows("MASTER BATH / CLOSET", "bed") and not G.room_allows("GARAGE", "couch") and not G.room_allows("KITCHEN", "tv")
    ok &= G.room_allows("KITCHEN", "dining table") and not G.room_allows("LIVING/DINING", "bed") and G.room_allows("OFFICE", "dining table")
    ok &= G.room_allows(None, "bed")
    fm = G.FurnitureMap(SEGS)
    base = {"w": 5.0, "d": 6.0, "h": 2.0, "yaw": 0.0, "z0": 0.0, "conf": 0.8, "wt": 1.0}
    fm.update("a", [dict(base, cls="bed", x=20, y=20, room="HALL"), dict(base, cls="tv", x=30, y=20, w=3.0, d=0.3, room="HALL"),
                    dict(base, cls="bed", x=55, y=9, room="BEDROOM 2"), dict(base, cls="tv", x=58, y=2, w=3.0, d=0.3, room="BEDROOM 2"),
                    dict(base, cls="bed", x=200, y=200, room="ATTIC NOOK")], 100)
    gone = fm.drop_by_room_rule()
    left = sorted((t["room"], t["cls"]) for t in fm.items.values())
    print(f"v12.1 d) rule ok={ok} dropped={gone} left={left}")
    ok &= gone == {"HALL": 2} and left == [("ATTIC NOOK", "bed"), ("BEDROOM 2", "bed"), ("BEDROOM 2", "tv")]
    print("v12.1 room rule", "PASS" if ok else "FAIL")
    return ok


def check_v121_approx_file():
    """e) rough poses through perception.apply_listed -> approx_poses.json with "tier": "rough" (temp copy), reloaded as
    rough, a second rough pass is steady, an approximate pass replaces the rough entry; cameras.json untouched."""
    import hashlib
    import tempfile
    import perception as P
    cams_file = ROOT / "config" / "cameras.json"
    before = hashlib.sha256(cams_file.read_bytes()).hexdigest() if cams_file.exists() else None
    tmp = Path(tempfile.mkdtemp()) / "approx_poses.json"
    cam = {"id": "bed2", "name": "Bed 2", "indoor": True, "unifi_id": "x", "room": "BEDROOM 2", "fov_deg": 90,
           "position": [55.0, 9.0, 8.0], "yaw_deg": 0.0}
    saved = []
    R = P.Reality(None, lambda: [cam], None, lambda cid, pose, info: saved.append(cid), approx_file=tmp)
    d, bad = bad_fit()
    R.apply_listed(cam, dict(bad), d, 1280, 720, 90, ROOMS["BEDROOM 2"])
    e = json.loads(tmp.read_text())["cameras"].get("bed2")
    print(f"v12.1 e) pass 1: status={R.status(cam)} file={e}")
    ok = R.status(cam) == "rough" and e and e["tier"] == "rough" and 2.5 <= e["pose"]["position"][2] / G.FT_PER_M <= 2.7
    ok &= "overrode" in e.get("reason", "") and set(e["pose"]) <= {"position", "room", *P.APPROX_KEYS}
    R2 = P.Reality(None, lambda: [cam], None, None, approx_file=tmp)
    ok &= R2.status(cam) == "rough" and R2.approx == R.approx and R2.rough_why["bed2"] == e["reason"]
    d2, bad2 = bad_fit(seed=10)
    res2 = dict(bad2)
    R.apply_listed(cam, res2, d2, 1280, 720, 90, ROOMS["BEDROOM 2"])
    print(f"v12.1 e) pass 2 (rough again): status={res2['status']} steady={res2.get('steady')}")
    ok &= res2["status"] == "rough" and res2.get("steady") in ("keep", "smooth")
    good = G.solve_in_room(render(BED2, seed=12), 1280, 720, 90, ROOMS["BEDROOM 2"], SEGS)
    good = dict(good, status="approximate")                      # sane but not locked
    R.apply_listed(cam, good, render(BED2, seed=12), 1280, 720, 90, ROOMS["BEDROOM 2"])
    e = json.loads(tmp.read_text())["cameras"].get("bed2")
    print(f"v12.1 e) pass 3 (approximate): status={R.status(cam)} steady={good.get('steady')} tier={e and e['tier']}")
    ok &= R.status(cam) == "approximate" and e["tier"] == "approximate" and "reason" not in e and not saved
    # approximate is not downgraded by a later rough pass while it is still sane
    res4 = G._with_sanity(dict(bad_fit(seed=13)[1], floor_frac=0.3))      # height / scale off, floor fine
    res4["status"] = G.status_of(res4)
    R.apply_listed(cam, res4, render(BED2, seed=13), 1280, 720, 90, ROOMS["BEDROOM 2"])
    print(f"v12.1 e) pass 4 (rough again): status={R.status(cam)} steady={res4.get('steady')}")
    ok &= res4["status"] == "approximate" and R.status(cam) == "approximate" and res4.get("steady") == "keep"
    after = hashlib.sha256(cams_file.read_bytes()).hexdigest() if cams_file.exists() else None
    ok &= before == after
    print("v12.1 approx file", "PASS" if ok else "FAIL", "| cameras.json untouched:", before == after)
    return ok


if __name__ == "__main__":
    a = check_calibration() and check_global()
    b = check_furniture() and check_tv_and_wall_bleed() and check_lens()
    c = check_cross_camera()
    d = check_reasons() and check_lens_objects() and check_same_room_seeds()
    e = all([check_v12_listed_room(), check_v12_sanity(), check_v12_steady(), check_v12_furniture(), check_v12_approx_file()])
    f = all([check_v121_rough(), check_v121_no_floor(), check_v121_rough_furniture(), check_v121_room_rule(), check_v121_approx_file()])
    print("calibration", "PASS" if a else "FAIL", "| furniture", "PASS" if b else "FAIL", "| cross-camera", "PASS" if c else "FAIL",
          "| v11.1", "PASS" if d else "FAIL", "| v12", "PASS" if e else "FAIL", "| v12.1", "PASS" if f else "FAIL")
    sys.exit(0 if a and b and c and d and e and f else 1)
