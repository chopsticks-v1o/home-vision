"""
test_pose.py - box tests for v15 body pose (pose.py + its use in perception.py). Synthetic only: no real
people, no camera pictures; nothing is written outside a temp folder.

Run it:   python3 tools/test_pose.py        (Windows: py -3.12 tools\\test_pose.py)
          HV_POSE_MODEL=<path to yolov8n-pose.onnx> also times the real model (default: models folder /
          /workspace/hv-models13); without the file that part is skipped.

    a) decode(): a hand-made output0 tensor with one pose at a known place (+ a weaker duplicate -> NMS)
       and match() to YOLO boxes by IoU; crop_region() stays inside the picture
    b) heading: a 3D stick figure at a known plan heading, projected through a known camera pose
       (geometry.project) -> front / back / side / diagonal views within +-20 deg; side-on without a nose -> None
    c) sit / stand / walk with hysteresis on synthetic sequences (no flicker near the thresholds);
       heading from motion when there are no keypoints; a front/back flip is fixed by the motion
    d) perception: track_people fills heading / state / speed / vx / vy / t; /api/reality people[] has them
       and no keypoints; paused game mode -> no pose calls; missing model file -> pose off, one log line
    e) the real model loads on CPU and runs on a random picture (timing printed)
"""
import io
import math
import os
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

import geometry as G  # noqa: E402
import pose as PZ  # noqa: E402

failures = 0


def check(what, ok):
    global failures
    print(("ok   " if ok else "FAIL ") + what)
    failures += not ok


def angdiff(a, b):
    return abs(PZ.wrap180(a - b))


# ---------------------------------------------------------------------------
def test_decode():
    out = np.zeros((1, 56, 8400), np.float32)
    kp = np.zeros((17, 3), np.float32)
    for i in range(17):
        kp[i] = (300 + i, 200 + 10 * i, 0.9)

    def put(j, cx, cy, w, h, s):
        out[0, :5, j] = (cx, cy, w, h, s)
        out[0, 5:, j] = kp.ravel()
    put(10, 320, 280, 100, 240, 0.92)
    put(11, 322, 281, 102, 238, 0.80)                    # duplicate of the same person: NMS drops it
    put(500, 100, 100, 40, 90, 0.10)                     # below the score threshold
    poses = PZ.decode(out)
    check("decode: one pose after threshold + NMS", len(poses) == 1)
    p = poses[0]
    check("decode: box at the known place", np.allclose(p["box"], [270, 160, 370, 400], atol=0.01) and abs(p["score"] - 0.92) < 1e-6)
    check("decode: 17 keypoints (x, y, conf) in order", p["kp"].shape == (17, 3) and np.allclose(p["kp"][16], [316, 360, 0.9]))
    boxes = [[600, 0, 640, 50], [265, 150, 372, 405]]
    check("match: pose goes to the overlapping YOLO box only", PZ.match(poses, boxes) == [None, 0])
    check("match: nothing overlapping -> None", PZ.match(poses, [[0, 0, 10, 10]]) == [None])
    x1, y1, x2, y2, s, left, top = PZ.crop_region([[10, 20, 30, 60]], 1280, 720)
    check("crop_region: small box -> >= 256 px crop inside the picture",
          0 <= x1 < x2 <= 1280 and 0 <= y1 < y2 <= 720 and x2 - x1 >= 256 and y2 - y1 >= 256 and abs(s - 2.5) < 0.01)
    x1, y1, x2, y2, s, left, top = PZ.crop_region([[0, 0, 1280, 720]], 1280, 720)
    check("crop_region: whole picture -> letterbox 0.5x, padded top", (x1, y1, x2, y2) == (0, 0, 1280, 720) and s == 0.5 and top == 140)


# ---------------------------------------------------------------------------
CAM = {"position": [0.0, 0.0, 8.0], "yaw_deg": 0.0, "pitch_deg": -25.0, "roll_deg": 0.0, "fov_deg": 90}
W, H = 1280, 720


def skeleton(px, py, heading_deg, sit=False):
    """3D COCO joints (plan feet, z up) of a person at (px, py) facing heading_deg. Left = F x up (plan y south)."""
    h = math.radians(heading_deg)
    F = np.array([math.cos(h), math.sin(h), 0.0])
    L = np.array([F[1], -F[0], 0.0])                     # facing east -> left is north (-y)
    P = np.array([px, py, 0.0])
    z = np.array([0, 0, 1.0])
    hip_z = 1.6 if sit else 3.0
    sh_z = hip_z + 1.6
    j = {}
    j[PZ.NOSE] = P + z * (sh_z + 0.75) + F * 0.35
    j[PZ.LEYE] = P + z * (sh_z + 0.9) + F * 0.3 + L * 0.12
    j[PZ.REYE] = P + z * (sh_z + 0.9) + F * 0.3 - L * 0.12
    j[PZ.LEAR] = P + z * (sh_z + 0.85) + L * 0.28
    j[PZ.REAR] = P + z * (sh_z + 0.85) - L * 0.28
    for side, sg in ((0, 1), (1, -1)):
        j[PZ.LSH + side] = P + z * sh_z + L * 0.65 * sg
        j[7 + side] = P + z * (sh_z - 1.0) + L * 0.75 * sg
        j[9 + side] = P + z * (sh_z - 1.9) + L * 0.75 * sg
        j[PZ.LHIP + side] = P + z * hip_z + L * 0.45 * sg
        if sit:
            j[PZ.LKNEE + side] = P + z * hip_z + L * 0.45 * sg + F * 1.5
            j[PZ.LANK + side] = P + z * 0.3 + L * 0.45 * sg + F * 1.5
        else:
            j[PZ.LKNEE + side] = P + z * 1.6 + L * 0.42 * sg
            j[PZ.LANK + side] = P + z * 0.3 + L * 0.4 * sg
    pts = np.array([j[i] for i in range(17)])
    u, v, _ = G.project(CAM, pts, W, H)
    to_cam = np.array(CAM["position"][:2]) - P[:2]
    facing = float(F[:2] @ (to_cam / np.linalg.norm(to_cam)))
    conf = np.full(17, 0.9)
    conf[[PZ.NOSE, PZ.LEYE, PZ.REYE]] = 0.9 if facing > 0.15 else 0.05     # face hidden from behind / side-on away
    kp = np.stack([u, v, conf], 1)
    box = [float(u.min()) - 10, float(v.min()) - 15, float(u.max()) + 10, float(v.max()) + 10]
    return kp, box


def test_heading():
    for px, py in ((14.0, 0.0), (12.0, 5.0), (9.0, -6.0)):
        toward = math.degrees(math.atan2(-py, -px)) % 360
        cases = [("front view (facing the camera)", toward), ("back view", toward + 180),
                 ("side view (facing camera-right)", toward + 90 + 180 * 0), ("side view (other way)", toward - 90),
                 ("diagonal front", toward + 40), ("diagonal back", toward + 150)]
        for name, hd in cases:
            hd %= 360
            # side-on: give the face a hint of visibility like a real profile (nose visible, conf 0.6)
            kp, box = skeleton(px, py, hd)
            if "side" in name:
                kp[PZ.NOSE, 2] = 0.6
            h, q = PZ.heading_from_kp(kp, CAM, (px, py), W, H)
            check(f"heading at ({px:.0f},{py:.0f}) {name}: want {hd:.0f}, got {h if h is None else round(h)} (q {q})",
                  h is not None and angdiff(h, hd) <= 20)
    rng, bad = np.random.default_rng(3), []
    for hd in range(0, 360, 15):                        # pixel noise (3 px) like a real pose model
        kp, _ = skeleton(12, 4, hd)
        kp[:, :2] += rng.normal(0, 3, (17, 2))
        h, q = PZ.heading_from_kp(kp, CAM, (12, 4), W, H)
        if h is not None and angdiff(h, hd) > 20:
            bad.append((hd, round(h)))
    check(f"24 headings with 3 px keypoint noise: none off by > 20 deg ({bad})", not bad)
    kp, _ = skeleton(14, 0, 90)
    kp[[PZ.NOSE, PZ.LEYE, PZ.REYE], 2] = 0.05
    h, q = PZ.heading_from_kp(kp, CAM, (14, 0), W, H)
    check(f"side-on, no face: shoulder tilt still tells the side ({h if h is None else round(h)})", h is not None and angdiff(h, 90) <= 20)
    kp, _ = skeleton(14, 0, 180)
    kp[[PZ.LSH, PZ.RSH, PZ.LHIP, PZ.RHIP], 2] = 0.1
    check("no shoulders / hips -> unknown heading", PZ.heading_from_kp(kp, CAM, (14, 0), W, H)[0] is None)
    kp, _ = skeleton(14, 0, 180)
    kp[:, :2] = kp[[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15], :2]    # mirrored left/right labels
    kp[:, 0] = kp[:, 0].mean()                                                         # + squashed flat: no shape
    kp[[PZ.NOSE, PZ.LEYE, PZ.REYE], 2] = 0.3                                           # + face unsure
    h, q = PZ.heading_from_kp(kp, CAM, (14, 0), W, H)
    check(f"no usable shape -> unknown or low quality ({h if h is None else round(h)}, q {q})", h is None or q < 0.35)


# ---------------------------------------------------------------------------
def feed(t, seq, cam="cam1", dt=1.0, t0=1000.0):
    states = []
    for i, ob in enumerate(seq):
        now = t0 + i * dt
        t["x"], t["y"] = ob["x"], ob["y"]
        PZ.update_track(t, ob, cam, now)
        states.append(t["state"])
    return states


def test_states():
    kp_st, box_st = skeleton(14, 0, 180)
    kp_si, box_si = skeleton(14, 0, 180, sit=True)
    s_st, _ = PZ.body_scores(kp_st, box_st)
    s_si, _ = PZ.body_scores(kp_si, box_si)
    check(f"sit score: standing low ({s_st}), sitting facing the camera high ({s_si})", s_st < 0.3 and s_si > 0.6)
    kp_side, box_side = skeleton(14, 0, 90, sit=True)
    s_side, _ = PZ.body_scores(kp_side, box_side)
    check(f"sit score: sitting side-on high ({s_side})", s_side > 0.6)
    # lying: torso flat in the picture
    kp_lie = kp_st.copy()
    kp_lie[PZ.LHIP, :2], kp_lie[PZ.RHIP, :2] = kp_lie[PZ.LSH, :2] + [160, 8], kp_lie[PZ.RSH, :2] + [160, 8]
    _, lie = PZ.body_scores(kp_lie, [0, 0, 300, 100])
    check("lying score: torso flat + wide box -> 1", lie == 1.0)

    t = {"x": 10.0, "y": 5.0}
    stand = [{"x": 10.0 + 0.15 * ((-1) ** i), "y": 5.0, "sit_obs": 0.05, "lie_obs": 0.0} for i in range(6)]
    st = feed(t, stand)
    check(f"standing still with jitter -> stand every step ({set(st)})", set(st) == {"stand"})
    sit = [{"x": 10.0, "y": 5.0, "sit_obs": v, "lie_obs": 0.0} for v in (0.9, 0.9, 0.9, 0.9)]
    st = feed(t, sit, t0=2000)
    check(f"sitting observations -> sit after a step or two ({st})", st[-1] == "sit" and st[-2] == "sit")
    noisy = [{"x": 10.0, "y": 5.0, "sit_obs": v, "lie_obs": 0.0} for v in (0.5, 0.4, 0.55, 0.45, 0.5, 0.4)]
    st = feed(t, noisy, t0=3000)
    check(f"sit score wobbling around the threshold -> stays sit (hysteresis) ({st})", set(st) == {"sit"})
    st = feed(t, [{"x": 10.0, "y": 5.0, "sit_obs": 0.05, "lie_obs": 0.0}] * 3, t0=4000)
    check(f"stands up -> stand ({st})", st[-1] == "stand")

    t = {"x": 0.0, "y": 0.0}
    walk = [{"x": 3.0 * i, "y": 0.0, "sit_obs": 0.0} for i in range(6)]             # 3 ft/s east
    st = feed(t, walk, t0=5000)
    check(f"walking 3 ft/s -> walk ({st})", st[-1] == "walk" and st[-2] == "walk")
    check(f"speed ~3 ft/s ({t['speed']:.2f}), vx > 0, vy ~ 0", 2.2 < t["speed"] < 3.3 and t["vx"] > 2 and abs(t["vy"]) < 0.3)
    check(f"no keypoints: heading from motion (east = 0) ({t.get('heading', 0):.0f})", angdiff(t["heading"], 0) < 10)
    slow = [{"x": 15.0 + 0.65 * i, "y": 0.0, "sit_obs": 0.0} for i in range(1, 4)]      # 0.65 ft/s: between off/on
    st = feed(t, slow, t0=5006)
    check(f"slowing to 0.65 ft/s -> still walk (hysteresis) ({st})", set(st) == {"walk"})
    st = feed(t, [{"x": 16.95, "y": 0.0, "sit_obs": 0.0}] * 4, t0=5010)
    check(f"stops -> stand ({st})", st[-1] == "stand")
    t2 = {"x": 0.0, "y": 0.0}
    feed(t2, [{"x": 0.65 * i, "y": 0.0, "sit_obs": 0.0} for i in range(6)], t0=6000)
    check(f"never faster than 0.65 ft/s -> never walk ({t2['state']})", t2["state"] == "stand")

    t = {"x": 0.0, "y": 0.0}
    seq = [{"x": 0.0, "y": 3.0 * i, "heading_obs": (270.0, 0.9)} for i in range(6)]   # moving south, kp says north
    feed(t, seq, t0=7000)
    check(f"keypoints flipped against clear motion -> motion wins (south = 90) ({t['heading']:.0f})", angdiff(t["heading"], 90) < 25)
    t = {"x": 0.0, "y": 0.0}
    feed(t, [{"x": 0.0, "y": 0.0, "heading_obs": (200.0, 0.9)}] * 5, t0=8000)
    check(f"standing: heading from keypoints ({t['heading']:.0f})", angdiff(t["heading"], 200) < 5 and t["kp_ok"])
    feed(t, [{"x": 0.0, "y": 0.0, "heading_obs": (350.0, 0.9)}] * 6, t0=8100)
    check(f"angle-aware smoothing goes the short way round 200 -> 350 ({t['heading']:.0f})", angdiff(t["heading"], 350) < 8)
    feed(t, [{"x": 0.0, "y": 0.0, "heading_obs": None}] * 3, t0=8200)
    check("unknown heading -> keeps the last one", angdiff(t["heading"], 350) < 8)
    t = {"x": 0.0, "y": 0.0}
    feed(t, [{"x": 0.0, "y": 0.0}], cam="a", t0=9000)
    PZ.update_track(t, {"x": 2.0, "y": 0.0}, "b", 9000.3)
    check("two cameras disagreeing by 2 ft at the same time -> not a 7 ft/s walk", t["speed"] < 0.1 and t["state"] == "stand")


# ---------------------------------------------------------------------------
class CountingPose:
    provider = "CPU"
    warmup_ms = 1.0

    def __init__(self):
        self.calls = 0
        self.tokens = 99

    def take(self, now):
        return True

    def run(self, img, boxes):
        self.calls += 1
        out = []
        for b in boxes:
            kp, _ = skeleton(14, 0, 180)
            out.append(kp)
        return out


class Paused:
    def __init__(self):
        self.p = False

    def is_paused(self):
        return self.p

    def state(self):
        return {"mode": "ON" if self.p else "AUTO", "paused": self.p}


def test_perception(tmp):
    import perception as P
    r = P.Reality(None, lambda: [], lambda *a: None, approx_file=tmp / "approx.json", faces_file=tmp / "faces.json")
    pm = CountingPose()
    r.pose_model = pm
    r.game = Paused()
    img = np.zeros((H, W, 3), np.uint8)
    found = [{"cls": "person", "x": 14.0, "y": 0.0, "conf": 0.9, "box": [600, 200, 700, 600]},
             {"cls": "dog", "x": 10.0, "y": 2.0, "conf": 0.8, "box": [100, 500, 200, 600]}]
    ms = r.pose_step(img, found, CAM, 1000.0)
    check("pose step ran once for the picture's people (dog not sent)", pm.calls == 1 and ms is not None)
    check("person got heading / sit numbers, no keypoints kept",
          found[0].get("heading_obs") and "sit_obs" in found[0] and not any(isinstance(v, np.ndarray) for v in found[0].values()))
    check("pet got no pose numbers", "heading_obs" not in found[1])
    r.game.p = True
    found2 = [dict(f) for f in found]
    r.pose_step(img, found2, CAM, 1001.0)
    check("paused game mode -> no pose calls", pm.calls == 1 and r.pose_idle.get("game mode") == 1)
    r.game.p = False
    check("no people -> no pose call", r.pose_step(img, [found[1]], CAM, 1002.0) is None and pm.calls == 1)
    now = time.time()
    with r.lock:
        for i in range(4):
            fs = [{"cls": "person", "x": 14.0 + 3.0 * i, "y": 0.0, "conf": 0.9, "box": [0, 0, 1, 1], "heading_obs": None},
                  {"cls": "dog", "x": 10.0, "y": 2.0, "conf": 0.8}]
            r.track_people("cam1", fs, now - 3 + i)
    s = r.summary()
    ppl = {p["cls"]: p for p in s["people"]}
    want = {"id", "cls", "x", "y", "name", "conf", "heading_deg", "state", "speed", "vx", "vy", "t", "kp_ok", "age_s", "cam"}
    check(f"/api/reality people[] has the v15 fields ({sorted(ppl['person'])})",
          set(ppl["person"]) <= want and {"heading_deg", "state", "speed", "vx", "vy", "t", "kp_ok"} <= set(ppl["person"]))
    check(f"walking track: state walk, vx > 0, heading east ({ppl['person']['state']}, {ppl['person']['vx']}, {ppl['person']['heading_deg']})",
          ppl["person"]["state"] == "walk" and ppl["person"]["vx"] > 1 and angdiff(ppl["person"]["heading_deg"], 0) < 15)
    check("dog track: stand, heading unknown (never moved), ids stable",
          ppl["dog"]["state"] == "stand" and ppl["dog"]["heading_deg"] is None and ppl["dog"]["id"].startswith("d"))
    check("no keypoint arrays anywhere in a track", not any(isinstance(v, np.ndarray) for t in r.people.values() for v in t.values()))
    check("summary has pose counters", s["pose"]["runs"] == 1 and s["pose"]["idle"].get("game mode") == 1)
    with r.lock:
        r.track_people("cam1", [], now + P.TRACK_KEEP_S - 0.5)
    check(f"tracks kept {P.TRACK_KEEP_S:.0f} s after last seen", len(r.people) == 2)
    with r.lock:
        r.track_people("cam1", [], now + P.TRACK_KEEP_S + 0.5)
    check("... and dropped after that", len(r.people) == 0)

    buf = io.StringIO()
    with redirect_stdout(buf):
        m = PZ.load(tmp)
    lines = [x for x in buf.getvalue().splitlines() if x.strip()]
    check(f"missing model file -> pose off, one log line ({lines})", m is None and len(lines) == 1 and "pose off" in lines[0])


# ---------------------------------------------------------------------------
def test_real_model():
    cands = [os.environ.get("HV_POSE_MODEL"), os.environ.get("HV_MODELS") and str(Path(os.environ["HV_MODELS"]) / PZ.POSE_FILE),
             str(ROOT / "models" / PZ.POSE_FILE), "/workspace/hv-models13/" + PZ.POSE_FILE]
    path = next((Path(c) for c in cands if c and Path(c).exists()), None)
    if path is None:
        print("skip real model (yolov8n-pose.onnx not found; set HV_POSE_MODEL)")
        return
    buf = io.StringIO()
    with redirect_stdout(buf):
        m = PZ.load(path.parent, ["CPUExecutionProvider"])
    check(f"real model loads on CPU ({buf.getvalue().strip()})", m is not None and m.provider == "CPU")
    img = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    boxes = [[500, 150, 640, 620], [800, 300, 860, 460]]
    ms = []
    for _ in range(6):
        t0 = time.perf_counter()
        out = m.run(img, boxes)
        ms.append((time.perf_counter() - t0) * 1000)
    check(f"real model runs on a random picture -> one entry per box ({len(out)})", len(out) == 2)
    print(f"     timing (CPU, this box, 2 person boxes): median {sorted(ms)[len(ms) // 2]:.1f} ms, first {ms[0]:.1f} ms, warm-up {m.warmup_ms} ms")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        test_decode()
        test_heading()
        test_states()
        test_perception(Path(d))
        test_real_model()
    print("ALL OK" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)
