"""
pose.py - v15 body pose for the reality view: which way each person faces, and walk / stand / sit.

YOLOv8n-pose (yolov8n-pose.onnx in the models folder) looks at the people in a camera picture that the
YOLO pass already found. One run per picture: the part of the picture around all person boxes (+ a margin,
at least 256 px) is letterboxed to 640 x 640, so far-away people get more pixels than in the whole picture.
Its output0 [1, 56, 8400] = cx, cy, w, h, score, then 17 COCO keypoints (x, y, conf):

    0 nose  1/2 eyes  3/4 ears  5/6 shoulders  7/8 elbows  9/10 wrists  11/12 hips  13/14 knees  15/16 ankles
    (odd = the person's LEFT side, even = RIGHT)

Each pose is matched to its YOLO person box (IoU), then turned into small numbers for the track:
    * heading (plan degrees, same as camera yaw: 0 = east, 90 = south) from the shoulder / hip line and
      whether the face is visible (nose / eyes -> facing the camera, none -> back view), using the ray
      from the camera to the person on the plan
    * a "sit" score (thigh close to horizontal: knee not far below the hip, knee bent) and a "lying" score
update_track() then smooths speed (ft/s), velocity, heading (angle-aware) and the state
"walk" / "stand" / "sit" / "lying" with hysteresis so it doesn't flicker.

PRIVACY: keypoints live only inside one perception step (RAM); they are never stored on a track, written
to disk, logged or sent to the page. Only counts and timings are printed / shown.

numpy / onnxruntime / Pillow are imported inside the functions (NO-AI mode never imports them).
"""
import math
import os
import time
from pathlib import Path

POSE_FILE = "yolov8n-pose.onnx"
NOSE, LEYE, REYE, LEAR, REAR, LSH, RSH = 0, 1, 2, 3, 4, 5, 6
LHIP, RHIP, LKNEE, RKNEE, LANK, RANK = 11, 12, 13, 14, 15, 16
KP_CONF = 0.35                  # a keypoint counts as seen above this


def env_num(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


RATE = env_num("HV_POSE_RATE", 6)            # pose runs per second, whole house (token bucket)
WALK_ON, WALK_OFF = 0.8, 0.5                  # ft/s: start / stop "walk" (hysteresis)
SIT_ON, SIT_OFF = 0.6, 0.35                   # smoothed sit score: start / stop "sit"
LIE_ON, LIE_OFF = 0.65, 0.35
MOTION_HEADING_FPS = 0.5                      # moving faster than this: the way they move is a heading too
MAX_SPEED = 12.0                              # ft/s - faster is a jump between cameras, not walking


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------
# model
class PoseModel:
    def __init__(self, path, providers):
        import numpy as np
        import onnxruntime as ort
        self.np = np
        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(path), so, providers=list(providers))
        self.inp = self.sess.get_inputs()[0].name
        self.provider = "DirectML" if self.sess.get_providers()[0] == "DmlExecutionProvider" else "CPU"
        self.tokens, self.tok_at = RATE, 0.0

    def warm_up(self):
        """First run compiles the DirectML shaders - do it now, not on the first person."""
        t0 = time.perf_counter()
        self.sess.run(None, {self.inp: self.np.zeros((1, 3, 640, 640), self.np.float32)})
        return round((time.perf_counter() - t0) * 1000, 1)

    def take(self, now):
        """House-wide budget: RATE pose runs per second."""
        self.tokens = min(RATE, self.tokens + max(0.0, now - self.tok_at) * RATE) if self.tok_at else RATE
        self.tok_at = now
        if self.tokens < 1:
            return False
        self.tokens -= 1
        return True

    def run(self, img, boxes):
        """img: RGB picture (H, W, 3 uint8), boxes: person boxes [x1, y1, x2, y2] in it.
        -> [keypoints (17, 3) in picture pixels, or None] in the same order as boxes."""
        np = self.np
        from PIL import Image
        H, W = img.shape[:2]
        x1, y1, x2, y2, s, left, top = crop_region(boxes, W, H)
        crop = img[y1:y2, x1:x2]
        nh, nw = max(1, int(round((y2 - y1) * s))), max(1, int(round((x2 - x1) * s)))
        small = np.asarray(Image.fromarray(crop).resize((nw, nh), Image.BILINEAR))
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = small[:640 - top, :640 - left]
        x = canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        out0 = self.sess.run(None, {self.inp: x})[0]
        del canvas, small, x
        poses = decode(out0)
        for p in poses:                                   # letterbox -> picture pixels
            p["box"] = [(p["box"][0] - left) / s + x1, (p["box"][1] - top) / s + y1,
                        (p["box"][2] - left) / s + x1, (p["box"][3] - top) / s + y1]
            p["kp"][:, 0] = (p["kp"][:, 0] - left) / s + x1
            p["kp"][:, 1] = (p["kp"][:, 1] - top) / s + y1
        return [poses[i]["kp"] if i is not None else None for i in match(poses, boxes)]


def load(folder, providers=("CPUExecutionProvider",)):
    """-> PoseModel or None (missing file / HV_POSE=0 / broken: pose off, everything else keeps working)."""
    if os.environ.get("HV_POSE", "1").strip().lower() in ("0", "false", "no", "off"):
        print("pose: off (HV_POSE=0)", flush=True)
        return None
    path = Path(folder) / POSE_FILE
    if not path.exists():
        print(f"pose: {POSE_FILE} not in the models folder - body pose off (people still shown)", flush=True)
        return None
    try:
        m = PoseModel(path, providers)
        warm = m.warm_up()
    except Exception as e:                               # noqa: BLE001 - say why, keep the rest running
        print(f"pose: could not load {POSE_FILE} ({type(e).__name__}) - body pose off", flush=True)
        return None
    m.warmup_ms = warm
    print(f"pose: {POSE_FILE} on {m.provider} (warm-up {warm} ms)", flush=True)
    return m


def crop_region(boxes, W, H, min_side=256):
    """Part of the picture around all person boxes -> (x1, y1, x2, y2, scale, pad_left, pad_top) for a 640 letterbox."""
    bx = [b for b in boxes]
    x1 = min(b[0] for b in bx); y1 = min(b[1] for b in bx); x2 = max(b[2] for b in bx); y2 = max(b[3] for b in bx)
    m = 0.12 * max(x2 - x1, y2 - y1)
    x1, y1, x2, y2 = x1 - m, y1 - m, x2 + m, y2 + m
    for lo, hi, lim in ((0, 2, W), (1, 3, H)):          # at least min_side px (no silly zoom on tiny boxes)
        c = [x1, y1, x2, y2]
        side = min(max(c[hi] - c[lo], min_side), lim)
        mid = (c[lo] + c[hi]) / 2
        a = min(max(mid - side / 2, 0), lim - side)
        if lo == 0:
            x1, x2 = a, a + side
        else:
            y1, y2 = a, a + side
    x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(W, math.ceil(x2))), int(min(H, math.ceil(y2)))
    s = 640.0 / max(x2 - x1, y2 - y1, 1)
    nw, nh = int(round((x2 - x1) * s)), int(round((y2 - y1) * s))
    return x1, y1, x2, y2, s, (640 - nw) // 2, (640 - nh) // 2


def decode(out0, conf=0.3, iou_th=0.5, max_det=20):
    """output0 [1, 56, N] -> [{"box": [x1, y1, x2, y2], "score": s, "kp": (17, 3) array}] after NMS (letterbox px)."""
    import numpy as np
    p = np.asarray(out0)[0].T                            # N x 56
    keep = p[:, 4] > conf
    p = p[keep]
    if not len(p):
        return []
    boxes = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
    order = p[:, 4].argsort()[::-1]
    chosen = []
    while len(order) and len(chosen) < max_det:
        i = order[0]
        chosen.append(i)
        rest = order[1:]
        ious = np.array([iou(boxes[i], boxes[j]) for j in rest]) if len(rest) else np.zeros(0)
        order = rest[ious < iou_th]
    return [{"box": [float(v) for v in boxes[i]], "score": float(p[i, 4]), "kp": p[i, 5:].reshape(17, 3).copy()}
            for i in chosen]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def match(poses, boxes, min_iou=0.3):
    """Greedy best-IoU pairing -> for each box the index of its pose (or None)."""
    pairs = sorted(((iou(p["box"], b), i, j) for i, p in enumerate(poses) for j, b in enumerate(boxes)), reverse=True)
    out, used = [None] * len(boxes), set()
    for v, i, j in pairs:
        if v < min_iou:
            break
        if out[j] is None and i not in used:
            out[j], used = i, used | {i}
    return out


# ---------------------------------------------------------------------------
# keypoints -> heading / sit / lying (picture pixels in, plan numbers out)
def _pt(kp, i):
    return (float(kp[i][0]), float(kp[i][1])) if float(kp[i][2]) > KP_CONF else None


def _mid(a, b):
    if a and b:
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    return a or b


TEMPLATE_HEADINGS = 72                 # candidate headings for the fit (every 5 deg)


def heading_from_kp(kp, cam_pose, person_xy, W, H):
    """kp: (17, 3) picture keypoints, cam_pose: the camera pose (position, yaw / pitch / roll / fov, k1),
    person_xy: where the person stands on the plan. -> (heading_deg, quality 0..1) or (None, 0).
    Plan heading: 0 = +x (east), 90 = +y (south) - the same as camera yaw.

    Fit: a template body (shoulders 4.6 ft, hips 3.0 ft, nose) standing at person_xy is turned to every
    5 deg and projected through the camera pose (geometry.project, so perspective / pitch / off-centre
    people are handled). Its left-right shoulder and hip lines (and the nose's side, when seen) are
    compared with the picture's, all divided by the torso length. A visible face means facing the camera,
    no face means a back view. The best fit wins; a close runner-up 60+ deg away lowers the quality."""
    import numpy as np
    import geometry as G
    ls, rs, lh, rh = _pt(kp, LSH), _pt(kp, RSH), _pt(kp, LHIP), _pt(kp, RHIP)
    sh, hp = _mid(ls, rs), _mid(lh, rh)
    if sh is None or hp is None or not ((ls and rs) or (lh and rh)):
        return None, 0.0
    torso = math.hypot(hp[0] - sh[0], hp[1] - sh[1])
    if torso < 6:
        return None, 0.0
    th = np.radians(np.arange(TEMPLATE_HEADINGS) * (360.0 / TEMPLATE_HEADINGS))
    F = np.stack([np.cos(th), np.sin(th)], 1)
    L = np.stack([F[:, 1], -F[:, 0]], 1)                 # the person's left (plan y points south)
    px, py = float(person_xy[0]), float(person_xy[1])

    def at(side, fwd, z):
        xy = np.array([px, py]) + L * side + F * fwd
        return np.concatenate([xy, np.full((len(th), 1), z)], 1)
    P = np.concatenate([at(0.65, 0, 4.6), at(-0.65, 0, 4.6), at(0.45, 0, 3.0), at(-0.45, 0, 3.0), at(0, 0.35, 5.35)])
    u, v, zc = G.project(cam_pose, P, W, H)
    if (zc <= 0.1).any():
        return None, 0.0
    uv = np.stack([u, v], 1).reshape(5, len(th), 2)
    t_sh, t_hp = (uv[0] + uv[1]) / 2, (uv[2] + uv[3]) / 2
    t_torso = np.linalg.norm(t_hp - t_sh, axis=1)[:, None] + 1e-6
    err = np.zeros(len(th))
    if ls and rs:
        err += (((uv[0] - uv[1]) / t_torso - (np.array(ls) - np.array(rs)) / torso) ** 2).sum(1)
    if lh and rh:
        err += (((uv[2] - uv[3]) / t_torso - (np.array(lh) - np.array(rh)) / torso) ** 2).sum(1)
    nose = _pt(kp, NOSE)
    if nose:
        err += 0.5 * (((uv[4, :, 0] - t_sh[:, 0]) / t_torso[:, 0] - (nose[0] - sh[0]) / torso) ** 2)
    to_cam = np.array(cam_pose["position"][:2], float) - np.array([px, py])
    facing = F @ (to_cam / (np.linalg.norm(to_cam) + 1e-6))
    face = max(float(kp[NOSE][2]), float(kp[LEYE][2]), float(kp[REYE][2]))
    if face > 0.5:
        err += 0.6 * np.clip(-facing - 0.1, 0, None)     # face seen -> not facing away
    elif face < 0.15:
        err += 0.6 * np.clip(facing - 0.1, 0, None)      # no face -> not facing the camera
    i = int(err.argmin())
    far = np.abs((np.arange(len(th)) - i + len(th) // 2) % len(th) - len(th) // 2) * (360.0 / len(th)) >= 60
    e1, e2 = float(err[i]), float(err[far].min())
    margin = (e2 - e1) / (e2 + 0.05)
    if margin < 0.15:
        return None, 0.0                                 # two very different headings fit as well
    vis = min(float(kp[LSH][2]), float(kp[RSH][2])) if ls and rs else 0.5
    q = max(0.0, min(1.0, vis)) * min(1.0, 0.4 + margin)
    return float(np.degrees(th[i])), round(q, 2)


def body_scores(kp, box=None):
    """-> (sit 0..1 | None, lying 0..1 | None) from keypoints (picture pixels)."""
    sh = _mid(_pt(kp, LSH), _pt(kp, RSH))
    hp = _mid(_pt(kp, LHIP), _pt(kp, RHIP))
    if sh is None or hp is None:
        return None, None
    torso = math.hypot(hp[0] - sh[0], hp[1] - sh[1])
    if torso < 6:
        return None, None
    lie = 1.0 if abs(hp[0] - sh[0]) > 1.3 * abs(hp[1] - sh[1]) else 0.0
    if box is not None and lie:
        lie = 1.0 if (box[2] - box[0]) > 1.2 * (box[3] - box[1]) else 0.5
    kn = _mid(_pt(kp, LKNEE), _pt(kp, RKNEE))
    if kn is None:
        if box is None:
            return None, lie
        h, w = box[3] - box[1], max(1.0, box[2] - box[0])
        return max(0.0, min(1.0, (2.0 - h / w) / 0.8)) * 0.7, lie       # short, wide box: a weak "sit"
    r = (kn[1] - hp[1]) / torso                        # standing ~0.9, thigh flat ~0..0.5
    sit = max(0.0, min(1.0, (0.75 - r) / 0.35))
    an = _mid(_pt(kp, LANK), _pt(kp, RANK))
    if an is not None:                                  # bent knee (~90 deg) vs straight leg (~180 deg)
        v1, v2 = (hp[0] - kn[0], hp[1] - kn[1]), (an[0] - kn[0], an[1] - kn[1])
        n = math.hypot(*v1) * math.hypot(*v2)
        if n > 1e-6:
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / n))))
            sit = max(sit, 0.6 * sit + 0.4 * max(0.0, min(1.0, (150 - ang) / 50)))   # (front view: knee angle says little)
    return round(sit, 3), lie


def observe(kp, box, person_xy, cam_pose, W, H):
    """One person's keypoints -> the small numbers a track keeps (the keypoints themselves are dropped)."""
    h, q = heading_from_kp(kp, cam_pose, person_xy, W, H)
    sit, lie = body_scores(kp, box)
    return {"heading_obs": (h, q) if h is not None else None, "sit_obs": sit, "lie_obs": lie}


# ---------------------------------------------------------------------------
# per track: velocity, speed, heading, state (all plan feet / seconds)
def update_track(t, obs, cam_id, now):
    """t: the track dict (x, y already updated), obs: this detection (x, y = raw spot from this camera,
    + heading_obs / sit_obs / lie_obs from observe()). Velocity comes from the same camera's previous
    spot only (two cameras disagree by a foot or two - that's not walking)."""
    t.setdefault("vx", 0.0); t.setdefault("vy", 0.0)
    m = t.setdefault("_m", {})
    prev = m.get(cam_id)
    if now - t.get("_vt", now) > 2.5:                   # no fresh velocity for a while: let it die down
        t["vx"] *= 0.3; t["vy"] *= 0.3
        t["_vt"] = now
    if prev and 0.3 <= now - prev[2] <= 4.0:
        dt = now - prev[2]
        vx, vy = (obs["x"] - prev[0]) / dt, (obs["y"] - prev[1]) / dt
        sp = math.hypot(vx, vy)
        if sp > MAX_SPEED:
            vx, vy = vx * MAX_SPEED / sp, vy * MAX_SPEED / sp
        a = 1 - math.exp(-dt / 1.0)
        t["vx"] += a * (vx - t["vx"]); t["vy"] += a * (vy - t["vy"])
        t["_vt"] = now
    m[cam_id] = (obs["x"], obs["y"], now)
    for k in [k for k, v in m.items() if now - v[2] > 6]:
        del m[k]
    speed = math.hypot(t["vx"], t["vy"])
    t["speed"] = speed

    # heading: keypoints first, the way they move when moving (and to fix a front/back flip)
    motion = math.degrees(math.atan2(t["vy"], t["vx"])) % 360 if speed > MOTION_HEADING_FPS else None
    ho = obs.get("heading_obs")
    want, alpha = None, 0.0
    if ho and ho[0] is not None and ho[1] >= 0.35:
        want, alpha = ho[0], 0.6 * ho[1]
        if motion is not None and abs(wrap180(want - motion)) > 120:
            want, alpha = motion, 0.5                   # walking backwards is rare: trust the motion
    elif motion is not None:
        want, alpha = motion, min(0.6, 0.25 + 0.15 * speed)
    if want is not None:
        h = t.get("heading")
        t["heading"] = want % 360 if h is None else (h + alpha * wrap180(want - h)) % 360
        t["kp_ok"] = bool(ho and ho[0] is not None)
    elif "kp_ok" not in t:
        t["kp_ok"] = False

    # state with hysteresis
    for key, obs_key in (("_sit", "sit_obs"), ("_lie", "lie_obs")):
        v = obs.get(obs_key)
        if v is not None:
            t[key] = t.get(key, 0.0) + 0.5 * (v - t.get(key, 0.0))
    if t.get("_walk"):
        t["_walk"] = speed > WALK_OFF
    else:
        t["_walk"] = speed > WALK_ON
    t["_sitf"] = t.get("_sit", 0.0) > (SIT_OFF if t.get("_sitf") else SIT_ON)
    t["_lief"] = t.get("_lie", 0.0) > (LIE_OFF if t.get("_lief") else LIE_ON)
    if t["_lief"] and speed < 1.0:
        t["state"] = "lying"
    elif t["_sitf"] and speed < 1.5:
        t["state"] = "sit"
    elif t["_walk"]:
        t["state"] = "walk"
    else:
        t["state"] = "stand"
    return t
