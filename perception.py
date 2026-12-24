"""
perception.py - the "reality view" brain: camera pictures -> 3D people, pets, furniture, surfaces.

For a few cameras in turn (default: up to 6 online indoor cameras) it grabs the normal
Protect snapshot (the same read-only picture the feed panel uses, about 1 per second per
camera at most) and runs two AI models with ONNX Runtime:
    * YOLO11n-seg      -> people, cats, dogs, furniture + their outline (mask)
    * Depth Anything V2 Metric Indoor Small (Hypersim) -> distance of every pixel in metres
      (falls back to the v6 relative model + floor fit if the metric model file is missing)
Then it turns pixels into feet in the house, using each camera's pose from
config/cameras.json (position + height, yaw, pitch, roll, fov):
    * the floor is z = 0, so rays that go down hit the floor at a known distance - with
      metric depth that is a CHECK (and a correction if the two clearly disagree)
    * auto-calibration (v9): a few depth maps per camera -> floor plane (height, pitch, roll)
      -> wall points lined up with the real walls in floorplan/house.json (yaw, x, y);
      saved to config/cameras.json (numbers only) only when the fit is confident
    * a person / pet stands where the bottom of its box hits the floor
    * furniture = the 3D points of its mask -> oriented box on the floor (geometry.py),
      fused across frames and cameras, locked when stable, snapped to nearby walls
    * a sparse coloured point cloud per camera for walls and other surfaces
    * v15: YOLOv8n-pose on the people (pose.py) -> which way each person faces + walk / stand / sit,
      smoothed speed and velocity per track (keypoints never leave the step, never stored)

EVERYTHING stays in memory. No picture, depth map, mask or point cloud is ever written
to disk or sent anywhere except to this computer's own web page.

GPU: on Windows it uses DirectML (onnxruntime-directml) on the adapter whose name matches
HV_GPU_NAME (default "9070"), never the iGPU; otherwise it falls back to the CPU.
Switch it off with HV_PERCEPTION=0.
"""
import collections
import io
import json
import math
import os
import re
import string
import sys
import statistics
import threading
import time
from pathlib import Path

import faces as F
import geometry as G
import pose as PZ

ROOT = Path(__file__).resolve().parent

PEOPLE = {0: "person", 15: "cat", 16: "dog"}
FURNITURE = {56: "chair", 57: "couch", 58: "potted plant", 59: "bed", 60: "dining table", 61: "toilet",
             62: "tv", 63: "laptop", 68: "microwave", 69: "oven", 71: "sink", 72: "refrigerator",
             73: "book", 74: "clock", 13: "bench", 75: "vase"}
FURN_KEEP = {"chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "microwave", "oven",
             "sink", "refrigerator", "bench"}
# minimum footprint (w, d, h) in feet - a camera only sees the front of things
MIN_SIZE = {"couch": (5.5, 2.8, 2.6), "bed": (5, 6.3, 2), "dining table": (3, 3, 2.5), "chair": (1.6, 1.6, 2.8),
            "tv": (2.5, 0.3, 1.5), "refrigerator": (2.8, 2.4, 5.8), "oven": (2.5, 2.2, 3), "sink": (2, 1.6, 0.8),
            "toilet": (1.3, 2.2, 2.4), "potted plant": (1.2, 1.2, 2), "microwave": (1.6, 1.2, 1), "bench": (3.5, 1.4, 1.5)}
# class-plausible limits (w, d, h) in feet: TV <= 1.2 m tall and 0.15 m deep, couch <= 1.1 m deep, ...
MAX_SIZE = {"couch": (9.5, 3.6, 3.6), "bed": (7.2, 7.0, 2.8), "dining table": (10, 4.3, 3.1), "chair": (2.8, 2.8, 3.9),
            "tv": (7, 0.5, 3.9), "refrigerator": (3.5, 3.1, 7), "oven": (3, 3, 4), "sink": (4, 2.5, 3.5),
            "toilet": (2.2, 2.6, 3.3), "potted plant": (3, 3, 6.5), "microwave": (2.5, 2, 1.8), "bench": (6, 2, 2.2)}
DEFAULT_PITCH = -30.0
METRIC_DEPTH_FILE = "depth_anything_v2_metric_indoor_small.onnx"
DEPTH_EVERY = max(1, int(os.environ.get("HV_DEPTH_EVERY", "2")))      # metric depth every Nth picture per camera
AUTOCAL = os.environ.get("HV_AUTOCAL", "1").strip().lower() not in ("0", "false", "no", "off", "")
AUTOCAL_FRAMES = max(1, int(os.environ.get("HV_AUTOCAL_FRAMES", "6")))
APPROX_FILE = ROOT / "config" / "approx_poses.json"     # v12: approximate poses (numbers only; never cameras.json)
APPROX_KEYS = ("yaw_deg", "pitch_deg", "roll_deg", "fov_deg", "k1", "depth_scale")


def env_on(name, default="1"):
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off", "")


CROSS = env_on("HV_CROSS", "0")          # v11 cross-camera matching: optional since v12 (the listed room is searched)
AUTOCAL_REPEAT_S = 60 * max(0.0, float(os.environ.get("HV_AUTOCAL_REPEAT_MIN", "30")))   # re-solve unlocked cameras (0 = never)
TRACK_KEEP_S = max(2.0, float(os.environ.get("HV_TRACK_KEEP_S", "8")))   # v15: person / pet track kept this long after last seen


def clean_pose(pose):
    """A pose with numbers only (+ the room name) - what approx_poses.json may hold."""
    out = {"position": [round(float(v), 3) for v in pose["position"][:3]]}
    for k in APPROX_KEYS:
        if pose.get(k) is not None:
            out[k] = round(float(pose[k]), 4)
    if pose.get("room"):
        out["room"] = str(pose["room"])[:40]
    for v in out["position"] + [out.get(k, 0.0) for k in APPROX_KEYS]:
        if not math.isfinite(v):
            raise ValueError("pose not finite")
    return out


# ---------------------------------------------------------------------------
# GPU adapter picking (Windows / DirectML)
def dxgi_adapters():
    """[(index, name, vram_bytes, luid)] in DXGI EnumAdapters1 order - the order DirectML's device_id uses."""
    if sys.platform != "win32":
        return []
    import ctypes

    class GUID(ctypes.Structure):
        _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]

    class DESC1(ctypes.Structure):
        _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint),
                    ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint), ("DedicatedVideoMemory", ctypes.c_size_t),
                    ("DedicatedSystemMemory", ctypes.c_size_t), ("SharedSystemMemory", ctypes.c_size_t),
                    ("LuidLow", ctypes.c_uint32), ("LuidHigh", ctypes.c_int32), ("Flags", ctypes.c_uint)]
    iid = GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
    fac = ctypes.c_void_p()
    if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(fac)) != 0:
        return []

    def method(obj, idx, *argtypes):
        vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[idx])

    out, i = [], 0
    while True:
        ad = ctypes.c_void_p()
        if method(fac, 12, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))(fac, i, ctypes.byref(ad)) != 0:
            break
        d = DESC1()
        method(ad, 10, ctypes.POINTER(DESC1))(ad, ctypes.byref(d))
        if not (d.Flags & 2):                       # skip the "Microsoft Basic Render Driver" software adapter
            out.append((i, d.Description, d.DedicatedVideoMemory, f"{d.LuidHigh:08X}_{d.LuidLow:08X}"))
        method(ad, 2)(ad)
        i += 1
    method(fac, 2)(fac)
    return out


def find_models_dir():
    if os.environ.get("HV_MODELS"):
        return Path(os.environ["HV_MODELS"])
    if sys.platform == "win32":
        import ctypes
        for letter in string.ascii_uppercase:
            root = f"{letter}:\\"
            buf = ctypes.create_unicode_buffer(261)
            if ctypes.windll.kernel32.GetVolumeInformationW(root, buf, 261, None, None, None, None, 0):
                if buf.value.strip().upper() == "MP400" and Path(root, "home-vision-models").exists():
                    return Path(root, "home-vision-models")
    return ROOT / "models"


# ---------------------------------------------------------------------------
class Models:
    def __init__(self, folder):
        import numpy as np
        import onnxruntime as ort
        self.np = np
        self.folder = Path(folder)
        self.provider = "CPU"
        self.adapter = "CPU"
        providers = ["CPUExecutionProvider"]
        avail = ort.get_available_providers()
        if "DmlExecutionProvider" in avail and env_on("HV_GPU", "1"):
            want = os.environ.get("HV_GPU_NAME", "9070").lower()
            ads = dxgi_adapters()
            pick = next((a for a in ads if want in a[1].lower()), None)
            if pick is None and ads:
                pick = max(ads, key=lambda a: a[2])   # biggest VRAM = the real GPU, not the iGPU
            if pick is not None:
                providers = [("DmlExecutionProvider", {"device_id": pick[0]}), "CPUExecutionProvider"]
                self.adapter = f"{pick[1]} (DXGI #{pick[0]}, LUID {pick[3]})"
        self.providers = providers            # faces.py uses the same GPU / CPU choice
        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.log_severity_level = 3
        self.yolo = ort.InferenceSession(str(self.folder / "yolo11n-seg.onnx"), so, providers=providers)
        metric = self.folder / METRIC_DEPTH_FILE
        self.metric = metric.exists() and env_on("HV_METRIC_DEPTH", "1")
        self.depth_name = METRIC_DEPTH_FILE if self.metric else "depth_anything_v2_small.onnx"
        self.depth = ort.InferenceSession(str(self.folder / self.depth_name), so, providers=providers)
        self.depth_in = self.depth.get_inputs()[0].name
        used = self.yolo.get_providers()[0]
        self.provider = "DirectML" if used == "DmlExecutionProvider" else "CPU"
        if self.provider == "CPU":
            self.adapter = "CPU"

    # ---- YOLO11-seg: boxes + masks ----------------------------------------
    def detect(self, img):
        np = self.np
        H, W = img.shape[:2]
        s = 640 / max(H, W)
        nh, nw = int(round(H * s)), int(round(W * s))
        from PIL import Image
        small = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
        canvas = np.full((640, 640, 3), 114, np.uint8)
        top, left = (640 - nh) // 2, (640 - nw) // 2
        canvas[top:top + nh, left:left + nw] = small
        x = canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        out0, protos = self.yolo.run(None, {"images": x})
        p = out0[0].T                                   # 8400 x 116
        cls_scores = p[:, 4:84]
        cls = cls_scores.argmax(1)
        conf = cls_scores[np.arange(len(cls)), cls]
        wanted = np.array([c in PEOPLE or (c in FURNITURE and FURNITURE[c] in FURN_KEEP) for c in range(80)])
        keep = (conf > 0.35) & wanted[cls]
        p, cls, conf = p[keep], cls[keep], conf[keep]
        if not len(p):
            return []
        xy = p[:, :4]
        boxes = np.stack([xy[:, 0] - xy[:, 2] / 2, xy[:, 1] - xy[:, 3] / 2, xy[:, 0] + xy[:, 2] / 2, xy[:, 1] + xy[:, 3] / 2], 1)
        order = conf.argsort()[::-1]
        chosen = []
        while len(order):                               # simple per-class NMS
            i = order[0]
            chosen.append(i)
            rest = order[1:]
            ix1 = np.maximum(boxes[i, 0], boxes[rest, 0]); iy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            ix2 = np.minimum(boxes[i, 2], boxes[rest, 2]); iy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
            area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
            iou = inter / (area(boxes[i]) + area(boxes[rest]) - inter + 1e-6)
            order = rest[(iou < 0.5) | (cls[rest] != cls[i])]
        chosen = chosen[:30]
        pr = protos[0].reshape(32, -1)                  # 32 x 25600
        dets = []
        for i in chosen:
            m = 1 / (1 + np.exp(-(p[i, 84:] @ pr)))
            m = m.reshape(160, 160)
            b = boxes[i] / 4.0                          # in the 160x160 mask grid
            mask = np.zeros_like(m, bool)
            x1, y1, x2, y2 = [int(v) for v in (max(b[0], 0), max(b[1], 0), min(b[2] + 1, 160), min(b[3] + 1, 160))]
            mask[y1:y2, x1:x2] = m[y1:y2, x1:x2] > 0.5
            if int(cls[i]) not in PEOPLE and mask.sum() > 80:      # furniture: shave the mask edge (it bleeds onto walls / floor)
                er = mask.copy()
                for dy_, dx_ in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    er &= np.roll(mask, (dy_, dx_), (0, 1))
                if er.sum() > 40:
                    mask = er
            # back to original image pixels
            bx = (boxes[i] - [left, top, left, top]) / s
            dets.append({"cls": int(cls[i]), "conf": float(conf[i]),
                         "box": [float(np.clip(bx[0], 0, W)), float(np.clip(bx[1], 0, H)), float(np.clip(bx[2], 0, W)), float(np.clip(bx[3], 0, H))],
                         "mask": mask, "mask_map": (left, top, s)})
        return dets

    # ---- Depth Anything V2: metric depth (feet) or relative inverse depth ------
    def depth_map(self, img):
        """-> (map, metric). metric=True: planar depth in FEET (518 x 518 for the whole picture)."""
        np = self.np
        from PIL import Image
        H, W = img.shape[:2]
        if self.metric:
            x = np.asarray(Image.fromarray(img).resize((518, 518), Image.BICUBIC)).astype(np.float32) / 255.0
            x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
            d = self.depth.run(None, {self.depth_in: x})[0].reshape(518, 518)
            return d * G.FT_PER_M, True
        w = 518
        h = max(14, int(round(518 * H / W / 14)) * 14)
        x = np.asarray(Image.fromarray(img).resize((w, h), Image.BICUBIC)).astype(np.float32) / 255.0
        x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        d = self.depth.run(None, {self.depth_in: x})[0][0]
        return d, False                                  # h x w, bigger = closer


# ---------------------------------------------------------------------------
class Reality:
    """Runs the loop in a background thread and keeps the latest results in memory."""

    def __init__(self, live, load_cameras, save_cameras, save_auto=None, approx_file=None, faces_file=None):
        self.live = live
        self.load_cameras = load_cameras
        self.save_cameras = save_cameras
        self.save_auto = save_auto            # (cam_id, pose, info) -> writes cameras.json (numbers only)
        self.depth_cache = {}
        self.calib = {}                       # cam id -> last auto-calibration result
        self.autocal_acc = {}
        self.autocal_done = set()
        self.autocal_force = set()
        self.autocal_busy = False
        self.approx = {}                      # cam id -> approximate pose (v12: also config/approx_poses.json, never cameras.json)
        self.approx_score = {}                # cam id -> that pose's score (steady poses: same-camera comparison only)
        self.approx_tier = {}                 # cam id -> "approximate" / "rough" (v12.1: forced height, see geometry.make_rough)
        self.rough_why = {}                   # cam id -> which sanity checks the rough pose overrode (short text, numbers only)
        self.dropped_by_rule = {}             # room -> furniture detections / items dropped by geometry.ROOM_RULES (since start)
        self.approx_file = Path(approx_file) if approx_file else APPROX_FILE
        self.autocal_at = {}                  # cam id -> time of its last solve (unlocked cameras re-solve now and then)
        self.autocal_last = {}                # cam id -> newest picture's furniture masks + depth + small picture (RAM only)
        self.joint_in = {}                    # cam id -> candidate poses + local furniture (numbers only) for cross-camera matching
        self.cross_why = {}                   # cam id -> last cross-camera reason (printed only when it changes)
        self.cross_pair = {}                  # (cam a, cam b) -> last printed pair line
        self.lock = threading.Lock()
        self.enabled = env_on("HV_PERCEPTION", "1")
        self.models = None
        self.error = None
        self.ms = {}
        self.cams = {}            # cam id -> per-camera state
        self.people = {}          # id -> person / pet track
        self.next_id = 1
        self.overrides = {}       # cam id -> pose override (calibration preview, not saved)
        self.frames = 0
        self.thread = None
        try:
            house = json.loads((ROOT / "floorplan" / "house.json").read_text(encoding="utf-8"))
            self.rooms = {r["name"]: r for r in house["rooms"]}
            self.wall_segs = house.get("wall_lines") or []
            self.house_ceiling = house.get("wall_height_ft") if isinstance(house.get("wall_height_ft"), (int, float)) else None
        except (OSError, ValueError, KeyError):
            self.rooms, self.wall_segs, self.house_ceiling = {}, [], None
        self.fmap = G.FurnitureMap(self.wall_segs)
        self.load_approx()
        self.faces = F.Faces(faces_file or F.FACES_FILE)     # v13 face recognition (models load in run())
        if not self.enabled:
            self.faces.state = "perception off"
        self.hq_at = {}                       # cam id -> time of its last HQ snapshot for faces
        self.face_ms = collections.deque(maxlen=21)   # recent face steps that looked at someone (ms) -> median
        self.face_first_ms = None             # the very first one (DirectML may compile shaders then): kept apart
        self.face_last = (0.0, 0.0)           # (time, ms) of the newest face step that looked at someone
        self.face_idle = {}                   # why face steps did nothing: reason -> count
        self.face_error = None                # last exception in a face step (type + message, no picture data)
        self.game = None                      # v14: gamemode.GameMode (server.py); paused -> no pictures, no models
        self.last_frame_t = None              # when the newest picture was processed (for "stale_s" while paused)
        self.paused_polls = 0                 # loop turns skipped because of game mode (since start)
        self.pose_model = None                # v15: pose.PoseModel (None = pose off; people still tracked)
        self.pose_state = "off" if not self.enabled else "not loaded"
        self.pose_ms = collections.deque(maxlen=21)   # recent pose runs (ms) -> median
        self.pose_first_ms = None             # first real run kept apart (like faces)
        self.pose_runs = 0
        self.pose_idle = {}                   # why a picture with people got no pose: reason -> count
        self.pose_error = None

    # ---- v12: approximate poses in config/approx_poses.json ------------------------------
    def load_approx(self):
        try:
            doc = json.loads(self.approx_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        try:
            locked = {c["id"] for c in self.load_cameras() if self.is_locked(c)} if self.load_cameras else set()
        except Exception:
            locked = set()
        for cid, e in (doc.get("cameras") or {}).items() if isinstance(doc, dict) else ():
            try:
                if cid in locked:
                    continue                      # locked meanwhile: its saved pose wins (entry dropped on the next write)
                self.approx[str(cid)] = clean_pose(e["pose"])
                self.approx_score[str(cid)] = float(e.get("score") or 0.0)
                self.approx_tier[str(cid)] = "rough" if e.get("tier") == "rough" else "approximate"
                if e.get("tier") == "rough" and isinstance(e.get("reason"), str):
                    self.rough_why[str(cid)] = e["reason"][:200]
            except (KeyError, TypeError, ValueError, IndexError):
                continue

    def save_approx(self):
        """Atomic write of every approximate pose (numbers only, no pictures)."""
        with self.lock:
            doc = {"version": 1, "note": "v12 approximate camera poses (rough placement); locked poses live in cameras.json; "
                                          "tier rough = v12.1 forced height (geometry.make_rough)",
                   "cameras": {cid: self._approx_entry(cid, p) for cid, p in sorted(self.approx.items())}}
        try:
            tmp = self.approx_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
            json.loads(tmp.read_text(encoding="utf-8"))
            tmp.replace(self.approx_file)
        except OSError as e:
            print(f"reality: could not write {self.approx_file.name}: {type(e).__name__}", flush=True)

    def _approx_entry(self, cid, p):
        e = {"pose": clean_pose(p), "score": round(float(self.approx_score.get(cid, 0.0)), 3),
             "tier": self.approx_tier.get(cid, "approximate")}
        if e["tier"] == "rough" and self.rough_why.get(cid):
            e["reason"] = self.rough_why[cid][:200]
        return e

    def set_approx(self, cid, pose, score, write=True, tier="approximate", reason=None):
        self.approx[cid] = clean_pose(pose)
        self.approx_score[cid] = float(score or 0.0)
        self.approx_tier[cid] = tier
        if tier == "rough" and reason:
            self.rough_why[cid] = str(reason)[:200]
        elif tier != "rough":
            self.rough_why.pop(cid, None)
        if write:
            self.save_approx()

    def drop_approx(self, cid):
        had = self.approx.pop(cid, None) is not None
        self.approx_score.pop(cid, None)
        self.approx_tier.pop(cid, None)
        self.rough_why.pop(cid, None)
        if had:
            self.save_approx()

    def clamp_room(self, cam, x, y, margin):
        """Indoor cameras can't see through walls: keep things inside the camera's room."""
        r = self.rooms.get(cam.get("room"))
        if not r or not cam.get("indoor"):
            return x, y
        m1, m2 = min(margin, r["w"] / 2 - 0.1), min(margin, r["h"] / 2 - 0.1)
        return min(max(x, r["x"] + m1), r["x"] + r["w"] - m1), min(max(y, r["y"] + m2), r["y"] + r["h"] - m2)

    # ---- camera list + pose ------------------------------------------------
    def camera_set(self):
        cams = self.live.cameras_merged() if self.live else self.load_cameras()
        want = [x.strip() for x in os.environ.get("HV_PERCEPTION_CAMS", "").split(",") if x.strip()]
        if want:
            return [c for c in cams if c["id"] in want and c.get("unifi_id")]
        n = int(os.environ.get("HV_PERCEPTION_MAX", "16"))
        indoor = [c for c in cams if c.get("indoor") and c.get("unifi_id") and c.get("online") is not False]
        return indoor[:n]

    def pose(self, cam):
        p = dict(cam)
        if not self.is_locked(cam):
            p.update(self.approx.get(cam["id"], {}))
        p.update(self.overrides.get(cam["id"], {}))
        p.setdefault("pitch_deg", DEFAULT_PITCH)
        return p

    # ---- geometry ------------------------------------------------------------
    def rays(self, pose, us, vs, W, H):
        """World-space ray directions (plan feet: x east, y south, z up) with forward length 1."""
        return G.pixel_rays(pose, us, vs, W, H)

    def depth_for(self, cam_id, img):
        """Metric depth is the slow model: run it every HV_DEPTH_EVERY-th picture per camera (people use the fast path)."""
        st = self.depth_cache.get(cam_id)
        n = st[3] + 1 if st else 0
        if st and st[2] == img.shape[:2] and n % DEPTH_EVERY:
            self.depth_cache[cam_id] = (st[0], st[1], st[2], n)
            return st[0], st[1], False
        d, metric = self.models.depth_map(img)
        self.depth_cache[cam_id] = (d, metric, img.shape[:2], n)
        return d, metric, True

    def process(self, cam, img, cached=None):
        np = self.models.np
        t0 = time.perf_counter()
        dets = cached[0] if cached else self.models.detect(img)
        t1 = time.perf_counter()
        if cached:
            disp, metric, fresh = cached[1], cached[2], False
        else:
            disp, metric, fresh = self.depth_for(cam["id"], img)
        t2 = time.perf_counter()
        H, W = img.shape[:2]
        dh, dw = disp.shape
        pose = self.pose(cam)
        cx, cy, cz = pose["position"]
        cpos = np.array([cx, cy, cz], float)

        # grid of sample pixels at depth-map resolution
        step = 4 if metric else 3
        gy, gx = np.mgrid[0:dh:step, 0:dw:step]
        us = (gx.ravel() + 0.5) * W / dw
        vs = (gy.ravel() + 0.5) * H / dh
        dvals = disp[gy.ravel(), gx.ravel()]
        rays = self.rays(pose, us, vs, W, H)

        # which samples are inside an object (not floor)?
        objmask = np.zeros(len(us), bool)
        for d in dets:
            objmask |= objmask_for(d, us, vs, np)

        # floor: rays that go down hit z = 0 at depth tz = cz / -dir.z
        down = rays[:, 2] < -0.02
        tz = np.where(down, cz / np.maximum(-rays[:, 2], 1e-6), np.inf)
        cand = down & ~objmask & (tz < 40) & (vs > H * 0.45)
        scale_ok = False
        floor_check = None
        if metric:
            # metric depth already in feet; the floor plane is the check (and a correction if it clearly disagrees)
            z = dvals * float(pose.get("depth_scale", 1.0))
            if cand.sum() > 40:
                ratio = tz[cand] / np.maximum(z[cand], 0.1)
                med = float(np.median(ratio))
                agree = float((np.abs(ratio - med) < 0.12 * med).mean())
                floor_check = {"ratio": round(med, 3), "agree": round(agree, 2)}
                if not pose.get("auto_calibrated") and agree > 0.5 and abs(med - 1) > 0.1:
                    z = z * min(max(med, 0.7), 1.4)
                    floor_check["applied"] = True
            scale_ok = True
        else:
            a = b = None
            if cand.sum() > 40:
                X, Y = 1.0 / tz[cand], dvals[cand]
                rng = np.random.default_rng(0)
                best, best_n = None, 0
                tol = 0.04 * (Y.max() - Y.min() + 1e-6)
                for _ in range(60):                         # RANSAC: disparity = a / depth + b
                    i, j = rng.choice(len(X), 2, replace=False)
                    if abs(X[i] - X[j]) < 1e-6:
                        continue
                    aa = (Y[i] - Y[j]) / (X[i] - X[j])
                    if aa <= 0:
                        continue
                    bb = Y[i] - aa * X[i]
                    n = int((np.abs(aa * X + bb - Y) < tol).sum())
                    if n > best_n:
                        best, best_n = (aa, bb), n
                if best and best_n > 0.3 * len(X):
                    inl = np.abs(best[0] * X + best[1] - Y) < tol
                    A = np.stack([X[inl], np.ones(inl.sum())], 1)
                    a, b = np.linalg.lstsq(A, Y[inl], rcond=None)[0]
                    scale_ok = a > 0
            if scale_ok:
                z = a / np.maximum(dvals - b, 1e-3)
            else:                                           # fallback: plain inverse disparity, rough
                z = 12.0 * dvals.mean() / np.maximum(dvals, 1e-3)
        z = np.clip(z, 0.5, 60)
        pts = cpos[None] + rays * z[:, None]

        # coloured sparse cloud
        ok = (z < 45) & (pts[:, 2] > -1) & (pts[:, 2] < 10.5)
        r = self.rooms.get(cam.get("room")) if cam.get("indoor") else None
        if r and not cached:   # live: walls stop the view (+2 ft slack); calibration preview shows everything
            ok &= ((pts[:, 0] > r["x"] - 2) & (pts[:, 0] < r["x"] + r["w"] + 2)
                   & (pts[:, 1] > r["y"] - 2) & (pts[:, 1] < r["y"] + r["h"] + 2))
        pix = img[np.clip(vs.astype(int), 0, H - 1), np.clip(us.astype(int), 0, W - 1)]
        cloud_p, cloud_c = pts[ok], pix[ok]
        if len(cloud_p) > 20000:
            sel = np.random.default_rng(1).choice(len(cloud_p), 20000, replace=False)
            cloud_p, cloud_c = cloud_p[sel], cloud_c[sel]

        edge = depth_edges(z, gy.shape, np)

        # people / pets / furniture
        now = time.time()
        found_people, found_furn = [], []
        dropped = {}                                    # room -> detections dropped by the room-type rule (this picture)
        tex_pose = {k: pose.get(k) for k in ("position", "yaw_deg", "pitch_deg", "roll_deg", "fov_deg", "k1")}
        tex_pose["roll_deg"] = tex_pose["roll_deg"] or 0.0
        tex_pose["fov_deg"] = tex_pose["fov_deg"] or 90
        for d in dets:
            c = d["cls"]
            x1, y1, x2, y2 = d["box"]
            if c in PEOPLE:
                u, v = (x1 + x2) / 2, y2
                ray = self.rays(pose, np.array([u]), np.array([v]), W, H)[0]
                if ray[2] < -0.02 and y2 < H - 2:
                    t = cz / -ray[2]
                else:                                   # feet cut off: use the depth inside the mask
                    sel = objmask_for(d, us, vs, np)
                    t = float(np.median(z[sel])) if sel.any() else 10.0
                p = cpos + ray * t
                if math.hypot(*(p[:2] - cpos[:2])) > max(35, pose.get("range_ft", 25) * 1.6):
                    continue
                px, py = self.clamp_room(pose, float(p[0]), float(p[1]), 0.8)
                found_people.append({"cls": PEOPLE[c], "x": px, "y": py, "conf": d["conf"], "box": d["box"]})
            else:
                fp = furniture_points(d, us, vs, z, pts, edge, np)
                if fp is None:
                    continue
                name, sel, q = fp
                box = G.fit_box(q, cpos, MIN_SIZE.get(name, (1.5, 1.5, 1.5)), MAX_SIZE.get(name, (8, 8, 8)), tv=(name == "tv"))
                if box is None:
                    continue
                if math.hypot(box["x"] - cx, box["y"] - cy) > max(35, pose.get("range_ft", 25) * 1.6):
                    continue
                wt = d["conf"] * min(1.0, sel.sum() / 150) / (1 + math.hypot(box["x"] - cx, box["y"] - cy) / 15)
                room = self.rooms.get(pose.get("room")) if pose.get("indoor") else None
                if room and not G.room_allows(room["name"], name):    # v12.1: no bed in a hall, no TV in a bath ...
                    dropped[room["name"]] = dropped.get(room["name"], 0) + 1
                    continue
                if room:                                # v12: the whole footprint inside the camera's room
                    box = G.fit_in_room(box, room)
                    if box is None:                     # far bigger than the room: not a real item of it
                        continue
                    box["room"] = room["name"]
                box.update(cls=name, conf=d["conf"], wt=wt)
                if not cached:      # small picture of the item for its texture (RAM only, never saved)
                    px_, py_ = (x2 - x1) * 0.06, (y2 - y1) * 0.06
                    a, b = int(max(0, y1 - py_)), int(min(H, y2 + py_))
                    l, r_ = int(max(0, x1 - px_)), int(min(W, x2 + px_))
                    if b - a > 24 and r_ - l > 24:
                        stp = max(1, int(max(b - a, r_ - l) / 384))
                        box["_crop"] = img[a:b:stp, l:r_:stp].copy()
                        box["_crop_area"] = (b - a) * (r_ - l)
                        box["_tex"] = {"cam": cam["id"], "box": [round(l / W, 4), round(a / H, 4), round(r_ / W, 4), round(b / H, 4)],
                                       "w": W, "h": H, "pose": tex_pose}
                        mp = pix[sel]
                        box["color"] = [int(v) for v in np.median(mp, 0)] if len(mp) else None
                found_furn.append(box)
        t3 = time.perf_counter()
        pose_ms = self.pose_step(img, found_people, pose, now) if not cached else None
        t4 = time.perf_counter()

        with self.lock:
            self.track_people(cam["id"], found_people, now)
            status = self.status(cam)
            if not cached and status in ("locked", "approximate", "rough"):
                self.fmap.update(cam["id"], found_furn, now, approximate=(status != "locked"), rough=(status == "rough"))
                for k, n in self.fmap.drop_by_room_rule().items():      # items already in the map (room set later)
                    dropped[k] = dropped.get(k, 0) + n
            for k, n in dropped.items():
                self.dropped_by_rule[k] = self.dropped_by_rule.get(k, 0) + n
            prev = self.cams.get(cam["id"], {})
            self.cams[cam["id"]] = {"id": cam["id"], "name": cam["name"], "last": now, "ok": True, "error": None,
                                    "scale_ok": bool(scale_ok), "metric": bool(metric), "floor_check": floor_check,
                                    "points": int(len(cloud_p)),
                                    "cloud": (cloud_p.astype(np.float32), cloud_c.astype(np.uint8)),
                                    "cache": (dets, disp, metric, (W, H), img[::4, ::4].copy()),
                                    "detections": len(dets), "calib": prev.get("calib"), "status": status,
                                    "height_ft": round(float(cz), 2),
                                    "unifi_id": cam.get("unifi_id")}
            if not cached:
                self.ms = {"yolo": round((t1 - t0) * 1000, 1), "depth": round((t2 - t1) * 1000, 1) if fresh else self.ms.get("depth", 0),
                           "depth_fresh": fresh, "geometry": round((t3 - t2) * 1000, 1),
                           "total": round((t4 - t0) * 1000, 1), "face": self.ms.get("face", 0),     # face: median of recent face steps
                           "face_first_ms": self.ms.get("face_first_ms"),
                           "pose": round(statistics.median(self.pose_ms), 1) if self.pose_ms else 0,   # median of runs with people
                           "pose_last": pose_ms}
                self.frames += 1
                self.last_frame_t = now
        if not cached and self.faces.ready():
            self.face_step(cam, img, found_people, now)
        if fresh and metric and not cached:
            self.collect_for_calibration(cam, disp, dets, W, H, self.cams[cam["id"]]["cache"][4])

    # ---- auto-calibration ---------------------------------------------------------
    def collect_for_calibration(self, cam, disp, dets, W, H, small=None):
        np = self.models.np
        if not AUTOCAL or not cam.get("indoor") or cam.get("room") not in self.rooms:
            return
        forced = cam["id"] in self.autocal_force
        if not forced:
            if cam["id"] in self.autocal_done and (self.is_locked(cam) or not AUTOCAL_REPEAT_S
                                                   or time.time() - self.autocal_at.get(cam["id"], 0) < AUTOCAL_REPEAT_S):
                return                                     # v12: unlocked cameras solve again now and then (steady poses)
            if cam.get("calibrated") and not cam.get("auto_calibrated"):
                return                                     # Chopsticks's own C-panel calibration wins
        dh, dw = disp.shape
        d = disp.astype(np.float32).copy()
        if dets:
            gy, gx = np.mgrid[0:dh, 0:dw]
            us, vs = (gx.ravel() + 0.5) * W / dw, (gy.ravel() + 0.5) * H / dh
            m = np.zeros(dh * dw, bool)
            for det in dets:
                m |= objmask_for(det, us, vs, np)
            d.ravel()[m] = np.nan
        acc = self.autocal_acc.setdefault(cam["id"], [])
        acc.append(d)
        del acc[:-max(AUTOCAL_FRAMES, 8)]                 # keep only the newest pictures while another camera is busy
        # v11: the newest picture's furniture (masks + raw depth + small picture), RAM only, for cross-camera matching
        furn = [det for det in dets if det["cls"] in FURNITURE and FURNITURE[det["cls"]] in FURN_KEEP]
        if furn and small is not None:                    # keep the newest picture WITH furniture (one per camera)
            self.autocal_last[cam["id"]] = (furn, disp, small)
        if len(acc) < AUTOCAL_FRAMES or self.autocal_busy:
            return
        frames = acc[:]
        acc.clear()
        last = self.autocal_last.pop(cam["id"], None)
        self.autocal_busy = True
        threading.Thread(target=self._calibrate, args=(cam, frames, W, H, last), daemon=True, name="autocal").start()

    def local_furniture(self, last, prep, W, H, fov, k1=0.0):
        """Furniture of one picture in the camera-local frame (camera at plan 0, 0, yaw 0; height / pitch / roll from
        the floor fit made with the same lens k1; depth not scaled) -> geometry.local_objects. Same mask -> 3D points
        -> box path as process()."""
        np = self.models.np
        dets, disp, small = last
        dh, dw = disp.shape
        gy, gx = np.mgrid[0:dh:4, 0:dw:4]
        us = (gx.ravel() + 0.5) * W / dw
        vs = (gy.ravel() + 0.5) * H / dh
        z = np.clip(disp[gy.ravel(), gx.ravel()].astype(float), 0.5, 60)
        pts = G.local_points(z, us, vs, W, H, fov, prep, k1)
        edge = depth_edges(z, gy.shape, np)
        pix = small[np.clip((vs / 4).astype(int), 0, small.shape[0] - 1), np.clip((us / 4).astype(int), 0, small.shape[1] - 1)]
        meas = []
        for d in dets:
            fp = furniture_points(d, us, vs, z, pts, edge, np)
            if fp is None:
                continue
            name, sel, q = fp
            meas.append({"cls": name, "q": q, "min_size": MIN_SIZE.get(name, (1.5, 1.5, 1.5)), "max_size": MAX_SIZE.get(name, (8, 8, 8)),
                         "tv": name == "tv", "rgb": [float(v) for v in np.median(pix[sel], 0)]})
        return [o for o in G.local_objects(meas) if math.hypot(o["x"], o["y"]) <= 35]

    def _calibrate(self, cam, frames, W, H, last=None):
        np = self.models.np
        t0 = time.time()
        print(f"reality: auto-calibration {cam['id']}: working on {len(frames)} pictures", flush=True)
        self.joint_in.pop(cam["id"], None)                 # a new solve: the old candidates no longer count
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(np.stack(frames), 0)          # already feet
            # the pictures must agree (a person walking past or a moved camera spoils the fit)
            stack = np.stack(frames)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                change = float(np.nanmedian(np.abs(stack - med[None]) / np.maximum(med[None], 0.5)))
            if change > 0.12:
                res = {"ok": False, "why": f"pictures disagree ({change:.0%} change)", "confidence": 0.0}
            listed = self.rooms.get(cam.get("room")) if cam.get("indoor") else None
            fov = float(cam.get("fov_deg", 90))
            if change > 0.12:
                res = {"ok": False, "why": f"pictures disagree ({change:.0%} change)", "confidence": 0.0}
            elif listed:
                # v12: only the camera's listed room is searched (look-alike rooms elsewhere can't win)
                res = G.solve_in_room(med, W, H, fov, listed, self.wall_segs)
            else:
                # v10: no priors from cameras.json - every room, every turn, every spot (multi-start), lens k1 sweep
                rooms = list(self.rooms.values())
                res = G.solve_global(med, W, H, fov, rooms, self.wall_segs, listed_room=cam.get("room"))
                if res.get("pose"):
                    res["pose"]["room"] = res.get("room")
            # v11: its furniture in its own frame, so other cameras can confirm one of its candidate poses
            # v11.1: measured once per distinct lens k1 of its candidates (object size / place depend on k1)
            if CROSS and res.get("candidate_poses"):
                by_k1 = {}
                for k in sorted({G.k1_key(c["pose"].get("k1")) for c in res["candidate_poses"]}) if last else ():
                    prep = G.wall_points(med, W, H, fov, k1=k)
                    by_k1[k] = self.local_furniture(last, prep, W, H, fov, k1=k) if prep else []
                objs = by_k1.get(0.0) or next((o for o in by_k1.values() if o), [])
                self.joint_in[cam["id"]] = {"room": cam.get("room"), "candidates": res["candidate_poses"],
                                            "objects": objs, "objects_by_k1": by_k1, "res": res}
                res["objects_seen"] = sorted({o["cls"] for o in objs})
            last = None                                    # masks / depth / picture: dropped after use
            res["frames"] = len(frames)
            res["secs"] = round(time.time() - t0, 1)
            res["at"] = time.strftime("%Y-%m-%d %H:%M")
            res["saved"] = False
            if listed:
                self.apply_listed(cam, res, med, W, H, fov, listed)
            else:
                self.apply_global(cam, res)
        except Exception as e:
            res = {"ok": False, "why": f"{type(e).__name__}: {e}"[:200], "confidence": 0.0, "saved": False}
        res.setdefault("status", self.status(cam) if self.status(cam) != "solving" else "feed-only")
        if res.get("pose_used") or res.get("pose"):
            res["height_ft"] = round(float((res.get("pose_used") or res["pose"])["position"][2]), 2)
        with self.lock:
            self.autocal_done.add(cam["id"])
            self.autocal_at[cam["id"]] = time.time()
            self.autocal_force.discard(cam["id"])
            self.calib[cam["id"]] = res
            self.autocal_acc.pop(cam["id"], None)
        print(f"reality: auto-calibration {cam['id']}: conf={res.get('confidence')} err={res.get('err_cm')}cm "
              f"saved={res.get('saved')} k1={res.get('k1')} agree={res.get('agree')} behind={res.get('behind')} "
              f"room={res.get('room')} status={res.get('status')} steady={res.get('steady')} h={res.get('height_ft')}ft "
              f"rival_agree={res.get('rival_agree')} {res.get('secs')}s {res.get('why', '')}"[:400], flush=True)
        if CROSS:
            try:
                self.cross_check()
            except Exception as e:
                print(f"reality: cross-camera check failed: {type(e).__name__}: {e}"[:200], flush=True)
        self.autocal_busy = False                          # only now: no second run of the same camera

    def apply_global(self, cam, res):
        """v10/v11 decision for a camera WITHOUT a valid listed room (the all-rooms search)."""
        # the solver may find a look-alike spot in another room (big plain rooms like the garage attract wrong fits):
        # only trust a different room than the camera's listed one when the fit is overwhelming
        if res.get("room") and res["room"] != cam.get("room") and not (
                res.get("agree", 0) >= 0.8 and res.get("agree", 0) - res.get("rival_agree", 1) >= 0.25):
            res["why"] = f"found a look-alike spot in {res['room']}, not {cam.get('room')} - not trusted"
            res["room_mismatch"] = True
        if G.good_enough(res) and not res.get("room_mismatch") and self.save_auto:
            self.save_auto(cam["id"], res["pose"], {"err_cm": res["err_cm"], "confidence": res["confidence"]})
            res["saved"] = True
            self.drop_approx(cam["id"])
            self.forget_camera(cam["id"])
        elif G.approximate_ok(res) and not res.get("room_mismatch") and not self.is_locked(cam):
            self.set_approx(cam["id"], res["pose"], G.pose_score(res))
            res["approximate"] = True
            self.forget_camera(cam["id"])
        elif not self.is_locked(cam):
            self.drop_approx(cam["id"])
            self.forget_camera(cam["id"])                         # feed-only: its furniture would land in the wrong place
        res["status"] = "locked" if res["saved"] or self.is_locked(cam) else ("approximate" if res.get("approximate") else "feed-only")

    def apply_listed(self, cam, res, depth, W, H, fov, room):
        """v12 decision for a camera solved inside its listed room: locked (strict gates, saved to cameras.json as before) /
        approximate (sanity only, config/approx_poses.json) / feed-only, with steady poses between passes
        (geometry.steady_update: a new pose replaces the current one only when clearly better on the same pictures)."""
        cid = cam["id"]
        status = res.get("status") or G.status_of(res)
        if status == "locked" and self.save_auto:
            self.save_auto(cid, res["pose"], {"err_cm": res["err_cm"], "confidence": res["confidence"]})
            res["saved"] = True
            self.drop_approx(cid)
            self.forget_camera(cid)
            res["status"] = "locked"
            return
        if self.is_locked(cam):                               # a saved pose stays until a pass passes every gate again
            res["status"], res["steady"] = "locked", "kept locked pose"
            return
        tier = self.approx_tier.get(cid, "approximate")
        cur = {"pose": self.approx[cid], "score": self.approx_score.get(cid, 0.0)} if cid in self.approx else None
        if cur and not (res.get("ok") and res.get("pose")):
            # the measurement itself failed (no floor / wall / candidate): no evidence against the current pose
            res["status"], res["steady"] = tier, "kept (this pass measured nothing)"
            res["why"] = f"{res.get('why') or 'no pose'}; kept the {tier} pose"
            res["approximate"], res["rough"] = True, tier == "rough"
            res["pose_used"] = clean_pose(self.approx[cid])
            if tier == "rough":
                res["rough_why"] = self.rough_why.get(cid)
            return
        # v12.1: what this pass offers - an approximate (sane) pose, else a rough one (forced height / fixed-height guess)
        new, new_tier, why_not = None, None, None
        if status == "approximate":
            new, new_tier = res, "approximate"
        else:
            rough, why_not = G.try_rough(depth, W, H, fov, res, room, self.wall_segs, G.rough_height_ft(room, self.house_ceiling))
            if rough:
                new, new_tier = dict(rough, sane=True), "rough"    # rough sanity = forward + footprint (geometry.rough_sane)
        old_eval = None
        if cur:
            old_eval = G.evaluate_pose(depth, W, H, fov, cur["pose"], room, self.wall_segs, floor_frac=res.get("floor_frac"))
            if tier == "rough":
                old_eval["sane"] = G.rough_sane(old_eval)
        # tiers: approximate beats rough. An approximate pose still sane is kept over a new rough one; a rough pose is
        # replaced by any new approximate one; within one tier the v12 steady rule (hysteresis) decides.
        if cur and tier == "approximate" and new_tier == "rough" and old_eval.get("sane"):
            state, action, final = {"pose": dict(cur["pose"]), "score": old_eval["score"]}, "keep", "approximate"
        elif cur and tier == "rough" and new_tier == "approximate":
            state, action, final = {"pose": dict(new["pose"]), "score": new["score"]}, "replace", "approximate"
        else:
            state, action = G.steady_update(cur, new, old_eval)
            final = new_tier if action in ("new", "replace") else tier
        res["steady"] = action
        if old_eval:
            res["old_score"] = old_eval.get("score")
        if state is None:
            if cur:
                self.drop_approx(cid)
                self.forget_camera(cid)
            res["status"] = "feed-only"
            res["why"] = why_not or ("failed sanity: " + (G.sanity_fail(res) or res.get("why") or "no pose"))
            return
        reason = new.get("rough_why") if final == "rough" and new and action in ("new", "replace", "smooth") else self.rough_why.get(cid)
        self.set_approx(cid, dict(state["pose"], room=room["name"]), state["score"],
                        write=action != "keep" or cur is None or final != tier, tier=final, reason=reason)
        if action in ("new", "replace"):
            self.forget_camera(cid)                           # its furniture was measured with the old pose
        res["status"] = final
        res["approximate"] = True
        res["pose_used"] = clean_pose(self.approx[cid])
        if final == "rough":
            res["rough"] = True
            res["rough_why"] = self.rough_why.get(cid)
            if new_tier == "rough":
                res["rough_overrode"] = new.get("rough_overrode")
                res["rough_fit"] = {k: new.get(k) for k in ("agree", "behind", "err_cm", "forward_ft", "footprint_in", "score")}
        if not G.good_enough(res):
            res["gate"] = G.gate_fail(res)

    # ---- v11: cross-camera matching -------------------------------------------------
    def locked_pose(self, cam):
        return {"position": list(cam["position"]), "yaw_deg": float(cam["yaw_deg"]),
                "depth_scale": float(cam.get("depth_scale") or 1.0), "k1": float(cam.get("k1") or 0.0), "room": cam.get("room")}

    def anchor_objects(self, cam):
        """A locked camera that didn't re-solve this run: its last picture's furniture in its local frame (pose height / pitch / roll)."""
        with self.lock:
            cache = (self.cams.get(cam["id"]) or {}).get("cache")
        if not cache or not cache[2] or not cam.get("position"):
            return []
        dets, disp, _, (W, H), small = cache
        furn = [d for d in dets if d["cls"] in FURNITURE and FURNITURE[d["cls"]] in FURN_KEEP]
        if not furn:
            return []
        ds = float(cam.get("depth_scale") or 1.0)
        prep = {"h": cam["position"][2] / ds, "pitch": cam.get("pitch_deg", DEFAULT_PITCH), "roll": cam.get("roll_deg") or 0.0}
        return self.local_furniture((furn, disp, small), prep, W, H, float(cam.get("fov_deg", 90)), k1=cam.get("k1") or 0.0)

    def cross_check(self):
        """Cameras that see the same couch / TV within ~30 cm confirm each other's pose (beats look-alike rooms).
        A confirmed camera still has to pass every own safety gate to be saved (or to be approximate).
        v11.1: every run says why nothing was confirmed (per camera, printed when the reason changes) + one summary line."""
        t0 = time.time()
        now_cams = {c["id"]: c for c in self.camera_set()}
        inp, why = {}, {}
        for cid, cam in now_cams.items():
            j = self.joint_in.get(cid)
            if j and j["res"].get("saved"):              # saved by its own fit this run: a fixed anchor
                inp[cid] = {"room": j["res"].get("room"), "locked_pose": j["res"]["pose"], "candidates": [],
                            "objects": j["objects"], "objects_by_k1": j.get("objects_by_k1")}
            elif self.is_locked(cam) and cam.get("position") and cam.get("yaw_deg") is not None:
                lp = self.locked_pose(cam)
                objs = (G.objects_for(j, lp) or j["objects"]) if j else self.anchor_objects(cam)
                if objs:
                    inp[cid] = {"room": cam.get("room"), "locked_pose": lp, "candidates": [], "objects": objs}
                else:
                    why[cid] = "locked, no furniture seen"
            elif j:
                inp[cid] = {"room": j["room"], "locked_pose": None, "candidates": j["candidates"], "objects": j["objects"],
                            "objects_by_k1": j.get("objects_by_k1")}
            elif cam.get("indoor") and cid in self.autocal_done:
                why[cid] = "no pose candidates" if not (self.calib.get(cid) or {}).get("pending") else "collecting pictures"
        with_obj = [cid for cid, c in inp.items() if c["objects"] or any((c.get("objects_by_k1") or {}).values())]
        confirmed = 0
        if len(with_obj) < 2:
            for cid in inp:
                why[cid] = "only 1 camera with objects" if cid in with_obj else "no furniture seen"
        else:
            rep = {}
            got = G.joint_solve(inp, report=rep)
            why.update(rep["why"])
            for p in rep["pairs"]:                         # best shared-object distance per pair (both locked: nothing to learn)
                if p["best_ft"] is None or (inp[p["a"]]["locked_pose"] and inp[p["b"]]["locked_pose"]):
                    continue
                line = (f"reality: cross-camera pair {p['a']}~{p['b']}: best {p['best_ft']} ft {p['cls']} "
                        f"({p['cand_a']} {p['room_a']} / {p['cand_b']} {p['room_b']})")
                if self.cross_pair.get((p["a"], p["b"])) != line:
                    self.cross_pair[(p["a"], p["b"])] = line
                    print(line[:200], flush=True)
            for cid, r in got.items():
                if inp[cid]["locked_pose"]:
                    why[cid] = "anchor, " + why.get(cid, "")
                elif r is not None:
                    ok, note = self.apply_confirmed(now_cams[cid], self.joint_in[cid], r,
                                                    any(inp[b]["locked_pose"] for b in r["confirmed_by"]))
                    confirmed += ok
                    why[cid] = note or why.get(cid)
        counts = {}
        for cid, w in why.items():
            k = reason_key(w)
            counts[k] = counts.get(k, 0) + 1
            if self.cross_why.get(cid) != w:
                self.cross_why[cid] = w
                print(f"reality: cross-camera {cid}: {w}"[:200], flush=True)
            with self.lock:
                if cid in self.calib:
                    self.calib[cid]["cross_why"] = w
        print(f"reality: cross-camera summary: {len(inp)} cams in, {confirmed} confirmed, reasons: {counts} "
              f"{(time.time() - t0) * 1000:.0f}ms"[:300], flush=True)

    def apply_confirmed(self, cam, j, r, by_locked=False):
        """-> (counts as confirmed, short reason when the confirmation is not used fully (wrong room / own gate failed) or None)."""
        cand = j["candidates"][r["candidate_index"]]
        cid = cam["id"]
        # wrong-room rule: a confirmation is overwhelming evidence only in the listed room, or when a locked camera confirms it
        if r["room"] != cam.get("room") and not by_locked:
            return False, f"wrong room: confirmed in {r['room']} not listed {cam.get('room')}, partner not locked"
        old = self.calib.get(cid) or {}
        if old.get("confirmed_by") == r["confirmed_by"] and old.get("pose") == cand["pose"]:
            return True, old.get("cross_why")               # same answer as last time: nothing to do
        res = dict(j["res"])
        for k in ("ok", "room", "agree", "behind", "err_cm", "inliers", "k1", "wall_points", "view_spread_deg", "height_ok"):
            res[k] = cand.get(k)
        res["pose"] = dict(cand["pose"])
        # the confirmed candidate replaces the look-alike rivals: its own confidence, without the global-rival penalty
        res["confidence"] = cand["confidence"]
        res["room"] = r["room"]
        res["pose"]["room"] = r["room"]                   # saved with the pose, so furniture is kept in the right room
        res.pop("room_mismatch", None)
        res.pop("why", None)
        res.update(confirmed_by=r["confirmed_by"], match_cm=r["match_cm"], shared=r["shared"], saved=False, approximate=False)
        note = None
        if G.good_enough(res) and self.save_auto:            # every own safety gate still applies
            self.save_auto(cid, res["pose"], {"err_cm": res["err_cm"], "confidence": res["confidence"]})
            res["saved"] = True
            self.drop_approx(cid)
            self.forget_camera(cid)
        elif G.approximate_ok(res):
            if self.approx.get(cid) != clean_pose(res["pose"]):
                self.set_approx(cid, res["pose"], G.pose_score(res))
                self.forget_camera(cid)
            res["approximate"] = True
            note = f"confirmed, approximate only: own fit failed gate {G.gate_fail(res)}"
        else:
            res["why"] = "confirmed by another camera, but its own fit is not good enough"
            note = f"confirmed but own fit failed gate {G.gate_fail(res)}"
        with self.lock:
            self.calib[cid] = res
        print(f"reality: cross-camera {cid}: confirmed by {','.join(r['confirmed_by'])} ({r['match_cm']} cm, {'/'.join(r['shared'])}) "
              f"room={res['room']} conf={res['confidence']} err={res['err_cm']}cm agree={res['agree']} "
              f"saved={res['saved']} approx={res['approximate']}", flush=True)
        return True, note

    def is_locked(self, cam):
        return bool(cam.get("auto_calibrated") or cam.get("calibrated"))

    def status(self, cam):
        """locked (saved pose) / approximate (sanity-checked pose, config/approx_poses.json) / rough (v12.1: forced height,
        also config/approx_poses.json) / feed-only (no pose: show its picture) / solving."""
        if self.is_locked(cam):
            return "locked"
        if cam["id"] in self.approx:
            return self.approx_tier.get(cam["id"], "approximate")
        if cam["id"] in self.autocal_done:
            return "feed-only"
        return "solving"

    def forget_camera(self, cam_id):
        with self.lock:
            self.fmap.forget_camera(cam_id)
            self.depth_cache.pop(cam_id, None)

    def request_autocal(self, cam_ids):
        with self.lock:
            for c in cam_ids:
                self.autocal_force.add(c)
                self.autocal_done.discard(c)
                self.autocal_acc.pop(c, None)
                self.calib[c] = {"ok": False, "why": "collecting pictures", "confidence": 0.0, "pending": True}

    # ---- simple tracking -----------------------------------------------------
    def track_people(self, cam_id, found, now):
        for t in self.people.values():
            t["matched"] = False
        for f in found:
            best, bd = None, 5.0
            for t in self.people.values():
                if t["cls"] != f["cls"] or t["matched"]:
                    continue
                dd = math.hypot(t["x"] - f["x"], t["y"] - f["y"])
                if dd < bd:
                    best, bd = t, dd
            if best is None:
                best = {"id": f"{f['cls'][0]}{self.next_id}", "cls": f["cls"], "x": f["x"], "y": f["y"], "first": now}
                self.next_id += 1
                self.people[best["id"]] = best
            else:
                best["x"] += (f["x"] - best["x"]) * 0.6
                best["y"] += (f["y"] - best["y"]) * 0.6
            best.update(matched=True, conf=round(f["conf"], 2), cam=cam_id, seen=now)
            PZ.update_track(best, f, cam_id, now)          # v15: speed, velocity, heading, walk / stand / sit
            f["track"] = best["id"]
        for k in [k for k, t in self.people.items() if now - t["seen"] > TRACK_KEEP_S]:
            del self.people[k]

    # ---- v15: body pose on the people in this picture --------------------------------
    def pose_step(self, img, found, pose, now):
        """YOLOv8n-pose once per picture with people (house-wide budget, never while game mode pauses the AI).
        Adds heading_obs / sit_obs / lie_obs to the person detections; the keypoints are dropped right here.
        -> ms of the run, or None when it didn't run (why: pose_idle)."""
        people = [f for f in found if f["cls"] == "person"]
        if not people or self.pose_model is None:
            return None
        why = None
        if self.is_paused():
            why = "game mode"
        elif not self.pose_model.take(now):
            why = "budget"
        if why:
            self.pose_idle[why] = self.pose_idle.get(why, 0) + 1
            return None
        t0 = time.perf_counter()
        try:
            kps = self.pose_model.run(img, [f["box"] for f in people])
        except Exception as e:                                 # noqa: BLE001 - say why, keep the camera running
            self.pose_error = f"{type(e).__name__}: {e}"[:200]
            self.pose_idle["error"] = self.pose_idle.get("error", 0) + 1
            return None
        H, W = img.shape[:2]
        for f, kp in zip(people, kps):
            if kp is not None:
                f.update(PZ.observe(kp, f["box"], (f["x"], f["y"]), pose, W, H))
        del kps
        dt = round((time.perf_counter() - t0) * 1000, 1)
        self.pose_runs += 1
        if self.pose_first_ms is None:
            self.pose_first_ms = dt
        else:
            self.pose_ms.append(dt)
        return dt

    def pose_check(self):
        """/api/reality pose: is the pose step running, how fast, and why not (counts only)."""
        return {"state": self.pose_state, "provider": self.pose_model.provider if self.pose_model else None,
                "runs": self.pose_runs, "median_ms": round(statistics.median(self.pose_ms), 1) if self.pose_ms else None,
                "first_ms": self.pose_first_ms, "warmup_ms": getattr(self.pose_model, "warmup_ms", None),
                "idle": dict(self.pose_idle), "error": self.pose_error}

    # ---- v13: faces on person tracks -----------------------------------------------
    def face_step(self, cam, img, found, now):
        """Faces for the people in this picture whose track isn't named yet (or due a re-check), at most
        faces.RATE per second house-wide. Small faces: one HQ snapshot per camera every few seconds (RAM only).
        ms["face"] = median of the recent steps that looked at someone (steps with nobody to look at don't
        count - before v13.1 their absence froze the number at the last real step); the first step is kept
        apart in ms["face_first_ms"] (DirectML shader compile). Why steps did nothing: face_check in summary()."""
        t0 = time.perf_counter()
        try:
            why = self.face_work(cam, img, found, now)
        except Exception as e:                                 # noqa: BLE001 - say why, keep the camera running
            why, self.face_error = "error", f"{type(e).__name__}: {e}"[:200]
        if why != "ran":
            self.face_idle[why] = self.face_idle.get(why, 0) + 1
            return
        dt = round((time.perf_counter() - t0) * 1000, 1)
        with self.lock:
            if self.face_first_ms is None:
                self.face_first_ms = dt
            else:
                self.face_ms.append(dt)
            self.face_last = (time.time(), dt)
            self.ms["face"] = round(statistics.median(self.face_ms), 1) if self.face_ms else dt
            self.ms["face_first_ms"] = self.face_first_ms

    def face_check(self):
        """/api/reality face_check: is the face step running, how fast, and why not."""
        at, last = self.face_last
        return {"steps": len(self.face_ms) + (self.face_first_ms is not None), "median_ms": self.ms.get("face"),
                "first_ms": self.face_first_ms, "last_ms": last or None,
                "last_s_ago": round(time.time() - at, 1) if at else None, "warmup_ms": self.faces.warmup_ms,
                "idle": dict(self.face_idle), "error": self.face_error}

    def face_work(self, cam, img, found, now):
        """-> "ran" (looked at >= 1 face) or why it didn't: no people / named or just tried / too far / budget."""
        fc = self.faces
        todo = []
        with self.lock:
            for f in found:
                t = self.people.get(f.get("track"))
                if f["cls"] == "person" and t is not None and fc.wants(t, now):
                    todo.append(f)
        if not todo:
            return "named or just tried" if any(f["cls"] == "person" for f in found) else "no people"
        todo = [f for f in todo if self.face_size(f["box"]) >= 12]       # too far away even for an HQ picture
        if not todo:
            return "too far"
        todo = [f for f in todo if fc.take(now)]
        if not todo:
            return "budget"
        src, sx, sy = img, 1.0, 1.0
        need_hq = min(self.face_size(f["box"]) for f in todo) < F.HQ_BELOW
        if need_hq and self.live is not None and cam.get("unifi_id") and now - self.hq_at.get(cam["id"], 0) >= F.HQ_EVERY_S:
            self.hq_at[cam["id"]] = now
            try:
                import numpy as np
                from PIL import Image
                data, _ = self.live.snapshot(cam["unifi_id"], hq=True)          # read-only GET, never saved
                hq = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
                del data
                if hq.shape[1] > img.shape[1]:
                    src, sx, sy = hq, hq.shape[1] / img.shape[1], hq.shape[0] / img.shape[0]
            except Exception:                                                  # no HQ: the normal picture will do
                pass
        for f in todo:
            with self.lock:
                t = self.people.get(f["track"])
                if t is not None:
                    t["face_try"] = now
            x1, y1, x2, y2 = f["box"]
            res, why = fc.analyze(src, [x1 * sx, y1 * sy, x2 * sx, y2 * sy])
            fc.count(why)
            if res is None:
                continue
            with self.lock:
                t = self.people.get(f["track"])
                if t is not None:
                    fc.assign(t, res, cam["id"], now)
        del src
        return "ran"

    @staticmethod
    def face_size(box):
        """Rough face width (px) from a person box: ~0.4 of the shoulders, ~1/6 of the visible height."""
        x1, y1, x2, y2 = box
        return min(0.4 * (x2 - x1), (y2 - y1) / 6)

    def furniture_crops(self):
        """[(id, cls, crop_array, crop_time)] for furniture that's shown - for AI textures (memory only)."""
        with self.lock:
            return [(t["id"], t["cls"], t["_crop"], t.get("_crop_t", 0)) for t in self.fmap.items.values()
                    if t["hits"] >= 2 and t.get("_crop") is not None]

    def crop_jpeg(self, fid):
        """The raw camera crop of one item, JPEG in memory (for projective texturing on this PC's page)."""
        from PIL import Image
        with self.lock:
            t = self.fmap.items.get(fid)
            crop = t.get("_crop") if t else None
        if crop is None:
            return None
        buf = io.BytesIO()
        Image.fromarray(crop).save(buf, "JPEG", quality=85)
        return buf.getvalue()


    # ---- loop ------------------------------------------------------------------
    def start(self):
        if not self.enabled:
            return
        self.thread = threading.Thread(target=self.run, daemon=True, name="perception")
        self.thread.start()

    def run(self):
        try:
            import numpy  # noqa: F401
            from PIL import Image  # noqa: F401
            folder = find_models_dir()
            self.models = Models(folder)
            print(f"reality: models from {folder} ({self.models.depth_name}) on {self.models.provider} - {self.models.adapter}", flush=True)
        except Exception as e:                           # missing package / model: stay off, say why
            self.error = f"perception off: {type(e).__name__}: {e}"[:300]
            self.faces.state = "perception off"
            print("reality:", self.error, flush=True)
            return
        self.faces.load_models(folder, self.models.providers)      # missing face models: faces off, the rest runs
        self.pose_model = PZ.load(folder, self.models.providers)    # missing pose model: pose off, the rest runs
        self.pose_state = "ok" if self.pose_model else "off"
        import numpy as np
        from PIL import Image
        idx = 0
        last = {}
        while True:
            if self.is_paused():              # v14 game mode: no snapshots, no YOLO / depth / faces / auto-calibration
                self.paused_polls += 1
                time.sleep(0.5)
                continue
            cams = self.camera_set()
            if not cams or self.live.mode == "off":
                time.sleep(2)
                continue
            cam = cams[idx % len(cams)]
            idx += 1
            gap = 1.0 / max(0.5, float(os.environ.get("HV_PERCEPTION_FPS", "5")))     # whole-house cap: keep the GPU calm
            since = time.time() - last.get("_any", 0)
            if since < gap:
                time.sleep(gap - since)
            last["_any"] = time.time()
            wait = 1.0 - (time.time() - last.get(cam["id"], 0))   # at most ~1 picture per second per camera
            if wait > 0:
                time.sleep(min(wait, 1.0) / max(1, len(cams)))
                if time.time() - last.get(cam["id"], 0) < 1.0:
                    continue
            if self.is_paused():              # paused while we waited for this camera's turn
                continue
            last[cam["id"]] = time.time()
            try:
                data, _ = self.live.snapshot(cam["unifi_id"])
                img = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
                del data
                self.process(cam, img)
            except Exception as e:
                with self.lock:
                    st = self.cams.setdefault(cam["id"], {"id": cam["id"], "name": cam["name"]})
                    st.update(ok=False, error=f"{type(e).__name__}: {e}"[:200], last=time.time())
                time.sleep(0.5)

    def is_paused(self):
        return bool(self.game and self.game.is_paused())

    # ---- calibration: re-project the last frame with a new pose (no new picture) --
    def preview_pose(self, cam_id, pose):
        with self.lock:
            self.overrides[cam_id] = pose
            st = self.cams.get(cam_id)
            cache = st and st.get("cache")
        if not cache or not self.models:
            return False
        dets, disp, metric, (W, H), small = cache
        cam = next((c for c in self.camera_set() if c["id"] == cam_id), None) or {"id": cam_id, "name": cam_id}
        cam = dict(cam, **pose)
        # rebuild only the cloud with the cached depth (fast)
        np = self.models.np
        img = np.repeat(np.repeat(small, 4, 0), 4, 1)[:H, :W]
        self.process(cam, img, cached=(dets, disp, metric))
        return True     # same maths, no new picture, no models

    def clear_override(self, cam_id):
        with self.lock:
            self.overrides.pop(cam_id, None)

    # ---- what the web page asks for ----------------------------------------------
    def camera_entry(self, c, now):
        """/api/reality camera entry: + status, height_ft, err_cm, sanity (dict of checks), why (feed-only reason)."""
        out = {k: v for k, v in c.items() if k not in ("cloud", "cache")} | {"age_s": round(now - c.get("last", now), 1)}
        r = self.calib.get(c["id"]) or {}
        if out.get("status") == "feed-only" and r.get("height_ft") is not None:
            out["height_ft"] = r["height_ft"]
        out["err_cm"] = r.get("err_cm")
        out["sanity"] = r.get("sanity")
        out["why"] = r.get("why") if out.get("status") in ("feed-only", "solving") else (r.get("gate") and f"not locked: {r['gate']}")
        if out.get("status") == "rough":
            out["why"] = self.rough_why.get(c["id"]) or r.get("rough_why")
        return out

    def person_entry(self, t, now):
        """/api/reality people[] entry (+ "name" once the face is known; never the face itself)."""
        out = {"id": t["id"], "cls": t["cls"], "x": round(t["x"], 2), "y": round(t["y"], 2), "conf": t.get("conf"),
               "cam": t.get("cam"), "age_s": round(now - t["seen"], 1),
               # v15: the page glides each figure with these (no keypoints here - privacy + size)
               "heading_deg": round(t["heading"], 1) if t.get("heading") is not None else None,
               "state": t.get("state", "stand"), "speed": round(t.get("speed", 0.0), 2),
               "vx": round(t.get("vx", 0.0), 2), "vy": round(t.get("vy", 0.0), 2), "t": round(t["seen"], 2),
               "kp_ok": bool(t.get("kp_ok"))}
        name = self.faces.name_of(t.get("face_cluster"))       # follows renames / forgets at once
        if name:
            out["name"] = name
        return out

    def summary(self):
        now = time.time()
        with self.lock:
            furn = self.fmap.view(now)
            by_room = {}
            for f in furn:
                by_room[f.get("room") or "?"] = by_room.get(f.get("room") or "?", 0) + 1
            return {
                "enabled": self.enabled and self.models is not None,
                "error": self.error,
                "provider": self.models.provider if self.models else None,
                "adapter": self.models.adapter if self.models else None,
                "ms": self.ms, "frames": self.frames, "face_check": self.face_check(), "pose": self.pose_check(),
                "cameras": [self.camera_entry(c, now) for c in self.cams.values()],
                "people": [self.person_entry(t, now) for t in self.people.values()],
                "furniture": furn,
                "furniture_by_room": dict(sorted(by_room.items())),
                "furniture_dropped_by_rule": dict(sorted(self.dropped_by_rule.items())),
                "furniture_by_status": {"locked": sum(1 for f in furn if not f["approximate"]),
                                        "approximate": sum(1 for f in furn if f["approximate"] and not f["rough"]),
                                        "rough": sum(1 for f in furn if f["rough"])},
                "depth_model": self.models.depth_name if self.models else None,
                "calibration": {cid: {k: v for k, v in r.items() if k != "candidate_poses"} for cid, r in self.calib.items()},
                "cross_why": dict(self.cross_why),
            } | self.pause_fields(now)

    def pause_fields(self, now):
        """v14: while game mode pauses the AI, people / furniture are the last ones seen (frozen, not emptied)."""
        paused = self.is_paused()
        return {"paused": paused, "game_mode": self.game.state() if self.game else None,
                "stale_s": round(now - self.last_frame_t, 1) if paused and self.last_frame_t else (0.0 if paused else None)}

    def cloud_bytes(self, cam_id):
        """Binary point cloud: uint32 count, then count*3 float32 (x, y, z feet), then count*3 uint8 colours."""
        import struct
        with self.lock:
            st = self.cams.get(cam_id)
            cloud = st and st.get("cloud")
        if not cloud:
            return None
        p, c = cloud
        return struct.pack("<I", len(p)) + p.tobytes() + c.tobytes()


def objmask_for(d, us, vs, np):
    l, t, s = d["mask_map"]
    mx = np.clip(((us * s) + l) / 4, 0, 159).astype(int)
    my = np.clip(((vs * s) + t) / 4, 0, 159).astype(int)
    return d["mask"][my, mx]


def reason_key(why):
    """'ic04: nearest shared object 1.9 ft > 1.0 ft limit (couch, ...)' -> 'nearest shared object' (for summary counts)."""
    w = why.split(", ", 1)[1] if why.startswith("anchor, ") else why
    w = w.split(": ", 1)[1] if ": " in w and " " not in w.split(": ", 1)[0] else w     # drop the partner id
    if w.startswith("confirmed by"):
        return "confirmed"
    return re.split(r"[\d(:]", w)[0].strip(" ,-") or w[:40]


def depth_edges(z, shape, np):
    """Depth edges: neighbouring samples that jump a lot (the outline of an item, not its surface)."""
    zg = z.reshape(shape)
    jump = np.zeros(zg.shape, bool)
    dzx = np.abs(np.diff(zg, axis=1)) > 0.12 * zg[:, 1:] + 0.5
    dzy = np.abs(np.diff(zg, axis=0)) > 0.12 * zg[1:, :] + 0.5
    jump[:, 1:] |= dzx; jump[:, :-1] |= dzx; jump[1:, :] |= dzy; jump[:-1, :] |= dzy
    return jump.ravel()


def furniture_points(d, us, vs, z, pts, edge, np):
    """One furniture detection -> (class name, sample selection, its 3D points) or None. Same path for plan and local frames."""
    name = FURNITURE.get(d["cls"])
    sel = objmask_for(d, us, vs, np)
    if sel.sum() < 8:
        return None
    lim = MAX_SIZE.get(name, (8, 8, 8))
    sel = sel & ~edge                                   # depth jumps = outline of the item, not its surface
    if sel.sum() < 8:
        return None
    zs = z[sel]
    zref = np.percentile(zs, 25)                        # the near surface; wall behind the item is further
    keep = (zs <= zref + lim[1] * 1.3 + 0.5) & (zs >= zref - lim[1] - 0.5)
    q = pts[sel][keep]
    return name, sel, q[(q[:, 2] > -0.5) & (q[:, 2] < 9)]
