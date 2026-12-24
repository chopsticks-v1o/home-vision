"""
faces.py - face recognition for the reality view: "show me a face and I will tell you who it is".

For each person YOLO finds (perception.py), the top of the person box goes through two small
OpenCV Zoo models with ONNX Runtime (same GPU / CPU choice as the other models):
    * YuNet  (face_detection_yunet_2023mar.onnx, MIT)        -> face box + 5 landmarks
    * SFace  (face_recognition_sface_2021dec.onnx, Apache-2.0) -> 128 numbers per face
The face is lined up with the 5 landmarks (eyes, nose, mouth corners) first, so the same
person gives nearly the same 128 numbers every time (cosine similarity >= HV_FACE_SAME).

Unknown faces are grouped on the fly ("clusters"); Chopsticks names a cluster in the FACES panel (N)
and from then on that person's marker carries the name.

Privacy:
    * pictures and face crops stay in memory only - never written to disk, never logged
    * config/faces.json holds ONLY named people: name + 128 numbers + count (no pictures,
      no unknown faces). HV_PERSIST_FACES=0 -> the file is never written (or read).
    * "forget" removes a person from memory and from faces.json at once
Switch the whole feature off with HV_FACES=0.

v13.1: enroll a person from a photo (POST /api/faces/enroll): the photo is decoded, searched and turned
into 128 numbers in RAM only, then thrown away - the photo / face crop is never stored or sent back.
"""
import io
import json
import math
import os
import re
import threading
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FACES_FILE = ROOT / "config" / "faces.json"
DETECT_FILES = ("face_detection_yunet_2023mar.onnx", "yunet.onnx")
EMBED_FILES = ("face_recognition_sface_2021dec.onnx", "sface.onnx")


def env_on(name, default="1"):
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off", "")


def env_num(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


SAME = env_num("HV_FACE_SAME", 0.363)          # SFace's own cosine threshold: same person
JOIN = env_num("HV_FACE_JOIN", 0.40)           # stricter: join an unknown cluster
MIN_FACE = env_num("HV_FACE_MIN_PX", 32)       # face width in picture pixels
BLUR_MIN = env_num("HV_FACE_BLUR", 10)         # variance of the Laplacian of the aligned 112x112 face
SCORE_MIN = env_num("HV_FACE_SCORE", 0.6)      # YuNet score for a face we use
TILT_MAX = env_num("HV_FACE_TILT", 40)         # eye-line tilt (degrees)
HQ_BELOW = env_num("HV_FACE_HQ_BELOW", 64)     # use an HQ snapshot when the normal-picture face would be smaller
HQ_EVERY_S = env_num("HV_FACE_HQ_EVERY", 3)    # at most one HQ snapshot per camera this often
RATE = env_num("HV_FACE_RATE", 2)              # face checks per second, whole house
RECHECK_S = env_num("HV_FACE_RECHECK", 15)     # a named person is looked at again this often
MAX_CLUSTERS = int(env_num("HV_FACE_CLUSTERS", 40))
PERSIST = env_on("HV_PERSIST_FACES", "1")
SFACE_BGR = env_on("HV_FACE_BGR", "0")         # OpenCV's FaceRecognizerSF feeds RGB (blobFromImage swapRB=true)
DET_THR, NMS_THR = 0.6, 0.3
WEIGHT_CAP = 50                                # running means: newest faces keep some pull
NAME_MAX = 40
ENROLL_MAX_BYTES = 12 * 1024 * 1024            # photo upload limit
ENROLL_SCORE = env_num("HV_ENROLL_SCORE", 0.6)  # relaxed vs live: the owner chose this photo
ENROLL_MIN_PX = env_num("HV_ENROLL_MIN_PX", 48)  # face width in the original photo
ENROLL_GOOD_PX = 80                            # below this: still enrolled, warning "small"
ENROLL_WEIGHT = 3                              # a new photo identity counts as 3 faces (live faces don't drag it away)
ENROLL_LIKE = 0.5                              # photo this close to someone else -> warning "looks like <name>"
ENROLL_SIDE = 2560                             # photos are shrunk to this long side first
ENROLL_PIXELS = 100_000_000                    # refuse pictures with more pixels than this (decompression bombs)
ENROLL_FORMATS = ("JPEG", "PNG", "WEBP", "BMP")
CID = re.compile(r"^c[0-9]{1,9}$")
# ArcFace 112x112 landmark template: right eye, left eye, nose, right mouth corner, left mouth corner
TEMPLATE = ((38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366), (41.5493, 92.3655), (70.7299, 92.2041))


# ---- pure helpers (numpy only) ---------------------------------------------------
def decode_yunet(outs, size=640, score_thr=DET_THR, nms_thr=NMS_THR, top_k=50):
    """YuNet raw heads -> N x 15 (x, y, w, h, 5 landmarks x/y, score) in the 640 x 640 input."""
    import numpy as np
    rows = []
    for s in (8, 16, 32):
        n = size // s
        cls = np.clip(np.asarray(outs[f"cls_{s}"], np.float32).reshape(-1), 0, 1)
        obj = np.clip(np.asarray(outs[f"obj_{s}"], np.float32).reshape(-1), 0, 1)
        score = np.sqrt(cls * obj)
        idx = np.nonzero(score >= score_thr)[0]
        if not len(idx):
            continue
        r, c = (idx // n).astype(np.float32), (idx % n).astype(np.float32)
        bb = np.asarray(outs[f"bbox_{s}"], np.float32).reshape(-1, 4)[idx]
        kp = np.asarray(outs[f"kps_{s}"], np.float32).reshape(-1, 10)[idx]
        cx, cy = (c + bb[:, 0]) * s, (r + bb[:, 1]) * s
        w, h = np.exp(np.clip(bb[:, 2], -10, 6)) * s, np.exp(np.clip(bb[:, 3], -10, 6)) * s
        k = np.empty_like(kp)
        k[:, 0::2] = (kp[:, 0::2] + c[:, None]) * s
        k[:, 1::2] = (kp[:, 1::2] + r[:, None]) * s
        rows.append(np.concatenate([np.stack([cx - w / 2, cy - h / 2, w, h], 1), k, score[idx, None]], 1))
    if not rows:
        return np.zeros((0, 15), np.float32)
    f = np.concatenate(rows)
    return f[nms(f[:, :4], f[:, 14], nms_thr)[:top_k]]


def nms(xywh, scores, thr):
    import numpy as np
    x1, y1 = xywh[:, 0], xywh[:, 1]
    x2, y2 = x1 + xywh[:, 2], y1 + xywh[:, 3]
    area = np.maximum(xywh[:, 2], 0) * np.maximum(xywh[:, 3], 0)
    order = scores.argsort()[::-1]
    keep = []
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(int(i))
        iw = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = iw * ih
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) < thr]
    return keep


def similarity(src, dst):
    """Least-squares similarity transform (Umeyama, no reflection): 2 x 3 matrix M with dst ~ M @ [src, 1]."""
    import numpy as np
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    ms, md = src.mean(0), dst.mean(0)
    s0, d0 = src - ms, dst - md
    cov = d0.T @ s0 / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    var = (s0 ** 2).sum() / len(src)
    scale = (S * np.diag(D)).sum() / var if var > 0 else 1.0
    M = np.zeros((2, 3))
    M[:, :2] = scale * R
    M[:, 2] = md - M[:, :2] @ ms
    return M


def align(img, kps, size=112):
    """Picture (H x W x 3 uint8) + 5 landmarks -> the 112 x 112 face lined up with TEMPLATE."""
    import numpy as np
    from PIL import Image
    M = similarity(np.asarray(kps, float).reshape(5, 2), TEMPLATE)     # picture -> template
    A = np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2]                  # template -> picture (what PIL wants)
    out = Image.fromarray(img).transform((size, size), Image.AFFINE, tuple(A.ravel()), resample=Image.BILINEAR)
    return np.asarray(out)


def laplacian_var(gray):
    import numpy as np
    g = np.asarray(gray, np.float32)
    lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


def frontal(kps):
    """Roughly frontal: nose between the eyes, eye line tilted less than TILT_MAX."""
    import math
    (rx, ry), (lx, ly), (nx, _ny) = kps[0], kps[1], kps[2]
    lo, hi = min(rx, lx), max(rx, lx)
    if hi - lo < 1 or not (lo < nx < hi):
        return False
    return abs(math.degrees(math.atan2(ly - ry, lx - rx))) < TILT_MAX


def unit(v):
    import numpy as np
    v = np.asarray(v, np.float32)
    return v / (float(np.linalg.norm(v)) + 1e-9)


def clean_name(name):
    """User-typed name -> safe text (no control characters, <= 40 chars) or ValueError."""
    if not isinstance(name, str):
        raise ValueError("name must be text")
    s = "".join(ch for ch in name if not unicodedata.category(ch).startswith("C"))
    s = " ".join(s.split())
    if not s:
        raise ValueError("name is empty")
    if len(s) > NAME_MAX:
        raise ValueError(f"name longer than {NAME_MAX} characters")
    if CID.match(s):
        raise ValueError("pick a name that doesn't look like a cluster id")
    return s


class EnrollError(Exception):
    """Enroll refused: .args[0] is the short error for the page, .status the HTTP status."""
    def __init__(self, error, status=400, detail=None):
        super().__init__(error)
        self.status, self.detail = status, detail


def decode_photo(data):
    """Photo bytes (JPEG / PNG / WebP / BMP) -> (RGB array, long side <= ENROLL_SIDE, scale to the original).
    EXIF orientation applied. RAM only. Anything else -> EnrollError("bad image")."""
    import numpy as np
    from PIL import Image, ImageOps
    if not data:
        raise EnrollError("no image")
    if len(data) > ENROLL_MAX_BYTES:
        raise EnrollError("too big", 413, detail=f"max {ENROLL_MAX_BYTES // 2 ** 20} MB")
    try:
        with Image.open(io.BytesIO(data), formats=ENROLL_FORMATS) as im:
            w, h = im.size
            if w < 16 or h < 16 or w * h > ENROLL_PIXELS:
                raise EnrollError("bad image", detail=f"{w} x {h} pixels")
            f = ENROLL_SIDE / max(w, h)
            if f < 1 and im.format in ("JPEG", "MPO"):
                im.draft("RGB", (math.ceil(w * f), math.ceil(h * f)))     # decode big JPEGs at 1/2, 1/4, 1/8 size
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            if max(rgb.size) > ENROLL_SIDE:
                rgb.thumbnail((ENROLL_SIDE, ENROLL_SIDE), Image.BILINEAR)
            arr = np.array(rgb)
            rgb.close()
    except EnrollError:
        raise
    except Exception:                                 # noqa: BLE001 - Pillow raises many kinds; never echo content
        raise EnrollError("bad image", detail="use a JPEG, PNG, WebP or BMP photo") from None
    return arr, max(arr.shape[:2]) / max(w, h)


def tiles(H, W, overlap=0.15):
    """2 x 2 overlapping tiles (top, left, bottom, right) of an H x W picture."""
    th, tw = int(H * (0.5 + overlap / 2)), int(W * (0.5 + overlap / 2))
    return [(t, l, t + th, l + tw) for t in (0, H - th) for l in (0, W - tw)]


# ---- the two models ------------------------------------------------------------------
class FaceModels:
    def __init__(self, det_file, rec_file, providers):
        import numpy as np
        import onnxruntime as ort
        self.np = np
        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.log_severity_level = 3
        self.det = ort.InferenceSession(str(det_file), so, providers=providers)
        self.rec = ort.InferenceSession(str(rec_file), so, providers=providers)
        self.det_in = self.det.get_inputs()[0].name
        self.det_out = [o.name for o in self.det.get_outputs()]
        self.rec_in = self.rec.get_inputs()[0].name
        used = self.det.get_providers()[0]
        self.provider = "DirectML" if used == "DmlExecutionProvider" else "CPU"
        self.run_lock = threading.Lock()            # DirectML sessions must not run from two threads at once (enroll + live)

    def warm_up(self):
        """One run of each model on a blank picture: DirectML compiles its shaders on the first run (can take
        hundreds of ms) - do that at start-up, not on the first real face. -> ms it took."""
        np = self.np
        t0 = time.perf_counter()
        self.detect(np.zeros((360, 640, 3), np.uint8))
        self.embed(np.zeros((112, 112, 3), np.uint8))
        return round((time.perf_counter() - t0) * 1000, 1)

    def detect(self, img):
        """RGB picture -> N x 15 faces (x, y, w, h, landmarks, score) in that picture's pixels."""
        np = self.np
        from PIL import Image
        h, w = img.shape[:2]
        s = min(640 / max(h, w), 3.0)                # small head crops: upscale at most 3x
        nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
        small = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
        x = np.zeros((640, 640, 3), np.float32)     # OpenCV pads right / bottom with 0
        x[:nh, :nw] = small[:, :, ::-1]             # YuNet: BGR 0-255
        with self.run_lock:
            outs = dict(zip(self.det_out, self.det.run(None, {self.det_in: x.transpose(2, 0, 1)[None]})))
        del x, small
        f = decode_yunet(outs)
        f[:, :14] /= s
        return f

    def embed(self, face112):
        np = self.np
        x = face112[:, :, ::-1] if SFACE_BGR else face112
        with self.run_lock:
            v = self.rec.run(None, {self.rec_in: np.ascontiguousarray(x, np.float32).transpose(2, 0, 1)[None]})[0][0]
        return unit(v)


# ---------------------------------------------------------------------------------------
class Faces:
    """Clusters of unknown faces + named people (+ config/faces.json). Thread-safe (RLock)."""

    def __init__(self, store=FACES_FILE, persist=None, enabled=None):
        self.store = Path(store)
        self.persist = PERSIST if persist is None else bool(persist)
        self.enabled = env_on("HV_FACES", "1") if enabled is None else bool(enabled)
        self.lock = threading.RLock()
        self.models = None
        self.state = "off" if not self.enabled else "waiting for perception"
        self.clusters = {}        # cid -> {id, name, emb, count, first, last, cam, crop (JPEG bytes, RAM only), q}
        self.named = {}           # name -> {emb, count, updated, cid (its cluster this run, for the picture)}
        self.alias = {}           # merged-away cid -> cid it went into (tracks keep pointing at the old one)
        self.next_cid = 1
        self.dirty = False
        self.saved_at = 0.0
        self.tokens, self.tok_at = RATE, 0.0
        self.stats = {}
        self.warmup_ms = None
        self.load()

    # ---- models ----------------------------------------------------------------------
    def load_models(self, folder, providers=("CPUExecutionProvider",)):
        if not self.enabled:
            self.state = "off"
            return False
        folder = Path(folder)
        det = next((folder / f for f in DETECT_FILES if (folder / f).exists()), None)
        rec = next((folder / f for f in EMBED_FILES if (folder / f).exists()), None)
        if det is None or rec is None:
            self.state = "models missing"
            print(f"faces: models missing in {folder} (need {DETECT_FILES[0]} + {EMBED_FILES[0]}) - face recognition off", flush=True)
            return False
        try:
            self.models = FaceModels(det, rec, list(providers))
        except Exception as e:                       # broken file / provider: stay off, say why
            self.state = f"error: {type(e).__name__}: {e}"[:200]
            print("faces:", self.state, flush=True)
            return False
        try:
            self.warmup_ms = self.models.warm_up()
        except Exception as e:                       # noqa: BLE001 - the first real face will tell
            print(f"faces: warm-up failed ({type(e).__name__})", flush=True)
        self.state = "ok"
        print(f"faces: {det.name} + {rec.name} on {self.models.provider} (warm-up {self.warmup_ms} ms), "
              f"{len(self.named)} named people loaded", flush=True)
        return True

    def ready(self):
        return self.models is not None

    def take(self, now):
        """House-wide budget: RATE face checks per second (token bucket)."""
        with self.lock:
            self.tokens = min(RATE, self.tokens + max(0.0, now - self.tok_at) * RATE) if self.tok_at else RATE
            self.tok_at = now
            if self.tokens < 1:
                return False
            self.tokens -= 1
            return True

    def count(self, why):
        self.stats[why] = self.stats.get(why, 0) + 1

    # ---- one person box -> one face (or why not) -----------------------------------------
    def analyze(self, img, box):
        """img: RGB picture, box: person box (x1, y1, x2, y2) in it. -> (result | None, reason)."""
        np = self.models.np
        from PIL import Image
        H, W = img.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        l, r = int(max(0, x1 - 0.1 * bw)), int(min(W, x2 + 0.1 * bw))
        t, b = int(max(0, y1 - 0.05 * bh)), int(min(H, y1 + 0.45 * bh))     # head + shoulders
        if r - l < MIN_FACE or b - t < MIN_FACE:
            return None, "small"
        crop = img[t:b, l:r]
        found = self.models.detect(crop)
        if not len(found):
            return None, "no face"
        f = found[np.argmax(found[:, 14] * found[:, 2])]
        fw, score = float(f[2]), float(f[14])
        kps = f[4:14].reshape(5, 2)
        if fw < MIN_FACE:
            return None, "small"
        if score < SCORE_MIN:
            return None, "low score"
        if not frontal(kps):
            return None, "not frontal"
        face = align(crop, kps)
        sharp = laplacian_var(face @ np.array([0.299, 0.587, 0.114], np.float32))
        if sharp < BLUR_MIN:
            return None, "blurry"
        emb = self.models.embed(face)
        m = 0.25 * max(f[2], f[3])                   # the thumbnail: face box + a little margin, <= 160 px
        fl, ft = int(max(0, f[0] - m)), int(max(0, f[1] - m))
        fr, fb = int(min(crop.shape[1], f[0] + f[2] + m)), int(min(crop.shape[0], f[1] + f[3] + m))
        thumb = Image.fromarray(crop[ft:fb, fl:fr])
        thumb.thumbnail((160, 160))
        buf = io.BytesIO()
        thumb.save(buf, "JPEG", quality=85)
        return {"emb": emb, "q": fw * min(1.0, sharp / 100) * score, "crop": buf.getvalue(),
                "w": round(fw, 1), "score": round(score, 3), "sharp": round(sharp, 1)}, "ok"

    # ---- matching -----------------------------------------------------------------------
    def resolve(self, cid):
        seen = 0
        while cid in self.alias and seen < 50:
            cid, seen = self.alias[cid], seen + 1
        return cid if cid in self.clusters else None

    def name_of(self, cid):
        with self.lock:
            c = self.clusters.get(self.resolve(cid)) if cid else None
            return c["name"] if c else None

    def best_named(self, e):
        import numpy as np
        best, bc = None, -1.0
        for n, p in self.named.items():
            c = float(np.dot(e, p["emb"]))
            if c > bc:
                best, bc = n, c
        return (best, bc) if bc >= SAME else (None, bc)

    def best_cluster(self, e):
        import numpy as np
        best, bc = None, -1.0
        for c in self.clusters.values():
            if c["name"]:
                continue
            s = float(np.dot(e, c["emb"]))
            if s > bc:
                best, bc = c["id"], s
        return (best, bc) if bc >= JOIN else (None, bc)

    def observe(self, e, res, cam, now, avg=None):
        """One good face -> cluster id it belongs to (a named person's cluster, an unknown one, or a new one).
        avg: the track's running mean embedding (more evidence for a named match)."""
        import numpy as np
        with self.lock:
            name, cos = self.best_named(e)
            if name is None and avg is not None:          # weak face: the track's mean decides, if this face roughly agrees
                name, cos = self.best_named(avg)
                if name and float(np.dot(e, self.named[name]["emb"])) < SAME / 2:
                    name = None
            if name:
                p = self.named[name]
                if float(np.dot(e, p["emb"])) >= SAME:   # only a face that really fits moves the centre
                    p["emb"] = unit(p["emb"] * min(p["count"], WEIGHT_CAP) + e)
                    p["count"] += 1
                    p["updated"] = now
                    self.dirty = True
                c = self.clusters.get(self.resolve(p.get("cid")))
                if c is None:
                    c = self.new_cluster(p["emb"], cam, now, name=name, count=0)
                    p["cid"] = c["id"]
                c["emb"] = p["emb"]
                self.touch(c, res, cam, now)
                self.maybe_save(now)
                return c["id"]
            cid, cos = self.best_cluster(e)
            if cid is None:
                c = self.new_cluster(e, cam, now)
                self.touch(c, res, cam, now)
                self.trim()
                return c["id"]
            c = self.clusters[cid]
            c["emb"] = unit(c["emb"] * min(c["count"], WEIGHT_CAP) + e)
            self.touch(c, res, cam, now)
            return cid

    def new_cluster(self, e, cam, now, name=None, count=0):
        cid = f"c{self.next_cid}"
        self.next_cid += 1
        c = {"id": cid, "name": name, "emb": unit(e), "count": count, "first": now, "last": now, "cam": cam, "crop": None, "q": -1.0}
        self.clusters[cid] = c
        return c

    def touch(self, c, res, cam, now):
        c["count"] += 1
        c["last"], c["cam"] = now, cam
        if res and res.get("crop") and res["q"] > c["q"]:
            c["crop"], c["q"] = res["crop"], res["q"]

    def trim(self):
        """At most MAX_CLUSTERS unknown clusters: drop the smallest (then the oldest)."""
        unknown = [c for c in self.clusters.values() if not c["name"]]
        for c in sorted(unknown, key=lambda c: (c["count"], c["last"]))[:max(0, len(unknown) - MAX_CLUSTERS)]:
            self.drop_cluster(c["id"])

    def drop_cluster(self, cid):
        self.clusters.pop(cid, None)
        for k in [k for k, v in self.alias.items() if v == cid or k == cid]:
            del self.alias[k]

    # ---- a track (perception.py people) gets a face ------------------------------------------
    def wants(self, t, now):
        """Should this person track be looked at now? Named + recently confirmed tracks are skipped."""
        if now - t.get("face_try", 0) < 1.0:
            return False
        if self.name_of(t.get("face_cluster")) and t.get("face_n", 0) >= 2:
            return now - t.get("face_at", 0) >= RECHECK_S
        return True

    def assign(self, t, res, cam, now):
        """A good face seen on track t: cluster it, keep the track's running mean, keep / switch its name."""
        e = res["emb"]
        s = t.get("_face_sum")
        avg = unit(s + e) if s is not None else None
        cid = self.observe(e, res, cam, now, avg=avg)
        with self.lock:
            prev = self.resolve(t.get("face_cluster")) if t.get("face_cluster") else None
            if prev is None or prev == cid:
                t["face_cluster"], t["face_doubt"] = cid, 0
                t["_face_sum"] = (s + e) if (s is not None and prev is not None) else e.copy()
                t["face_n"] = t.get("face_n", 0) + 1 if prev else 1
            else:                                       # a different face on this track: needs 2 in a row
                t["face_doubt"] = t.get("face_doubt", 0) + 1
                if t["face_doubt"] >= 2:
                    t.update(face_cluster=cid, face_doubt=0, _face_sum=e.copy(), face_n=1)
            t["face_at"] = now
            t["name"] = self.name_of(t["face_cluster"])
        return t["face_cluster"]

    # ---- naming / merging / forgetting (the FACES panel) ----------------------------------------
    def ref(self, x):
        """'c12' -> ('c', cid) (a named cluster counts as its name), else ('n', name)."""
        if not isinstance(x, str):
            raise ValueError("bad id")
        if CID.match(x):
            cid = self.resolve(x)
            if cid is None:
                raise KeyError("no such cluster")
            n = self.clusters[cid]["name"]
            return ("n", n) if n else ("c", cid)
        if x not in self.named:
            raise KeyError("no such person")
        return "n", x

    def merge_clusters(self, a, b):
        """Cluster a goes into cluster b (b keeps its name / id, the better picture wins)."""
        ca, cb = self.clusters[a], self.clusters[b]
        cb["emb"] = unit(ca["emb"] * ca["count"] + cb["emb"] * max(cb["count"], 1))
        cb["count"] += ca["count"]
        cb["first"], cb["last"] = min(ca["first"], cb["first"]), max(ca["last"], cb["last"])
        if ca["last"] >= cb["last"]:
            cb["cam"] = ca["cam"]
        if ca["q"] > cb["q"]:
            cb["crop"], cb["q"] = ca["crop"], ca["q"]
        del self.clusters[a]
        self.alias[a] = b
        if len(self.alias) > 500:
            for k in [k for k, v in self.alias.items() if self.resolve(v) is None]:
                del self.alias[k]

    def name_cluster(self, cid, name, save=True):
        with self.lock:
            name = clean_name(name)
            kind, val = self.ref(cid)
            if kind == "n":
                if val == name:
                    return {"ok": True, "name": name}
                return self.merge(val, name) if name in self.named else self.rename(val, name)
            c = self.clusters[val]
            now = time.time()
            p = self.named.get(name)
            if p is None:
                self.named[name] = {"emb": c["emb"].copy(), "count": c["count"], "updated": now, "cid": c["id"]}
                c["name"] = name
            else:
                p["emb"] = unit(p["emb"] * min(p["count"], WEIGHT_CAP) + c["emb"] * min(c["count"], WEIGHT_CAP))
                p["count"] += c["count"]
                p["updated"] = now
                old = self.resolve(p.get("cid"))
                if old:
                    self.merge_clusters(val, old)
                else:
                    c["name"], p["cid"] = name, c["id"]
                self.clusters[self.resolve(p["cid"])]["emb"] = p["emb"]
            if save:
                self.save()
            return {"ok": True, "name": name}

    def merge(self, src, dst):
        with self.lock:
            a, b = self.ref(src), self.ref(dst)
            if a == b:
                raise ValueError("that is the same one")
            if a[0] == "c" and b[0] == "c":
                self.merge_clusters(a[1], b[1])
                return {"ok": True}
            if a[0] == "c":
                return self.name_cluster(a[1], b[1])
            if b[0] == "c":
                return self.name_cluster(b[1], a[1])
            pa, pb = self.named.pop(a[1]), self.named[b[1]]        # person a becomes person b
            pb["emb"] = unit(pa["emb"] * min(pa["count"], WEIGHT_CAP) + pb["emb"] * min(pb["count"], WEIGHT_CAP))
            pb["count"] += pa["count"]
            pb["updated"] = time.time()
            ca, cb = self.resolve(pa.get("cid")), self.resolve(pb.get("cid"))
            if ca and cb:
                self.merge_clusters(ca, cb)
            elif ca:
                self.clusters[ca]["name"], pb["cid"] = b[1], ca
            if self.resolve(pb.get("cid")):
                self.clusters[self.resolve(pb["cid"])]["emb"] = pb["emb"]
            self.save()
            return {"ok": True, "name": b[1]}

    def rename(self, name, new_name):
        with self.lock:
            new_name = clean_name(new_name)
            if name not in self.named:
                raise KeyError("no such person")
            if new_name == name:
                return {"ok": True, "name": name}
            if new_name in self.named:
                return self.merge(name, new_name)
            p = self.named.pop(name)
            self.named[new_name] = p
            c = self.clusters.get(self.resolve(p.get("cid")))
            if c:
                c["name"] = new_name
            self.save()
            return {"ok": True, "name": new_name}

    def forget(self, cid=None, name=None):
        """Forget an unknown cluster (or a named one's picture), or a named person (also from faces.json)."""
        with self.lock:
            if name is not None:
                if name not in self.named:
                    raise KeyError("no such person")
                p = self.named.pop(name)
                c = self.resolve(p.get("cid"))
                if c:
                    self.drop_cluster(c)
                self.save(force=True)
                return {"ok": True}
            c = self.resolve(cid) if isinstance(cid, str) and CID.match(cid) else None
            if c is None:
                raise KeyError("no such cluster")
            n = self.clusters[c]["name"]
            if n and self.named.get(n, {}).get("cid") == c:
                self.named[n]["cid"] = None
            self.drop_cluster(c)
            return {"ok": True}

    # ---- v13.1: enroll a person from a photo -------------------------------------------------
    def photo_face(self, data):
        """Photo bytes -> the largest good face's embedding + facts about it. RAM only: the decoded picture
        and the aligned face are zeroed and dropped before this returns."""
        np = self.models.np
        img, scale = decode_photo(data)
        face = None
        try:
            H, W = img.shape[:2]
            found = self.models.detect(img)
            if not len(found[found[:, 14] >= ENROLL_SCORE]) and max(H, W) >= 1280:      # small face in a big photo
                parts = []
                for t, l, b, r in tiles(H, W):
                    f = self.models.detect(img[t:b, l:r])
                    f[:, 0:14:2] += l
                    f[:, 1:14:2] += t
                    parts.append(f)
                found = np.concatenate(parts)
                found = found[nms(found[:, :4], found[:, 14], NMS_THR)]
            found = found[found[:, 14] >= ENROLL_SCORE]
            usable = found[found[:, 2] / scale >= ENROLL_MIN_PX]
            if not len(usable):
                biggest = float(found[:, 2].max() / scale) if len(found) else 0
                raise EnrollError("no face found", detail=f"largest face {biggest:.0f} px wide, need {ENROLL_MIN_PX:.0f}"
                                  if len(found) else "no face in the photo")
            f = usable[np.argmax(usable[:, 2] * usable[:, 3])]
            kps = f[4:14].reshape(5, 2)
            face = align(img, kps)
            sharp = laplacian_var(face @ np.array([0.299, 0.587, 0.114], np.float32))
            emb = self.models.embed(face)
            px = float(f[2]) / scale
            warn = [w for w, bad in (("blurry", sharp < BLUR_MIN), ("not frontal", not frontal(kps)),
                                     ("small", px < ENROLL_GOOD_PX)) if bad]
            return {"emb": emb, "faces_found": int(len(found)), "face_px": int(round(px)),
                    "score": round(float(f[14]), 3), "warnings": warn}
        finally:
            for a in (img, face):                     # wipe what we can (a read-only view just gets dropped)
                if a is not None and a.flags.writeable:
                    a.fill(0)
            del img, face

    def enroll(self, name, data):
        """Name + photo bytes -> {"ok": True, name, merged, faces_found, face_px, score, warnings, named_count}.
        Same name already known: the photo's numbers are averaged in (merged). Unknown clusters that look
        like the person are merged into them at once (their tracks get the name). Raises EnrollError."""
        import numpy as np
        if not isinstance(name, str) or not name.strip():
            raise EnrollError("name required")
        try:
            name = clean_name(name)
        except ValueError as e:
            raise EnrollError("bad name", detail=str(e)) from None
        if not self.ready():
            raise EnrollError("models missing", 503, detail=self.state)
        r = self.photo_face(data)
        e = r.pop("emb")
        now = time.time()
        with self.lock:
            others = sorted(((float(np.dot(e, p["emb"])), n) for n, p in self.named.items() if n != name), reverse=True)
            if others and others[0][0] >= ENROLL_LIKE:
                r["warnings"].append(f"looks like {others[0][1]}")
            p = self.named.get(name)
            merged = p is not None
            if merged:
                p["emb"] = unit(p["emb"] * min(p["count"], WEIGHT_CAP) + e)
                p["count"] += 1
                p["updated"] = now
            else:
                p = self.named[name] = {"emb": e, "count": ENROLL_WEIGHT, "updated": now, "cid": None}
            c = self.clusters.get(self.resolve(p.get("cid")))
            if c is not None:
                c["emb"] = p["emb"]
            ref = p["emb"].copy()
            took = [c["id"] for c in list(self.clusters.values())
                    if not c["name"] and float(np.dot(ref, c["emb"])) >= JOIN]
            for cid in took:                              # live people already seen: they carry the name now
                if self.resolve(cid) == cid and not self.clusters[cid]["name"]:
                    self.name_cluster(cid, name, save=False)
            self.save()
            return {"ok": True, "name": name, "merged": merged, **r, "named_count": len(self.named),
                    "clusters_merged": len(took)}

    # ---- config/faces.json: named people only, numbers only -------------------------------------
    def load(self):
        if not self.persist or not self.store.exists():
            return
        try:
            doc = json.loads(self.store.read_text(encoding="utf-8"))
            for p in doc.get("people", []):
                emb = p.get("embedding")
                if not (isinstance(emb, list) and len(emb) == 128 and all(isinstance(v, (int, float)) for v in emb)):
                    continue
                try:
                    name = clean_name(p.get("name"))
                except ValueError:
                    continue
                self.named[name] = {"emb": unit(emb), "count": max(1, int(p.get("count") or 1)),
                                    "updated": float(p.get("updated") or 0), "cid": None}
        except (OSError, ValueError, TypeError, AttributeError) as e:
            print(f"faces: could not read {self.store.name} ({type(e).__name__}) - starting with nobody named", flush=True)

    def save(self, force=False):
        """Atomic write (tmp + replace). Only when persist is on."""
        if not self.persist:
            self.dirty = False
            return False
        with self.lock:
            doc = {"version": 1, "people": [{"name": n, "embedding": [round(float(v), 6) for v in p["emb"]],
                                             "count": int(p["count"]), "updated": round(float(p["updated"]), 1)}
                                            for n, p in sorted(self.named.items())]}
            try:
                self.store.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.store.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
                os.replace(tmp, self.store)
            except OSError as e:
                print(f"faces: could not save {self.store.name} ({type(e).__name__})", flush=True)
                return False
            self.dirty = False
            self.saved_at = time.time()
            return True

    def maybe_save(self, now):
        if self.dirty and now - self.saved_at >= 60:
            self.save()

    # ---- what the web page asks for ---------------------------------------------------------------
    def status(self):
        now = time.time()
        with self.lock:
            cl = sorted(self.clusters.values(), key=lambda c: -c["last"])
            return {"enabled": self.enabled and self.models is not None, "models": self.state, "persist": self.persist,
                    "provider": self.models.provider if self.models else None, "warmup_ms": self.warmup_ms,
                    "thresholds": {"same": SAME, "join": JOIN, "min_face_px": MIN_FACE, "blur": BLUR_MIN, "score": SCORE_MIN},
                    "clusters": [{"id": c["id"], "name": c["name"], "count": c["count"], "last_seen_s": round(now - c["last"], 1),
                                  "cam": c["cam"], "has_crop": c["crop"] is not None} for c in cl],
                    "named": [{"name": n, "count": p["count"], "cluster": self.resolve(p.get("cid"))}
                              for n, p in sorted(self.named.items())],
                    "checks": dict(self.stats)}

    def crop_jpeg(self, cid):
        with self.lock:
            c = self.clusters.get(self.resolve(cid)) if isinstance(cid, str) and CID.match(cid) else None
            return c["crop"] if c else None
