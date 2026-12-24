"""
server.py - the tiny web server for "FSD 15 for my house".

Start it:
    Windows (PowerShell) :  $env:PORT=8090; py -3.12 server.py
    Linux / macOS        :  PORT=8090 python3 server.py
then open http://localhost:8090   (PORT defaults to 8080)

    HV_HOST=127.0.0.1   the address it listens on (default 127.0.0.1 = this computer only)
    HV_NO_AI=1          NO-AI mode (v14.1, e.g. a Mac without numpy / onnxruntime / Pillow): perception,
                        faces, AI realism and the game-mode detector are never imported or started. The 3D
                        house, Walk mode, cameras and UniFi events still work; AI routes answer "no AI".
    HV_REALISM=0        AI REALISM / AI FURNITURE off (v16): the diffusion model never loads, its routes answer 503.
    HV_REMOTE_PORT=8091 REMOTE VIEW (v16): a second listener for the Cloudflare tunnel -> Vercel page. JSON only,
                        a short list of GET routes, every request needs the X-HV-Token header = HV_REMOTE_TOKEN
                        (from .env, at least 32 characters, or the listener doesn't start). No pictures of any
                        kind ever go out this way (see RemoteHandler). Unset / 0 = off.

Only uses the Python standard library - no pip installs needed.

What it serves:
    /                     -> web/index.html (the 3D page)
    /web/...              -> files in web/      (also served at / for convenience)
    /assets/...           -> files in assets/   (generated art)
    /api/health           -> {"ok": true, ...}
    /api/house            -> floorplan/house.json
    /api/cameras          -> config/cameras.json + live info (unifi_id, online) when we have it
    /api/unifi/status     -> are we connected? which camera names didn't match?
    /api/unifi/cameras    -> raw-ish camera list from your UniFi console
    /api/events/stream    -> LIVE detections, as Server-Sent Events (the page listens to this)
    /api/events/recent    -> the last 100 detections
    /api/assets           -> {"generated": [...]} which optional pictures exist in assets/generated/
    /api/reality          -> the "reality view": 3D people, pets, furniture from the camera pictures
                             (perception.py, in memory only; HV_PERCEPTION=0 turns it off)
    /api/reality/cloud/<cam id> -> that camera's coloured point cloud (binary, in memory only)
    POST /api/calibrate/preview|save|reset -> nudge a camera's pose (save writes config/cameras.json).
    POST /api/calibrate/auto {"id": cam or "all"} -> re-run auto-calibration (v9).
    GET  /api/reality/crop/<fid> -> camera crop of one furniture item (memory only, this PC only).
    GET  /api/realism                    -> AI REALISM status (model, GPU, ms)
    POST /api/realism/on|off             -> load SD-Turbo on the GPU / free it again
    POST /api/realism/furniture {on}     -> AI FURNITURE textures on/off; GET it for the list,
    GET  /api/realism/furniture/<id>     -> one furniture texture (JPEG, RAM only)
    POST /api/realism/frame              -> Walk-mode frame (JPEG) in, AI-repainted JPEG out (memory only)
    (all POSTs: this PC's own page only - other web sites get 403)
                             Only from this PC's own page (the server only listens on 127.0.0.1).
    GET  /api/faces                      -> FACES panel (N): clusters + named people (no pictures, no numbers)
    GET  /api/faces/crop/<cid>           -> best face crop of one cluster (JPEG, RAM only, this PC only)
    POST /api/faces/name {id, name} | merge {from, to} | rename {name, new_name} | forget {id | name}
                          (faces: this PC's own page only; config/faces.json keeps named people only)
    POST /api/faces/enroll  -> add a person from a photo: multipart/form-data fields "name" + "image"
                               (JPEG / PNG / WebP / BMP, <= 12 MB), or the raw photo with Content-Type
                               image/... and ?name=... . RAM only: the photo is never stored or sent back.
    /api/status           -> uptime, event mode, perception / realism state, "game_mode" (v14)
    /api/gamemode         -> GAME MODE state {mode, paused, reason, since, detector}
    POST /api/gamemode    -> {"mode": "AUTO" | "ON" | "OFF"} (this PC's own page only) -> the new state.
                             While a game runs the AI pauses (gamemode.py): no camera pictures, no models,
                             the realism worker is stopped; /api/reality keeps the last people/furniture
                             with "paused", "stale_s", "game_mode".
    /api/cameras/<unifi_id>/snapshot[?hq=1][&package=1]
                          -> one fresh still picture from that camera (the "feed" panel asks
                             about once a second). Passed straight through from UniFi, never saved.

Live events come from UniFi Protect (see protect_events.py), or from pretend events
if you start with MOCK_EVENTS=1.

It NEVER serves .env or any other dot-file, and never shows the API key.
Requests that came through Cloudflare or another proxy (Cf-Connecting-Ip, Cf-Ray, Cdn-Loop: cloudflare,
X-Forwarded-For) get 403 here: the tunnel must point at the remote listener, never at this one.
"""
import email.message
import hmac
import json
import mimetypes
import os
import queue
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import faces as F                   # stdlib at import time (numpy / onnxruntime only inside functions)
import gamemode
import protect_events
import unifi

NO_AI = os.environ.get("HV_NO_AI", "").strip().lower() not in ("", "0", "false", "no", "off")
NO_AI_REASON = "no AI on this computer"
# v16: HV_REALISM=0 -> AI REALISM / AI FURNITURE (the diffusion model) never load (small laptop GPU); the rest of the AI runs
def realism_off():
    return NO_AI or os.environ.get("HV_REALISM", "1").strip().lower() in ("0", "false", "no", "off")


REALISM_OFF = realism_off()         # read again in main() after .env is loaded
REALISM_OFF_REASON = NO_AI_REASON if NO_AI else "AI realism off on this computer (HV_REALISM=0)"
if not NO_AI:                       # these pull in numpy (geometry.py) - never touched in NO-AI mode
    import perception
    import realism

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
ASSETS = ROOT / "assets"
CAMERAS_FILE = ROOT / "config" / "cameras.json"
STARTED = time.time()
HEARTBEAT_S = 15          # SSE: send a tiny "still here" comment this often

# JavaScript modules MUST have a JS content-type or the browser refuses them
# (Windows sometimes has this wrong in the registry).
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/json", ".json")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def config_cameras():
    """The cameras from config/cameras.json (read fresh each time, so edits show up)."""
    try:
        return read_json(CAMERAS_FILE).get("cameras", [])
    except (OSError, ValueError):
        return []


LIVE = None   # the protect_events.Live manager, made in main()
REALITY = None  # the perception.Reality worker, made in main()
REALISM = None  # the realism.Realism AI repaint worker (loads on demand)
FACES = None    # the faces.Faces store (REALITY.faces), made in main()
GAME = None     # the gamemode.GameMode detector (v14), made in main()
FACE_CROP_ROUTE = re.compile(r"^/api/faces/crop/(c[0-9]{1,9})$")
FACE_POSTS = ("/api/faces/name", "/api/faces/merge", "/api/faces/rename", "/api/faces/forget", "/api/faces/enroll")
REALISM_ROUTES = ("/api/realism/on", "/api/realism/off", "/api/realism/frame", "/api/realism/furniture")
MULTIPART_SLACK = 64 * 1024        # form fields + part headers on top of the photo
FURN_TEX_ROUTE = re.compile(r"^/api/realism/furniture/(f[0-9]{1,9})$")
CROP_ROUTE = re.compile(r"^/api/reality/crop/(f[0-9]{1,9})$")
CLOUD_ROUTE = re.compile(r"^/api/reality/cloud/([a-z0-9_]{1,60})$")
POSE_LIMITS = {"x": (-60, 200), "y": (-60, 140), "z": (0.5, 20), "yaw_deg": (-720, 720), "pitch_deg": (-89, 30), "fov_deg": (20, 170),
               "roll_deg": (-45, 45), "depth_scale": (0.5, 2.0), "k1": (-0.6, 0.6)}
_BACKED_UP = []


def save_camera_pose(cam_id, pose, auto=None):
    """Write one camera's calibrated pose into config/cameras.json (keeps the file's layout). Numbers only.
    auto=None: Chopsticks's own C-panel save (wins over auto-calibration). auto={err_cm, confidence}: auto-calibration."""
    doc = read_json(CAMERAS_FILE)
    for c in doc["cameras"]:
        if c["id"] == cam_id:
            for k in ("x", "y", "z"):
                v = pose["position"]["xyz".index(k)]
                if not (POSE_LIMITS[k][0] <= v <= POSE_LIMITS[k][1]):
                    raise ValueError(f"{k} out of range")
            c["position"] = [round(v, 2) for v in pose["position"]]
            c["yaw_deg"] = round(pose["yaw_deg"] % 360, 1)
            c["pitch_deg"] = round(max(-89, min(30, pose["pitch_deg"])), 1)
            c["fov_deg"] = round(pose["fov_deg"], 1)
            c["roll_deg"] = round(max(-45, min(45, pose.get("roll_deg", c.get("roll_deg", 0.0)))), 1)
            if "k1" in pose:
                c["k1"] = round(max(-0.6, min(0.6, pose["k1"])), 3)
            if "depth_scale" in pose:
                c["depth_scale"] = round(max(0.5, min(2.0, pose["depth_scale"])), 3)
            c["position_guessed"] = False
            c["calibrated"] = time.strftime("%Y-%m-%d %H:%M")
            if auto:
                if pose.get("room"):
                    c["room"] = str(pose["room"])[:40]           # the room the solver found the camera in
                c["auto_calibrated"] = c["calibrated"]
                c["calib_err_cm"] = round(float(auto["err_cm"]), 1)
                c["calib_conf"] = round(float(auto["confidence"]), 2)
            else:
                for k in ("auto_calibrated", "calib_err_cm", "calib_conf"):
                    c.pop(k, None)
            break
    else:
        raise KeyError(cam_id)
    head = {k: v for k, v in doc.items() if k != "cameras"}
    lines = ["{"] + [f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}," for k, v in head.items()]
    lines.append('  "cameras": [')
    lines.append(",\n".join("    " + json.dumps(c, ensure_ascii=False) for c in doc["cameras"]))
    lines += ["  ]", "}", ""]
    tmp = CAMERAS_FILE.with_suffix(".json.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    json.loads(tmp.read_text(encoding="utf-8"))          # never replace the file with something broken
    if auto and not _BACKED_UP:                          # first auto-save this run: keep the old file
        bak = CAMERAS_FILE.with_name(f"cameras.backup-{time.strftime('%Y%m%d-%H%M%S')}.json")
        bak.write_bytes(CAMERAS_FILE.read_bytes())
        _BACKED_UP.append(str(bak))
    tmp.replace(CAMERAS_FILE)


def save_auto_pose(cam_id, pose, info):
    save_camera_pose(cam_id, pose, auto=info)


def parse_pose(body):
    cid = str(body.get("id", ""))
    if not re.fullmatch(r"[a-z0-9_]{1,60}", cid) or not any(c["id"] == cid for c in config_cameras()):
        raise ValueError("unknown camera id")
    pos = body.get("position")
    if not (isinstance(pos, list) and len(pos) == 3):
        raise ValueError("position must be [x, y, z]")
    vals = {"x": pos[0], "y": pos[1], "z": pos[2], "yaw_deg": body.get("yaw_deg"),
            "pitch_deg": body.get("pitch_deg"), "fov_deg": body.get("fov_deg")}
    for k, v in vals.items():
        if not isinstance(v, (int, float)) or not (POSE_LIMITS[k][0] <= v <= POSE_LIMITS[k][1]):
            raise ValueError(f"{k} out of range")
    out = {"position": [float(pos[0]), float(pos[1]), float(pos[2])], "yaw_deg": float(vals["yaw_deg"]),
           "pitch_deg": float(vals["pitch_deg"]), "fov_deg": float(vals["fov_deg"])}
    for k in ("roll_deg", "depth_scale", "k1"):
        v = body.get(k)
        if v is not None:
            if not isinstance(v, (int, float)) or not (POSE_LIMITS[k][0] <= v <= POSE_LIMITS[k][1]):
                raise ValueError(f"{k} out of range")
            out[k] = float(v)
    return cid, out
# ---- CORS: which OTHER web pages may read this server --------------------------
# Only the private Vercel preview of home-vision (and this PC itself). The browser
# sends "Origin: https://..." and we only say yes to these exact ones.
# Add more with HV_CORS_ORIGINS="https://a.vercel.app,https://b.vercel.app".
VERCEL_PREVIEW_ORIGINS = [
    # The "home-vision" Vercel project (all behind Vercel Authentication):
    "https://home-vision-5e6z1wq6t-mzx-6838s-projects.vercel.app",   # the private preview
    "https://home-vision-81mgnh6ta-mzx-6838s-projects.vercel.app",   # first deployment
    "https://home-vision-mzx-6838s-projects.vercel.app",             # its project alias
]


def allowed_origins(port):
    extra = [o.strip().rstrip("/") for o in os.environ.get("HV_CORS_ORIGINS", "").split(",") if o.strip()]
    local = [f"http://localhost:{port}", f"http://127.0.0.1:{port}"]
    return set(VERCEL_PREVIEW_ORIGINS + extra + local)


CORS_ORIGINS = set()   # set in main()

SNAPSHOT_ROUTE = re.compile(r"^/api/cameras/([^/]+)/snapshot$")   # the id is checked later by LIVE.snapshot


def parse_multipart(body, ctype, max_parts=8):
    """multipart/form-data body (bytearray) -> {field: (filename or None, memoryview of the content)}.
    Small and strict on purpose (the stdlib cgi module is gone in Python 3.13): CRLF line ends, a quoted
    or plain boundary, part headers <= 8 KB, at most max_parts parts. The views point into body (no copies),
    so zeroing body afterwards wipes the photo too. Broken input -> ValueError."""
    m = email.message.Message()
    m["Content-Type"] = ctype
    boundary = m.get_param("boundary")
    if not isinstance(boundary, str) or not 1 <= len(boundary) <= 70:
        raise ValueError("no multipart boundary")
    delim = b"--" + boundary.encode("latin-1")
    pos = body.find(delim)
    if pos < 0 or (pos > 0 and body[pos - 2:pos] != b"\r\n"):
        raise ValueError("multipart boundary not found")
    view, fields = memoryview(body), {}
    pos += len(delim)
    while body[pos:pos + 2] != b"--":                      # "--boundary--" ends the form
        if body[pos:pos + 2] != b"\r\n":
            raise ValueError("broken multipart boundary line")
        start = pos + 2
        end = body.find(b"\r\n" + delim, start)
        sep = body.find(b"\r\n\r\n", start, end)
        if end < 0 or sep < 0 or sep - start > 8192:
            raise ValueError("broken multipart part")
        if len(fields) >= max_parts:
            raise ValueError("too many form fields")
        disp = None
        for line in bytes(body[start:sep]).decode("utf-8", "replace").split("\r\n"):
            key, _, val = line.partition(":")
            if key.strip().lower() == "content-disposition":
                disp = val.strip()
        h = email.message.Message()
        h["Content-Disposition"] = disp or ""
        name = h.get_param("name", header="content-disposition")
        if disp and isinstance(name, str) and name not in fields:
            fname = h.get_param("filename", header="content-disposition")
            fields[name] = (fname if isinstance(fname, str) else None, view[sep + 4:end])
        pos = end + 2 + len(delim)
    return fields


def safe_file(base, rel):
    """Turn a URL path into a file inside `base`, or None if it tries to escape
    (../../) or touches a dot-file like .env."""
    parts = [p for p in rel.split("/") if p]
    if any(p.startswith(".") for p in parts):
        return None
    target = (base / Path(*parts)) if parts else base
    try:
        target = target.resolve()
        target.relative_to(base.resolve())
    except (ValueError, OSError):
        return None
    if target.is_dir():
        target = target / "index.html"
    return target if target.is_file() else None


def generated_assets():
    """Names of the pictures in assets/generated/ (just names, no folders, no
    dot-files). The page asks for this first so it never requests a missing
    file - no red 404s in the browser console."""
    folder = ASSETS / "generated"
    try:
        return sorted(f.name for f in folder.iterdir()
                      if f.is_file() and not f.name.startswith("."))
    except OSError:
        return []     # folder doesn't exist yet - that's fine


def via_proxy(headers):
    """True if a request came through Cloudflare (or any proxy). The local listener refuses those (v16)."""
    return bool(headers.get("Cf-Connecting-Ip") or headers.get("Cf-Ray") or headers.get("X-Forwarded-For")
                or "cloudflare" in (headers.get("Cdn-Loop") or "").lower())


class Handler(SimpleHTTPRequestHandler):
    server_version = "HomeVision/2"

    def parse_request(self):
        """v16: a request that came through the tunnel / a proxy never reaches the local routes."""
        if not super().parse_request():
            return False
        if via_proxy(self.headers):
            self.close_connection = True
            self.send_json({"error": "not available remotely"}, 403)
            return False
        return True

    # ---- CORS ---------------------------------------------------------
    def cors_origin(self):
        """The caller's Origin if it's on our allow-list, else None."""
        origin = (self.headers.get("Origin") or "").rstrip("/")
        return origin if origin in CORS_ORIGINS else None

    def end_headers(self):
        # Every answer to an allowed page gets the "you may read this" headers.
        origin = self.cors_origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        # v13.1 fix: page files (html / js / css) are re-checked on every load, so a new version is never
        # mixed with a cached old module (If-Modified-Since keeps that cheap). API answers set their own.
        path = urlparse(self.path).path
        if (self.command in ("GET", "HEAD") and not path.startswith("/api/") and (path.endswith((".js", ".html", ".css")) or path == "/")
                and not any(b"Cache-Control" in h for h in getattr(self, "_headers_buffer", []))):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_OPTIONS(self):
        """The browser's "may I?" question (preflight) before a cross-site request.
        We only ever allow GET - this server is read-only."""
        origin = self.cors_origin()
        if not origin:
            self.send_response(403)
            self.send_header("Content-Length", "0")
            return self.end_headers()
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        asked = self.headers.get("Access-Control-Request-Headers")
        if asked:
            self.send_header("Access-Control-Allow-Headers", "Cache-Control, Content-Type")
        if self.headers.get("Access-Control-Request-Private-Network") == "true":
            self.send_header("Access-Control-Allow-Private-Network", "true")   # Chrome: public page -> your PC
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.end_headers()

    # ---- tiny helpers -------------------------------------------------
    def send_json(self, data, status=200):
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path):
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def sse(self, event, data):
        """One Server-Sent Event: 'event: name' + 'data: {json}' + blank line."""
        msg = f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"
        self.wfile.write(msg.encode("utf-8"))
        self.wfile.flush()

    def stream_events(self):
        """Keep the connection open and push detections as they happen."""
        q, snap = LIVE.store.subscribe()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.wfile.write(b"retry: 3000\n\n")            # browser: reconnect after 3 s if we drop
            self.sse("snapshot", {"tracks": snap, "status": LIVE.status_brief()})
            while True:
                try:
                    event, data = q.get(timeout=HEARTBEAT_S)
                except queue.Empty:
                    self.wfile.write(b": heartbeat\n\n")     # a comment line - keeps the connection alive
                    self.wfile.flush()
                    continue
                self.sse(event, data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass     # the browser tab closed - totally normal
        finally:
            LIVE.store.unsubscribe(q)
            self.close_connection = True

    def send_snapshot(self, protect_id, query):
        """One camera picture, passed straight from UniFi to the browser (never saved)."""
        q = parse_qs(query)
        hq = q.get("hq", ["0"])[0] == "1"
        package = q.get("package", ["0"])[0] == "1"
        try:
            data, ctype = LIVE.snapshot(protect_id, hq=hq, package=package)
        except protect_events.SnapshotError as e:
            return self.send_json({"error": str(e)}, e.status)
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    # ---- POSTs: calibration + AI realism (local page only) -------------
    def local_only(self):
        """Only this PC, only our own page (blocks other web sites from posting here)."""
        origin = (self.headers.get("Origin") or "").rstrip("/")
        local_origins = {f"http://localhost:{self.server.server_port}", f"http://127.0.0.1:{self.server.server_port}"}
        return self.client_address[0] == "127.0.0.1" and (not origin or origin in local_origins)

    def face_local(self):
        """Faces: local_only, and not a picture another web site embeds (browsers say Sec-Fetch-Site: cross-site)."""
        return self.local_only() and (self.headers.get("Sec-Fetch-Site") or "same-origin") in ("same-origin", "none")

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/api/calibrate/preview", "/api/calibrate/save", "/api/calibrate/reset", "/api/calibrate/auto",
                        "/api/realism/on", "/api/realism/off", "/api/realism/frame", "/api/realism/furniture",
                        "/api/gamemode", *FACE_POSTS):
            return self.send_json({"error": "unknown endpoint"}, 404)
        if not self.local_only() or (path in FACE_POSTS and not self.face_local()):
            return self.send_json({"error": "this only works from this PC's own page"}, 403)
        if NO_AI and (path in REALISM_ROUTES or path in FACE_POSTS or path == "/api/calibrate/auto"):
            n = self.headers.get("Content-Length") or "0"
            self.discard_body(int(n) if n.isdigit() else 2 ** 31)       # unreadable length: just hang up after
            return self.send_json({"error": NO_AI_REASON, "no_ai": True}, 503)
        if REALISM_OFF and path in REALISM_ROUTES:
            n = self.headers.get("Content-Length") or "0"
            self.discard_body(int(n) if n.isdigit() else 2 ** 31)
            return self.send_json({"error": REALISM_OFF_REASON, "no_ai": True, "state": "off"}, 503)
        if path == "/api/realism/frame":
            return self.realism_frame()
        if path == "/api/faces/enroll":
            return self.face_enroll(urlparse(self.path).query)
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self.send_json({"error": "send JSON"}, 415)
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 4096:
            return self.send_json({"error": "bad size"}, 400)
        try:
            body = json.loads(self.rfile.read(n))
            if path in FACE_POSTS:
                return self.face_post(path, body)
            if path == "/api/gamemode":
                if not isinstance(body, dict) or not isinstance(body.get("mode"), str):
                    raise ValueError("send {\"mode\": \"AUTO\" | \"ON\" | \"OFF\"}")
                return self.send_json(GAME.set_mode(body["mode"]))
            if path == "/api/realism/on":
                return self.send_json(REALISM.turn_on())
            if path == "/api/realism/off":
                return self.send_json(REALISM.turn_off())
            if path == "/api/realism/furniture":
                return self.send_json(REALISM.set_furniture(body.get("on") is True))
            if path == "/api/calibrate/auto":
                want = str(body.get("id", ""))
                ids = [c["id"] for c in config_cameras() if c.get("indoor")] if want == "all" else [want]
                if not all(any(c["id"] == i for c in config_cameras()) for i in ids):
                    raise ValueError("unknown camera id")
                REALITY.request_autocal(ids)
                return self.send_json({"ok": True, "queued": ids})
            if path == "/api/calibrate/reset":
                if REALITY:
                    REALITY.clear_override(str(body.get("id", "")))
                return self.send_json({"ok": True})
            cid, pose = parse_pose(body)
        except (ValueError, TypeError) as e:
            return self.send_json({"error": str(e)}, 400)
        if path == "/api/calibrate/preview":
            redrawn = REALITY.preview_pose(cid, pose) if REALITY else False
            return self.send_json({"ok": True, "redrawn": redrawn})
        save_camera_pose(cid, pose)
        if REALITY:
            REALITY.forget_camera(cid)
            REALITY.preview_pose(cid, pose)
        return self.send_json({"ok": True, "saved": cid})

    def face_post(self, path, body):
        """FACES panel actions. ValueError -> 400, KeyError (unknown id / name) -> 404."""
        if FACES is None:
            return self.send_json({"error": "faces off"}, 503)
        if not isinstance(body, dict):
            raise ValueError("send a JSON object")
        text = lambda k: body.get(k) if isinstance(body.get(k), str) else ""      # noqa: E731
        try:
            if path == "/api/faces/name":
                return self.send_json(FACES.name_cluster(text("id"), body.get("name")))
            if path == "/api/faces/merge":
                return self.send_json(FACES.merge(text("from"), text("to")))
            if path == "/api/faces/rename":
                return self.send_json(FACES.rename(text("name"), body.get("new_name")))
            if "name" in body:
                return self.send_json(FACES.forget(name=text("name")))
            return self.send_json(FACES.forget(cid=text("id")))
        except KeyError as e:
            return self.send_json({"error": str(e.args[0]) if e.args else "not found"}, 404)

    def enroll_fail(self, error, status=400, detail=None):
        return self.send_json({"ok": False, "error": error, **({"detail": detail} if detail else {})}, status)

    def face_enroll(self, query):
        """A photo of a person + their name -> a named identity (faces.Faces.enroll). The upload is read into
        one buffer, turned into 128 numbers and then zeroed: nothing is written, logged or sent back."""
        ctype = self.headers.get("Content-Type") or ""
        kind = ctype.split(";")[0].strip().lower()
        multipart = kind == "multipart/form-data"
        if not (multipart or kind.startswith("image/")):
            return self.enroll_fail("send multipart/form-data (name + image) or an image/... body with ?name=", 415)
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n <= 0:
            return self.enroll_fail("no image")
        if n > F.ENROLL_MAX_BYTES + (MULTIPART_SLACK if multipart else 0):
            self.discard_body(n)
            return self.enroll_fail("too big", 413, f"max {F.ENROLL_MAX_BYTES // 2 ** 20} MB")
        if FACES is None:
            self.discard_body(n)
            return self.enroll_fail("models missing", 503, "faces off")
        self.connection.settimeout(60)                   # a stalled upload doesn't hold this thread forever
        body = self.read_body(n)
        fields = {}
        try:
            if multipart:
                fields = parse_multipart(body, ctype)
                name = bytes(fields["name"][1]).decode("utf-8", "replace") if "name" in fields else ""
                image = fields["image"][1] if "image" in fields else None
                if image is not None and not len(image):
                    image = None
            else:
                name, image = parse_qs(query).get("name", [""])[0], body
            if not name.strip():
                return self.enroll_fail("name required")
            if image is None:
                return self.enroll_fail("no image")
            return self.send_json(FACES.enroll(name, image))
        except F.EnrollError as e:
            return self.enroll_fail(e.args[0], e.status, e.detail)
        except ValueError as e:                          # broken form
            return self.enroll_fail("bad form", 400, str(e)[:100])
        finally:
            image = None
            for _, v in fields.values():
                v.release()
            body[:] = bytes(len(body))                  # wipe the upload before letting it go
            del body, fields

    def read_body(self, n):
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            k = self.rfile.readinto(view[got:])
            if not k:
                buf[:] = bytes(n)
                raise ConnectionError("upload cut short")
            got += k
        view.release()
        return buf

    def discard_body(self, n, limit=64 * 2 ** 20):
        """Read (and drop) a refused upload so the client sees our answer; huge ones: just hang up."""
        if n > limit:
            self.close_connection = True
            return
        while n > 0:
            k = len(self.rfile.read(min(n, 2 ** 20)))
            if not k:
                break
            n -= k

    def realism_frame(self):
        """Rendered Walk-mode frame (JPEG) in -> AI-repainted JPEG out. Memory only, never saved."""
        if (self.headers.get("Content-Type") or "") not in ("image/jpeg", "image/webp", "image/png"):
            return self.send_json({"error": "send a JPEG"}, 415)
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 3_000_000:
            return self.send_json({"error": "bad size"}, 400)
        data = self.rfile.read(n)
        try:
            out, ms = REALISM.repaint(data, self.headers.get("X-Realism-Level"))
        except RuntimeError as e:
            return self.send_json({**REALISM.status(), "error": str(e)}, 503)
        except Exception as e:  # noqa: BLE001 - a bad picture shouldn't kill the server
            return self.send_json({"error": f"{type(e).__name__}: {e}"[:200]}, 400)
        del data
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(out)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Realism-Ms", str(ms))
        self.end_headers()
        self.wfile.write(out)

    def face_get(self, path):
        """Names and face pictures: this PC's own page only, never cached."""
        if not self.face_local():
            return self.send_json({"error": "this only works from this PC's own page"}, 403)
        if path == "/api/faces":
            return self.send_json(FACES.status() if FACES else {"enabled": False, "models": "no AI" if NO_AI else "off",
                                                                 "clusters": [], "named": []})
        crop = FACE_CROP_ROUTE.match(path)
        data = FACES.crop_jpeg(crop.group(1)) if (crop and FACES) else None
        if not data:
            return self.send_json({"error": "no crop"}, 404)
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_cloud(self, cam_id):
        data = REALITY.cloud_bytes(cam_id) if REALITY else None
        if not data:
            return self.send_json({"error": "no cloud yet"}, 404)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    # ---- routes -------------------------------------------------------
    def do_GET(self):
        url = urlparse(self.path)
        path = unquote(url.path)

        snap = SNAPSHOT_ROUTE.match(path)
        if snap:
            return self.send_snapshot(snap.group(1), url.query)

        if path == "/api/health":
            return self.send_json(health())
        if path == "/api/gamemode":
            return self.send_json(GAME.state())
        if path == "/api/status":
            return self.send_json(status())
        if path == "/api/cameras":
            return self.send_json(cameras_doc())
        if path == "/api/house":
            return self.send_json(house_doc())
        if REALISM_OFF and (path == "/api/realism" or path.startswith("/api/realism/")):
            return self.send_json({"error": REALISM_OFF_REASON, "no_ai": True, "state": "off"}, 503)
        if path == "/api/realism":
            return self.send_json(REALISM.status())
        if path == "/api/realism/furniture":
            return self.send_json(REALISM.furniture_list())
        ftex = FURN_TEX_ROUTE.match(path)
        if ftex:
            data = REALISM.furniture_jpg(ftex.group(1))
            if not data:
                return self.send_json({"error": "no texture"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return self.wfile.write(data)
        crop = CROP_ROUTE.match(path)
        if crop:
            if not self.local_only():
                return self.send_json({"error": "this only works from this PC's own page"}, 403)
            data = REALITY.crop_jpeg(crop.group(1)) if REALITY else None
            if not data:
                return self.send_json({"error": "no crop"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return self.wfile.write(data)
        if path == "/api/reality":
            return self.send_json(reality_doc())
        if path == "/api/faces" or path.startswith("/api/faces/"):
            return self.face_get(path)
        cloud = CLOUD_ROUTE.match(path)
        if cloud:
            return self.send_cloud(cloud.group(1))
        if path == "/api/unifi/status":
            return self.send_json(LIVE.status())
        if path == "/api/unifi/cameras":
            return self.send_json(unifi.cameras_summary())
        if path == "/api/events/stream":
            return self.stream_events()
        if path == "/api/events/recent":
            return self.send_json(recent_doc())
        if path == "/api/assets":
            return self.send_json({"generated": generated_assets()})
        if path.startswith("/api/"):
            return self.send_json({"error": "unknown endpoint"}, 404)

        if path.startswith("/assets/"):
            f = safe_file(ASSETS, path[len("/assets/"):])
        elif path.startswith("/web/"):
            f = safe_file(WEB, path[len("/web/"):])
        else:
            f = safe_file(WEB, path)
        if f is None:
            return self.send_error(404, "Not found")
        self.send_file(f)

    def do_HEAD(self):
        self.send_error(405)

    def log_message(self, fmt, *args):
        # Quieter logs: skip the noisy 200s for static files.
        if len(args) > 1 and str(args[1]) == "200" and "/api/" not in str(args[0]):
            return
        if args and "/api/faces/" in str(args[0]):          # ?name=... stays out of the console
            args = (re.sub(r"\?\S*", "", str(args[0])),) + args[1:]
        super().log_message(fmt, *args)


def health():
    return {"ok": True, "uptime_s": round(time.time() - STARTED, 1), "mode": LIVE.mode}


def cameras_doc():
    doc = read_json(CAMERAS_FILE)
    doc["cameras"] = LIVE.cameras_merged()
    return doc


def house_doc():
    return read_json(ROOT / "floorplan" / "house.json")


def reality_doc():
    return REALITY.summary() if REALITY else no_reality()


def recent_doc():
    return {"tracks": LIVE.store.recent_list()}


def no_reality():
    """/api/reality without perception (NO-AI mode or never started): the shape the page reads, all empty."""
    return {"enabled": False, "error": "AI off: " + NO_AI_REASON if NO_AI else "reality: off",
            "reason": NO_AI_REASON if NO_AI else "perception off", "no_ai": NO_AI,
            "provider": None, "adapter": None, "ms": {}, "frames": 0, "cameras": [], "people": [], "furniture": [],
            "furniture_by_room": {}, "furniture_dropped_by_rule": {},
            "furniture_by_status": {"locked": 0, "approximate": 0, "rough": 0}, "depth_model": None,
            "calibration": {}, "cross_why": {}, "paused": False, "game_mode": GAME.state() if GAME else None, "stale_s": None}


class NoAIGame:
    """NO-AI mode stand-in for gamemode.GameMode: nothing to pause, so no detector thread; never paused."""
    detector = "no-ai"

    def __init__(self):
        self.mode = "OFF"

    def state(self):
        return {"mode": self.mode, "paused": False, "reason": None, "since": round(STARTED, 1), "detector": self.detector}

    def set_mode(self, mode):
        mode = str(mode).upper()
        if mode not in gamemode.MODES:
            raise ValueError("mode must be AUTO, ON or OFF")
        self.mode = mode                 # remembered for this run only; it changes nothing without AI
        return self.state()

    def is_paused(self):
        return False


def status():
    """/api/status: a small overview (no secrets, no camera data)."""
    return {"ok": True, "uptime_s": round(time.time() - STARTED, 1), "mode": LIVE.mode, "no_ai": NO_AI,
            "perception": {"enabled": bool(REALITY and REALITY.enabled), "running": bool(REALITY and REALITY.models),
                           "frames": REALITY.frames if REALITY else 0, "paused_polls": REALITY.paused_polls if REALITY else 0},
            "realism": REALISM.state if REALISM else None,
            "game_mode": GAME.state(),
            # v16: the last perception loop in ms (yolo, depth, geometry, pose, face, total) - readable remotely too
            "pipeline_ms": dict(REALITY.ms) if REALITY else {},
            "unifi": LIVE.status_brief(),
            "remote": {"enabled": REMOTE["port"] is not None, "port": REMOTE["port"]}}


# ---- v16: REMOTE VIEW listener (Cloudflare quick tunnel -> Vercel proxy -> password page) ------------
# cloudflared connects from 127.0.0.1, so "remote" can't be told by address: it gets its own port and its
# own handler. Only these GET routes, JSON only, token checked on every request. Each answer is cut down to
# an allowlist of fields (remote_shape), then scrub() drops anything that looks like a picture, a URL or a
# secret. There is no code path here that can send a picture: send() only writes json.dumps(...).
REMOTE = {"port": None}
REMOTE_MIN_TOKEN = 32
REMOTE_PATHS = ("/api/health", "/api/status", "/api/gamemode", "/api/house", "/api/cameras", "/api/reality",
                "/api/events/recent", "/api/unifi/status", "/api/faces")
# key names that never go out (whole words of the key: "unifi_id" is fine, "snapshot_url" is not)
BAD_KEY_WORDS = {"image", "images", "img", "url", "urls", "uri", "crop", "crops", "thumb", "thumbs", "thumbnail",
                 "jpeg", "jpg", "png", "webp", "b64", "base64", "snapshot", "snapshots", "rtsp", "rtsps", "token",
                 "key", "apikey", "secret", "password", "host", "hostname", "ip", "addr", "address", "cloud", "tex",
                 "texture", "pixels", "rgb", "color", "colour", "photo", "picture", "embedding", "embeddings", "frame"}
BAD_KEY_PARTS = ("data_url", "dataurl", "base64", "jpeg", "thumbnail", "snapshot", "rtsp", "token", "password",
                 "secret", "apikey", "api_key")
MAX_STR = 2000


def bad_key(k):
    low = str(k).lower()
    words = re.findall(r"[a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(k)).lower())
    return any(w in BAD_KEY_WORDS for w in words) or any(p in low for p in BAD_KEY_PARTS)


def scrub(v):
    """Remote answers: drop picture-ish / secret-ish keys, long strings, data: / rtsp / URL strings, bytes,
    NaN, and anything that isn't plain JSON. Dicts and lists are cleaned all the way down."""
    if isinstance(v, dict):
        return {str(k): scrub(x) for k, x in v.items() if not bad_key(k) and keep_value(x)}
    if isinstance(v, (list, tuple)):
        return [scrub(x) for x in v if keep_value(x)]
    if isinstance(v, str):
        return re.sub(r"\b\d{1,3}(\.\d{1,3}){3}\b", "x.x.x.x", v)       # no LAN addresses in error texts
    if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
        return None
    return v


def keep_value(x):
    if isinstance(x, str):
        low = x.lower()
        return len(x) <= MAX_STR and not low.lstrip().startswith("data:") and "rtsp" not in low and "://" not in low
    return x is None or isinstance(x, (bool, int, float, dict, list, tuple))


def pick(d, keys):
    return {k: d[k] for k in keys if isinstance(d, dict) and k in d}


PERSON_KEYS = ("id", "cls", "x", "y", "conf", "cam", "age_s", "heading_deg", "state", "speed", "vx", "vy", "t", "kp_ok", "name")
FURN_KEYS = ("id", "cls", "x", "y", "w", "d", "h", "z0", "yaw", "hits", "conf", "locked", "size_m", "spread_ft",
             "snapped_cm", "age_s", "room", "approximate", "rough")          # no "color" / "tex": they come from camera pixels
REALITY_CAM_KEYS = ("id", "name", "ok", "status", "detections", "points", "age_s", "height_ft", "err_cm", "metric", "scale_ok")
CAM_KEYS = ("id", "name", "indoor", "room", "position", "yaw_deg", "pitch_deg", "roll_deg", "fov_deg", "range_ft",
            "position_guessed", "unifi_id", "state", "online", "matched", "calibrated", "auto_calibrated",
            "calib_err_cm", "calib_conf")
TRACK_KEYS = ("id", "event_id", "camera_id", "camera_name", "config_cam_id", "kind", "text", "event_type", "start",
              "end", "active", "expired", "source")


def remote_reality():
    r = reality_doc()
    out = pick(r, ("enabled", "error", "reason", "no_ai", "provider", "adapter", "ms", "frames", "face_check", "pose",
                   "furniture_by_room", "furniture_dropped_by_rule", "furniture_by_status", "depth_model",
                   "paused", "game_mode", "stale_s"))
    out["people"] = [pick(t, PERSON_KEYS) for t in r.get("people", [])]
    out["furniture"] = [pick(f, FURN_KEYS) for f in r.get("furniture", [])]
    out["cameras"] = [pick(c, REALITY_CAM_KEYS) for c in r.get("cameras", [])]
    return out


def remote_unifi():
    s = LIVE.status()
    return {"mode": s.get("mode"), "configured": s.get("configured"), "active_tracks": s.get("active_tracks"),
            "events": pick(s.get("events") or {}, ("connected", "last_error", "transport", "last_event_time", "disconnected_for_s")),
            "cameras": pick(s.get("cameras") or {}, ("fetched_at", "protect_count", "config_count", "matched",
                                                       "unmatched_config_names", "unmatched_protect_names", "last_error"))}


def remote_faces():
    """Names only: no clusters, crops, counts, thresholds or face numbers."""
    st = FACES.status() if FACES else {"enabled": False, "named": []}
    return {"enabled": bool(st.get("enabled")), "named": [{"name": n["name"]} for n in st.get("named", []) if n.get("name")]}


def remote_shape(path):
    """The JSON for one allowlisted remote route (before scrub)."""
    if path == "/api/health":
        return health()
    if path == "/api/status":
        return status()
    if path == "/api/gamemode":
        return pick(GAME.state(), ("mode", "paused", "reason", "since", "detector"))
    if path == "/api/house":
        return house_doc()
    if path == "/api/cameras":
        return {"cameras": [pick(c, CAM_KEYS) for c in cameras_doc().get("cameras", [])]}
    if path == "/api/reality":
        return remote_reality()
    if path == "/api/events/recent":
        return {"tracks": [pick(t, TRACK_KEYS) for t in recent_doc()["tracks"]]}
    if path == "/api/unifi/status":
        return remote_unifi()
    if path == "/api/faces":
        return remote_faces()
    raise KeyError(path)


class RemoteHandler(BaseHTTPRequestHandler):
    """The tunnel's listener. Token first, then GET only, then the exact path allowlist. JSON out, always."""
    server_version = "HomeVision-remote"
    sys_version = ""
    timeout = 20                          # a stalled client doesn't keep a thread forever

    def send(self, status, data):
        """The ONLY way this handler writes a body: JSON text, nothing else."""
        body = json.dumps(data, separators=(",", ":"), allow_nan=False).encode("utf-8")
        assert isinstance(data, (dict, list)) and body[:1] in (b"{", b"[")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Robots-Tag", "noindex")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def send_error(self, code, message=None, explain=None):
        """http.server's own errors (bad request line, unknown method) as JSON too, never its HTML page."""
        self.close_connection = True
        self.send(405 if code == 501 else code, {"error": "method not allowed" if code in (405, 501) else "bad request"})

    def authorized(self):
        given = (self.headers.get("X-HV-Token") or "").encode("utf-8", "surrogateescape")
        return hmac.compare_digest(given, self.server.hv_token)

    def refuse(self):
        """Not GET: token first (no hints without it), then 405."""
        self.close_connection = True                 # the body (if any) is never read
        if not self.authorized():
            return self.send(401, {"error": "unauthorized"})
        return self.send(405, {"error": "method not allowed"})

    do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_HEAD = refuse

    def do_GET(self):
        if not self.authorized():
            self.close_connection = True
            return self.send(401, {"error": "unauthorized"})
        path = urlparse(self.path).path
        if path not in REMOTE_PATHS:
            return self.send(403, {"error": "not available remotely"})
        try:
            data = scrub(remote_shape(path))
        except Exception as e:                       # noqa: BLE001 - say what broke, not the details
            print(f"remote {path}: {type(e).__name__}")
            return self.send(500, {"error": "server error"})
        return self.send(200, data)

    def log_message(self, fmt, *args):
        # no query strings, no headers (the token is a header and is never printed)
        if args:
            args = (re.sub(r"\?\S*", "", str(args[0])),) + args[1:]
        super().log_message("remote " + fmt, *args)


def start_remote(host):
    """HV_REMOTE_PORT set: start the remote listener in a thread -> the server, or None (off / refused)."""
    raw = os.environ.get("HV_REMOTE_PORT", "").strip()
    port = int(raw) if raw.isdigit() else 0
    if not port:
        return None
    token = os.environ.get("HV_REMOTE_TOKEN", "").strip()
    if len(token) < REMOTE_MIN_TOKEN:
        print(f"remote view listener NOT started: HV_REMOTE_TOKEN missing or shorter than {REMOTE_MIN_TOKEN} characters")
        return None
    try:
        httpd = ThreadingHTTPServer((host, port), RemoteHandler)
    except OSError as e:
        print(f"remote view listener NOT started: port {port}: {e.strerror or e}")
        return None
    httpd.daemon_threads = True
    httpd.hv_token = token.encode("utf-8")
    REMOTE["port"] = httpd.server_port
    threading.Thread(target=httpd.serve_forever, name="remote-view", daemon=True).start()
    print(f"remote view listener on {host}:{httpd.server_port} (JSON only, token required)")
    return httpd


def on_game_change(paused, reason):
    """GAME MODE flipped: stop / allow the GPU work and say so in the live events list."""
    if paused and REALISM:
        REALISM.pause()                  # stops the diffusion worker -> its GPU memory goes back
    kind = "fullscreen game" if (reason or "").startswith("fullscreen") else "game running" if reason and reason != "forced ON" else "forced ON"
    LIVE.store.note("gamemode", f"Game mode: AI paused ({kind})" if paused else "Game mode: AI resumed")


def main():
    global LIVE, REALISM_OFF
    unifi.load_dotenv()  # loads .env quietly (never printed)
    REALISM_OFF = realism_off()
    port = int(os.environ.get("PORT", "8080"))
    CORS_ORIGINS.update(allowed_origins(port))
    LIVE = protect_events.Live(config_cameras)
    LIVE.start()
    global REALITY, FACES, REALISM, GAME
    if NO_AI:                                 # no perception / faces / realism workers, no game detector thread
        GAME = NoAIGame()
    else:
        REALITY = perception.Reality(LIVE, config_cameras, save_camera_pose, save_auto_pose)
        REALITY.start()
        FACES = REALITY.faces
        if not REALISM_OFF:
            REALISM = realism.Realism(REALITY)    # loads nothing until the page switches AI REALISM on
        GAME = gamemode.GameMode(on_change=on_game_change)
        REALITY.game = GAME
        if REALISM:
            REALISM.game = GAME
        GAME.start()                              # Windows: polls every 2.5 s; elsewhere "unsupported" (AUTO never pauses)
    host = os.environ.get("HV_HOST", "127.0.0.1").strip() or "127.0.0.1"
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True    # open event streams don't stop Ctrl+C
    remote = start_remote(host)
    words = {"unifi": "listening to UniFi Protect", "mock": "MOCK events (pretend)",
             "off": "UniFi not set up - the page will use DEMO mode"}
    shown = "localhost" if host in ("127.0.0.1", "localhost") else host
    print(f"FSD 15 for my house -> http://{shown}:{port}   ({words[LIVE.mode]}){'   NO-AI mode' if NO_AI else ''}"
          f"{'   AI realism off' if REALISM_OFF and not NO_AI else ''}   Ctrl+C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye!")
    finally:
        httpd.server_close()
        if remote:
            remote.shutdown()
            remote.server_close()


if __name__ == "__main__":
    main()
