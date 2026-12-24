"""
test_remote.py - v16 REMOTE VIEW listener (HV_REMOTE_PORT): JSON only, token required, no pictures ever.

Run it:   python3 tools/test_remote.py               (Windows: py -3.12 tools\\test_remote.py)

No cameras, no network: the code is copied to a temp folder without .env, server.py runs in NO-AI mode with
MOCK events, a random local port, a random remote port and a random 64-hex token.

    a) remote: no token / wrong token -> 401 {"error": "unauthorized"} and nothing else
    b) remote: every allowlisted route with the token -> 200 application/json (+ no-store, noindex)
    c) remote: pages, snapshots, crops, clouds, realism, furniture textures, assets, the SSE stream -> 403 JSON;
       POST / PUT / DELETE / HEAD -> 405 JSON; no answer is ever a picture
    d) local listener: Cloudflare / proxy headers -> 403; a normal request still works; /api/status says remote on
    e) the token is never printed in the server log
    f) a token shorter than 32 characters -> the remote listener doesn't start (one log line), the local one does
    g) sanitizer unit tests: picture / URL / secret keys and data: / rtsp strings are dropped; /api/reality loses
       furniture colours + texture boxes; /api/faces is names only
    h) the Vercel proxy (deploy/vercel/lib/allow.js) has exactly the same allowlist as server.py
"""
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
failures = 0


def check(what, ok):
    global failures
    print(("ok   " if ok else "FAIL ") + what)
    failures += not ok


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_copy(tmp):
    app = tmp / "app"
    app.mkdir(parents=True)
    for f in ROOT.glob("*.py"):
        shutil.copy2(f, app / f.name)
    for d in ("web", "floorplan", "config", "assets"):
        if (ROOT / d).is_dir():
            shutil.copytree(ROOT / d, app / d, ignore=shutil.ignore_patterns("__pycache__", ".*"))
    return app


def start(tmp, name, port, remote_port, token, log):
    app = make_copy(tmp / name)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("UNIFI_", "HV_", "MOCK_"))}
    env.update(HV_NO_AI="1", HV_HOST="127.0.0.1", PORT=str(port), HV_REMOTE_PORT=str(remote_port), HV_REMOTE_TOKEN=token,
               HV_NO_DOTENV="1", MOCK_EVENTS="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.Popen([sys.executable, "server.py"], cwd=app, env=env, stdout=log, stderr=subprocess.STDOUT)


def wait_up(port, proc, secs=20):
    end = time.time() + secs
    while time.time() < end and proc.poll() is None:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1).close()
            return True
        except OSError:
            time.sleep(0.2)
    return False


def req(port, path, method="GET", headers=None, body=None):
    """(status, headers dict lower-case, body bytes) using a raw connection (any method, any header)."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        c.request(method, path, body=body, headers=headers or {})
        r = c.getresponse()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
    finally:
        c.close()


def jbody(raw):
    try:
        return json.loads(raw)
    except ValueError:
        return None


def is_json(h, raw):
    return h.get("content-type", "").startswith("application/json") and jbody(raw) is not None


def looks_like_picture(raw):
    return raw[:3] == b"\xff\xd8\xff" or raw[:8] == b"\x89PNG\r\n\x1a\n" or raw[:4] in (b"RIFF", b"GIF8") or b"<html" in raw[:200].lower()


def run_remote_checks(port, rport, token, log_path):
    tok = {"X-HV-Token": token}
    # ---- a) token
    for what, h in (("no token", {}), ("wrong token", {"X-HV-Token": "0" * 64}), ("token + 1 char", {"X-HV-Token": token + "0"}),
                    ("empty token", {"X-HV-Token": ""})):
        st, hd, raw = req(rport, "/api/health", headers=h)
        check(f"remote {what} -> 401 {{error: unauthorized}} only", st == 401 and jbody(raw) == {"error": "unauthorized"} and is_json(hd, raw))
    st, hd, raw = req(rport, "/api/snapshot", headers={})
    check("remote no token on a blocked route -> 401 too (no route hints)", st == 401)

    # ---- b) allowlist
    for path in ("/api/health", "/api/status", "/api/gamemode", "/api/house", "/api/cameras", "/api/reality",
                 "/api/events/recent", "/api/unifi/status", "/api/faces"):
        st, hd, raw = req(rport, path, headers=tok)
        check(f"remote GET {path} -> 200 JSON, no-store, noindex",
              st == 200 and is_json(hd, raw) and hd.get("cache-control") == "no-store" and hd.get("x-robots-tag") == "noindex")
    st, _, raw = req(rport, "/api/status", headers=tok)
    s = jbody(raw) or {}
    check("remote /api/status: remote {enabled, port}, pipeline_ms, unifi brief, no token",
          s.get("remote") == {"enabled": True, "port": rport} and "pipeline_ms" in s and "unifi" in s and token not in raw.decode())
    st, _, raw = req(rport, "/api/unifi/status", headers=tok)
    check("remote /api/unifi/status: no connection block (host / port)", "connection" not in (jbody(raw) or {}))
    st, _, raw = req(rport, "/api/cameras", headers=tok)
    cams = (jbody(raw) or {}).get("cameras") or []
    check("remote /api/cameras: cameras listed, no comment / guess text", cams and all("guess_reason" not in c for c in cams)
          and set(jbody(raw)) == {"cameras"})
    st, _, raw = req(rport, "/api/faces", headers=tok)
    check("remote /api/faces: names only", jbody(raw) == {"enabled": False, "named": []})
    time.sleep(2.5)                                   # MOCK events: let a few arrive
    st, _, raw = req(rport, "/api/events/recent", headers=tok)
    tracks = (jbody(raw) or {}).get("tracks")
    check(f"remote /api/events/recent: {len(tracks or [])} mock tracks, JSON list", isinstance(tracks, list))

    # ---- c) blocked
    cam = cams[0]["id"] if cams else "ic01_foyer"
    for path in ("/", "/index.html", "/js/main.js", "/web/index.html", "/data/walk.json", "/api/cameras/X/snapshot",
                 "/api/cameras/X/snapshot?hq=1", "/api/cameras/X/snapshot?package=1", "/api/reality/crop/f1",
                 "/api/faces/crop/c1", f"/api/reality/cloud/{cam}", "/api/realism", "/api/realism/frame",
                 "/api/realism/furniture", "/api/realism/furniture/f1", "/api/assets", "/api/events/stream", "/assets/x",
                 "/assets/generated/sky.jpg", "/api/unifi/cameras", "/api/faces/enroll", "/api/health/", "/api/HEALTH",
                 "/api/health/../reality/crop/f1", "/api//health", "/.env", "/floorplan/house.pdf"):
        st, hd, raw = req(rport, path, headers=tok)
        check(f"remote GET {path} -> 403 JSON, not a picture",
              st == 403 and is_json(hd, raw) and jbody(raw) == {"error": "not available remotely"} and not looks_like_picture(raw))
    st, hd, raw = req(rport, "/api/faces/enroll?name=x", "POST", {**tok, "Content-Type": "image/jpeg"}, b"\xff\xd8\xff" + bytes(2000))
    check("remote POST /api/faces/enroll -> 405 JSON", st == 405 and is_json(hd, raw))
    for m in ("POST", "PUT", "DELETE", "PATCH", "OPTIONS"):
        st, hd, raw = req(rport, "/api/gamemode", m, {**tok, "Content-Type": "application/json"}, b'{"mode":"ON"}')
        check(f"remote {m} /api/gamemode -> 405 JSON", st == 405 and is_json(hd, raw))
    st, hd, raw = req(rport, "/api/health", "HEAD", tok)
    check("remote HEAD -> 405", st == 405)
    st, hd, raw = req(rport, "/api/health", "BREW", tok)
    check("remote unknown method -> 405 JSON (not http.server's HTML page)", st == 405 and is_json(hd, raw))
    st, hd, raw = req(rport, "/api/realism/on", "POST", {"Content-Type": "application/json"}, b"{}")
    check("remote POST without token -> 401", st == 401)
    st, _, raw = req(rport, "/api/gamemode", headers=tok)
    check("remote game mode unchanged by the refused POSTs", (jbody(raw) or {}).get("mode") == "OFF")

    # ---- d) local listener
    for h in ({"Cf-Connecting-Ip": "203.0.113.7"}, {"Cf-Ray": "8a1b2c3d4e5f-AMS"}, {"Cdn-Loop": "cloudflare; loops=1"},
              {"X-Forwarded-For": "203.0.113.7"}):
        for path in ("/api/health", "/", "/api/cameras/X/snapshot"):
            st, hd, raw = req(port, path, headers=h)
            check(f"local GET {path} with {list(h)[0]} -> 403", st == 403 and is_json(hd, raw))
    st, _, raw = req(port, "/api/realism/on", "POST", {"Cf-Ray": "x", "Content-Type": "application/json"}, b"{}")
    check("local POST with Cf-Ray -> 403", st == 403)
    st, hd, raw = req(port, "/api/health")
    check("local GET /api/health normal -> 200", st == 200 and (jbody(raw) or {}).get("ok") is True)
    st, hd, raw = req(port, "/")
    check("local GET / normal -> the page", st == 200 and b'id="walk-hud"' in raw)
    st, _, raw = req(port, "/api/status")
    check("local /api/status: remote {enabled: true, port}", (jbody(raw) or {}).get("remote") == {"enabled": True, "port": rport})
    st, _, raw = req(port, "/api/faces")
    check("local /api/faces unchanged (clusters + named)", set(jbody(raw) or {}) >= {"clusters", "named"})

    # ---- e) log
    text = log_path.read_text(encoding="utf-8", errors="replace")
    check("start line: remote view listener on 127.0.0.1:<port> (JSON only, token required)",
          f"remote view listener on 127.0.0.1:{rport} (JSON only, token required)" in text)
    check("token never in the log", token not in text and token[:16] not in text)
    check("no Traceback in the server output", "Traceback" not in text)


def run_short_token(tmp):
    port, rport = free_port(), free_port()
    out = tmp / "short.log"
    with open(out, "wb") as log:
        proc = start(tmp, "short", port, rport, "abc123", log)
        try:
            up = wait_up(port, proc)
            check("short token: local listener still starts", up)
            with socket.socket() as s:
                s.settimeout(1)
                check("short token: remote port is NOT listening", s.connect_ex(("127.0.0.1", rport)) != 0)
            st, _, raw = req(port, "/api/status")
            check("short token: /api/status remote enabled false", (jbody(raw) or {}).get("remote") == {"enabled": False, "port": None})
        finally:
            proc.terminate()
            proc.wait(5)
    text = out.read_text(encoding="utf-8", errors="replace")
    check("short token: one log line says why", text.count("remote view listener NOT started") == 1 and "abc123" not in text)


def run_unit():
    os.environ["HV_NO_AI"] = "1"
    sys.path.insert(0, str(ROOT))
    import server as S

    dirty = {"ok": True, "snapshot": "x", "snapshotUrl": "/a", "thumbUrl": "/b", "image_b64": "AAAA", "imageData": "x",
             "data_url": "data:image/png;base64,AAAA", "crop": b"\xff\xd8", "rtspAlias": "abc", "api_key": "k", "token": "t",
             "host": "192.168.1.1", "ip": "10.0.0.2", "jpeg": b"..", "png": "x", "cloud": [1, 2], "color": [9, 9, 9],
             "photo": "x", "texture": "x", "note": "data:image/jpeg;base64,/9j/", "stream": "rtsps://192.168.1.1:7441/abc",
             "link": "https://example.com/a.jpg", "big": "x" * 2001, "fine": "x" * 2000, "nan": float("nan"),
             "err": "connect to 192.168.1.1 failed", "unifi_id": "abc123", "frames": 4, "hasPackageCamera": True,
             "nested": {"list": [{"thumbnail": "x", "name": "Chopsticks"}, "data:,", b"raw", {"url": "u"}], "depth_model": "m"}}
    clean = S.scrub(dirty)
    check("scrub: picture / url / secret keys dropped",
          not any(k in clean for k in ("snapshot", "snapshotUrl", "thumbUrl", "image_b64", "imageData", "data_url", "crop",
                                       "rtspAlias", "api_key", "token", "host", "ip", "jpeg", "png", "cloud", "color",
                                       "photo", "texture")))
    check("scrub: data: / rtsp / URL / >2000-char strings and bytes dropped",
          not any(k in clean for k in ("note", "stream", "link", "big")) and clean["nested"]["list"] == [{"name": "Chopsticks"}, {}])
    check("scrub: plain fields kept (unifi_id, frames, hasPackageCamera, 2000-char string)",
          clean["unifi_id"] == "abc123" and clean["frames"] == 4 and clean["hasPackageCamera"] is True and len(clean["fine"]) == 2000
          and clean["nested"]["depth_model"] == "m")
    check("scrub: NaN -> null, LAN address hidden in text", clean["nan"] is None and clean["err"] == "connect to x.x.x.x failed")
    json.dumps(clean, allow_nan=False)

    class FakeReality:
        ms = {"yolo": 20.0, "depth": 40.0, "pose": 9.0, "face": 5.0, "total": 80.0}

        def summary(self):
            return {"enabled": True, "ms": dict(self.ms), "frames": 7, "error": None, "provider": "DmlExecutionProvider",
                    "people": [{"id": "p1", "cls": "person", "x": 1.0, "y": 2.0, "heading_deg": 90.0, "state": "walk",
                                "name": "Chopsticks", "face_crop": "x", "keypoints": [[1, 2]], "box": [1, 2, 3, 4]}],
                    "furniture": [{"id": "f1", "cls": "couch", "x": 1, "y": 2, "w": 6, "d": 3, "h": 3, "yaw": 0.1,
                                   "color": [120, 110, 100], "tex": {"cam": "ic01", "box": [0.1, 0.2, 0.3, 0.4]}, "tex_v": 3,
                                   "room": "FAMILY", "approximate": False, "rough": False}],
                    "cameras": [{"id": "ic01", "name": "[IC01] Foyer", "ok": True, "status": "locked", "points": 900,
                                 "unifi_id": "abc", "calib": {"x": 1}, "floor_check": {"a": 1}}],
                    "calibration": {"ic01": {"candidate_poses": [1], "err_cm": 3}}, "cross_why": {"ic01": "text"},
                    "paused": False, "stale_s": None}

    class FakeFaces:
        def status(self):
            return {"enabled": True, "models": "ready", "thresholds": {"same": 0.5},
                    "clusters": [{"id": "c1", "name": None, "count": 3, "cam": "ic01", "has_crop": True}],
                    "named": [{"name": "Chopsticks", "count": 12, "cluster": "c2"}, {"name": "Sam", "count": 4, "cluster": None}],
                    "checks": {"looked": 10}}

    S.REALITY, S.FACES = FakeReality(), FakeFaces()
    r = S.scrub(S.remote_reality())
    f = r["furniture"][0]
    check("remote /api/reality: furniture box kept, colour + texture box + tex_v dropped",
          f["cls"] == "couch" and f["w"] == 6 and not {"color", "tex", "tex_v"} & set(f))
    p = r["people"][0]
    check("remote /api/reality: people keep position / heading / state / name, nothing else",
          p == {"id": "p1", "cls": "person", "x": 1.0, "y": 2.0, "heading_deg": 90.0, "state": "walk", "name": "Chopsticks"})
    check("remote /api/reality: no calibration / cross_why; cameras without unifi_id / calib",
          "calibration" not in r and "cross_why" not in r and set(r["cameras"][0]) == {"id", "name", "ok", "status", "points"})
    check("remote /api/reality: pipeline ms kept", r["ms"]["total"] == 80.0 and r["frames"] == 7)
    check("remote /api/faces: names only", S.scrub(S.remote_faces()) == {"enabled": True, "named": [{"name": "Chopsticks"}, {"name": "Sam"}]})


def run_allowlist_match():
    js = (ROOT / "deploy" / "vercel" / "lib" / "allow.js").read_text(encoding="utf-8")
    block = re.search(r"ALLOWED_PATHS\s*=\s*\[(.*?)\]", js, re.S)
    paths = tuple(re.findall(r"'([^']+)'", block.group(1))) if block else ()
    sys.path.insert(0, str(ROOT))
    import server as S
    check("Vercel proxy allowlist == server.py REMOTE_PATHS", sorted(paths) == sorted(S.REMOTE_PATHS))


def main():
    tmp = Path(tempfile.mkdtemp(prefix="hv-remote-test-"))
    port, rport = free_port(), free_port()
    token = secrets.token_hex(32)
    out = tmp / "server.log"
    proc = None
    try:
        with open(out, "wb") as log:
            proc = start(tmp, "main", port, rport, token, log)
            if not wait_up(port, proc):
                print(out.read_text(encoding="utf-8", errors="replace")[-3000:])
                check("server started", False)
                return
            time.sleep(0.3)
            run_remote_checks(port, rport, token, out)
        proc.terminate()
        proc.wait(5)
        run_short_token(tmp)
        run_unit()
        run_allowlist_match()
    finally:
        if proc and proc.poll() is None:
            proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
    print("ALL PASSED" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)
