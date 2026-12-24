"""
test_no_ai.py - NO-AI mode (v14.1, HV_NO_AI=1): the app must start and serve on a computer WITHOUT numpy,
onnxruntime, Pillow or torch (e.g. a Mac with plain python3), and without .env / UniFi key.

Run it:   python3 tools/test_no_ai.py               (Windows: py -3.12 tools\\test_no_ai.py)
          python3 tools/test_no_ai.py --serve 8095  same setup, but just keep the server running (Ctrl+C stops it)
                                                    - handy for: node tools/page_check.js http://127.0.0.1:8095/

How: the code is copied to a temp folder WITHOUT .env (so no key, no camera console), every UNIFI_* /
MOCK_EVENTS / HV_* setting is dropped, and server.py runs in a subprocess with an import blocker in front
(a sys.meta_path finder): any try to import numpy / onnxruntime / PIL / torch raises ImportError AND is
written down - so even an attempt that something catches and ignores fails the test.

    a) server starts, listens on 127.0.0.1 only, says NO-AI mode; no import of an AI package was even tried
    b) page + the APIs the page polls answer without 500: /, /js/main.js, /api/status (no_ai), /api/reality,
       /api/faces, /api/cameras (all offline / not linked), /api/house, /api/gamemode, /api/events/*, ...
    c) AI endpoints refuse cleanly: realism GET/POST -> 503 "no AI on this computer", faces enroll /
       auto-calibration -> 503; POST /api/gamemode still answers (never paused)
"""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKED = ("numpy", "onnxruntime", "PIL", "torch")

# runs first in the server process: block the AI packages, write down every try, then run server.py
LAUNCHER = r"""
import importlib.abc, os, runpy, sys
BLOCKED, LOG = {blocked!r}, os.environ["HV_TEST_BLOCK_LOG"]
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(name + "\n")
            raise ImportError(f"{{name}} is blocked (test_no_ai: not installed on this computer)")
        return None
sys.meta_path.insert(0, Block())
for m in [m for m in sys.modules if m.split(".")[0] in BLOCKED]:
    del sys.modules[m]
sys.path.insert(0, os.getcwd())
sys.argv = ["server.py"]
runpy.run_path("server.py", run_name="__main__")
""".format(blocked=BLOCKED)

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
    """The app without .env (and without anything else it doesn't need to run)."""
    app = tmp / "app"
    app.mkdir()
    for f in ROOT.glob("*.py"):
        shutil.copy2(f, app / f.name)
    for d in ("web", "floorplan", "config", "assets"):
        if (ROOT / d).is_dir():
            shutil.copytree(ROOT / d, app / d, ignore=shutil.ignore_patterns("__pycache__", ".*"))
    assert not (app / ".env").exists()
    return app


def start(tmp, port, log):
    app = make_copy(tmp)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("UNIFI_", "HV_", "MOCK_"))}
    env.update(HV_NO_AI="1", HV_HOST="127.0.0.1", PORT=str(port), PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1", HV_TEST_BLOCK_LOG=str(tmp / "blocked.log"))
    return subprocess.Popen([sys.executable, "-c", LAUNCHER], cwd=app, env=env, stdout=log, stderr=subprocess.STDOUT)


def request(base, path, body=None, headers=None, timeout=10):
    """(status, content type, body bytes) - error answers too."""
    req = urllib.request.Request(base + path, data=body, headers=headers or {}, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers.get("Content-Type") or "", r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type") or "", e.read()


def jbody(raw):
    try:
        return json.loads(raw)
    except ValueError:
        return None


def lan_ip():
    """This computer's address on the network (no packet is sent), or None."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
        return None if ip.startswith("127.") else ip
    except OSError:
        return None


def run_checks(base, port, tmp, out):
    # ---- a) started, loopback only, nothing AI imported
    st, _, raw = request(base, "/api/health")
    check("server answers on 127.0.0.1", st == 200 and (jbody(raw) or {}).get("ok") is True)
    text = out.read_text(encoding="utf-8", errors="replace")
    check("start line says NO-AI mode", "NO-AI mode" in text)
    ip = lan_ip()
    if ip:
        with socket.socket() as s:
            s.settimeout(1)
            check(f"not reachable on the network address ({ip})", s.connect_ex((ip, port)) != 0)
    else:
        print("skip network-address check: no non-loopback address")

    # ---- b) page + what it polls
    for path, want in (("/", b'id="walk-hud"'), ("/js/main.js", b"markNoAi"), ("/js/reality.js", b"startReality"),
                       ("/data/walk.json", b'"walls"')):
        st, _, raw = request(base, path)
        check(f"GET {path} -> 200", st == 200 and want in raw)
    st, _, raw = request(base, "/api/status")
    s = jbody(raw) or {}
    check("/api/status: no_ai true, perception off, realism None",
          st == 200 and s.get("no_ai") is True and s.get("perception", {}).get("enabled") is False and s.get("realism") is None)
    check("/api/status: game mode never paused, detector no-ai",
          (s.get("game_mode") or {}).get("paused") is False and (s.get("game_mode") or {}).get("detector") == "no-ai")
    check("/api/status: UniFi not set up (mode off, no MOCK events)", s.get("mode") == "off")
    st, _, raw = request(base, "/api/reality")
    r = jbody(raw) or {}
    check("/api/reality: enabled false + reason + empty lists the page reads",
          st == 200 and r.get("enabled") is False and r.get("reason") == "no AI on this computer"
          and all(r.get(k) == [] for k in ("people", "furniture", "cameras")) and r.get("paused") is False
          and isinstance(r.get("furniture_by_status"), dict))
    st, _, raw = request(base, "/api/faces")
    f = jbody(raw) or {}
    check("/api/faces: enabled false, models 'no AI', no clusters / names",
          st == 200 and f == {"enabled": False, "models": "no AI", "clusters": [], "named": []})
    st, _, raw = request(base, "/api/cameras")
    cams = (jbody(raw) or {}).get("cameras") or []
    check(f"/api/cameras: {len(cams)} cameras, none online", st == 200 and cams and not any(c.get("online") for c in cams))
    for path in ("/api/house", "/api/gamemode", "/api/assets", "/api/events/recent", "/api/unifi/status", "/api/unifi/cameras",
                 "/api/reality/cloud/" + (cams[0]["id"] if cams else "x"), "/api/reality/crop/f1", "/api/faces/crop/c1",
                 "/api/cameras/abc123/snapshot"):
        st, ctype, raw = request(base, path)
        check(f"GET {path} -> {st} (no 500, JSON)", st != 500 and "json" in ctype)   # snapshot: 503 = UniFi not set up
    with urllib.request.urlopen(base + "/api/events/stream", timeout=5) as r:
        first = r.read1(4096) + r.read1(4096)
    check("/api/events/stream sends its snapshot event", b"event: snapshot" in first)

    # ---- c) AI endpoints
    no_ai = lambda st, raw: st == 503 and (jbody(raw) or {}).get("error") == "no AI on this computer"   # noqa: E731
    js = {"Content-Type": "application/json"}
    for path in ("/api/realism", "/api/realism/furniture", "/api/realism/furniture/f1"):
        check(f"GET {path} -> 503 no AI", no_ai(*request(base, path)[::2]))
    for path, body in (("/api/realism/on", b"{}"), ("/api/realism/off", b"{}"), ("/api/realism/furniture", b'{"on": true}'),
                       ("/api/calibrate/auto", b'{"id": "all"}'), ("/api/faces/name", b'{"id": "c1", "name": "x"}')):
        check(f"POST {path} -> 503 no AI", no_ai(*request(base, path, body, js)[::2]))
    check("POST /api/realism/frame (a JPEG) -> 503 no AI",
          no_ai(*request(base, "/api/realism/frame", b"\xff\xd8" + bytes(5000), {"Content-Type": "image/jpeg"})[::2]))
    check("POST /api/faces/enroll (a photo) -> 503 no AI",
          no_ai(*request(base, "/api/faces/enroll?name=x", b"\xff\xd8" + bytes(5000), {"Content-Type": "image/jpeg"})[::2]))
    st, _, raw = request(base, "/api/gamemode", b'{"mode": "ON"}', js)
    check("POST /api/gamemode ON -> 200, still not paused", st == 200 and (jbody(raw) or {}).get("paused") is False)
    st, _, _ = request(base, "/api/realism/on", b"{}", {**js, "Origin": "http://evil.example"})
    check("other web site still gets 403 first", st == 403)

    tried = (tmp / "blocked.log").read_text().split() if (tmp / "blocked.log").exists() else []
    check(f"no import of numpy / onnxruntime / PIL / torch was even tried{': ' + ', '.join(sorted(set(tried))) if tried else ''}",
          not tried)
    text = out.read_text(encoding="utf-8", errors="replace")
    check("no Traceback in the server output", "Traceback" not in text)


def main():
    serve = "--serve" in sys.argv
    port = int(sys.argv[sys.argv.index("--serve") + 1]) if serve and len(sys.argv) > sys.argv.index("--serve") + 1 else free_port()
    base = f"http://127.0.0.1:{port}"
    tmp = Path(tempfile.mkdtemp(prefix="hv-noai-test-"))
    out = tmp / "server.log"
    proc = None
    try:
        with open(out, "wb") as log:
            proc = start(tmp, port, log)
            end = time.time() + 20
            while time.time() < end and proc.poll() is None:
                try:
                    urllib.request.urlopen(base + "/api/health", timeout=1).close()
                    break
                except OSError:
                    time.sleep(0.2)
            if proc.poll() is not None or time.time() >= end:
                print(out.read_text(encoding="utf-8", errors="replace")[-3000:])
                check("server started", False)
                return
            if serve:
                print(f"NO-AI server (no .env, AI packages blocked) on {base}/ - Ctrl+C stops it", flush=True)
                signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))   # kill -> clean up too
                try:
                    proc.wait()
                except KeyboardInterrupt:
                    pass
                return
            run_checks(base, port, tmp, out)
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
    if "--serve" not in sys.argv:
        print("ALL PASSED" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)
