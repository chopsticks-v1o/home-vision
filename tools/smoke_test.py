"""
smoke_test.py - starts the MOCK UniFi console + the app, checks they talk, then stops both.

Run it:   python3 tools/smoke_test.py        (Windows: py -3.12 tools\\smoke_test.py)

It uses spare ports (18443 for the mock, 18090 for the app) and a FAKE key ("test").
It never reads your .env (HV_NO_DOTENV=1), so it can't touch your real console.
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MOCK_PORT, APP_PORT = 18443, 18090
APP = f"http://127.0.0.1:{APP_PORT}"


def get_json(path):
    with urllib.request.urlopen(APP + path, timeout=5) as r:
        return json.loads(r.read())


def get_raw(path):
    """(status, content type, cache-control, body) - also for error answers."""
    try:
        with urllib.request.urlopen(APP + path, timeout=10) as r:
            return r.status, r.headers.get("Content-Type"), r.headers.get("Cache-Control"), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type"), e.headers.get("Cache-Control"), e.read()


def check_snapshots(cams, label):
    """The camera feed panel's picture endpoint: good id, bad ids, offline camera."""
    ok = True
    online = next(c for c in cams if c.get("unifi_id") and c.get("online"))
    st, ct, cc, body = get_raw(f"/api/cameras/{online['unifi_id']}/snapshot")
    good = st == 200 and (ct or "").startswith("image/") and cc == "no-store" and body[:4] == b"\x89PNG"
    print(f"{label} snapshot {online['name']}: HTTP {st} {ct} cache={cc} {len(body)} bytes -> {'ok' if good else 'FAIL'}")
    ok &= good
    st, ct, _, body = get_raw(f"/api/cameras/{online['unifi_id']}/snapshot?hq=1")
    ok &= st == 200 and len(body) > 0
    print(f"{label} snapshot hq=1: HTTP {st}")
    for bad in ("..%2F..%2Fetc%2Fpasswd", "aaaaaaaaaaaaaaaaaaaaaaaa", "abc%20def"):
        st, *_ = get_raw(f"/api/cameras/{bad}/snapshot")
        print(f"{label} snapshot bad id {bad!r}: HTTP {st} -> {'ok' if st == 404 else 'FAIL'}")
        ok &= st == 404
    off = next((c for c in cams if c.get("online") is False and c.get("unifi_id")), None)
    if off:
        st, *_ = get_raw(f"/api/cameras/{off['unifi_id']}/snapshot")
        print(f"{label} snapshot offline {off['name']}: HTTP {st} -> {'ok' if st == 503 else 'FAIL'}")
        ok &= st == 503
    return ok


def wait_for(path, seconds=10):
    end = time.time() + seconds
    while time.time() < end:
        try:
            return get_json(path)
        except OSError:
            time.sleep(0.3)
    raise SystemExit(f"app never answered {path}")


def read_stream(seconds):
    """Read the Server-Sent Events stream for a few seconds; return (event, data) pairs."""
    got = []
    with urllib.request.urlopen(APP + "/api/events/stream", timeout=seconds + 5) as r:
        end = time.time() + seconds
        event = None
        while time.time() < end:
            line = r.readline().decode("utf-8").rstrip("\n")
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: ") and event:
                got.append((event, json.loads(line[6:])))
                event = None
    return got


def post(path, data, ctype, origin=None):
    """(status, content type, body) for a POST to the app."""
    h = {"Content-Type": ctype}
    if origin:
        h["Origin"] = origin
    req = urllib.request.Request(APP + path, data=data, method="POST", headers=h)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.headers.get("Content-Type"), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type"), e.read()


def check_realism():
    """v7 AI REALISM with the stub filter: on -> repaint a frame -> off; other web sites get 403."""
    import io
    try:
        from PIL import Image
    except ImportError:
        print("realism: Pillow missing - skipped")
        return True
    buf = io.BytesIO()
    Image.new("RGB", (640, 360), (120, 90, 60)).save(buf, "JPEG")
    jpg = buf.getvalue()
    good = True
    st, _, _ = post("/api/realism/frame", jpg, "image/jpeg", origin="http://evil.example")
    print(f"realism frame from another website -> HTTP {st} -> {'ok' if st == 403 else 'FAIL'}")
    good &= st == 403
    st, _, _ = post("/api/realism/frame", jpg, "image/jpeg")
    print(f"realism frame while off -> HTTP {st} -> {'ok' if st == 503 else 'FAIL'}")
    good &= st == 503
    post("/api/realism/on", b"{}", "application/json")
    for _ in range(20):
        if get_json("/api/realism")["state"] == "ready":
            break
        time.sleep(0.25)
    st, ct, body = post("/api/realism/frame", jpg, "image/jpeg")
    w_ok = False
    if st == 200:
        w = Image.open(io.BytesIO(body)).size
        w_ok = w == (get_json("/api/realism")["width"], get_json("/api/realism")["height"])
    print(f"realism repaint (stub) -> HTTP {st} {ct} size ok={w_ok} -> {'ok' if st == 200 and w_ok else 'FAIL'}")
    good &= st == 200 and w_ok
    st, _, body = post("/api/realism/off", b"{}", "application/json")
    off = json.loads(body).get("state") == "off"
    print(f"realism off -> {'ok' if off else 'FAIL'}")
    st, *_ = get_raw("/api/realism/furniture/f1")
    print(f"furniture texture when off -> HTTP {st} -> {'ok' if st == 404 else 'FAIL'}")
    return good and off and st == 404


def main():
    env = dict(os.environ, HV_NO_DOTENV="1", UNIFI_HOST="127.0.0.1", UNIFI_PORT=str(MOCK_PORT),
               UNIFI_SCHEME="http", UNIFI_API_KEY="test", PORT=str(APP_PORT), PYTHONUNBUFFERED="1",
               HV_PERCEPTION="0", HV_REALISM_STUB="1")   # AI realism: test filter instead of the model              # no AI worker in the smoke test (keeps it fast)
    env.pop("MOCK_EVENTS", None)
    quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mock = subprocess.Popen([sys.executable, str(ROOT / "tools" / "mock_protect.py"), "--port", str(MOCK_PORT)], **quiet)
    app = subprocess.Popen([sys.executable, str(ROOT / "server.py")], env=env, cwd=ROOT, **quiet)
    ok = True
    try:
        wait_for("/api/health")
        time.sleep(2.5)                      # give it a moment to fetch cameras + open the WebSocket

        status = get_json("/api/unifi/status")
        print("status: mode=%s connected=%s matched=%s/%s unmatched_protect=%s unmatched_config=%s" % (
            status["mode"], status["events"]["connected"], status["cameras"]["matched"],
            status["cameras"]["config_count"], status["cameras"]["unmatched_protect_names"],
            status["cameras"]["unmatched_config_names"]))
        text = json.dumps(status)
        if '"test"' in text:
            print("FAIL: the API key showed up in /api/unifi/status!")
            ok = False

        cams = get_json("/api/cameras")["cameras"]
        linked = [c for c in cams if c.get("unifi_id")]
        offline = [c["name"] for c in cams if c.get("online") is False]
        print(f"cameras: {len(cams)} in config, {len(linked)} linked to Protect, offline: {offline}")
        ok &= len(cams) == 29 and len(linked) == 29 and status["events"]["connected"]
        ok &= check_snapshots(cams, "unifi(mock console)")

        walk = get_json("/data/walk.json")            # Walk mode's 3D wall boxes
        walk_ok = len(walk.get("walls", [])) > 50 and isinstance(walk.get("gaps"), list)
        print(f"walk.json: {len(walk.get('walls', []))} wall boxes, {len(walk.get('gaps', []))} gaps -> {'ok' if walk_ok else 'FAIL'}")
        ok &= walk_ok
        st, ct, _, body = get_raw("/")
        page_ok = st == 200 and b'id="walk-hud"' in body and b'id="btn-walk"' in body
        print(f"page has Walk mode buttons -> {'ok' if page_ok else 'FAIL'}")
        ok &= page_ok

        reality = get_json("/api/reality")            # v6 reality layer (worker switched off here)
        r_ok = reality.get("enabled") is False and isinstance(reality.get("people"), list)
        print(f"reality: enabled={reality.get('enabled')} -> {'ok' if r_ok else 'FAIL'}")
        ok &= r_ok
        req = urllib.request.Request(APP + "/api/calibrate/reset", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json", "Origin": "http://evil.example"})
        try:
            urllib.request.urlopen(req, timeout=5)
            st = 200
        except urllib.error.HTTPError as e:
            st = e.code
        print(f"calibrate from another website -> HTTP {st} -> {'ok' if st == 403 else 'FAIL'}")
        ok &= st == 403
        # v9: auto-calibration trigger + furniture crops only for this PC's own page
        for path, data in (("/api/calibrate/auto", b'{"id": "all"}'), ("/api/reality/crop/f1", None)):
            req = urllib.request.Request(APP + path, data=data, method="POST" if data else "GET",
                                         headers={"Content-Type": "application/json", "Origin": "http://evil.example"})
            try:
                urllib.request.urlopen(req, timeout=5)
                st = 200
            except urllib.error.HTTPError as e:
                st = e.code
            print(f"{path} from another website -> HTTP {st} -> {'ok' if st == 403 else 'FAIL'}")
            ok &= st == 403
        try:
            urllib.request.urlopen(APP + "/api/reality/crop/f999", timeout=5)
            st = 200
        except urllib.error.HTTPError as e:
            st = e.code
        print(f"crop of unknown item -> HTTP {st} -> {'ok' if st == 404 else 'FAIL'}")
        ok &= st == 404

        ok &= check_realism()

        # v13 faces: perception is off here, so faces say so; other web sites get 403; no crops
        fj = get_json("/api/faces")
        f_ok = fj.get("enabled") is False and fj.get("models") == "perception off" and fj.get("clusters") == []
        print(f"faces: enabled={fj.get('enabled')} models={fj.get('models')!r} persist={fj.get('persist')} -> {'ok' if f_ok else 'FAIL'}")
        ok &= f_ok
        for path, data in (("/api/faces", None), ("/api/faces/crop/c1", None), ("/api/faces/name", b'{"id": "c1", "name": "x"}')):
            req = urllib.request.Request(APP + path, data=data, method="POST" if data else "GET",
                                         headers={"Content-Type": "application/json", "Origin": "http://evil.example"})
            try:
                urllib.request.urlopen(req, timeout=5)
                st = 200
            except urllib.error.HTTPError as e:
                st = e.code
            print(f"{path} from another website -> HTTP {st} -> {'ok' if st == 403 else 'FAIL'}")
            ok &= st == 403
        st, _, cc, _ = get_raw("/api/faces/crop/c1")
        print(f"face crop of unknown cluster -> HTTP {st} -> {'ok' if st == 404 else 'FAIL'}")
        ok &= st == 404
        page = get_raw("/")[3]
        ok &= b'id="btn-faces"' in page and b'id="faces"' in page

        events = read_stream(7)
        kinds = {}
        for ev, data in events:
            if ev == "track":
                kinds[data["kind"]] = kinds.get(data["kind"], 0) + 1
        names = {ev for ev, _ in events}
        print(f"stream: {len(events)} messages {sorted(names)}; track kinds: {kinds}")
        sample = next((d for ev, d in events if ev == "track"), None)
        if sample:
            print("example track:", json.dumps(sample))
        ok &= "snapshot" in names and "track" in names

        recent = get_json("/api/events/recent")["tracks"]
        print(f"recent: {len(recent)} tracks")
    finally:
        app.terminate()
        mock.terminate()
        app.wait(5)
        mock.wait(5)

    # 2) MOCK_EVENTS=1 (no network at all), then 3) nothing set up (-> the page uses DEMO)
    for extra, want_mode in (({"MOCK_EVENTS": "1"}, "mock"), ({}, "off")):
        env2 = {k: v for k, v in env.items() if not k.startswith("UNIFI_")}
        env2.update(extra)
        app = subprocess.Popen([sys.executable, str(ROOT / "server.py")], env=env2, cwd=ROOT, **quiet)
        try:
            wait_for("/api/health")
            status = get_json("/api/unifi/status")
            tracks = [d for ev, d in read_stream(4) if ev == "track"] if want_mode == "mock" else []
            print(f"{want_mode}: mode={status['mode']} configured={status['configured']} "
                  f"matched={status['cameras']['matched']} tracks in 4 s={len(tracks)}")
            ok &= status["mode"] == want_mode and (want_mode == "off" or len(tracks) > 0)
            if want_mode == "mock":
                ok &= check_snapshots(get_json("/api/cameras")["cameras"], "MOCK_EVENTS")
            else:
                st, *_ = get_raw("/api/cameras/abc123/snapshot")
                print(f"off: snapshot -> HTTP {st} -> {'ok' if st == 503 else 'FAIL'}")
                ok &= st == 503
        finally:
            app.terminate()
            app.wait(5)
    print("SMOKE TEST", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
