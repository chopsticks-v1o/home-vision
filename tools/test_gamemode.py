"""
test_gamemode.py - box tests for GAME MODE (v14, gamemode.py). Every Windows call is faked: the detector
gets made-up foreground windows / program lists. Nothing is written outside a temp folder.

Run it:   python3 tools/test_gamemode.py        (Windows: py -3.12 tools\\test_gamemode.py)

    a) decide(): fullscreen game / browser / player / explorer, known exes, Steam + Epic folders, launchers
    b) hysteresis: a 1-poll blip doesn't pause, 2 do; one negative (alt-tab) doesn't resume, 3 do (< 10 s)
    c) modes AUTO / ON / OFF + config/gamemode.json round trip (temp dir); unsupported OS; broken probe
    d) perception loop with fakes: paused -> no snapshots, no model calls, people frozen + stale flag; resume
    e) realism (stub worker): pause stops the worker process, requests refused, reload on demand after
    f) API: GET/POST /api/gamemode (this PC only, bad mode -> 400), /api/status has game_mode, events note
"""
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HV_REALISM_STUB", "1")
import gamemode as GM  # noqa: E402

failures = 0
TMP = None          # temp folder, made in __main__ (spawned realism workers re-import this file)


def check(what, ok):
    global failures
    print(("ok   " if ok else "FAIL ") + what)
    failures += not ok


def wait(cond, seconds):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return cond()


def fs(exe, full=True, shell=False):
    return {"exe": exe, "fullscreen": full, "shell": shell}


# ---------------------------------------------------------------------------
def test_decide():
    d = GM.decide
    check("fullscreen game exe -> game", d(fs(r"D:\Games\Hades\Hades.exe"), []) == "fullscreen: hades.exe")
    for exe in (r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files\VideoLAN\VLC\vlc.exe",
                r"C:\Windows\explorer.exe", r"C:\Program Files\DAUM\PotPlayer\PotPlayerMini64.exe",
                r"C:\Users\m\AppData\Local\Programs\Python\Python312\python.exe", r"C:\Windows\System32\LockApp.exe"):
        check(f"fullscreen {GM.base_name(exe)} -> not a game", d(fs(exe), []) is None)
    check("fullscreen desktop / shell -> not a game", d(fs(r"C:\Windows\explorer.exe", shell=True), []) is None
          and d(fs(r"D:\x\game.exe", shell=True), []) is None)
    check("windowed (not fullscreen) unknown exe -> not a game", d(fs(r"D:\x\game.exe", full=False), []) is None)
    check("windowed exe on the games list -> game",
          d(fs(r"C:\Games\Roblox\RobloxPlayerBeta.exe", full=False), [r"C:\Games\Roblox\RobloxPlayerBeta.exe"]) == "running: robloxplayerbeta.exe")
    check("bare running name on the list (cs2) -> game", d(None, ["cs2.exe"]) == "running: cs2.exe")
    check("steamapps\\common path -> game",
          d(None, [r"D:\SteamLibrary\steamapps\common\Hollow Knight\hollow_knight.exe"]) == "running: steamapps\\common\\Hollow Knight")
    check("steam.exe / steamwebhelper / EpicGamesLauncher / EpicWebHelper -> not a game", d(None, [
        r"C:\Program Files (x86)\Steam\steam.exe", r"C:\Program Files (x86)\Steam\bin\cef\cef.win7x64\steamwebhelper.exe",
        r"C:\Program Files (x86)\Epic Games\Launcher\Portal\Binaries\Win64\EpicGamesLauncher.exe",
        r"C:\Program Files (x86)\Epic Games\Launcher\Engine\Binaries\Win64\EpicWebHelper.exe",
        r"C:\Program Files (x86)\Epic Games\Launcher\Engine\Binaries\Win64\UnrealCEFSubProcess.exe"]) is None)
    check("crash handlers / launchers inside game folders -> not a game", d(None, [
        r"D:\SteamLibrary\steamapps\common\Some Game\UnityCrashHandler64.exe",
        r"D:\SteamLibrary\steamapps\common\Some Game\CrashReportClient.exe",
        r"D:\SteamLibrary\steamapps\common\Some Game\GameLauncher.exe",
        r"D:\SteamLibrary\steamapps\common\Steamworks Shared\_CommonRedist\vcredist\2019\VC_redist.x64.exe",
        r"D:\SteamLibrary\steamapps\common\wallpaper_engine\wallpaper64.exe"]) is None)
    fort = r"C:\Program Files\Epic Games\Fortnite\FortniteGame\Binaries\Win64\FortniteClient-Win64-Shipping.exe"
    check("Epic Games\\Fortnite\\...\\FortniteClient-Win64-Shipping.exe -> game", d(None, [fort]) == "running: fortniteclient-win64-shipping.exe")
    check("other Epic Games\\<game> path -> game",
          d(None, [r"E:\Epic Games\RocketLeague2\Binaries\Win64\Thing.exe"]) == "running: Epic Games\\RocketLeague2")
    check("HV_GAME_IGNORE-style extra ignore wins", d(fs(r"D:\x\Kiosk.exe"), [], ignore=GM.DEFAULT_IGNORE + ("kiosk",)) is None)
    check("HV_GAME_EXES-style extra game", d(None, [r"C:\x\witcher3.exe"], games=GM.DEFAULT_GAMES + ("witcher3",)) == "running: witcher3.exe")
    os.environ["HV_GAME_EXES"], os.environ["HV_GAME_IGNORE"] = "Witcher3.exe, hades", "kiosk"
    g = GM.GameMode(mode_file=TMP / "env.json", probe=lambda: (None, []))
    del os.environ["HV_GAME_EXES"], os.environ["HV_GAME_IGNORE"]
    check("env lists are added to the defaults", "witcher3" in g.games and "hades" in g.games and "cs2" in g.games
          and "kiosk" in g.ignore and "chrome" in g.ignore)


# ---------------------------------------------------------------------------
class FakeProbe:
    def __init__(self):
        self.game = False
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return (fs(r"D:\Games\Hades\Hades.exe") if self.game else fs(r"C:\Windows\explorer.exe", shell=True)), []


def test_hysteresis():
    p = FakeProbe()
    changes = []
    g = GM.GameMode(mode_file=TMP / "h.json", probe=p, on_change=lambda paused, why: changes.append((paused, why)))
    check("starts AUTO, not paused, detector ok", g.state()["mode"] == "AUTO" and not g.paused and g.state()["detector"] == "ok")
    seq = []
    for game in (True, False, False, True, True):            # blip, quiet, then a real game
        p.game = game
        seq.append(g.step())
    check("1 positive blip doesn't pause; 2 in a row do", seq == [False, False, False, False, True])
    check("reason names the exe only", g.state()["reason"] == "fullscreen: hades.exe" and changes == [(True, "fullscreen: hades.exe")])
    seq = []
    for game in (False, True, False, False, False):          # alt-tab, back in the game, then the game closes
        p.game = game
        seq.append(g.step())
    check("single negative (alt-tab) doesn't resume; 3 in a row do", seq == [True, True, True, True, False])
    check("resume reported once", changes[-1] == (False, None) and len(changes) == 2)
    check("resume within 10 s at 2.5 s polls", g.hyst.off_after * g.poll_s <= 10.0 and g.poll_s == 2.5)
    check("pause within ~5 s at 2.5 s polls", g.hyst.on_after * g.poll_s <= 5.0)
    check("mode file not written by polling", not (TMP / "h.json").exists())


def test_modes():
    f = TMP / "cfg" / "gamemode.json"
    p = FakeProbe()
    changes = []
    g = GM.GameMode(mode_file=f, probe=p, on_change=lambda paused, why: changes.append((paused, why)))
    st = g.set_mode("on")
    check("ON -> paused at once, reason 'forced ON'", st["paused"] and st["reason"] == "forced ON" and st["mode"] == "ON")
    check("ON stays paused with no game", not p.game and g.step() and g.step() and g.step())
    check("mode file has only the mode", json.loads(f.read_text()) == {"mode": "ON"})
    g2 = GM.GameMode(mode_file=f, probe=FakeProbe())
    check("persistence round trip: a new GameMode starts ON + paused", g2.mode == "ON" and g2.paused)
    st = g.set_mode("OFF")
    check("OFF -> resumed", not st["paused"] and st["reason"] is None)
    p.game = True
    check("OFF never pauses, even with a game", not any(g.step() for _ in range(5)))
    st = g.set_mode("AUTO")
    check("back to AUTO with a game already seen -> paused", st["paused"] and st["reason"] == "fullscreen: hades.exe")
    check("on_change called for each flip", [c[0] for c in changes] == [True, False, True])
    try:
        g.set_mode("TURBO")
        check("bad mode -> ValueError", False)
    except ValueError:
        check("bad mode -> ValueError", json.loads(f.read_text()) == {"mode": "AUTO"})
    f.write_text("{broken")
    check("broken mode file -> AUTO", GM.GameMode(mode_file=f, probe=FakeProbe()).mode == "AUTO")

    u = GM.GameMode(mode_file=TMP / "u.json", platform="linux")
    u.start()
    check("unsupported OS: detector 'unsupported', no thread", u.state()["detector"] == "unsupported" and u.thread is None)
    check("unsupported OS: AUTO never paused", not any(u.step() for _ in range(5)))
    check("unsupported OS: ON is paused", u.set_mode("ON")["paused"] and u.set_mode("AUTO")["paused"] is False)
    w = GM.GameMode(mode_file=TMP / "w.json", platform="win32")       # the real probe can't work on the box
    for _ in range(4):
        w.step()
    check("probe error -> detector 'error: ...', counted as no game", w.state()["detector"].startswith("error:") and not w.paused)


# ---------------------------------------------------------------------------
class FakeLive:
    mode = "mock"

    def __init__(self):
        self.snaps = 0

    def cameras_merged(self):
        return [{"id": "kitchen", "name": "Kitchen", "indoor": True, "unifi_id": "u1", "online": True}]

    def snapshot(self, uid, hq=False, package=False):
        from PIL import Image
        self.snaps += 1
        buf = io.BytesIO()
        Image.new("RGB", (64, 36), (90, 90, 90)).save(buf, "PNG")
        return buf.getvalue(), "image/png"


class FakeModels:
    def __init__(self, folder):
        import numpy as np
        self.np, self.provider, self.adapter, self.depth_name, self.providers = np, "CPU", "CPU", "fake", ["CPUExecutionProvider"]
        self.calls = 0

    def detect(self, img):
        self.calls += 1
        return []

    def depth_map(self, img):
        self.calls += 1


def test_perception():
    import perception as P
    P.find_models_dir = lambda: TMP
    P.Models = FakeModels
    live = FakeLive()
    faces_file = TMP / "faces.json"
    r = P.Reality(live, lambda: [], lambda *a: None, approx_file=TMP / "approx.json", faces_file=faces_file)
    r.enabled = True
    r.faces.load_models = lambda *a: None

    def fake_process(cam, img, cached=None):          # stands in for YOLO + depth + faces + auto-calibration
        r.models.detect(img)
        r.models.depth_map(img)
        now = time.time()
        with r.lock:
            r.track_people(cam["id"], [{"cls": "person", "x": 10.0, "y": 5.0, "conf": 0.9}, {"cls": "cat", "x": 3.0, "y": 4.0, "conf": 0.8}], now)
            r.cams[cam["id"]] = {"id": cam["id"], "name": cam["name"], "ok": True, "last": now}
            r.frames += 1
            r.last_frame_t = now
    r.process = fake_process
    g = GM.GameMode(mode_file=TMP / "p.json", probe=FakeProbe())
    r.game = g
    r.start()
    check("perception runs while not paused", wait(lambda: live.snaps >= 2 and r.models and r.models.calls >= 4, 8))
    s = r.summary()
    check("summary: paused false, game_mode present", s["paused"] is False and s["game_mode"]["mode"] == "AUTO" and len(s["people"]) == 2)
    g.set_mode("ON")
    time.sleep(0.8)                                    # a picture already on its way finishes
    snaps, calls, frames = live.snaps, r.models.calls, r.frames
    time.sleep(2.5)
    check("paused: no snapshot fetches", live.snaps == snaps)
    check("paused: no model calls, no frames", r.models.calls == calls and r.frames == frames and r.paused_polls > 0)
    s = r.summary()
    check("paused: people kept (frozen, not emptied) + stale flag",
          s["paused"] is True and len(s["people"]) == 2 and s["stale_s"] >= 2.0 and s["game_mode"]["paused"])
    check("paused: faces.json not written", not faces_file.exists())
    g.set_mode("AUTO")
    check("resume: pictures + models start again by themselves", wait(lambda: live.snaps > snaps and r.models.calls > calls, 4))
    check("resume: summary not paused", r.summary()["paused"] is False and r.summary()["stale_s"] is None)


# ---------------------------------------------------------------------------
def test_realism():
    import realism as R
    g = GM.GameMode(mode_file=TMP / "r.json", probe=FakeProbe())
    rz = R.Realism(None)
    rz.game = g
    rz.turn_on()
    check("realism (stub) loads", wait(lambda: rz.state == "ready", 60))
    proc = rz.proc
    out, _ = rz.repaint(_jpeg())
    check("realism repaints before the game", out[:2] == b"\xff\xd8")
    g.set_mode("ON")
    rz.pause()
    check("pause: worker process stopped (GPU memory released), state 'paused'",
          rz.state == "paused" and rz.proc is None and rz.conn is None and not proc.is_alive())
    try:
        rz.repaint(_jpeg())
        check("paused: repaint refused", False)
    except RuntimeError as e:
        check("paused: repaint refused with 'game mode: AI paused'", str(e) == "game mode: AI paused")
    check("paused: turn_on doesn't load", rz.turn_on()["state"] == "paused" and rz.proc is None)
    check("status says game_paused", rz.status()["game_paused"] is True)
    g.set_mode("OFF")
    try:
        rz.repaint(_jpeg())
        check("after the game: first request starts the reload", False)
    except RuntimeError as e:
        check("after the game: first request starts the reload ('loading')", str(e) == "loading")
    check("reloads on demand", wait(lambda: rz.state == "ready", 60))
    out, _ = rz.repaint(_jpeg())
    check("repaints again after the reload", out[:2] == b"\xff\xd8" and rz.proc is not None and rz.proc.pid != proc.pid)
    g.set_mode("ON")
    rz.pause()
    rz.set_furniture(True)
    check("paused: furniture on doesn't load", rz.state == "paused" and rz.proc is None)
    g.set_mode("AUTO")
    rz.set_furniture(True)
    check("after the game: furniture request reloads", wait(lambda: rz.state == "ready", 60))
    rz.turn_off()


def _jpeg():
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (128, 80), (120, 110, 100)).save(buf, "JPEG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
def test_api():
    import protect_events
    import realism as R
    import server
    from http.server import ThreadingHTTPServer

    class Live:
        mode = "mock"
        store = protect_events.TrackStore()

        def status_brief(self):          # v16: /api/status carries the UniFi brief too
            return {"mode": "mock", "configured": True, "connected": True, "disconnected_for_s": 0, "last_error": None, "matched": 0}
    server.LIVE, server.REALITY = Live(), None
    server.REALISM = R.Realism(None)
    server.GAME = GM.GameMode(mode_file=TMP / "api.json", probe=FakeProbe(), on_change=server.on_game_change)
    server.REALISM.game = server.GAME
    server.Handler.log_message = lambda *a: None
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    server.CORS_ORIGINS.update(server.allowed_origins(port))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    q, _ = Live.store.subscribe()
    real = ROOT / "config" / "gamemode.json"
    before = real.read_bytes() if real.exists() else None

    def call(path, body=None, headers=None, raw=None):
        h = {"Content-Type": "application/json"} if (body is not None or raw is not None) else {}
        h.update(headers or {})
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=h, method="POST" if data else "GET")
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")
    try:
        st, s = call("/api/status")
        check("/api/status has game_mode", st == 200 and s["game_mode"]["mode"] == "AUTO" and s["game_mode"]["paused"] is False)
        st, s = call("/api/gamemode")
        check("GET /api/gamemode -> state", st == 200 and set(s) == {"mode", "paused", "reason", "since", "detector"})
        st, s = call("/api/gamemode", {"mode": "ON"})
        check("POST ON -> paused", st == 200 and s["mode"] == "ON" and s["paused"] and s["reason"] == "forced ON")
        ev = q.get(timeout=2)
        check("live events: 'Game mode: AI paused' note (no camera)", ev[0] == "track" and ev[1]["kind"] == "gamemode"
              and ev[1]["text"].startswith("Game mode: AI paused") and not ev[1]["active"] and ev[1]["camera_id"] is None)
        st, s = call("/api/realism/frame", raw=_jpeg(), headers={"Content-Type": "image/jpeg"})
        check(f"realism frame while paused -> 503 'game mode: AI paused' ({st} {s.get('error')})", st == 503 and s["error"] == "game mode: AI paused")
        st, s = call("/api/gamemode", {"mode": "TURBO"})
        check("bad mode -> 400", st == 400 and "mode" in s["error"])
        st, s = call("/api/gamemode", {"nope": 1})
        check("missing mode -> 400", st == 400)
        st, s = call("/api/gamemode", raw=b"mode=ON", headers={"Content-Type": "application/x-www-form-urlencoded"})
        check("not JSON -> 415", st == 415)
        st, s = call("/api/gamemode", {"mode": "OFF"}, headers={"Origin": "http://evil.example"})
        check("other web site -> 403", st == 403 and server.GAME.mode == "ON")
        st, s = call("/api/gamemode", {"mode": "OFF"}, headers={"Origin": server.VERCEL_PREVIEW_ORIGINS[0]})
        check("Vercel preview (GET-only) -> 403 for POST", st == 403 and server.GAME.mode == "ON")
        st, s = call("/api/gamemode", {"mode": "AUTO"})
        ev = q.get(timeout=2)
        check("POST AUTO -> resumed + 'Game mode: AI resumed' note", st == 200 and not s["paused"] and ev[1]["text"] == "Game mode: AI resumed")
        check("notes in /api/events/recent", [t["text"] for t in call("/api/events/recent")[1]["tracks"][:2]]
              == ["Game mode: AI resumed", "Game mode: AI paused (forced ON)"])
        check("mode persisted in the temp file only", json.loads((TMP / "api.json").read_text()) == {"mode": "AUTO"}
              and (real.read_bytes() if real.exists() else None) == before)
    finally:
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    TMP = Path(tempfile.mkdtemp(prefix="hv-game-test-"))
    try:
        for t in (test_decide, test_hysteresis, test_modes, test_perception, test_realism, test_api):
            print(f"-- {t.__name__}")
            t()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("ALL PASSED" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)
