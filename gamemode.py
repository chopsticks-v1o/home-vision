"""
gamemode.py - GAME MODE (v14): when a game runs on MehPC, Home Vision gives the GPU back.

Every HV_GAME_POLL_S seconds (default 2.5) a small thread looks at two cheap signals (no admin):
    a) the foreground window covers its whole monitor (fullscreen / borderless) and its program is not
       on the "not a game" list (browsers, video players, explorer, OBS, Home Vision's own python ...)
    b) a running program is on the known-games list, or lives under ...\\steamapps\\common\\ or an
       Epic Games install folder (launchers, web helpers and crash reporters don't count)
AUTO pauses after 2 positive polls in a row (~5 s) and resumes after 3 negative ones (~7.5 s), so an
alt-tab doesn't flap. ON = always paused, OFF = never. The mode is kept in config/gamemode.json
({"mode": ...}, nothing else). Only program base names are ever logged - never window titles.

Windows only (ctypes, stdlib). Anywhere else the detector says "unsupported" and AUTO never pauses.

Env:  HV_GAME_POLL_S    seconds between polls (2.5)
      HV_GAME_ON_POLLS  positive polls in a row before pausing (2)
      HV_GAME_OFF_POLLS negative polls in a row before resuming (3)
      HV_GAME_EXES      extra game program names, comma list (e.g. "witcher3,hades")
      HV_GAME_IGNORE    extra "never a game" names, comma list (added to the defaults)
"""
import fnmatch
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODE_FILE = ROOT / "config" / "gamemode.json"
MODES = ("AUTO", "ON", "OFF")

# names are compared lower-case without ".exe"; "*" wildcards allowed
DEFAULT_GAMES = ("fortniteclient-win64-shipping", "robloxplayerbeta", "minecraft.windows", "cs2",
                 "valorant-win64-shipping", "gta5", "gta5_enhanced", "rocketleague", "r5apex", "overwatch",
                 "eldenring", "cyberpunk2077", "bg3", "bg3_dx11", "league of legends", "dota2", "helldivers2",
                 "marvel-win64-shipping", "cod", "bf2042")
DEFAULT_IGNORE = ("chrome", "msedge", "firefox", "brave", "opera", "opera_gx", "vivaldi", "arc", "explorer",
                  "vlc", "mpc-hc", "mpc-hc64", "mpc-be", "mpc-be64", "potplayer*", "wmplayer", "microsoft.media.player",
                  "video.ui", "mpv", "kodi", "plex*", "netflix", "obs64",
                  "python", "python3", "pythonw", "py", "pyw",          # Home Vision itself
                  "applicationframehost",          # hosts UWP apps (Movies & TV, Netflix app ...)
                  "lockapp", "logonui", "dwm", "*.scr")                 # lock screen / sign-in / screen savers
# never games even when they live in a game folder / match a pattern
HELPERS = ("steam", "steamwebhelper", "steamservice", "steamerrorreporter*", "gameoverlayui*", "epicgameslauncher",
           "epicwebhelper", "unrealcefsubprocess", "crashreport*", "unitycrashhandler*", "*launcher*",
           "wallpaper32", "wallpaper64", "ue4prereqsetup*", "vc_redist*", "dxsetup", "easyanticheat*", "beservice*")


def env_list(name):
    return tuple(x.strip().lower().removesuffix(".exe") for x in os.environ.get(name, "").split(",") if x.strip())


def base_name(path):
    """'C:\\Games\\X\\Bin\\Game.exe' -> 'game' (lower case, no .exe)."""
    return str(path).replace("/", "\\").rsplit("\\", 1)[-1].lower().removesuffix(".exe")


def matches(name, patterns):
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


def game_folder(path):
    """A Steam / Epic install path -> 'steamapps\\common\\<game>' / 'Epic Games\\<game>', else None."""
    parts = str(path).replace("/", "\\").split("\\")
    low = [p.lower() for p in parts]
    for i in range(len(low) - 2):
        if low[i] == "steamapps" and low[i + 1] == "common" and i + 3 < len(low):
            if low[i + 2] in ("steamworks shared", "steamvr", "wallpaper_engine"):
                return None
            return f"steamapps\\common\\{parts[i + 2]}"
        if low[i] == "epic games" and i + 2 < len(low) and low[i + 1] not in ("launcher", "epic online services"):
            return f"Epic Games\\{parts[i + 1]}"
    return None


def classify(path, games=DEFAULT_GAMES, ignore=DEFAULT_IGNORE):
    """One running program (full path or bare name) -> 'running: ...' if it's a game, else None."""
    name = base_name(path)
    if not name or matches(name, HELPERS) or matches(name, ignore):
        return None
    if matches(name, games):
        return f"running: {name}.exe"
    folder = game_folder(path)
    return f"running: {folder}" if folder else None


def decide(fg, procs, games=DEFAULT_GAMES, ignore=DEFAULT_IGNORE):
    """Pure decision (no Windows calls). fg = None or {"exe": path, "fullscreen": bool, "shell": bool};
    procs = full paths (or names) of running programs. -> a reason string when a game runs, else None."""
    if fg and fg.get("fullscreen") and not fg.get("shell") and fg.get("exe"):
        name = base_name(fg["exe"])
        if name and not matches(name, ignore) and not matches(name, HELPERS):
            return f"fullscreen: {name}.exe"
    for p in procs:
        why = classify(p, games, ignore)
        if why:
            return why
    return None


class Hysteresis:
    """Pause after on_after positives in a row, resume after off_after negatives in a row."""

    def __init__(self, on_after=2, off_after=3):
        self.on_after, self.off_after = max(1, on_after), max(1, off_after)
        self.on = False
        self.run = 0          # how many polls in a row disagreed with the current state

    def feed(self, positive):
        self.run = self.run + 1 if bool(positive) != self.on else 0
        if self.run >= (self.off_after if self.on else self.on_after):
            self.on, self.run = not self.on, 0
        return self.on


# ---- Windows probe (ctypes) ---------------------------------------------------------------
def windows_probe():
    """-> (foreground window info or None, list of running program paths). Programs we can't open are skipped."""
    import ctypes
    from ctypes import wintypes as W
    u32, k32 = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32")
    u32.GetForegroundWindow.restype = W.HWND
    u32.GetShellWindow.restype = W.HWND
    u32.GetDesktopWindow.restype = W.HWND
    u32.MonitorFromWindow.restype = W.HANDLE
    u32.MonitorFromWindow.argtypes = (W.HWND, W.DWORD)
    for f in (u32.IsWindowVisible, u32.IsIconic):
        f.argtypes = (W.HWND,)
    u32.GetWindowRect.argtypes = (W.HWND, ctypes.POINTER(W.RECT))
    u32.GetClassNameW.argtypes = (W.HWND, W.LPWSTR, ctypes.c_int)
    u32.GetWindowThreadProcessId.argtypes = (W.HWND, ctypes.POINTER(W.DWORD))
    k32.OpenProcess.restype = W.HANDLE
    k32.OpenProcess.argtypes = (W.DWORD, W.BOOL, W.DWORD)
    k32.QueryFullProcessImageNameW.argtypes = (W.HANDLE, W.DWORD, W.LPWSTR, ctypes.POINTER(W.DWORD))
    k32.CloseHandle.argtypes = (W.HANDLE,)
    k32.K32EnumProcesses.argtypes = (ctypes.POINTER(W.DWORD), W.DWORD, ctypes.POINTER(W.DWORD))

    class MONITORINFO(ctypes.Structure):
        _fields_ = [("cbSize", W.DWORD), ("rcMonitor", W.RECT), ("rcWork", W.RECT), ("dwFlags", W.DWORD)]
    u32.GetMonitorInfoW.argtypes = (W.HANDLE, ctypes.POINTER(MONITORINFO))

    def exe_of(pid):
        h = k32.OpenProcess(0x1000, False, pid)            # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return None
        try:
            buf, n = ctypes.create_unicode_buffer(1024), W.DWORD(1024)
            return buf.value if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)) else None
        finally:
            k32.CloseHandle(h)

    fg = None
    hwnd = u32.GetForegroundWindow()
    if hwnd and u32.IsWindowVisible(hwnd) and not u32.IsIconic(hwnd):
        cls = ctypes.create_unicode_buffer(64)
        u32.GetClassNameW(hwnd, cls, 64)
        shell = hwnd in (u32.GetShellWindow(), u32.GetDesktopWindow()) or cls.value in ("Progman", "WorkerW")
        r, mi = W.RECT(), MONITORINFO()
        mi.cbSize = ctypes.sizeof(MONITORINFO)
        mon = u32.MonitorFromWindow(hwnd, 2)                # MONITOR_DEFAULTTONEAREST
        full = False
        if mon and u32.GetWindowRect(hwnd, ctypes.byref(r)) and u32.GetMonitorInfoW(mon, ctypes.byref(mi)):
            m, s = mi.rcMonitor, 2                          # 2 px slack
            full = r.left <= m.left + s and r.top <= m.top + s and r.right >= m.right - s and r.bottom >= m.bottom - s
        pid = W.DWORD()
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        fg = {"exe": exe_of(pid.value) if pid.value else None, "fullscreen": full, "shell": shell}

    pids, got = (W.DWORD * 4096)(), W.DWORD()
    procs = []
    if k32.K32EnumProcesses(pids, ctypes.sizeof(pids), ctypes.byref(got)):
        for pid in pids[:got.value // ctypes.sizeof(W.DWORD)]:
            if pid:
                p = exe_of(pid)
                if p:
                    procs.append(p)
    return fg, procs


# ---- the manager ------------------------------------------------------------------------------
class GameMode:
    """Owns the mode (AUTO / ON / OFF), the detector thread and the paused flag.
    on_change(paused, reason) is called (from the poll thread or set_mode) whenever paused flips."""

    def __init__(self, mode_file=None, probe=None, platform=None, on_change=None):
        self.mode_file = Path(mode_file) if mode_file else MODE_FILE
        self.supported = (platform or sys.platform) == "win32"
        self.probe = probe or (windows_probe if self.supported else None)
        if probe is not None:
            self.supported = True
        self.poll_s = max(0.5, float(os.environ.get("HV_GAME_POLL_S", "2.5")))
        self.hyst = Hysteresis(int(os.environ.get("HV_GAME_ON_POLLS", "2")), int(os.environ.get("HV_GAME_OFF_POLLS", "3")))
        self.games = DEFAULT_GAMES + env_list("HV_GAME_EXES")
        self.ignore = DEFAULT_IGNORE + env_list("HV_GAME_IGNORE")
        self.on_change = on_change
        self.lock = threading.Lock()
        self.detected = None          # newest positive reason while AUTO is paused / pausing
        self.detector = "ok" if self.supported else "unsupported"
        self.mode = self.load_mode()
        self.paused = self.mode == "ON"
        self.since = time.time()
        self.thread = None

    def load_mode(self):
        try:
            m = json.loads(self.mode_file.read_text(encoding="utf-8")).get("mode")
            return m if m in MODES else "AUTO"
        except (OSError, ValueError, AttributeError):
            return "AUTO"

    def save_mode(self):
        try:
            self.mode_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.mode_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"mode": self.mode}) + "\n", encoding="utf-8")
            tmp.replace(self.mode_file)
        except OSError as e:
            print(f"gamemode: could not save {self.mode_file.name} ({type(e).__name__})", flush=True)

    def reason(self):
        if self.mode == "ON":
            return "forced ON"
        if self.mode == "OFF":
            return None
        return self.detected if self.paused else None

    def _apply(self, paused):
        """Caller holds the lock. Returns (paused, reason) to announce, or None."""
        if paused == self.paused:
            return None
        self.paused, self.since = paused, time.time()
        return paused, self.reason()

    def _announce(self, change):
        if not change:
            return
        print(f"gamemode: AI {'paused (' + str(change[1]) + ')' if change[0] else 'resumed'}", flush=True)
        if self.on_change:
            try:
                self.on_change(*change)
            except Exception as e:  # noqa: BLE001 - a broken listener must not stop the detector
                print(f"gamemode: on_change failed ({type(e).__name__})", flush=True)

    def set_mode(self, mode):
        mode = str(mode).upper()
        if mode not in MODES:
            raise ValueError("mode must be AUTO, ON or OFF")
        with self.lock:
            self.mode = mode
            self.save_mode()
            if mode == "AUTO":           # start from what the detector last saw
                change = self._apply(self.hyst.on and self.supported)
            else:
                change = self._apply(mode == "ON")
        self._announce(change)
        return self.state()

    def step(self):
        """One poll: probe -> decide -> hysteresis -> maybe pause / resume (AUTO only)."""
        why = None
        if self.supported:
            try:
                fg, procs = self.probe()
                why = decide(fg, procs, self.games, self.ignore)
                self.detector = "ok"
            except Exception as e:  # noqa: BLE001 - say what broke (type only), count it as "no game"
                self.detector = f"error: {type(e).__name__}"
        with self.lock:
            on = self.hyst.feed(why is not None)
            if why:
                self.detected = why
            change = self._apply(on) if self.mode == "AUTO" and self.supported else None
        self._announce(change)
        return self.paused

    def is_paused(self):
        return self.paused

    def state(self):
        with self.lock:
            return {"mode": self.mode, "paused": self.paused, "reason": self.reason(),
                    "since": round(self.since, 1), "detector": self.detector}

    def start(self):
        if not self.supported or self.thread:
            return
        self.thread = threading.Thread(target=self._loop, name="gamemode", daemon=True)
        self.thread.start()

    def _loop(self):
        while True:
            self.step()
            time.sleep(self.poll_s)
