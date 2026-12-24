"""
protect_events.py - LIVE events from UniFi Protect (who / what the cameras see right now).

How it works, in plain English:
  1. We open a WebSocket to the console:
         wss://UNIFI_HOST/proxy/protect/integration/v1/subscribe/events
     (a WebSocket is a phone call that stays open, so the console can tell us
     about events the moment they happen, instead of us asking again and again).
  2. Protect sends JSON messages like
         {"type": "add",    "item": {"id": "...", "type": "smartDetectZone", "device": "<camera id>",
                                     "start": 1741267544209, "end": null, "smartDetectTypes": ["person"]}}
         {"type": "update", "item": {"id": "...", "end": 1741267554209}}
  3. We turn each one into simple "tracks" the web page understands:
         {"id": "<event id>:person", "kind": "person", "camera_name": "[IC06] Kitchen", "active": true, ...}
  4. server.py streams those tracks to the browser (Server-Sent Events).

Everything here is the Python standard library - the WebSocket client is hand-made
with `socket` + `ssl` (RFC 6455), so there is nothing to pip install.

SECURITY: never print the API key or the request headers. We only LISTEN (read-only).
"""
import base64
import hashlib
import json
import os
import queue
import random
import re
import select
import socket
import ssl
import struct
import threading
import time
from pathlib import Path
from collections import OrderedDict

import placeholder
import unifi

EVENTS_PATH = unifi.API_PREFIX + "/subscribe/events"
EXPIRE_AFTER_S = 60          # an event with no "end" for this long is treated as finished
RECENT_MAX = 100             # how many tracks /api/events/recent remembers

# The event types that come from a CAMERA. Others (sensors, lights, alarm hub...) are ignored.
# Audio detections (smartAudioDetect, "audio:*") are left out on purpose: Chopsticks asked to remove audio.
CAMERA_EVENT_TYPES = {"motion", "smartDetectZone", "smartDetectLine", "smartDetectLoiterZone", "ring"}
SMART_VIDEO_TYPES = {"smartDetectZone", "smartDetectLine", "smartDetectLoiterZone"}


def now_ms():
    return int(time.time() * 1000)


# =============================================================================
# 1) A tiny WebSocket (RFC 6455), client AND server side
# =============================================================================
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"   # magic string from the WebSocket standard
OP_CONT, OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA
MAX_MESSAGE = 16 * 1024 * 1024                      # refuse silly-big messages (16 MB)


class WSClosed(Exception):
    """The WebSocket ended (closed by the other side, network gone, or a protocol error)."""


class WSHandshakeError(Exception):
    """The server didn't agree to become a WebSocket (e.g. HTTP 401 = wrong API key)."""


def accept_key(client_key):
    """The answer a server must give to prove it understood the WebSocket request."""
    digest = hashlib.sha1((client_key + WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _xor_mask(data, mask):
    """Client frames are 'masked': every byte XOR'd with a 4-byte key. Same op un-masks."""
    if not data:
        return data
    n = len(data)
    key = (mask * (n // 4 + 1))[:n]
    return (int.from_bytes(data, "big") ^ int.from_bytes(key, "big")).to_bytes(n, "big")


class WSConn:
    """One open WebSocket. is_client=True masks what we send (clients must)."""

    def __init__(self, sock, is_client, leftover=b""):
        self.sock = sock
        self.is_client = is_client
        self.buf = bytearray(leftover)   # bytes we already read but haven't used yet
        self.send_lock = threading.Lock()
        self.last_rx = time.time()       # last time ANY frame arrived (data, ping or pong)
        self.closed = False

    # ---- sending ------------------------------------------------------------
    def send(self, opcode, payload=b""):
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        head = bytearray([0x80 | opcode])                  # FIN bit + opcode
        mask_bit = 0x80 if self.is_client else 0
        n = len(payload)
        if n < 126:
            head.append(mask_bit | n)
        elif n < 65536:
            head.append(mask_bit | 126)
            head += struct.pack("!H", n)                   # 16-bit length
        else:
            head.append(mask_bit | 127)
            head += struct.pack("!Q", n)                   # 64-bit length
        if self.is_client:
            mask = os.urandom(4)
            head += mask
            payload = _xor_mask(payload, mask)
        with self.send_lock:
            self.sock.sendall(bytes(head) + payload)

    def send_text(self, text):
        self.send(OP_TEXT, text)

    def close(self, code=1000):
        if self.closed:
            return
        self.closed = True
        try:
            self.send(OP_CLOSE, struct.pack("!H", code))
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass

    # ---- receiving ----------------------------------------------------------
    def _recv_exact(self, n):
        while len(self.buf) < n:
            try:
                chunk = self.sock.recv(max(65536, n - len(self.buf)))
            except socket.timeout:
                raise WSClosed("timed out in the middle of a message") from None
            except OSError as e:
                raise WSClosed(f"network error ({type(e).__name__})") from None
            if not chunk:
                raise WSClosed("the other side hung up")
            self.buf += chunk
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def _readable(self, timeout):
        """Is there something to read within `timeout` seconds?"""
        if self.buf:
            return True
        if isinstance(self.sock, ssl.SSLSocket) and self.sock.pending():
            return True
        try:
            r, _, _ = select.select([self.sock], [], [], timeout)
        except (OSError, ValueError):
            raise WSClosed("socket closed") from None
        return bool(r)

    def _read_frame(self):
        b1, b2 = self._recv_exact(2)
        fin = bool(b1 & 0x80)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        n = b2 & 0x7F
        if n == 126:
            n = struct.unpack("!H", self._recv_exact(2))[0]
        elif n == 127:
            n = struct.unpack("!Q", self._recv_exact(8))[0]
        if n > MAX_MESSAGE:
            raise WSClosed("message too big")
        mask = self._recv_exact(4) if masked else None
        payload = self._recv_exact(n) if n else b""
        if mask:
            payload = _xor_mask(payload, mask)
        self.last_rx = time.time()
        return fin, opcode, payload

    def recv_message(self, timeout=1.0):
        """Wait up to `timeout` s for one whole message.
        Returns a str (text) or bytes (binary), or None if nothing arrived.
        Pings are answered automatically. Raises WSClosed when the socket ends."""
        if self.closed:
            raise WSClosed("already closed")
        if not self._readable(timeout):
            return None
        parts, first_op = [], None
        while True:
            fin, opcode, payload = self._read_frame()
            if opcode == OP_PING:
                self.send(OP_PONG, payload)         # "are you there?" -> "yes!"
                if not parts:
                    return None
                continue
            if opcode == OP_PONG:
                if not parts:
                    return None
                continue
            if opcode == OP_CLOSE:
                code = struct.unpack("!H", payload[:2])[0] if len(payload) >= 2 else 1005
                self.close()
                raise WSClosed(f"closed by the other side (code {code})")
            if opcode in (OP_TEXT, OP_BINARY):
                if parts:
                    raise WSClosed("protocol error: new message before the last one finished")
                first_op = opcode
            elif opcode == OP_CONT:
                if not parts and first_op is None:
                    raise WSClosed("protocol error: continuation with nothing to continue")
            else:
                raise WSClosed(f"protocol error: unknown opcode {opcode}")
            parts.append(payload)                   # big messages can come in pieces
            if sum(len(p) for p in parts) > MAX_MESSAGE:
                raise WSClosed("message too big")
            if fin:
                data = b"".join(parts)
                if first_op == OP_TEXT:
                    return data.decode("utf-8", errors="replace")
                return data


def _read_http_head(sock, limit=65536):
    """Read an HTTP header block. Returns (head_bytes, leftover_bytes)."""
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            raise WSHandshakeError("connection closed during handshake")
        data += chunk
        if len(data) > limit:
            raise WSHandshakeError("handshake reply too big")
    head, _, rest = data.partition(b"\r\n\r\n")
    return head, rest


def connect_ws(host, port, path, headers, use_tls, ssl_context=None, timeout=10):
    """Open a WebSocket CLIENT connection and do the RFC 6455 handshake.
    `headers` (like X-API-KEY) are sent but NEVER printed or put in errors."""
    sock = socket.create_connection((host, port), timeout=timeout)
    try:
        if use_tls:
            sock = (ssl_context or ssl.create_default_context()).wrap_socket(sock, server_hostname=host)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        default_port = 443 if use_tls else 80
        host_header = host if port == default_port else f"{host}:{port}"
        lines = [f"GET {path} HTTP/1.1",
                 f"Host: {host_header}",
                 "Upgrade: websocket",
                 "Connection: Upgrade",
                 f"Sec-WebSocket-Key: {key}",
                 "Sec-WebSocket-Version: 13",
                 "User-Agent: HomeVision/2"]
        lines += [f"{k}: {v}" for k, v in headers.items()]
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("utf-8"))

        head, leftover = _read_http_head(sock)
        status_line, *header_lines = head.decode("latin-1").split("\r\n")
        parts = status_line.split(" ", 2)
        code = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        if code != 101:
            # Only the status code: the reply might echo our headers back.
            raise WSHandshakeError(f"server said HTTP {code} instead of switching to WebSocket")
        got = {}
        for line in header_lines:
            k, _, v = line.partition(":")
            got[k.strip().lower()] = v.strip()
        if got.get("upgrade", "").lower() != "websocket":
            raise WSHandshakeError("server did not upgrade to WebSocket")
        if got.get("sec-websocket-accept") != accept_key(key):
            raise WSHandshakeError("server gave the wrong Sec-WebSocket-Accept")
        sock.settimeout(30)      # once a message starts, the rest must arrive within 30 s
        return WSConn(sock, is_client=True, leftover=leftover)
    except BaseException:
        try:
            sock.close()
        except OSError:
            pass
        raise


# =============================================================================
# 2) Protect event  ->  simple "track" for the web page
# =============================================================================
def kinds_for(item):
    """Which kinds of track does this event make? One smart event can be several
    things at once (e.g. a person AND a vehicle), so this returns a list."""
    t = item.get("type")
    types = item.get("smartDetectTypes") or []
    if not isinstance(types, list):
        types = []
    if t == "motion":
        return ["motion"]
    if t == "ring":
        return ["ring"]
    if t in SMART_VIDEO_TYPES:
        kinds = [str(x) for x in types if not str(x).startswith(("audio", "alrm"))]   # never any audio kinds
        return kinds or ["motion"]
    return []


class TrackStore:
    """Remembers events and active tracks, and tells listeners (the browser streams) about changes."""

    def __init__(self, expire_s=EXPIRE_AFTER_S, recent_max=RECENT_MAX):
        self.lock = threading.Lock()
        self.expire_s = expire_s
        self.recent_max = recent_max
        self.raw = OrderedDict()       # event id -> merged Protect event (updates can be partial)
        self.active = {}               # track id -> track (only tracks that haven't ended)
        self.last_seen = {}            # track id -> time.time() of the last message about it
        self.recent = OrderedDict()    # track id -> track (newest last), max recent_max
        self.subscribers = set()       # one queue per open browser stream
        self.camera_lookup = lambda protect_id: (None, None)   # -> (camera name, config cam id)
        self.last_event_time = None
        self.notes = 0                 # Home Vision messages so far (game mode)

    # ---- listeners (Server-Sent Events) ------------------------------------
    def subscribe(self):
        q = queue.Queue(maxsize=2000)
        with self.lock:
            self.subscribers.add(q)
            snap = [dict(t) for t in self.active.values()]
        return q, snap

    def unsubscribe(self, q):
        with self.lock:
            self.subscribers.discard(q)

    def publish(self, event, data):
        with self.lock:
            subs = list(self.subscribers)
        for q in subs:
            try:
                q.put_nowait((event, data))
            except queue.Full:
                pass      # that browser is too slow; it'll get the next snapshot when it reconnects

    def snapshot(self):
        with self.lock:
            return [dict(t) for t in self.active.values()]

    def recent_list(self):
        with self.lock:
            return [dict(t) for t in reversed(self.recent.values())]

    # ---- incoming Protect messages -----------------------------------------
    def handle_message(self, msg, source="unifi"):
        """Feed in one decoded WebSocket message. Unknown stuff is ignored, never a crash."""
        if not isinstance(msg, dict) or msg.get("type") not in ("add", "update"):
            return []
        item = msg.get("item")
        if not isinstance(item, dict) or not item.get("id"):
            return []
        if item.get("modelKey") not in (None, "event"):
            return []
        eid = str(item["id"])
        changed = []
        with self.lock:
            merged = dict(self.raw.get(eid, {}))
            merged.update(item)                       # updates may only carry some fields
            self.raw[eid] = merged
            self.raw.move_to_end(eid)
            while len(self.raw) > 500:
                self.raw.popitem(last=False)

            if merged.get("type") not in CAMERA_EVENT_TYPES or not merged.get("device"):
                return []                             # a sensor / light / etc. - not for us
            self.last_event_time = time.time()
            cam_name, cfg_id = self.camera_lookup(merged["device"])
            end = merged.get("end")
            for kind in kinds_for(merged):
                tid = f"{eid}:{kind}"
                track = {
                    "id": tid,
                    "event_id": eid,
                    "camera_id": merged["device"],
                    "camera_name": cam_name,
                    "config_cam_id": cfg_id,
                    "kind": kind,
                    "event_type": merged.get("type"),
                    "start": merged.get("start") or now_ms(),
                    "end": end,
                    "active": end is None,
                    "source": source,
                }
                changed.append(self._save(track))
            if end is not None:
                # The whole event is over: end every track that came from it.
                for tid, t in list(self.active.items()):
                    if t["event_id"] == eid and t["active"]:
                        t = dict(t, end=end, active=False)
                        changed.append(self._save(t))
        for t in changed:
            self.publish("track", t)
        return changed

    def _save(self, track):
        """Store a track (caller holds the lock). Returns a copy to publish."""
        tid = track["id"]
        if track["active"]:
            self.active[tid] = track
            self.last_seen[tid] = time.time()
        else:
            self.active.pop(tid, None)
            self.last_seen.pop(tid, None)
        self.recent[tid] = track
        self.recent.move_to_end(tid)
        while len(self.recent) > self.recent_max:
            self.recent.popitem(last=False)
        return dict(track)

    def note(self, kind, text):
        """A Home Vision message in the LIVE EVENTS list (v14: game mode paused / resumed). Never active,
        no camera, so it makes no marker on the map. Same stream + recent list as the detections."""
        t = now_ms()
        with self.lock:
            self.notes += 1
            track = self._save({"id": f"hv-{kind}-{self.notes}", "event_id": None, "camera_id": None, "camera_name": None,
                                "config_cam_id": None, "kind": kind, "text": str(text)[:120], "event_type": "system",
                                "start": t, "end": t, "active": False, "source": "home-vision"})
        self.publish("track", track)
        return track

    def expire(self):
        """Tracks that never got an 'end' are finished after EXPIRE_AFTER_S seconds."""
        cutoff = time.time() - self.expire_s
        ended = []
        with self.lock:
            for tid, t in list(self.active.items()):
                if self.last_seen.get(tid, 0) < cutoff:
                    ended.append(self._save(dict(t, end=now_ms(), active=False, expired=True)))
        for t in ended:
            self.publish("track", t)

    def relabel(self):
        """Camera names changed (we just matched cameras) - fix names on active tracks."""
        with self.lock:
            for t in self.active.values():
                t["camera_name"], t["config_cam_id"] = self.camera_lookup(t["camera_id"])


# =============================================================================
# 3) The background thread that listens to UniFi Protect
# =============================================================================
class EventListener:
    """Keeps a WebSocket to Protect open forever: if it drops, wait a bit and reconnect
    (1 s, 2 s, 4 s ... up to 60 s between tries, so we don't hammer the console)."""

    PING_EVERY_S = 30     # we say "are you there?" if it's been quiet this long
    DEAD_AFTER_S = 90     # nothing at all for this long -> reconnect

    def __init__(self, settings, store, on_connect=None):
        self.settings = settings
        self.store = store
        self.on_connect = on_connect
        self.stop_event = threading.Event()
        self.conn = None
        self.status = {"connected": False, "last_error": None, "last_event_time": None,
                       "connected_since": None, "reconnects": 0, "transport": None,
                       "disconnected_since": time.time()}

    def start(self):
        threading.Thread(target=self._run, name="protect-events", daemon=True).start()

    def stop(self):
        self.stop_event.set()
        if self.conn:
            self.conn.close()

    def _targets(self):
        """Where to connect: the normal one, plus plain ws:// on port 80 if allowed."""
        s = self.settings
        out = [("wss" if s.scheme == "https" else "ws", s.port)]
        if s.scheme == "https" and s.ws_fallback_http:
            out.append(("ws", 80))
        return out

    def _connect(self):
        s = self.settings
        last = None
        for transport, port in self._targets():
            try:
                conn = connect_ws(s.host, port, EVENTS_PATH, {"X-API-KEY": s.api_key()},
                                  use_tls=(transport == "wss"), ssl_context=s.ssl_context())
                return conn, transport
            except (OSError, WSHandshakeError, ssl.SSLError) as e:
                last = e
        raise last

    def _run(self):
        backoff = 1
        while not self.stop_event.is_set():
            try:
                self.conn, transport = self._connect()
                self.status.update(connected=True, last_error=None, transport=transport,
                                   connected_since=time.time(), disconnected_since=None)
                backoff = 1
                if self.on_connect:
                    self.on_connect()
                self._listen(self.conn)
            except Exception as e:        # anything at all: note it SAFELY and try again
                self.status["last_error"] = safe_error(e)
            finally:
                if self.conn:
                    self.conn.close()
                    self.conn = None
                if self.status["connected"]:
                    self.status.update(connected=False, disconnected_since=time.time())
            if self.stop_event.wait(backoff):
                break
            self.status["reconnects"] += 1
            backoff = min(backoff * 2, 60)

    def _listen(self, conn):
        last_ping = time.time()
        while not self.stop_event.is_set():
            text = conn.recv_message(timeout=1.0)
            if isinstance(text, str):
                try:
                    msg = json.loads(text)
                except ValueError:
                    continue          # not JSON - ignore it
                if isinstance(msg, dict):
                    self.store.handle_message(msg, "unifi")
                    self.status["last_event_time"] = time.time()
            quiet = time.time() - conn.last_rx
            if quiet > self.DEAD_AFTER_S:
                raise WSClosed(f"no data for {self.DEAD_AFTER_S} s")
            if quiet > self.PING_EVERY_S and time.time() - last_ping > self.PING_EVERY_S:
                conn.send(OP_PING, b"hv")
                last_ping = time.time()


def safe_error(e):
    """A short error message that can't contain secrets (no headers, no URLs)."""
    if isinstance(e, (WSClosed, WSHandshakeError, unifi.UniFiError)):
        return f"{type(e).__name__}: {e}"
    if isinstance(e, ssl.SSLError):
        return f"TLS error ({getattr(e, 'reason', None) or type(e).__name__})"
    if isinstance(e, OSError):
        return f"network error: {e.strerror or type(e).__name__}"
    return type(e).__name__


# =============================================================================
# 4) Pretend events (for tools/mock_protect.py and MOCK_EVENTS=1)
# =============================================================================
def fake_protect_id(name):
    """A stable 24-hex-digit id (like Protect uses) made from a camera name."""
    return hashlib.md5(name.encode("utf-8")).hexdigest()[:24]


class MockEventMaker:
    """Makes realistic Protect event messages ("add" then "update" with an end time).
    cameras = list of (protect id, name). Call tick() a few times a second."""

    def __init__(self, cameras, seed=None):
        self.cameras = list(cameras)
        self.rng = random.Random(seed)
        self.pending = []                       # [(due time ms, message)]
        self.next_add = now_ms() + 500

    def _new_id(self):
        return "%024x" % self.rng.getrandbits(96)

    def _pick_kinds(self, name):
        outdoor = "[OC" in name
        doorbell = "doorb" in name.lower()
        r = self.rng.random()
        if doorbell and r < 0.25:
            return "ring", []
        if r < 0.30:
            return "motion", []
        options = ["person"] * 5 + ["animal"] * 2 + (["vehicle"] * 3 + ["package"] if outdoor else [])
        types = [self.rng.choice(options)]
        if outdoor and self.rng.random() < 0.15:
            types = ["person", "vehicle"]        # one event, two things -> two tracks
        return self.rng.choice(["smartDetectZone"] * 4 + ["smartDetectLine", "smartDetectLoiterZone"]), types

    def tick(self):
        out = []
        t = now_ms()
        if self.cameras and t >= self.next_add:
            self.next_add = t + self.rng.randint(1000, 3000)
            cam_id, name = self.rng.choice(self.cameras)
            etype, types = self._pick_kinds(name)
            eid = self._new_id()
            item = {"id": eid, "modelKey": "event", "type": etype, "start": t, "end": None, "device": cam_id}
            if etype.startswith("smartDetect"):
                item["smartDetectTypes"] = types
            out.append({"type": "add", "item": item})
            dur = 1200 if etype == "ring" else self.rng.randint(3000, 12000)
            if etype.startswith("smartDetect") and self.rng.random() < 0.15:
                # Partway through, Protect also spots a face -> partial update.
                self.pending.append((t + dur // 2, {"type": "update", "item": {
                    "id": eid, "modelKey": "event", "smartDetectTypes": types + ["face"]}}))
            # About 1 in 25 events never gets its "end" - that tests the 60 s auto-expire.
            if self.rng.random() >= 0.04:
                self.pending.append((t + dur, {"type": "update", "item": {"id": eid, "modelKey": "event", "end": t + dur}}))
            if self.rng.random() < 0.05:
                # Something that ISN'T a camera event - the app must ignore it calmly.
                out.append({"type": "add", "item": {"id": self._new_id(), "modelKey": "event", "type": "sensorOpened",
                                                    "start": t, "end": t, "device": "sensor-" + self._new_id()[:8]}})
        due = [m for when, m in self.pending if when <= t]
        self.pending = [(when, m) for when, m in self.pending if when > t]
        return out + due


# =============================================================================
# 5) The manager server.py uses: cameras + events + status, all in one place
# =============================================================================
class SnapshotError(Exception):
    """A snapshot didn't work. .status = HTTP status for the browser, str() = safe message."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Live:
    CAMERA_REFRESH_S = 300

    def __init__(self, load_config_cameras):
        self.load_config_cameras = load_config_cameras     # function -> list of camera dicts
        self.settings = unifi.Settings()
        if os.environ.get("MOCK_EVENTS") == "1":
            self.mode = "mock"
        elif self.settings.configured:
            self.mode = "unifi"
        else:
            self.mode = "off"
        self.store = TrackStore()
        self.listener = None
        self.cam_lock = threading.Lock()
        self.protect_cams = []
        self.matches = {}
        self.unmatched_config, self.unmatched_protect = [], []
        self.cam_error = None
        self.cam_fetched_at = None
        self._last_status_key = None

    def start(self):
        if self.mode == "unifi":
            self.listener = EventListener(self.settings, self.store, on_connect=self._refresh_cameras_soon)
            self.listener.start()
            threading.Thread(target=self._camera_loop, name="protect-cameras", daemon=True).start()
        elif self.mode == "mock":
            # Pretend every config camera exists in Protect (all online).
            fake = [{"id": fake_protect_id(c["name"]), "name": c["name"], "state": "CONNECTED"}
                    for c in self.load_config_cameras()]
            self._set_cameras(fake)
            threading.Thread(target=self._mock_loop, name="mock-events", daemon=True).start()
        threading.Thread(target=self._housekeeping, name="housekeeping", daemon=True).start()

    # ---- cameras ------------------------------------------------------------
    def _set_cameras(self, protect_cams):
        config = self.load_config_cameras()
        matches, um_cfg, um_pro = unifi.match_cameras(config, protect_cams)
        by_protect = {pc.get("id"): (cid, pc.get("name")) for cid, pc in matches.items()}
        names = {pc.get("id"): pc.get("name") for pc in protect_cams}
        with self.cam_lock:
            self.protect_cams = protect_cams
            self.matches = matches
            self.unmatched_config, self.unmatched_protect = um_cfg, um_pro
            self.cam_fetched_at = time.time()
            self.cam_error = None

        def lookup(protect_id):
            cid, name = by_protect.get(protect_id, (None, names.get(protect_id)))
            return name, cid
        self.store.camera_lookup = lookup
        self.store.relabel()

    def _fetch_cameras(self):
        try:
            self._set_cameras(unifi.ProtectClient(self.settings).list_cameras())
            return True
        except unifi.UniFiError as e:
            self.cam_error = str(e)
            return False

    def _camera_loop(self):
        self._wake = threading.Event()
        while True:
            ok = self._fetch_cameras()
            self._wake.wait(self.CAMERA_REFRESH_S if ok else 30)
            self._wake.clear()

    def _refresh_cameras_soon(self):
        if getattr(self, "_wake", None):
            self._wake.set()

    def cameras_merged(self):
        """config/cameras.json + live info from Protect (unifi_id, online)."""
        config = self.load_config_cameras()
        with self.cam_lock:
            matches = dict(self.matches)
        out = []
        for c in config:
            c = dict(c)
            pc = matches.get(c["id"])
            if pc:
                c["unifi_id"] = pc.get("id")
                c["state"] = pc.get("state")
                c["hasPackageCamera"] = bool((pc.get("featureFlags") or {}).get("hasPackageCamera")
                                             or pc.get("hasPackageCamera"))
                c["online"] = pc.get("state") == "CONNECTED"
            else:
                c["state"] = None
                c["online"] = None      # unknown
            c["matched"] = bool(pc)
            out.append(c)
        return out

    # ---- snapshots (the camera "feed" panel) -------------------------------
    SNAPSHOT_ID_OK = re.compile(r"^[A-Za-z0-9]{1,64}$")
    snapshot_gate = threading.BoundedSemaphore(4)    # at most 4 snapshot requests at once

    def find_protect_camera(self, protect_id):
        """The Protect camera with this id, or None. Only ids we already know are
        allowed - so nobody can sneak "../../something" into the UniFi URL."""
        if not isinstance(protect_id, str) or not self.SNAPSHOT_ID_OK.match(protect_id):
            return None
        with self.cam_lock:
            for pc in self.protect_cams:
                if pc.get("id") == protect_id:
                    return pc
        return None

    def snapshot(self, protect_id, hq=False, package=False):
        """Return (picture bytes, content type) for one camera.
        Raises SnapshotError(http status, safe message) if it can't."""
        pc = self.find_protect_camera(protect_id)
        if self.mode == "off":
            raise SnapshotError(503, "unifi not connected")
        if pc is None:
            raise SnapshotError(404, "unknown camera")
        if pc.get("state") not in (None, "CONNECTED"):
            raise SnapshotError(503, "camera offline")
        if not self.snapshot_gate.acquire(timeout=10):
            raise SnapshotError(503, "too many snapshot requests - try again")
        try:
            if self.mode == "mock":
                test_dir = os.environ.get("MOCK_SNAPSHOT_DIR")      # box testing: real-looking sample photos
                if test_dir:
                    files = sorted(p for p in Path(test_dir).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
                    if files:
                        f = files[sum(map(ord, pc.get("name", protect_id))) % len(files)]
                        return f.read_bytes(), "image/png" if f.suffix.lower() == ".png" else "image/jpeg"
                w, h = (960, 540) if hq else (480, 270)
                return placeholder.make_png(pc.get("name", protect_id), w, h), "image/png"
            params = {"highQuality": "true" if hq else "false"}
            if package:
                params["channel"] = "package"
            try:
                return unifi.ProtectClient(self.settings).get_image(f"/cameras/{protect_id}/snapshot", params)
            except unifi.UniFiError as e:
                if e.status == 503:
                    raise SnapshotError(503, "camera offline") from None
                raise SnapshotError(502, str(e)) from None
        finally:
            self.snapshot_gate.release()

    # ---- mock ---------------------------------------------------------------
    def _mock_loop(self):
        with self.cam_lock:
            cams = [(pc["id"], pc["name"]) for pc in self.protect_cams]
        maker = MockEventMaker(cams)
        while True:
            for msg in maker.tick():
                self.store.handle_message(msg, "mock")
            time.sleep(0.2)

    # ---- status -------------------------------------------------------------
    def status(self):
        """Safe to show anywhere: NO api key, NO headers."""
        if self.mode == "mock":
            ev = {"connected": True, "last_error": None, "transport": "in-server mock",
                  "last_event_time": self.store.last_event_time, "disconnected_for_s": 0}
        elif self.listener:
            s = dict(self.listener.status)
            since = s.pop("disconnected_since", None)
            s["disconnected_for_s"] = round(time.time() - since, 1) if since else 0
            ev = s
        else:
            ev = {"connected": False, "last_error": None, "disconnected_for_s": None}
        with self.cam_lock:
            cams = {
                "fetched_at": self.cam_fetched_at,
                "protect_count": len(self.protect_cams),
                "config_count": len(self.load_config_cameras()),
                "matched": len(self.matches),
                "unmatched_config_names": list(self.unmatched_config),
                "unmatched_protect_names": list(self.unmatched_protect),
                "last_error": self.cam_error,
            }
        return {
            "mode": self.mode,                      # "unifi" | "mock" | "off"
            "configured": self.settings.configured or self.mode == "mock",
            "connection": self.settings.public() if self.mode == "unifi" else None,
            "events": ev,
            "cameras": cams,
            "active_tracks": len(self.store.active),
        }

    def status_brief(self):
        s = self.status()
        return {"mode": s["mode"], "configured": s["configured"], "connected": s["events"]["connected"],
                "disconnected_for_s": s["events"].get("disconnected_for_s"),
                "last_error": s["events"].get("last_error"), "matched": s["cameras"]["matched"]}

    def _housekeeping(self):
        """Once a second: expire old tracks, and tell browsers when the status changes."""
        while True:
            time.sleep(1)
            self.store.expire()
            brief = self.status_brief()
            key = (brief["mode"], brief["connected"], brief["last_error"], brief["matched"])
            if key != self._last_status_key:
                self._last_status_key = key
                self.store.publish("status", brief)
