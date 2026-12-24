"""
test_events.py - quick self-tests for protect_events.py (no network, no console needed).

Run it:   python3 tools/test_events.py        (Windows: py -3.12 tools\\test_events.py)

Checks the hand-made WebSocket (pieces, big messages, ping/pong, close) and how
Protect events become tracks (several types, partial updates, sensors ignored, expiry).
"""
import socket
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import protect_events as pe  # noqa: E402

failures = 0


def check(what, ok):
    global failures
    print(("ok   " if ok else "FAIL ") + what)
    failures += not ok


def test_websocket():
    a, b = socket.socketpair()
    srv = pe.WSConn(a, is_client=False)
    cli = pe.WSConn(b, is_client=True)
    # A message in two pieces, with a ping squeezed in between.
    a.sendall(bytes([0x01, 3]) + b"hel")
    a.sendall(bytes([0x89, 2]) + b"hi")
    a.sendall(bytes([0x80, 2]) + b"lo")
    check("fragmented message is glued back together", cli.recv_message(1) == "hello")
    check("ping is answered with a pong", srv._read_frame() == (True, pe.OP_PONG, b"hi"))
    big = "x" * 70000
    srv.send_text(big)
    check("64-bit length message", cli.recv_message(1) == big)
    mid = "y" * 300
    srv.send_text(mid)
    check("16-bit length message", cli.recv_message(1) == mid)
    cli.send_text("masked hello")
    check("client frames are masked and unmask correctly", srv.recv_message(1) == "masked hello")
    check("nothing waiting -> None", cli.recv_message(0.2) is None)
    srv.send(pe.OP_CLOSE, struct.pack("!H", 1000))
    try:
        cli.recv_message(1)
        check("close frame ends the connection", False)
    except pe.WSClosed:
        check("close frame ends the connection", True)


def test_tracks():
    st = pe.TrackStore(expire_s=1)
    st.camera_lookup = lambda d: ("[IC06] Kitchen", "ic06_kitchen") if d == "cam1" else (None, None)
    st.handle_message({"type": "add", "item": {"id": "e1", "modelKey": "event", "type": "smartDetectZone",
                                               "start": 1, "end": None, "device": "cam1",
                                               "smartDetectTypes": ["person", "vehicle"]}})
    check("one event with 2 types -> 2 tracks", sorted(t["id"] for t in st.snapshot()) == ["e1:person", "e1:vehicle"])
    check("camera name + config id filled in", st.snapshot()[0]["config_cam_id"] == "ic06_kitchen")
    st.handle_message({"type": "update", "item": {"id": "e1", "smartDetectTypes": ["person", "vehicle", "face"]}})
    check("partial update merges by id (adds face)", len(st.snapshot()) == 3)
    st.handle_message({"type": "update", "item": {"id": "e1", "end": 5}})
    check("update with end -> all its tracks end", len(st.snapshot()) == 0)
    check("sensor event ignored", st.handle_message({"type": "add", "item": {
        "id": "s1", "modelKey": "event", "type": "sensorOpened", "start": 1, "device": "x"}}) == [])
    check("junk ignored without crashing",
          st.handle_message("nope") == [] and st.handle_message({"type": "add"}) == []
          and st.handle_message({"type": "remove", "item": {"id": "z"}}) == [])
    st.handle_message({"type": "add", "item": {"id": "e2", "modelKey": "event", "type": "smartAudioDetect",
                                               "start": 1, "device": "cam1", "smartDetectTypes": ["alrmBark"]}})
    st.handle_message({"type": "add", "item": {"id": "e3", "modelKey": "event", "type": "ring", "start": 1, "device": "cam1"}})
    check("audio events dropped, ring kept", sorted(t["kind"] for t in st.snapshot()) == ["ring"])
    time.sleep(1.2)
    st.expire()
    check("tracks with no end expire", len(st.snapshot()) == 0)
    check("recent list keeps them", len(st.recent_list()) == 4)   # e1 x3, e3 (audio e2 dropped)


if __name__ == "__main__":
    test_websocket()
    test_tracks()
    print("ALL PASSED" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)
