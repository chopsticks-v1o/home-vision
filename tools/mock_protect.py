"""
mock_protect.py - a PRETEND UniFi Protect console, for testing without real cameras.

It answers the same two things Home Vision uses:
    GET /proxy/protect/integration/v1/cameras            -> our 29 camera names (+1 unknown one)
    GET /proxy/protect/integration/v1/subscribe/events   -> WebSocket of fake events every 1-3 s

Run it (plain http/ws, port 8443):
    py -3.12 tools\\mock_protect.py                 (Windows)
    python3 tools/mock_protect.py --port 8443       (Linux / macOS)

Then start the app pointing at it (PowerShell):
    $env:UNIFI_HOST="127.0.0.1"; $env:UNIFI_PORT="8443"; $env:UNIFI_SCHEME="http"; $env:UNIFI_API_KEY="test"
    $env:PORT=8090; py -3.12 server.py

Any X-API-KEY value works, but it must be THERE (like the real console wants).
Want HTTPS? Pass --cert cert.pem --key key.pem (then use UNIFI_SCHEME=https).
"""
import argparse
import json
import ssl
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import placeholder  # noqa: E402
import protect_events as pe  # noqa: E402  (needs the sys.path line above)

PREFIX = "/proxy/protect/integration/v1"
UNKNOWN_NAME = "[OC] Old Shed Cam"          # a camera Home Vision doesn't know -> "unmatched"
OFFLINE_NAME = "[OC] Main Gate Pillar S"     # pretend this one is unplugged


def fake_cameras():
    names = [c["name"] for c in json.loads((ROOT / "config" / "cameras.json").read_text(encoding="utf-8"))["cameras"]]
    names.append(UNKNOWN_NAME)
    return [{"id": pe.fake_protect_id(n), "modelKey": "camera", "name": n,
             "state": "DISCONNECTED" if n == OFFLINE_NAME else "CONNECTED",
             "type": "UVC Fake", "isMicEnabled": False}
            for n in names]


class MockHandler(BaseHTTPRequestHandler):
    server_version = "MockProtect/1"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print("[mock]", fmt % args)          # the mock never sees a real key, but we don't print headers anyway

    def send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.headers.get("X-API-KEY"):
            return self.send_json({"error": "missing X-API-KEY"}, 401)
        if self.path == PREFIX + "/cameras":
            return self.send_json(fake_cameras())
        if self.path == PREFIX + "/subscribe/events":
            return self.websocket()
        path = self.path.split("?", 1)[0]
        if path.startswith(PREFIX + "/cameras/") and path.endswith("/snapshot"):
            return self.snapshot(path[len(PREFIX + "/cameras/"):-len("/snapshot")])
        return self.send_json({"error": "not found (this mock only knows /cameras, /cameras/{id}/snapshot and /subscribe/events)"}, 404)

    def snapshot(self, cam_id):
        """Pretend camera picture (a generated PNG). 503 for the 'unplugged' camera, like real Protect."""
        cam = next((c for c in fake_cameras() if c["id"] == cam_id), None)
        if cam is None:
            return self.send_json({"error": "camera not found"}, 404)
        if cam["state"] != "CONNECTED":
            return self.send_json({"error": "camera offline"}, 503)
        hq = "highQuality=true" in self.path
        data = placeholder.make_png(cam["name"], *((960, 540) if hq else (480, 270)))
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def websocket(self):
        key = self.headers.get("Sec-WebSocket-Key")
        if self.headers.get("Upgrade", "").lower() != "websocket" or not key:
            return self.send_json({"error": "expected a WebSocket upgrade"}, 400)
        self.send_response(101, "Switching Protocols")
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", pe.accept_key(key))
        self.end_headers()
        self.wfile.flush()
        self.close_connection = True

        conn = pe.WSConn(self.connection, is_client=False)
        cams = [(c["id"], c["name"]) for c in fake_cameras() if c["state"] == "CONNECTED"]
        maker = pe.MockEventMaker(cams)
        print("[mock] event stream opened")
        try:
            while True:
                for msg in maker.tick():
                    conn.send_text(json.dumps(msg))
                conn.recv_message(timeout=0.2)     # answers pings, notices when the client leaves
        except (pe.WSClosed, OSError):
            pass
        finally:
            conn.close()
            print("[mock] event stream closed")


def main():
    ap = argparse.ArgumentParser(description="Pretend UniFi Protect console")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--cert", help="TLS certificate .pem (optional, for https/wss)")
    ap.add_argument("--key", help="TLS private key .pem (optional)")
    args = ap.parse_args()

    httpd = ThreadingHTTPServer((args.host, args.port), MockHandler)
    httpd.daemon_threads = True
    scheme = "http"
    if args.cert:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(args.cert, args.key)
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
        scheme = "https"
    print(f"Mock UniFi Protect on {scheme}://{args.host}:{args.port}{PREFIX}  (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye!")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
