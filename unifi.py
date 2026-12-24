"""
unifi.py - tiny READ-ONLY client for the UniFi Protect *Integration API*.

Settings come from environment variables (or the .env file next to this script):
    UNIFI_HOST        e.g. 192.168.1.1  (your UniFi console - leave blank to stay in demo mode)
    UNIFI_API_KEY     made in UniFi Protect -> Settings -> Control Plane -> Integrations
    UNIFI_SCHEME      "https" (default) or "http" (http is only for tools/mock_protect.py)
    UNIFI_PORT        optional, e.g. 8443 for the mock. Default: 443 for https, 80 for http
    UNIFI_VERIFY_TLS  optional, "1" to check the TLS certificate (most consoles use a
                      self-signed cert, so the default is OFF)
    HV_NO_DOTENV      optional, "1" = don't read .env at all (handy for testing)

SECURITY RULES (please keep them!):
  * never print / log the API key
  * READ ONLY: this file only ever sends GET requests. No POST / PATCH / DELETE.
  * no video, no RTSP, no snapshots (they need the owner's OK first - see docs/TODO_DETECTION.md)
  * .env is git-ignored and never served by server.py
"""
import json
import os
import ssl
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
API_PREFIX = "/proxy/protect/integration/v1"


def load_dotenv(path=ROOT / ".env"):
    """Tiny .env loader: reads KEY=VALUE lines into os.environ (real env vars win).
    It never prints anything it reads."""
    if os.environ.get("HV_NO_DOTENV") == "1":
        return
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


class UniFiError(Exception):
    """Raised with a SAFE message (no key, no URLs with tokens).
    .status is the HTTP status UniFi answered with (or None if we couldn't reach it)."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class Settings:
    """All the UniFi settings in one place. repr() never shows the key."""

    def __init__(self):
        load_dotenv()
        env = os.environ.get
        self.host = env("UNIFI_HOST", "").strip()
        # People sometimes paste "https://192.168.1.1" - keep just the host part.
        if "://" in self.host:
            self.host = self.host.split("://", 1)[1]
        self.host = self.host.strip("/")
        self.scheme = env("UNIFI_SCHEME", "https").strip().lower() or "https"
        if self.scheme not in ("http", "https"):
            self.scheme = "https"
        default_port = 443 if self.scheme == "https" else 80
        try:
            self.port = int(env("UNIFI_PORT", "") or default_port)
        except ValueError:
            self.port = default_port
        self.verify_tls = env("UNIFI_VERIFY_TLS", "0") == "1"
        self.ws_fallback_http = env("UNIFI_WS_FALLBACK_HTTP", "0") == "1"
        self._api_key = env("UNIFI_API_KEY", "")

    def __repr__(self):  # so printing settings never shows the key
        return f"<Settings host={self.host!r} scheme={self.scheme} port={self.port} configured={self.configured}>"

    @property
    def configured(self):
        return bool(self.host and self._api_key)

    def api_key(self):
        """Only protect_events.py / ProtectClient call this, to put it in a header."""
        return self._api_key

    def base_url(self):
        return f"{self.scheme}://{self.host}:{self.port}"

    def public(self):
        """Safe to show in the browser: no key, just where we connect."""
        return {"host": self.host, "scheme": self.scheme, "port": self.port,
                "verify_tls": self.verify_tls, "api_key_set": bool(self._api_key)}

    def ssl_context(self):
        if self.verify_tls:
            return ssl.create_default_context()
        # UniFi consoles usually have a self-signed certificate, so we skip checking it.
        # This is OK on your own home network, not on the internet.
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx


class ProtectClient:
    def __init__(self, settings=None, timeout=8):
        self.settings = settings or Settings()
        self.timeout = timeout

    def __repr__(self):
        return f"<ProtectClient {self.settings!r}>"

    @property
    def configured(self):
        return self.settings.configured

    def get(self, path):
        """GET {prefix}{path} and return the JSON. The ONLY way we talk to UniFi over HTTP."""
        s = self.settings
        url = s.base_url() + API_PREFIX + path
        req = urllib.request.Request(url, method="GET")
        req.add_header("X-API-KEY", s.api_key())
        req.add_header("Accept", "application/json")
        ctx = s.ssl_context() if s.scheme == "https" else None
        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=ctx) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            # Only the status code - never the headers (they echo our key) or body.
            raise UniFiError(f"UniFi Protect said HTTP {e.code} for GET {path}", e.code) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise UniFiError(f"Could not reach UniFi console ({type(e).__name__})") from None
        except ValueError:
            raise UniFiError(f"UniFi Protect sent something that isn't JSON for GET {path}") from None

    def get_image(self, path, params=None):
        """GET {prefix}{path}?params and return (picture bytes, content type).
        Used for camera snapshots. Still a plain read-only GET. The picture is only
        kept in memory long enough to pass it on to the browser - never saved."""
        s = self.settings
        url = s.base_url() + API_PREFIX + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, method="GET")
        req.add_header("X-API-KEY", s.api_key())
        req.add_header("Accept", "image/jpeg, image/*")
        ctx = s.ssl_context() if s.scheme == "https" else None
        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=ctx) as resp:
                ctype = resp.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
                data = resp.read(20 * 1024 * 1024)        # a snapshot is never bigger than 20 MB
        except urllib.error.HTTPError as e:
            raise UniFiError(f"UniFi Protect said HTTP {e.code} for the snapshot", e.code) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise UniFiError(f"Could not reach UniFi console ({type(e).__name__})") from None
        if not ctype.startswith("image/"):
            raise UniFiError("UniFi Protect did not send a picture", 502)
        return data, ctype

    def list_cameras(self):
        """GET /proxy/protect/integration/v1/cameras -> list of camera dicts."""
        cams = self.get("/cameras")
        return cams if isinstance(cams, list) else []


def norm_name(name):
    """How we compare camera names: trimmed and lower-case. "[IC06] Kitchen " == "[ic06] kitchen"."""
    return " ".join((name or "").replace("\u2019", "'").replace("\u2018", "'").split()).lower()


def match_cameras(config_cams, protect_cams):
    """Match our config/cameras.json cameras to UniFi Protect cameras BY NAME.
    (If you typed a unifi_id into cameras.json yourself, that wins over the name.)

    Returns (matches, unmatched_config, unmatched_protect) where
      matches = {config id: protect camera dict}
    """
    by_name, by_id = {}, {}
    for pc in protect_cams:
        by_name.setdefault(norm_name(pc.get("name")), pc)
        by_id[pc.get("id")] = pc
    matches, unmatched_config, used = {}, [], set()
    for cc in config_cams:
        pc = by_id.get(cc.get("unifi_id")) or by_name.get(norm_name(cc.get("name")))
        if pc:
            matches[cc["id"]] = pc
            used.add(pc.get("id"))
        else:
            unmatched_config.append(cc.get("name"))
    unmatched_protect = [pc.get("name") for pc in protect_cams if pc.get("id") not in used]
    return matches, unmatched_config, unmatched_protect


def cameras_summary():
    """What GET /api/unifi/cameras returns. Safe to show in the browser (no secrets)."""
    client = ProtectClient()
    if not client.settings.host:
        return {"configured": False,
                "note": "UNIFI_HOST is blank, so we are in demo mode. Put UNIFI_HOST and UNIFI_API_KEY in .env to connect."}
    if not client.settings.api_key():
        return {"configured": False, "note": "UNIFI_HOST is set but UNIFI_API_KEY is blank."}
    try:
        cams = client.list_cameras()
    except UniFiError as e:
        return {"configured": True, "ok": False, "error": str(e)}
    keep = ("id", "name", "state", "modelKey", "isMicEnabled", "videoMode")
    return {"configured": True, "ok": True,
            "cameras": [{k: c.get(k) for k in keep if k in c} for c in cams]}


if __name__ == "__main__":
    # Quick manual test:  python3 unifi.py   (prints camera names only - no secrets)
    print(json.dumps(cameras_summary(), indent=2))
