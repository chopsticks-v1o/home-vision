"""
build_vercel_remote.py - makes the files for the password-locked REMOTE view on Vercel (v16).

    python3 tools/build_vercel_remote.py <output folder>        e.g. /workspace/hv-vercel-remote

What goes in:
    public/        the 3D page (web/: index.html, js, css, three.js, the Xbot model, data/walk.json),
                   house.json + cameras.json (for when the home server is offline), config.js (HV_REMOTE = true)
    middleware.js  the password gate (every page and /api/... needs the hv_session cookie)
    api/           login.js, logout.js, hv.js (the JSON proxy to the tunnel) - from deploy/vercel/
    lib/           session.js (cookie), allow.js (the routes the proxy may ask for)
    vercel.json    noindex, same-origin referrer, no-store, CSP; /login and /api/hv/... rewrites
What NEVER goes in: server.py or any Python, .env, config/faces.json, floorplan/*.pdf (the street address),
    screenshots, generated pictures, models. The build checks this at the end and stops if it finds one.
The folder's .vercel/ (the "vercel link" to the project) is kept between builds.
"""
import base64
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "deploy" / "vercel"
PICTURE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".avif", ".heic", ".pdf", ".mp4", ".webm"}
NEVER_NAMES = {".env", "faces.json", "gamemode.json", "approx_poses.json"}
CAM_KEYS = ("id", "name", "indoor", "room", "position", "yaw_deg", "pitch_deg", "roll_deg", "fov_deg", "range_ft",
            "position_guessed")


def fail(msg):
    print("BUILD STOPPED: " + msg)
    sys.exit(1)


def check_walk(path):
    """walk.json must be wall boxes only: no picture, texture or link in it."""
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    if not isinstance(data, dict) or set(data) - {"walls", "shell", "gaps", "kind"}:
        fail(f"{path.name}: unexpected keys {sorted(set(data) - {'walls', 'shell', 'gaps', 'kind'})}")
    if re.search(r"data:|https?://|\.(jpe?g|png|webp)\b|tex|image|snapshot", text, re.I):
        fail(f"{path.name} mentions a picture or texture")


def clean_out(out):
    out.mkdir(parents=True, exist_ok=True)
    for p in out.iterdir():
        if p.name == ".vercel":
            continue                                   # the project link stays
        shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()


def csp(html):
    """Content-Security-Policy: our own files only, + the hash of the one inline script (three.js import map)."""
    hashes = []
    for m in re.finditer(r"<script([^>]*)>(.*?)</script>", html, re.S):
        if "src=" in m.group(1):
            continue
        hashes.append("'sha256-" + base64.b64encode(hashlib.sha256(m.group(2).encode("utf-8")).digest()).decode() + "'")
    return "; ".join([
        "default-src 'self'", "script-src 'self' " + " ".join(hashes), "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data: blob:", "connect-src 'self'", "worker-src 'self' blob:", "font-src 'self'",
        "object-src 'none'", "base-uri 'none'", "frame-ancestors 'none'", "form-action 'self'"])


def scan(out):
    """Last check: nothing picture-like or secret in the folder that gets deployed."""
    bad = []
    for p in out.rglob("*"):
        rel = p.relative_to(out)
        if rel.parts[0] == ".vercel" or not p.is_file():
            continue
        if p.suffix.lower() in PICTURE_EXT or p.name in NEVER_NAMES or p.name.startswith(".") or p.suffix == ".py" \
                or "screenshot" in str(rel).lower() or "floorplan" in str(rel).lower():
            bad.append(str(rel))
    if bad:
        fail("these must never be deployed: " + ", ".join(sorted(bad)))
    public = {str(p.relative_to(out / "public")) for p in (out / "public").rglob("*") if p.is_file()}
    if any(n.split("/")[-1].startswith("login") or n == "favicon.ico" for n in public):
        fail("a public file starts with 'login' - it would skip the password gate")


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    out = Path(sys.argv[1]).resolve()
    if out == ROOT or ROOT in out.parents:
        fail("the output folder must be outside the repo")
    clean_out(out)

    pub = out / "public"
    shutil.copytree(ROOT / "web", pub, ignore=shutil.ignore_patterns("__pycache__", ".*", "*.map"))
    check_walk(pub / "data" / "walk.json")

    # for when the home server is offline: the plain floor plan + camera spots (no UniFi ids, no notes)
    house = json.loads((ROOT / "floorplan" / "house.json").read_text(encoding="utf-8"))
    (pub / "house.json").write_text(json.dumps(house), encoding="utf-8")
    cams = json.loads((ROOT / "config" / "cameras.json").read_text(encoding="utf-8"))
    cams = {"cameras": [{**{k: c[k] for k in CAM_KEYS if k in c}, "unifi_id": None} for c in cams["cameras"]]}
    (pub / "cameras.json").write_text(json.dumps(cams), encoding="utf-8")

    (pub / "config.js").write_text(
        "// REMOTE view (v16): JSON through /api/hv/..., no pictures of any kind.\nwindow.HV_REMOTE = true;\n",
        encoding="utf-8")
    html = (pub / "index.html").read_text(encoding="utf-8")
    html = html.replace('<meta charset="utf-8">',
                        '<meta charset="utf-8">\n  <meta name="robots" content="noindex, nofollow">', 1)
    if '<script type="module" src="js/main.js"></script>' not in html:
        fail("index.html: main.js script tag not found")
    html = html.replace('<script type="module" src="js/main.js"></script>',
                        '<script src="config.js"></script>\n  <script type="module" src="js/main.js"></script>', 1)
    (pub / "index.html").write_text(html, encoding="utf-8")

    shutil.copy2(SRC / "middleware.js", out / "middleware.js")
    shutil.copy2(SRC / "package.json", out / "package.json")
    shutil.copytree(SRC / "api", out / "api")
    shutil.copytree(SRC / "lib", out / "lib")

    common = [{"key": "X-Robots-Tag", "value": "noindex, nofollow"}, {"key": "Referrer-Policy", "value": "same-origin"},
              {"key": "X-Content-Type-Options", "value": "nosniff"}, {"key": "X-Frame-Options", "value": "DENY"},
              {"key": "Permissions-Policy", "value": "camera=(), microphone=(), geolocation=()"},
              {"key": "Strict-Transport-Security", "value": "max-age=31536000"},
              {"key": "Content-Security-Policy", "value": csp(html)}]
    vercel = {
        "framework": None,
        "outputDirectory": "public",
        "cleanUrls": False,
        "trailingSlash": False,
        "rewrites": [{"source": "/login", "destination": "/api/login"},
                     {"source": "/api/hv/:path*", "destination": "/api/hv?p=:path*"}],
        "headers": [{"source": "/(.*)", "headers": common},
                    {"source": "/((?!vendor/).*)", "headers": [{"key": "Cache-Control", "value": "no-store"}]}],
    }
    (out / "vercel.json").write_text(json.dumps(vercel, indent=2), encoding="utf-8")
    scan(out)
    n = sum(1 for p in out.rglob("*") if p.is_file() and ".vercel" not in p.parts)
    print(f"remote view files -> {out}  ({n} files)")


if __name__ == "__main__":
    main()
