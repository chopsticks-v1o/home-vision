"""
build_vercel_preview.py - makes the static files for the PRIVATE Vercel preview.

    python3 tools/build_vercel_preview.py [output folder]     (default: ../home-vision-vercel)

What goes in:  web/ (the page + three.js + Walk mode's data/walk.json), house.json, cameras.json (unifi_id = null),
               config.js (turns on "preview mode"), vercel.json (noindex header).
What NEVER goes in: server.py, unifi.py, protect_events.py, .env, API keys,
               Protect camera ids, snapshots.

In preview mode the page first looks for your Home Vision server on MehPC
(http://localhost:8090, or the address you save in the HOME SERVER box). If it finds
it, live detections + pictures come straight from MehPC. If not -> DEMO mode.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "home-vision-vercel"

# Walk mode's 3D wall boxes come from house.json (no secrets, no address): rebuild them first.
sys.path.insert(0, str(ROOT / "tools"))
import build_walk_data  # noqa: E402
build_walk_data.main()

if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(ROOT / "web", OUT)

# Bake the floor plan and cameras. Protect ids are wiped - they're only
# filled in at runtime by MehPC's server.
house = json.loads((ROOT / "floorplan" / "house.json").read_text(encoding="utf-8"))
(OUT / "house.json").write_text(json.dumps(house), encoding="utf-8")
cams = json.loads((ROOT / "config" / "cameras.json").read_text(encoding="utf-8"))
for c in cams["cameras"]:
    c["unifi_id"] = None
(OUT / "cameras.json").write_text(json.dumps(cams), encoding="utf-8")

(OUT / "config.js").write_text(
    "// Preview mode: look for MehPC's Home Vision server, else DEMO.\nwindow.HV_STATIC = true;\n",
    encoding="utf-8")

html = (OUT / "index.html").read_text(encoding="utf-8")
html = html.replace('<meta charset="utf-8">',
                    '<meta charset="utf-8">\n  <meta name="robots" content="noindex, nofollow">', 1)
html = html.replace('<script type="module" src="js/main.js"></script>',
                    '<script src="config.js"></script>\n  <script type="module" src="js/main.js"></script>', 1)
(OUT / "index.html").write_text(html, encoding="utf-8")

vercel = {
    "cleanUrls": False,
    "rewrites": [{"source": "/api/house", "destination": "/house.json"},
                 {"source": "/api/cameras", "destination": "/cameras.json"}],
    "headers": [{"source": "/(.*)", "headers": [
        {"key": "X-Robots-Tag", "value": "noindex, nofollow"},
        {"key": "Cache-Control", "value": "no-store"},
        {"key": "Referrer-Policy", "value": "no-referrer"}]}],
}
(OUT / "vercel.json").write_text(json.dumps(vercel, indent=2), encoding="utf-8")
print(f"preview files -> {OUT}")
