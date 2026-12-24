# FSD 15 for my house 🏠⚡

A Tesla-FSD-style 3D view of the house: glowing walls traced from the real floor plan,
all 29 cameras with their view wedges, and **live detections from UniFi Protect**
(person, animal, vehicle, package, motion, doorbell ring…) glowing inside the camera
that saw them. No UniFi? It falls back to **demo mode** with pretend people.

## Start it (Windows, MehPC)

Open PowerShell and run:

```powershell
cd W:\home-vision
$env:PORT=8090; py -3.12 server.py
```

Then open **http://localhost:8090**. No `pip install` needed – it's just the Python
standard library (`requirements.txt` is empty on purpose), and three.js is already in
`web/vendor/`, so it works offline. Stop it with `Ctrl+C`.

Linux / macOS: `PORT=8090 python3 server.py`

## Connect to UniFi Protect

1. In UniFi Protect: **Settings → Control Plane → Integrations** → make an API key.
2. Copy `.env.example` to `.env` and fill in `UNIFI_HOST` (your console's IP) and `UNIFI_API_KEY`.
3. Start the server. The pill in the top-left says **UNIFI LIVE** when it's connected.

`.env` is **not committed** (it's in `.gitignore`), the server never serves it, and the
key is never printed or sent to the browser. The app is **read-only**: it only asks for
the camera list and listens to events. No video, no RTSP, no snapshots.

Cameras are linked to Protect **by name** (case and extra spaces don't matter), so the
names in `config/cameras.json` must match the names in Protect. Any name that doesn't
match is listed at http://localhost:8090/api/unifi/status.

### Settings (environment variables or `.env`)

| Name | What it does |
|---|---|
| `PORT` | web page port (default 8080 – we use 8090) |
| `UNIFI_HOST` | console IP, e.g. `192.168.1.1`. Blank = demo mode |
| `UNIFI_API_KEY` | the integration API key (secret!) |
| `UNIFI_SCHEME` | `https` (default) or `http` (http is for the mock) |
| `UNIFI_PORT` | default 443 for https, 80 for http |
| `UNIFI_VERIFY_TLS` | `1` = check the console's certificate (default off: consoles use self-signed certs) |
| `UNIFI_WS_FALLBACK_HTTP` | `1` = if `wss://` fails, also try plain `ws://` on port 80 |
| `MOCK_EVENTS` | `1` = pretend events made inside the server – no UniFi, no network |
| `HV_NO_DOTENV` | `1` = ignore `.env` (used by the tests) |
| `HV_HOST` | address the server listens on (default `127.0.0.1` = this computer only) |
| `HV_NO_AI` | `1` = NO-AI mode: no perception, faces, AI realism or game-mode detector (see below) |
| `HV_REALISM` | `0` = AI REALISM / AI FURNITURE never load (small GPU); their routes answer 503 |
| `HV_REMOTE_PORT` | v16 remote view: second, JSON-only listener for the Cloudflare tunnel (e.g. `8091`; unset = off) |
| `HV_REMOTE_TOKEN` | secret the remote listener wants in `X-HV-Token` (>= 32 chars, or it doesn't start) |

## Try it without cameras

**Quickest:** pretend events inside the server:

```powershell
$env:MOCK_EVENTS=1; $env:PORT=8090; py -3.12 server.py
```

**Like the real thing:** a fake UniFi console in a second window, and point the app at it:

```powershell
# window 1 - the pretend console
py -3.12 tools\mock_protect.py --port 8443

# window 2 - the app
$env:UNIFI_HOST="127.0.0.1"; $env:UNIFI_PORT="8443"; $env:UNIFI_SCHEME="http"; $env:UNIFI_API_KEY="test"
$env:PORT=8090; py -3.12 server.py
```

The mock has the 29 camera names, plus one unknown camera (`[OC] Old Shed Cam`) so
you can see how unmatched names are reported, and one camera pretending to be offline.

**Self-tests:**
`py -3.12 tools\test_events.py` (WebSocket + event logic) and
`py -3.12 tools\smoke_test.py` (starts mock + app on ports 18443 / 18090, checks everything, stops them).

## Run without AI (e.g. on a Mac)

The 3D house, Walk mode, the camera list and UniFi events need only the Python standard library.
`HV_NO_AI=1` switches everything AI off, so the AI packages (numpy, onnxruntime, Pillow, torch) are
never imported – nothing to install:

```bash
cd home-vision
python3 -m venv .venv && source .venv/bin/activate     # optional - there is nothing to pip install
HV_NO_AI=1 HV_HOST=127.0.0.1 PORT=8090 python3 server.py
```

then open http://127.0.0.1:8090. Without a `.env` / UniFi key the cameras show as "not linked"
and the page runs in DEMO mode; add a `.env` (see above) to see live UniFi events and pictures.

In NO-AI mode the REALITY dots, CALIBRATE, ACCURACY, FACES, AI / AI FURN / FSR 4K buttons are greyed
out and GAME MODE is hidden. `/api/status` says `"no_ai": true`, `/api/reality` and `/api/faces` answer
"off" with empty lists, and the realism / face-enroll / auto-calibration endpoints answer
`503 "no AI on this computer"`.
Self-test: `python3 tools/test_no_ai.py` (runs the server with those packages blocked and no `.env`).

## Controls
- Drag = spin, scroll = zoom, right-drag = pan
- **VIEW** (or `V`): orbit → top → chase (follows a demo person; click a name in DEMO PEOPLE)
- **DEMO** (or `D`): pretend people on/off. It says **(AUTO)** until you click it: then it
  switches to DEMO by itself when UniFi isn't set up or has been offline for 10 s.
  `?demo=1` / `?demo=0` in the URL sets it for you.
- **LABELS** (or `L`): hide/show the floating names
- Click a camera (or a LIVE EVENTS row) to fly to that camera
- **Camera feed:** click a camera's icon or its view wedge on the map (or its row in
  CAMERAS) to open its feed panel. It shows a fresh still picture about once a second
  (not video), the camera's online state and what it's detecting right now.
  **HQ** asks for a 1080p+ picture; **PACKAGE CAM** shows only on doorbells that have one.
  `Esc` or ✕ closes it, and pictures stop as soon as it's closed or the tab is hidden.
  Pictures go UniFi → this server → your browser and are **never saved**.

Status pill: **UNIFI LIVE** (connected) · **MOCK** (pretend events) · **DEMO** (pretend people) · **OFFLINE**.

## API (all GET, nothing secret in any answer)
| Endpoint | What it gives |
|---|---|
| `/api/health` | is the server alive |
| `/api/house` | the floor plan |
| `/api/cameras` | `config/cameras.json` + live `unifi_id`, `online`, `state` from Protect |
| `/api/unifi/status` | mode, connected?, last error, matched / unmatched camera names |
| `/api/unifi/cameras` | the camera list straight from your console (names, states) |
| `/api/events/stream` | live detections (Server-Sent Events: `snapshot`, `track`, `status`) |
| `/api/events/recent` | the last 100 detections |
| `/api/cameras/<unifi_id>/snapshot` | one still picture from that camera (`?hq=1` = 1080p+, `?package=1` = package cam). Passed through from Protect's read-only `GET /cameras/{id}/snapshot`, `Cache-Control: no-store`, never saved, at most 4 at once. In `MOCK_EVENTS=1` mode it's a made-up picture |

## Files
| File | What it is |
|---|---|
| `floorplan/house.json` | the floor plan **traced from the real PDF** (feet; north is assumed to be the top). Check it with `py -3.12 tools\check_house.py` |
| `config/cameras.json` | the 29 cameras. **Every position is a GUESS** (`position_guessed: true`) – walk around and fix `position`, `yaw_deg`, `fov_deg`, `range_ft`, then set `position_guessed` to `false` |
| `server.py` | web server + the API above |
| `unifi.py` | read-only UniFi Protect client (camera list, name matching) |
| `protect_events.py` | hand-made WebSocket client, event → track logic, pretend events |
| `tools/mock_protect.py` | a fake UniFi console for testing |
| `web/js/events.js` | draws live detections + the LIVE EVENTS list |
| `web/js/feed.js` | the camera feed panel (pictures about once a second) |
| `placeholder.py` | makes pretend camera pictures for the mock (stdlib only) |
| `web/js/world.js` | floor, walls, door marks, cameras |
| `web/js/demo.js` | the pretend people |
| `assets/generated/` | optional art (floor texture, skybox, icons). Missing files are fine |

## Where things are (positions)
UniFi only tells us *which camera* saw *what* – not exactly *where*. So each detection is
drawn at a spot inside that camera's view wedge. That's why good camera positions matter:
fix them in `config/cameras.json` (feet, x = east, y = south, `yaw_deg` 0 = east, 90 = south).

## Real detection (later)
See [`docs/TODO_DETECTION.md`](docs/TODO_DETECTION.md). It would need video (RTSP), so it
**needs the owner's approval first**.

## Private Vercel preview (optional)
`python3 tools/build_vercel_preview.py` makes a static copy of the page in `../home-vision-vercel/`
(the floor plan + cameras baked in with `unifi_id: null`, no server code, no `.env`, no keys).
It is deployed as a preview of the Vercel project **home-vision**, behind Vercel Authentication
(only your Vercel login can open it), with `noindex`.

On that page the map first looks for this server at **http://localhost:8090** (and then the
address you type in the HOME SERVER box). If it answers, live detections and camera pictures
come **straight from MehPC to your browser**, never through Vercel. Otherwise it's DEMO mode.

For that to work this server allows CORS (read-only GET) from the exact preview URLs listed in
`VERCEL_PREVIEW_ORIGINS` in `server.py` and from localhost. A new Vercel deploy gets a new URL:
add it with `HV_CORS_ORIGINS="https://home-vision-xxxx-mzx-6838s-projects.vercel.app"`.
Chrome/Edge may ask "allow this site to access devices on your local network?" - say Allow.
A LAN address like `http://192.168.x.x:8090` usually won't work from the https preview
(browsers block http "mixed content"), and the server only listens on 127.0.0.1 anyway.

## Remote view (v16, ROG-G14 + Cloudflare tunnel + password page)
The laptop runs the server with a second listener (`HV_REMOTE_PORT=8091`) that answers **JSON only**
(house, cameras, people / pets with heading + name, status, game mode) to requests carrying the secret token.
A Cloudflare quick tunnel points at that port; the password-locked Vercel page (`tools/build_vercel_remote.py`)
asks for it through its own proxy, which adds the token. **No picture of any kind goes out this way** - no
camera snapshots, crops, dots, AI pictures, furniture textures or colours. The normal listener refuses
anything that came through Cloudflare. Steps: [`deploy/rog/README.md`](deploy/rog/README.md).
Tests: `python3 tools/test_remote.py`, `node tools/test_vercel_remote.mjs`.
