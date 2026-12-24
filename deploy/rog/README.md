# Home Vision on the ROG-G14 + remote view (v16)

The AI server runs on the ROG-G14 laptop (RTX 3060 6 GB, Python 3.12, onnxruntime-directml).
A Cloudflare quick tunnel lets the password-locked Vercel page ask it for **JSON only**
(3D house, cameras, people / pets, status, game mode). **No picture of any kind ever goes out.**

```
phone / browser --password--> Vercel page --/api/hv/...--> Cloudflare tunnel --> 127.0.0.1:8091 (remote listener)
                                                 (adds the secret token)                      JSON only, token checked
this laptop's own page -------------------------------------------------------> 127.0.0.1:8090 (normal page, pictures)
```

## Once

1. Put the code in `C:\home-vision` (models in `C:\home-vision\models`, your `.env` with the UniFi settings).
2. Put `cloudflared.exe` in `C:\home-vision\bin\` (from Cloudflare's GitHub releases page).
3. Make the remote token (never shown on screen):

   ```
   powershell -ExecutionPolicy Bypass -File C:\home-vision\deploy\rog\new_token.ps1 -Copy
   ```

   It is now in `.env` and on the clipboard. Paste it into the Vercel project as `HV_REMOTE_TOKEN`
   (Settings -> Environment Variables, Production), then clear the clipboard.
4. In Vercel also set `HV_PASSWORD` (the page password) and `HV_SESSION_SECRET` (any long random text,
   at least 32 characters). Without them the page answers 503 "not configured".

## Every time

```
powershell -ExecutionPolicy Bypass -File C:\home-vision\deploy\rog\start_hv.ps1     # start (safe to run twice)
powershell -ExecutionPolicy Bypass -File C:\home-vision\deploy\rog\status_hv.ps1    # running? tunnel URL age? health?
powershell -ExecutionPolicy Bypass -File C:\home-vision\deploy\rog\stop_hv.ps1      # stop (only our two processes)
```

A quick tunnel gets a **new random address every start**. `start_hv.ps1` writes it to `run\tunnel_url.txt`.
Give it to the box and run there:

```
VERCEL_TOKEN=... tools/update_tunnel.sh https://<words>.trycloudflare.com
```

That rebuilds the page, sets `HV_TUNNEL_URL` in Vercel and deploys. Until then the page says **AI offline**
and shows the plain house with DEMO people.

## What start_hv.ps1 sets

Fixed (the tunnel depends on them): `HV_HOST=127.0.0.1`, `PORT=8090`, `HV_REMOTE_PORT=8091`.

Defaults for a 6 GB laptop GPU (a line with the same name in `.env` wins):

| setting | value | why |
| --- | --- | --- |
| `HV_GPU_NAME` | `3060` | DirectML picks the NVIDIA card, not the built-in Radeon |
| `HV_MODELS` | `C:\home-vision\models` | where the .onnx files are |
| `HV_REALISM` | `0` | AI REALISM / AI FURNITURE (the diffusion model) never load: not enough VRAM next to perception, and their pictures can't go remote anyway |
| `HV_PERCEPTION_MAX` | `8` | at most 8 indoor cameras in the round (default 16) |
| `HV_PERCEPTION_FPS` | `3` | 3 pictures a second for the whole house (default 5) |
| `HV_DEPTH_EVERY` | `3` | depth model on every 3rd picture of a camera (default 2) - depth is the heaviest model |
| `HV_AUTOCAL_REPEAT_MIN` | `60` | re-solve unlocked camera poses every hour (default 30 min) |

Logs: `run\server.log`, `run\server.err`, `run\cloudflared.log`. PIDs: `run\server.pid`, `run\cloudflared.pid`.

## Safety notes

- The tunnel points at **8091**, never 8090. If it ever points at 8090 by mistake, the normal listener refuses
  every request that carries Cloudflare / proxy headers (403).
- The remote listener needs the token on every request, answers only a short list of GET routes, and drops
  anything that looks like a picture, a link or a secret. Check what it sends with
  `http://127.0.0.1:8090/api/status` -> `remote`, and `py -3.12 tools\test_remote.py`.
- Never deploy `floorplan\*.pdf` (it has the street address); the Vercel build refuses picture / PDF files.
