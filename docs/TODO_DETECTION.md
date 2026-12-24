# TODO: real detection (exact positions on the floor plan)

> **Status (v2):** the app is already LIVE with UniFi Protect's *own* detections
> (person / animal / vehicle / ring…, via the events WebSocket – see `protect_events.py`).
> But Protect only says *which camera*, not *where in the room*, so markers are placed
> somewhere in that camera's view wedge.
>
> The plan below would give exact positions, but it needs **video (RTSP)**.
> ⚠️ **Do not build this without the owner's approval.** Right now the app is read-only:
> no RTSP, no video, no snapshots, and `unifi.py` only sends GET requests
> (the old `create_rtsps_stream()` stub was removed on purpose).

```
UniFi cameras --RTSPS--> detector.py --tracks JSON--> WebSocket --> web page
                         (YOLO + ByteTrack + homography)            (ingestTracks)
```

## 1. Get video from the cameras
- (Needs approval!) The Integration API has
  `POST /proxy/protect/integration/v1/cameras/{id}/rtsps-stream` – it's a POST that
  creates a stream, which is why the app doesn't use it today.
- Read frames with OpenCV: `cv2.VideoCapture(rtsps_url)`. Use the **low** quality stream
  if the computer struggles; 5–10 frames/second is plenty.
- **Never print the RTSPS URL** – it has a secret token in it.

## 2. Find people / pets / cars: YOLO exported to ONNX
- `pip install ultralytics` once, then export: `yolo export model=yolo11n.pt format=onnx imgsz=640`
- COCO class ids we care about: `0 person`, `15 cat`, `16 dog` (→ `pet`), `2 car`.
- Keep the `.onnx` file in `models/` (git-ignore it, it's big).

## 3. Run it fast on the Windows AMD box: ONNX Runtime + DirectML (not CUDA!)
- The PC has an AMD GPU, so CUDA won't work. Use DirectML:
  `py -3.12 -m pip install onnxruntime-directml opencv-python numpy`
- ```python
  import onnxruntime as ort
  sess = ort.InferenceSession("models/yolo11n.onnx",
                              providers=["DmlExecutionProvider", "CPUExecutionProvider"])
  ```
- Check `sess.get_providers()` says `DmlExecutionProvider` first, or it's running on the CPU.
- Don't install `onnxruntime` and `onnxruntime-directml` together – they fight.

## 4. Keep the same ID for the same thing: ByteTrack
- YOLO only says "there is a person here" in each frame. ByteTrack links boxes
  frame-to-frame so Person 3 stays Person 3.
- Simple options: the `supervision` package (`sv.ByteTrack()`), or port the ~300-line
  original ByteTrack. One tracker **per camera**.
- Later idea: when the same person is seen by two cameras, merge them (nearby floor points).

## 5. Camera pixels → floor-plan feet: a homography per camera
- A homography is a 3×3 matrix that maps points on the **floor** in the camera picture
  to points on the floor plan.
- For each camera: pick 4+ spots on the floor you can see (corners of rugs, door frames),
  write down their pixel (u, v) and their plan (x, y) in feet, then
  `H, _ = cv2.findHomography(np.array(pixels), np.array(feet))`.
- Use the **bottom-centre** of each box (the feet!) – that point is on the floor.
- Save it in `config/cameras.json` as `"homography": [[...],[...],[...]]`.
- Convert: `cv2.perspectiveTransform(np.array([[[u, v]]], dtype=np.float32), H)`.

## 6. Push tracks to the page
- The old `ws://localhost:8080/ws` plan (`web/js/live.js`) was removed in v2. The page
  now listens to `/api/events/stream` (Server-Sent Events). Easiest: add a new SSE event
  type (e.g. `"positions"`) from `server.py`, and in the page pass it to
  `ingestTracks()` in `web/js/tracks.js` – the demo people already use that.
- Send ~10 messages per second, exactly like the demo makes:
  ```json
  {"t": 1733860000.12,
   "tracks": [{"id": 3, "cls": "person", "x": 41.2, "y": 30.5, "conf": 0.92, "cam": "cam_kitchen"}]}
  ```
  `x`, `y` are feet on the floor plan (same as `floorplan/house.json`).
## Checklist
- [x] `.env` has `UNIFI_HOST` + `UNIFI_API_KEY`; `/api/unifi/status` shows 29 matched
- [x] `unifi_id`s are filled in automatically by camera name
- [ ] fix the guessed camera positions in `config/cameras.json`
- [ ] **owner approves** using RTSP video
- [ ] YOLO ONNX runs with DirectML at 10+ FPS
- [ ] ByteTrack IDs stay stable
- [ ] homography for each camera, checked by walking around
- [ ] WebSocket sends tracks → page shows LIVE
