"""
realism.py - "AI REALISM" for Walk mode (v7, SDXS in v8).

The browser sends the frame it just drew (a JPEG). A small one-step diffusion model repaints
it to look like a real photo and we send it back. Default model (v8): SDXS-512-DreamShaper
(IDKiro, openrail++ licence - commercial use allowed), ~0.3B UNet + a 5 MB TAESD decoder, with
its sketch ControlNet fed by an edge map of the frame (Sobel), so walls, furniture and people
stay where they are. Fallback: SD-Turbo (HV_REALISM_MODEL_KIND=sdturbo, non-commercial licence).
Both are ONNX files in the models folder; export recipe in tools/export_sdxs_onnx.py.

* img2img, ONE denoising step, with the SAME noise every time, so walls, furniture and people
  stay where they are and the picture doesn't flicker. Three strengths (the browser picks):
  low (t=249, close to the 3D view), med (t=332, default), high (t=499, more "photo", but it
  starts inventing things).
* Runs on the RX 9070 XT with ONNX Runtime DirectML (adapter picked by name, never the iGPU).
  No CUDA code anywhere.
* Runs in its OWN worker process, started when you switch it on (POST /api/realism/on) and
  stopped when you switch it off (POST /api/realism/off) - stopping the process gives every
  byte of GPU memory back. If the GPU gives up (e.g. other apps filled the VRAM), only that
  worker dies; the perception worker in server.py keeps running.
* Frames are camera-derived (they can contain the dots), so they're treated like footage:
  they only live in memory for one request. Nothing is written to disk or sent anywhere.
* AI FURNITURE: the same model, at low priority, turns each tracked furniture item's crop from
  its camera picture into a clean, realistic texture (a per-class prompt, e.g. "grey fabric
  couch"). Kept in RAM per furniture id, redone only when the item was seen again after
  3 minutes. Served to the page as a texture for the furniture proxy.

Env:  HV_REALISM_MODEL  folder (default <models>/sd-turbo)
      HV_REALISM_SIZE   "512x320" (multiples of 64; bigger = more GPU memory - 640x384 needs ~5.5 GB)
      HV_REALISM_LEVEL  low | med | high (default med)
      HV_REALISM_PROMPT the look
      HV_REALISM_STUB=1 test mode without a model (just a photo filter) - for the box
"""
import gc
import multiprocessing as mp
import html
import io
import json
import os
import re
import threading
import time
from pathlib import Path

import perception

PROMPT = ("a realistic photograph of a clean modern home interior, soft natural daylight, "
          "photorealistic, sharp focus, real materials, neutral colors, calm, high detail")
LATENT_SCALE = 0.18215
FURN_PROMPTS = {
    "couch": "a realistic photo of a soft fabric sofa, upholstery texture, product photo, clean, soft light",
    "chair": "a realistic photo of a chair, wood and fabric, product photo, clean, soft light",
    "bench": "a realistic photo of a wooden bench, product photo, clean, soft light",
    "bed": "a realistic photo of a made bed with a duvet and pillows, product photo, clean, soft light",
    "dining table": "a realistic photo of a wooden dining table, wood grain, product photo, clean, soft light",
    "tv": "a realistic photo of a flat screen television, black glass screen, product photo, clean",
    "refrigerator": "a realistic photo of a stainless steel refrigerator, product photo, clean",
    "oven": "a realistic photo of a kitchen oven and stove, stainless steel, product photo, clean",
    "microwave": "a realistic photo of a microwave oven, product photo, clean",
    "sink": "a realistic photo of a kitchen sink and counter, product photo, clean",
    "toilet": "a realistic photo of a white ceramic toilet, product photo, clean",
    "potted plant": "a realistic photo of a green potted house plant, product photo, clean, soft light",
}
LEVELS = {"low": 249, "med": 332, "high": 499}     # SD-Turbo trailing timesteps (4, 3 and 2 step schedules)
# SDXS: (how much of the 3D picture's colours/shapes is mixed into the starting noise, ControlNet strength,
#        how much of the picture's own colours are put back afterwards)
SDXS_LEVELS = {"low": (0.5, 1.0, 0.85), "med": (0.3, 0.85, 0.65), "high": (0.0, 0.7, 0.4)}
SDXS_FURN = (0.4, 0.7, 0.85)


# ---------------------------------------------------------------------------
# Minimal CLIP BPE tokenizer (same result as transformers' CLIPTokenizer for normal text)
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class ClipTokenizer:
    PAT = re.compile(r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|[^\s\w]+|_+""", re.IGNORECASE)

    def __init__(self, folder):
        self.vocab = json.loads((Path(folder) / "vocab.json").read_text(encoding="utf-8"))
        lines = (Path(folder) / "merges.txt").read_text(encoding="utf-8").split("\n")[1:49152 - 256 - 2 + 1]
        self.ranks = {tuple(m.split()): i for i, m in enumerate(lines) if m.strip()}
        self.byte_enc = _bytes_to_unicode()
        try:
            pad = json.loads((Path(folder) / "special_tokens_map.json").read_text(encoding="utf-8")).get("pad_token")
            pad = pad.get("content") if isinstance(pad, dict) else pad
            self.pad = 49407 if pad == "<|endoftext|>" else 0
        except (OSError, ValueError):
            self.pad = 0
        self.cache = {}

    def bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        while len(word) > 1:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            best = min(pairs, key=lambda p: self.ranks.get(p, 1e18))
            if best not in self.ranks:
                break
            a, b = best
            new, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new.append(a + b)
                    i += 2
                else:
                    new.append(word[i])
                    i += 1
            word = tuple(new)
        self.cache[token] = word
        return word

    def __call__(self, text, length=77):
        text = re.sub(r"\s+", " ", html.unescape(html.unescape(text))).strip().lower()
        ids = []
        for n, part in enumerate(text.split("!")):    # "!" is an added special token (id 0) in SD 2.x
            if n:
                ids.append(0)
            for tok in self.PAT.findall(part):
                tok = "".join(self.byte_enc[b] for b in tok.encode("utf-8"))
                ids += [self.vocab[p] for p in self.bpe(tok) if p in self.vocab]
        ids = [49406] + ids[:length - 2] + [49407]
        return ids + [self.pad] * (length - len(ids))     # SD 2.x pads with "!" (id 0), SD 1.x with <|endoftext|>


# ---------------------------------------------------------------------------
class Engine:
    """The model itself. Lives inside the worker process only."""

    def __init__(self):
        self.stub = perception.env_on("HV_REALISM_STUB", "0")
        size = os.environ.get("HV_REALISM_SIZE", "512x320").lower().split("x")
        self.w, self.h = (max(64, int(v) // 64 * 64) for v in size)
        self.prompt = os.environ.get("HV_REALISM_PROMPT", PROMPT)
        self.provider = self.adapter = "-"
        self.s = {}
        self.cls_emb = {}
        self.kind = "sdturbo" if os.environ.get("HV_REALISM_MODEL_KIND", "sdxs").lower() in ("sdturbo", "sd-turbo", "turbo") else "sdxs"
        self.name = "SD-Turbo" if self.kind == "sdturbo" else "SDXS-512"

    def folder(self):
        sub = "sd-turbo" if self.kind == "sdturbo" else "sdxs-512-dreamshaper"
        return Path(os.environ.get("HV_REALISM_MODEL") or perception.find_models_dir() / sub)

    def load(self):
        if self.stub:
            time.sleep(0.3)
            self.provider, self.adapter = "stub", "no model (test filter)"
            return
        import numpy as np
        import onnxruntime as ort
        folder = self.folder()
        if not (folder / "unet" / "model.onnx").exists():
            raise FileNotFoundError(f"no {self.name} model in {folder}")
        providers, self.provider, self.adapter = ["CPUExecutionProvider"], "CPU", "CPU"
        if "DmlExecutionProvider" in ort.get_available_providers() and perception.env_on("HV_GPU", "1"):
            want = os.environ.get("HV_GPU_NAME", "9070").lower()
            ads = perception.dxgi_adapters()
            pick = next((a for a in ads if want in a[1].lower()), None) or (max(ads, key=lambda a: a[2]) if ads else None)
            if pick:
                providers = [("DmlExecutionProvider", {"device_id": pick[0]}), "CPUExecutionProvider"]
                self.provider, self.adapter = "DirectML", f"{pick[1]} (DXGI #{pick[0]})"
        lh, lw = self.h // 8, self.w // 8

        def opts(dims):
            so = ort.SessionOptions()
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.log_severity_level = 3
            for k, v in dims.items():           # fixed shapes = much faster on DirectML
                so.add_free_dimension_override_by_name(k, v)
            return so

        # the prompts never change while running: encode them once on the CPU, then drop the text model
        tok = ClipTokenizer(folder / "tokenizer")
        te = ort.InferenceSession(str(folder / "text_encoder" / "model.onnx"),
                                  opts({"textenc_inputids_batch": 1, "textenc_inputids_sequence": 77}),
                                  providers=["CPUExecutionProvider"])

        def encode(text):
            return te.run(["last_hidden_state"], {"input_ids": np.array([tok(text)], dtype=np.int32)})[0].astype(np.float32)
        self.emb = encode(self.prompt)
        self.cls_emb = {k: encode(v) for k, v in FURN_PROMPTS.items()}
        del te
        gc.collect()
        if self.kind == "sdxs":
            self._load_sdxs(ort, np, folder, providers, opts, lh, lw)
            return
        self.s = {
            "enc": ort.InferenceSession(str(folder / "vae_encoder" / "model.onnx"), opts(
                {"vaeenc_sample_batch": 1, "vaeenc_sample_channels": 3, "vaeenc_sample_height": self.h,
                 "vaeenc_sample_width": self.w}), providers=providers),
            "unet": ort.InferenceSession(str(folder / "unet" / "model.onnx"), opts(
                {"unet_sample_batch": 1, "unet_sample_channels": 4, "unet_sample_height": lh, "unet_sample_width": lw,
                 "unet_timestep_batch": 1, "unet_ehs_batch": 1, "unet_ehs_sequence": 77}), providers=providers),
            "dec": ort.InferenceSession(str(folder / "vae_decoder" / "model.onnx"), opts(
                {"vaedec_sample_batch": 1, "vaedec_sample_channels": 4, "vaedec_sample_height": lh,
                 "vaedec_sample_width": lw}), providers=providers),
        }
        if self.s["unet"].get_providers()[0] != "DmlExecutionProvider":
            self.provider, self.adapter = "CPU", "CPU"
        # scheduler: Euler, scaled-linear betas (SD-Turbo's settings), one step from the chosen level
        betas = np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=np.float64) ** 2
        ac = np.cumprod(1 - betas)
        self.sigma = {k: float(((1 - ac[t]) / ac[t]) ** 0.5) for k, t in LEVELS.items()}
        self.noise = np.random.default_rng(7).standard_normal((1, 4, lh, lw)).astype(np.float32)   # fixed = no flicker
        self.np = np
        self._paint(np.zeros((self.h, self.w, 3), np.uint8), "med")     # warm-up (DirectML compiles here)

    def _load_sdxs(self, ort, np, folder, providers, opts, lh, lw):
        self.s = {
            "enc": ort.InferenceSession(str(folder / "vae_encoder" / "model.onnx"),
                                        opts({"enc_h": self.h, "enc_w": self.w}), providers=providers),
            "unet": ort.InferenceSession(str(folder / "unet" / "model.onnx"),
                                         opts({"unet_h": lh, "unet_w": lw, "cond_h": self.h, "cond_w": self.w}), providers=providers),
            "dec": ort.InferenceSession(str(folder / "vae_decoder" / "model.onnx"),
                                        opts({"dec_h": lh, "dec_w": lw}), providers=providers),
        }
        if self.s["unet"].get_providers()[0] != "DmlExecutionProvider":
            self.provider, self.adapter = "CPU", "CPU"
        betas = np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=np.float64) ** 2
        ac = np.cumprod(1 - betas)
        self.sig999 = float(((1 - ac[999]) / ac[999]) ** 0.5)
        self.noise = np.random.default_rng(7).standard_normal((1, 4, lh, lw)).astype(np.float32)   # fixed = no flicker
        self.np = np
        self._paint(np.zeros((self.h, self.w, 3), np.uint8), "med")       # warm-up (DirectML compiles here)

    @staticmethod
    def _edges(arr, np):
        """Sketch for the ControlNet: dark lines on white, from the picture's own edges (Sobel)."""
        from PIL import Image, ImageFilter
        g = np.asarray(Image.fromarray(arr).convert("L").filter(ImageFilter.GaussianBlur(1.2))).astype(np.float32)
        gx = np.zeros_like(g)
        gy = np.zeros_like(g)
        gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
        gy[1:-1, :] = g[2:, :] - g[:-2, :]
        mag = np.hypot(gx, gy)
        mag /= (np.percentile(mag, 97) + 1e-6)
        return (1.0 - np.clip(mag, 0, 1)).astype(np.float32)

    def _paint_sdxs(self, arr, level, emb=None):
        np = self.np
        from PIL import Image, ImageFilter
        a, cs, cm = SDXS_FURN if level == "furn" else SDXS_LEVELS[level]
        lat = self.s["enc"].run(None, {"sample": (arr.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]})[0]
        ln = (lat - lat.mean()) / (lat.std() + 1e-6)
        xin = (self.noise * (1 - a * a) ** 0.5 + ln * a).astype(np.float32)           # unit-variance model input at t=999
        cond = np.repeat(self._edges(arr, np)[None, None], 3, 1)
        eps = self.s["unet"].run(None, {"sample": xin, "timestep": np.array([999.0], np.float32),
                                        "encoder_hidden_states": self.emb if emb is None else emb,
                                        "cond": cond, "scale": np.array([cs], np.float32)})[0]
        x0 = xin * (self.sig999 ** 2 + 1) ** 0.5 - self.sig999 * eps                 # one Euler step, CFG 0
        img = self.s["dec"].run(None, {"latent": x0.astype(np.float32)})[0][0]
        out = ((img.transpose(1, 2, 0) + 1) * 127.5).clip(0, 255)
        if cm > 0:     # put the 3D picture's own broad colours back (the model likes pale rooms)
            blur = lambda im: np.asarray(Image.fromarray(im.astype(np.uint8)).filter(ImageFilter.GaussianBlur(self.w / 20)), np.float32)
            out = (out + cm * (blur(arr) - blur(out))).clip(0, 255)
        return out.astype(np.uint8)

    def _paint(self, arr, level, emb=None):
        if self.kind == "sdxs":
            return self._paint_sdxs(arr, level, emb)
        np = self.np
        t, sig = LEVELS[level], self.sigma[level]
        x = (arr.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
        lat = self.s["enc"].run(None, {"sample": x})[0] * LATENT_SCALE
        lat = lat + self.noise * sig                       # Euler add_noise
        inp = (lat / (sig * sig + 1) ** 0.5).astype(np.float32)
        eps = self.s["unet"].run(None, {"sample": inp, "timestep": np.array([t], np.float32),
                                        "encoder_hidden_states": self.emb if emb is None else emb})[0]
        lat = lat - eps * sig                              # one Euler step to sigma 0 (epsilon model)
        img = self.s["dec"].run(None, {"latent_sample": (lat / LATENT_SCALE).astype(np.float32)})[0][0]
        return ((img.transpose(1, 2, 0) + 1) * 127.5).clip(0, 255).astype(np.uint8)

    def _fit(self, img):
        """Center-crop to our aspect, then resize to w x h."""
        from PIL import Image
        iw, ih = img.size
        want = self.w / self.h
        if iw / ih > want:
            cw = int(ih * want)
            img = img.crop(((iw - cw) // 2, 0, (iw - cw) // 2 + cw, ih))
        elif iw / ih < want:
            ch = int(iw / want)
            img = img.crop((0, (ih - ch) // 2, iw, (ih - ch) // 2 + ch))
        return img.resize((self.w, self.h), Image.BICUBIC)

    def repaint(self, jpeg_bytes, level):
        from PIL import Image, ImageEnhance, ImageFilter
        img = self._fit(Image.open(io.BytesIO(jpeg_bytes)).convert("RGB"))
        if self.stub:
            time.sleep(0.2)
            out = ImageEnhance.Color(img.filter(ImageFilter.SMOOTH_MORE)).enhance(0.6)
            out = Image.blend(out, Image.new("RGB", out.size, (255, 236, 205)), 0.12)
        else:
            import numpy as np
            out = Image.fromarray(self._paint(np.asarray(img), level))
        buf = io.BytesIO()
        out.save(buf, "JPEG", quality=85)
        return buf.getvalue()

    def paint_furniture(self, cls, crop):
        """Camera crop of one furniture item -> clean realistic texture (JPEG, max 256 px)."""
        from PIL import Image, ImageEnhance, ImageFilter
        src = Image.fromarray(crop)
        if self.stub:
            out = ImageEnhance.Color(src.filter(ImageFilter.SMOOTH_MORE)).enhance(0.7)
        else:
            import numpy as np
            # letterbox the crop into the model's fixed frame, paint with the class prompt, cut it back out
            sc = min(self.w / src.width, self.h / src.height)
            cw, ch = max(8, int(src.width * sc)), max(8, int(src.height * sc))
            mean = tuple(int(v) for v in np.asarray(src).reshape(-1, 3).mean(0))
            canvas = Image.new("RGB", (self.w, self.h), mean)
            ox, oy = (self.w - cw) // 2, (self.h - ch) // 2
            canvas.paste(src.resize((cw, ch), Image.BICUBIC), (ox, oy))
            painted = self._paint(np.asarray(canvas), "furn" if self.kind == "sdxs" else "med", self.cls_emb.get(cls))
            out = Image.fromarray(painted).crop((ox, oy, ox + cw, oy + ch))
        out.thumbnail((256, 256))
        buf = io.BytesIO()
        out.save(buf, "JPEG", quality=82)
        return buf.getvalue()


def worker_main(conn):
    """The AI worker process: load, then answer requests until told to quit (or the pipe closes)."""
    eng = Engine()
    t0 = time.time()
    try:
        eng.load()
    except Exception as e:  # noqa: BLE001
        conn.send(("err", f"{type(e).__name__}: {e}"[:300]))
        return
    conn.send(("loaded", {"model": eng.name, "provider": eng.provider, "adapter": eng.adapter, "width": eng.w, "height": eng.h,
                          "stub": eng.stub, "load_s": round(time.time() - t0, 1)}))
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if msg[0] == "quit":
            return
        t = time.perf_counter()
        try:
            out = eng.repaint(msg[1], msg[2]) if msg[0] == "frame" else eng.paint_furniture(msg[1], msg[2])
            conn.send(("ok", out, round((time.perf_counter() - t) * 1000, 1)))
        except Exception as e:  # noqa: BLE001 - a broken GPU session: report and quit (frees the VRAM)
            conn.send(("gpu", f"{type(e).__name__}: {e}"[:300]))
            if not isinstance(e, (OSError, ValueError)):
                return


# ---------------------------------------------------------------------------
class Realism:
    """What server.py talks to. Starts / stops the worker process and keeps the furniture textures."""

    GPU_MSG = "the AI worker stopped (GPU out of memory or busy with other apps) - perception is fine; switch AI off and on to retry"

    def __init__(self, reality=None):
        self.reality = reality              # perception.Reality - source of furniture crops
        self.lock = threading.Lock()        # one request to the worker at a time
        self.state = "off"                  # off | loading | ready | error
        self.error = None
        self.proc = self.conn = None
        self.info = {}
        self.stub = perception.env_on("HV_REALISM_STUB", "0")
        self.level = os.environ.get("HV_REALISM_LEVEL") if os.environ.get("HV_REALISM_LEVEL") in LEVELS else "med"
        self.ms = self.ms_avg = None
        self.frames = 0
        self.furn_on = False
        self.tex = {}                       # furniture id -> {"jpg", "v", "t", "cls"} (RAM only)
        self.furn_ms = None
        self.last_frame = 0.0
        self.gen = 0                        # bumps on every on/off so old threads stop
        self.game = None                    # v14: gamemode.GameMode (server.py)

    # ---- v14 game mode ------------------------------------------------------
    # While a game runs the worker PROCESS is stopped (every byte of its GPU memory goes back) and state
    # says "paused". After the game it is NOT restarted by itself: the next frame / furniture request
    # (or POST /api/realism/on) loads it again ("reload on demand"). Furniture textures stay in RAM.
    def game_paused(self):
        return bool(self.game and self.game.is_paused())

    def pause(self):
        """Game started: stop the worker if it runs (or is loading). Remembers that AI was on."""
        if self.state not in ("ready", "loading"):
            return self.status()
        with self.lock:
            self.gen += 1                   # a load in progress kills its own worker when it finishes
            self._kill(self.proc, self.conn)
            self.proc = self.conn = None
            self.state, self.error = "paused", None
        print("realism: worker stopped for game mode (GPU memory released)", flush=True)
        return self.status()

    def _wake(self):
        """After the game: a request for the AI reloads the worker. True if a reload started."""
        if self.state == "paused" and not self.game_paused():
            self.state = "off"
            self.turn_on()
            return True
        return False

    # ---- on / off ---------------------------------------------------------
    def turn_on(self):
        if self.game_paused():
            with self.lock:
                self.state, self.error = "paused", None
            return self.status()
        with self.lock:
            if self.state in ("ready", "loading"):
                return self.status()
            self.state, self.error = "loading", None
            self.gen += 1
            gen = self.gen
        threading.Thread(target=self._start, args=(gen,), name="realism-load", daemon=True).start()
        return self.status()

    def _start(self, gen):
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=worker_main, args=(child,), name="home-vision-ai", daemon=True)
        proc.start()
        child.close()
        msg = None
        try:
            if parent.poll(300):
                msg = parent.recv()
        except (EOFError, OSError):
            msg = None
        with self.lock:
            if gen != self.gen or self.state != "loading":      # switched off meanwhile
                self._kill(proc, parent)
                return
            if msg and msg[0] == "loaded":
                self.proc, self.conn, self.info = proc, parent, msg[1]
                self.state = "ready"
                print(f"realism: worker ready in {msg[1]['load_s']} s on {msg[1]['provider']} - {msg[1]['adapter']}", flush=True)
            else:
                self._kill(proc, parent)
                self.state, self.error = "error", (msg[1] if msg else "the AI worker didn't start")
                print("realism: could not load -", self.error[:200], flush=True)
                return
        self._start_furn()

    @staticmethod
    def _kill(proc, conn):
        try:
            conn.send(("quit",))
        except (OSError, ValueError, AttributeError):
            pass
        if proc is not None:
            proc.join(3)
            if proc.is_alive():
                proc.terminate()
                proc.join(2)
        if conn is not None:
            conn.close()

    def turn_off(self):
        self.state, self.furn_on = "off", False      # say "off" right away; a request in progress finishes first
        with self.lock:
            self.gen += 1
            self._kill(self.proc, self.conn)
            self.proc = self.conn = None
            self.state, self.error, self.furn_on, self.tex = "off", None, False, {}
        return self.status()

    def set_furniture(self, on):
        self.furn_on = bool(on)
        if self.furn_on:
            if self.state == "paused":
                self._wake()
            elif self.state in ("off", "error"):
                self.turn_on()
            elif self.state == "ready":
                self._start_furn()
        else:
            self.tex = {}
        return self.status()

    def _start_furn(self):
        if self.furn_on and not any(t.name == "realism-furniture" and t.is_alive() for t in threading.enumerate()):
            threading.Thread(target=self._furn_loop, name="realism-furniture", daemon=True).start()

    # ---- talking to the worker (call with self.lock held) ---------------------
    def _ask(self, msg, timeout=60):
        try:
            self.conn.send(msg)
            if not self.conn.poll(timeout):
                raise TimeoutError
            res = self.conn.recv()
        except (EOFError, OSError, TimeoutError, AttributeError):
            res = ("gpu", "worker gone")
        if res[0] == "ok":
            return res[1], res[2]
        if not (self.proc and self.proc.is_alive()) or res[1] == "worker gone" or "onnxruntime" in res[1].lower() or "Dml" in res[1]:
            print("realism: worker failed -", res[1][:200], flush=True)
            self._kill(self.proc, self.conn)
            self.proc = self.conn = None
            self.state, self.error, self.furn_on, self.tex = "error", self.GPU_MSG, False, {}
            raise RuntimeError(self.error)
        raise ValueError(res[1])          # just a bad picture

    def repaint(self, jpeg_bytes, level=None):
        """JPEG in -> JPEG out (memory only). RuntimeError when not ready, ValueError for a bad picture."""
        level = level if level in LEVELS else self.level
        if self.game_paused():
            raise RuntimeError("game mode: AI paused")
        if self._wake():
            raise RuntimeError("loading")
        with self.lock:
            if self.state != "ready":
                raise RuntimeError(self.state if self.state != "error" else self.error)
            self.last_frame = time.time()
            out, ms = self._ask(("frame", jpeg_bytes, level))
            self.ms = ms
            self.ms_avg = round(ms if self.ms_avg is None else self.ms_avg * 0.8 + ms * 0.2, 1)
            self.frames += 1
            return out, ms

    # ---- AI furniture (low priority) -------------------------------------------
    def _furn_loop(self):
        gen = self.gen
        while self.furn_on and self.state == "ready" and gen == self.gen and self.reality is not None:
            time.sleep(1.0)
            try:
                items = self.reality.furniture_crops()
            except Exception:  # noqa: BLE001
                continue
            live = {i[0] for i in items}
            for k in [k for k in self.tex if k not in live]:
                self.tex.pop(k, None)
            todo = [i for i in items if i[0] not in self.tex or i[3] > self.tex[i[0]]["t"] + 180]   # seen again after 3 min -> redo
            if not todo or time.time() - self.last_frame < 0.6:      # the full-frame repaint goes first
                continue
            fid, cls, crop, crop_t = min(todo, key=lambda i: self.tex.get(i[0], {}).get("t", 0))
            if not self.lock.acquire(blocking=False):
                continue
            try:
                if self.state != "ready" or not self.furn_on or gen != self.gen:
                    break
                jpg, ms = self._ask(("furn", cls, crop))
                old = self.tex.get(fid, {})
                self.tex[fid] = {"jpg": jpg, "v": old.get("v", 0) + 1, "t": max(crop_t, time.time()), "cls": cls}
                self.furn_ms = ms
            except RuntimeError:
                break
            except ValueError:
                self.tex[fid] = {"jpg": b"", "v": 0, "t": time.time(), "cls": cls}   # skip this one for a while
            finally:
                self.lock.release()

    def furniture_list(self):
        return {"on": self.furn_on, "items": [{"id": k, "cls": v["cls"], "v": v["v"]} for k, v in list(self.tex.items()) if v["jpg"]]}

    def furniture_jpg(self, fid):
        t = self.tex.get(fid)
        return t and t["jpg"]

    def status(self):
        i = self.info
        return {"state": self.state, "error": self.error, "stub": self.stub, "game_paused": self.game_paused(),
                "model": "stub filter" if self.stub else {"SDXS-512": "SDXS-512-DreamShaper (ONNX, 1 step, edge ControlNet)"}.get(i.get("model"), f'{i.get("model", "SDXS-512")} (ONNX)'),
                "model_short": "stub" if self.stub else i.get("model", "SDXS-512"),
                "provider": i.get("provider", "-"), "adapter": i.get("adapter", "-"),
                "width": i.get("width", 512), "height": i.get("height", 320),
                "worker_pid": self.proc.pid if self.proc else None,
                "level": self.level, "levels": list(LEVELS),
                "ms": self.ms, "ms_avg": self.ms_avg, "load_s": i.get("load_s"), "frames": self.frames,
                "furniture_on": self.furn_on, "furniture_textures": len([t for t in self.tex.values() if t["jpg"]]),
                "furniture_ms": self.furn_ms}
