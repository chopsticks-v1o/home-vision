"""Make FSD-style art (floor texture, backdrop, person/pet/car icons) with a ~4.8B diffusion model.

MODEL: NVIDIA SANA 1.5 4.8B (Efficient-Large-Model/SANA1.5_4.8B_1024px_diffusers, Apache-2.0).
  4.8B params in bf16 is ~9.6 GB; its Gemma text encoder is ~5 GB. To fit MehPC's 16 GB RX 9070 XT we
  (1) turn every prompt into numbers first, (2) delete the text encoder, (3) only then run the big model.

RUN ON MehPC (Windows 11, Python 3.12, AMD GPU, NOT CUDA). Put the venv + model cache on the MP400 drive:
    py -3.12 -m venv F:\\hv-venv && F:\\hv-venv\\Scripts\\activate
    set HF_HOME=F:\\hf-cache
    pip install torch-directml diffusers transformers accelerate pillow sentencepiece protobuf
    python tools\\gen_assets.py                 (all assets)      |  python tools\\gen_assets.py icon_pet
Device order: HV_DEVICE env (cuda | dml | cpu) -> CUDA/ROCm torch if present -> DirectML -> CPU.
Optional: HV_LORA=<folder> loads your own FSD-style LoRA (see tools/train_lora_README.md).
NOT TESTED YET: the box that wrote this has no GPU. If DirectML chokes on SANA's linear attention,
try the AMD ROCm-on-Windows PyTorch build, or HV_DEVICE=cpu (slow but works, needs ~32 GB RAM).
Outputs -> assets/generated/*.png. The web page falls back to procedural visuals when they're missing.
"""
import gc, os, sys, time
import torch
from PIL import Image, ImageOps

MODEL = os.environ.get("HV_MODEL", "Efficient-Large-Model/SANA1.5_4.8B_1024px_diffusers")
LORA = os.environ.get("HV_LORA")
STEPS = int(os.environ.get("HV_STEPS", "20"))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "generated")

STYLE = ("Tesla FSD visualization style, pure black background, glowing neon blue and white "
         "outline wireframe, minimal, clean line art, soft bloom glow")
# name: (prompt, width, height)   (SANA likes 1024-ish; we shrink afterwards to keep files small)
JOBS = {
    "floor_tex":   ("seamless top-down floor tile, faint glowing blue grid lines on black, minimal, " + STYLE, 1024, 1024),
    "skybox":      ("empty dark night backdrop, very dim deep-blue haze and faint horizon glow, almost black, minimal", 1024, 512),
    "icon_person": ("single standing person icon, front view, centered, " + STYLE, 1024, 1024),
    "icon_pet":    ("single small dog icon, side view, centered, " + STYLE, 1024, 1024),
    "icon_car":    ("single sedan car icon, top-down view, centered, " + STYLE, 1024, 1024),
}

def pick_device():
    want = os.environ.get("HV_DEVICE", "").lower()
    if want in ("cuda", "") and torch.cuda.is_available():   # also true for ROCm builds of PyTorch
        return torch.device("cuda")
    if want in ("dml", ""):
        try:
            import torch_directml  # AMD-friendly path on Windows
            return torch_directml.device()
        except Exception:
            pass
    return torch.device("cpu")

def fsd_grade(img, name):
    """Force the FSD look: black background, blue->white glow. Icons get a transparent background."""
    g = ImageOps.grayscale(img)
    px = sorted(g.getdata())
    lo = px[int(len(px) * (0.55 if name.startswith("icon") else 0.25))]
    hi = px[int(len(px) * 0.995)]
    g = g.point(lambda v: max(0, min(255, int((v - lo) * 255 / max(1, hi - lo)))))
    g = g.point(lambda v: int(v * {"skybox": 0.2, "floor_tex": 0.6}.get(name, 1.0)))
    out = ImageOps.colorize(g, black=(0, 0, 0), mid=(20, 110, 255), white=(210, 235, 255)).convert("RGBA")
    if name.startswith("icon"):
        out.putalpha(g)
    return out

def main(only=None):
    from diffusers import SanaPipeline
    dev = pick_device()
    print("device:", dev, "| model:", MODEL, flush=True)
    jobs = {k: v for k, v in JOBS.items() if not only or k in only}
    os.makedirs(OUT, exist_ok=True)
    dtype = torch.bfloat16
    pipe = SanaPipeline.from_pretrained(MODEL, torch_dtype=dtype)
    pipe.text_encoder.to(dtype)
    pipe.vae.to(dtype)
    if LORA:
        pipe.load_lora_weights(LORA)

    # Step 1: encode all prompts with the text encoder, then throw the encoder away (saves ~5 GB VRAM).
    pipe.text_encoder.to(dev)
    enc = {}
    for name, (prompt, _, _) in jobs.items():
        with torch.no_grad():
            enc[name] = [t.cpu() if torch.is_tensor(t) else t for t in pipe.encode_prompt(
                prompt, do_classifier_free_guidance=True, device=dev)]
    pipe.text_encoder = None
    gc.collect()

    # Step 2: run the 4.8B transformer + VAE.
    pipe.transformer.to(dev)
    pipe.vae.to(dev)
    for name, (prompt, w, h) in jobs.items():
        t0 = time.time()
        pe, pm, npe, npm = [t.to(dev) if torch.is_tensor(t) else t for t in enc[name]]
        gen = torch.Generator("cpu").manual_seed(42)
        img = pipe(prompt=None, prompt_embeds=pe, prompt_attention_mask=pm,
                   negative_prompt_embeds=npe, negative_prompt_attention_mask=npm,
                   height=h, width=w, guidance_scale=4.5, num_inference_steps=STEPS,
                   generator=gen).images[0]
        img = fsd_grade(img, name)
        img = img.resize((512, 512 * h // w), Image.LANCZOS)
        img.save(os.path.join(OUT, name + ".png"))
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    main(sys.argv[1:] or None)
