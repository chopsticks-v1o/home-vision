# Train an "FSD-style" LoRA for SANA 1.5 4.8B (on MehPC, AMD GPU)

A **LoRA** = a small add-on file (tens of MB) that teaches a big model a new look without retraining all 4.8B parameters.
Nothing was trained on the Linux box (no GPU, little disk). v1 of the page uses procedural three.js visuals; the generated art comes from `tools/gen_assets.py` when you run it on MehPC.

**Base model:** `Efficient-Large-Model/SANA1.5_4.8B_1024px_diffusers` (4.8B, bf16, Apache-2.0). Weights ~9.6 GB + Gemma text encoder ~5 GB.

## Will it fit the RX 9070 XT (16 GB)?
- Generating: yes, with the "encode prompts first, drop the text encoder" trick already in `gen_assets.py` (~10-11 GB).
- Training: tight. Plan for **LoRA rank 8, batch size 1, 512px images, gradient checkpointing, 8-bit/paged optimizer, text-encoder embeddings cached to disk first** (so the Gemma model is not in VRAM). If it still runs out of memory, fall back to the 1.6B sibling `Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers` for training (same style, 3x smaller) or train on the ROG G14 only if you want CUDA (6 GB is NOT enough for 4.8B; use the 1.6B).

## AMD-friendly software (no CUDA-only code)
1. Python 3.12, venv and Hugging Face cache on the MP400 drive (`set HF_HOME=F:\hf-cache`).
2. Option A (simplest): `pip install torch-directml diffusers peft accelerate transformers` (DirectML = Microsoft's Windows GPU layer that works on AMD).
3. Option B (faster if available): AMD's PyTorch for **ROCm on Windows** with the RX 9070 XT (RDNA4, gfx1201). Check AMD's current install page for a wheel that lists gfx1201 before using it.
4. First step either way: run `python tools\gen_assets.py icon_pet` to prove inference works on the GPU before attempting training.

## Plan
1. **Data (40-80 images, about an hour):** screenshots of your own FSD-style page (top views, icons, floor tiles) plus your own drawings. Only your images, kept on MehPC. Each gets a caption file, e.g. `img01.txt`: `fsd style, glowing blue outline of a dog, black background`.
2. **Train** with diffusers' SANA LoRA script (`examples/dreambooth/train_dreambooth_lora_sana.py` in the diffusers repo) using the settings above, `--max_train_steps 800`, `--learning_rate 1e-4`, saving every 200 steps.
3. **Use it:** `set HV_LORA=F:\loras\fsd-style` then `python tools\gen_assets.py`.
4. **Check:** do icons still read as person/pet/car on black? If the style is too strong, lower the LoRA scale (0.7).
5. Keep compute modest: stop at the first checkpoint that looks right.
