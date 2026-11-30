# Age Regression & Progression
### Identity-preserving face age editing with StyleGAN2, SAM and a trained latent adapter

<p align="center">
  <img src="recordings/demo.gif" alt="Live demo: a portrait is aged and de-aged, then rendered as a five-frame timeline" width="900">
</p>

<p align="center">
  <a href="https://YOUR-SITE.vercel.app"><b>▶ Live demo</b></a> ·
  <a href="recordings/demo.mp4">Full walkthrough video</a> ·
  <a href="web/DEPLOY.md">Deployment guide</a>
</p>

> **About the live demo:** the model runs on my own laptop GPU (RTX 3060, 6 GB). The site is always up, but you can only submit photos while the GPU worker is running; otherwise the site says it's offline and shows earlier results.

---

## Overview

This project edits the apparent age of a real face. It never generates pixels directly. Instead it works in StyleGAN2's latent space:

1. a real photo is encoded into a **W+ latent code**,
2. a small trained network predicts an **age direction ΔW** for that face,
3. the edited code is decoded back into an image.

Because the edit is a controlled shift in latent space, the result keeps the person's identity, and the size of the change is controlled by a single number.

$$W_{new} = W + \alpha \cdot \Delta W \odot M$$

| Symbol | Meaning |
|---|---|
| `W` | 18 × 512 W+ code of the input face (from the SAM / pSp encoder) |
| `ΔW` | age direction predicted by the latent adapter |
| `α` | edit strength; negative values make the face younger, positive values make it older |
| `M` | per-layer mask that protects face structure (see below) |

## Features

- 🔁 **Age regression and progression** from a single model, chosen by the sign of α
- 🎚️ **Strength control**, plus a **five-frame timeline** (−α → +α) from one encoding
- 🧍 **Identity preservation**: training uses IR-SE50 identity loss, and inference uses layer masking
- 🛡️ **Stable edits**: each layer's ΔW is capped so the frozen generator never leaves its working range
- 📐 **FFHQ-style alignment** with MediaPipe landmarks before encoding
- 🌐 **Live web demo**: a React site on Vercel, with a job queue on Supabase and a GPU worker on my PC
- 🎥 **Automated demo recording** with Playwright, with loading time trimmed out

## How it works

```
Input photo
   │
   ▼
FFHQ alignment (MediaPipe 5-point + Umeyama warp)        ffhq_align.py
   │
   ▼
SAM / pSp encoder  (image + source-age channel)          → W+  [18 × 512]
   │
   ▼
Latent adapter  (512 → 1024 → 512 MLP, shared per layer) → ΔW
   │
   ▼
Per-layer clamp ‖ΔW‖ ≤ δmax  →  W + α·ΔW·M  →  clamp to [−5, 5]
   │
   ▼
StyleGAN2 FFHQ generator (1024 × 1024)                   → aged / de-aged face
```

**Protecting face structure.** StyleGAN's 18 layers control different levels of detail, so the `preserve_id` setting reduces the edit on the layers that hold bone structure:

| W+ layers | Controls | Edit weight |
|---|---|---|
| 0–3 (coarse) | skull, jaw, pose | `1 − preserve_id` |
| 4–7 (mid) | face shape | `1 − preserve_id / 2` |
| 8–17 (fine) | skin, wrinkles, hair texture | always `1` |

## Evaluation

Evaluated `checkpoints/adapter/adapter_ep1_step30000.pt` on **50 held-out FFHQ faces** (100% MediaPipe-aligned) across a 5-step latent timeline (`α ∈ {-1.0, -0.5, 0.0, +0.5, +1.0}`, `delta_max = 3.0`, `preserve_id = 0.0`) on an **NVIDIA GeForce RTX 3060 Laptop GPU**.

### Quantitative Results (All 50 Faces)

| Step | Alpha (`α`) | Mean ΔAge vs. Input | Mean ΔAge vs. Recon (`α=0`) | IR-SE50 Cos. Sim. (vs. Input) | ID Retention (vs. Recon) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Younger | `-1.0` | `-8.4 ± 6.3 yrs` | `-5.1 ± 4.7 yrs` | `0.354 ± 0.091` | `99.3%` |
| Slightly younger | `-0.5` | `-6.4 ± 5.4 yrs` | `-3.1 ± 3.5 yrs` | `0.359 ± 0.096` | `100.2%` |
| Reconstruction | `0.0` | `-3.3 ± 4.6 yrs` | `0.0 yrs` | `0.359 ± 0.097` | `100.0%` |
| Slightly older | `+0.5` | `-0.3 ± 4.5 yrs` | `+3.0 ± 3.0 yrs` | `0.357 ± 0.102` | `99.2%` |
| Older | `+1.0` | `+4.1 ± 6.7 yrs` | `+7.3 ± 6.3 yrs` | `0.350 ± 0.098` | `97.3%` |

### Summary Metrics

- **Age Span (`α = -1.0 → +1.0`):** `12.4 ± 9.4 yrs` across all 50 faces (`15.3 ± 8.3 yrs` on the 40 adult faces with DEX age ≥ 18).
- **Monotonicity (`Younger < Recon < Older`):** **90.0% (45/50)** overall; **100.0% (40/40)** on adult faces (**72.5%** strict 5-step monotonicity on adults; **60.0%** overall).
- **Identity Preservation:** Editing along `±1.0` retains **97.3%–99.3%** of the SAM/StyleGAN2 reconstruction's IR-SE50 cosine similarity (`< 0.01` absolute drop from `α = 0.0`).
- **Inference Speed:** **0.82s** steady-state per 5-frame timeline (**~0.16s/frame**; `0.87s` including warmup) on an RTX 3060 Laptop GPU.

> *Note: Perceived age and identity similarity are measured with DEX (VGG-16) and IR-SE50. Because both backbones also provide training supervision, these metrics measure consistency against the training objectives alongside latent-space controllability.*

## Live demo architecture

```
Browser ──► Vercel (React + Vite + Tailwind) ──► Supabase (jobs table + image storage)
                                                     ▲
                                                     │ outbound HTTPS only, no open ports
                                       My PC: worker.py → engine.py (models loaded once)
```

- **`engine.py`** loads SAM, StyleGAN2 and the adapter **once**. DEX age estimation is optional. A single edit takes a few seconds on the RTX 3060.
- **`worker.py`** sends a heartbeat every 10 s, which is how the site knows whether to show "GPU online". It claims queued jobs, uploads the results and deletes every upload after 15 minutes.
- **The website** gives a before/after drag slider, a timeline filmstrip, estimated ages and render time. When the worker is off it shows a gallery of earlier results.

The free tiers of Vercel and Supabase are enough, and neither needs a credit card. Setup steps: [`web/DEPLOY.md`](web/DEPLOY.md).

## Project structure

```text
age_regression_progression/
├── train_adapter.py         # Train the latent adapter (ID, cycle, LPIPS, age losses)
├── inference_pipeline.py    # One-shot CLI inference
├── engine.py                # Persistent inference engine (models loaded once)
├── worker.py                # GPU worker for the live site (heartbeat + job queue)
├── ffhq_align.py            # FFHQ-style face alignment (MediaPipe)
├── webcam_age.py            # Real-time webcam / image age editing
├── utils.py                 # Model loading utilities
├── diagnose_generator.py    # Generator sanity checks
├── test_reconstruct.py      # Encoder → generator reconstruction check
├── models/                  # Model code (pSp, SAM, StyleGAN2, DEX, IR-SE50); weights not included
├── criteria/                # ID loss, LPIPS, W-norm
├── web/
│   ├── frontend/            # React + Vite + Tailwind site
│   ├── supabase/schema.sql  # Tables, storage bucket, RLS, RPC functions
│   ├── record_demo.py       # Playwright recorder → trimmed MP4 + GIF
│   └── DEPLOY.md            # Deployment guide
├── recordings/              # demo.gif, demo.mp4
├── assets/                  # README figures
├── .env.example             # Worker config
└── README.md
```

## Getting started

### 1. Install

```bash
git clone https://github.com/pranjxl/age_regression_progression.git
cd age_regression_progression
python -m venv venv && venv\Scripts\activate        # Windows (source venv/bin/activate on Linux/macOS)
pip install torch torchvision opencv-python mediapipe pillow numpy lpips
```

You need an NVIDIA GPU with CUDA. The StyleGAN2 custom ops (`upfirdn2d`, `fused_act`) are compiled when first used.

### 2. Download pretrained weights into `models/`

```text
models/
├── sam_ffhq_aging.pt             # SAM aging encoder   (github.com/yuval-alaluf/SAM)
├── psp_ffhq_encode.pt            # pSp FFHQ encoder    (github.com/eladrich/pixel2style2pixel)
├── stylegan2-ffhq-config-f.pt    # StyleGAN2 FFHQ, rosinality format
├── model_ir_se50.pth             # IR-SE50 identity model (training only)
└── dex_age_classifier.pth        # DEX age estimator (training + optional age readout)
```

Put your trained adapter in `checkpoints/`.

### 3. Run inference from the command line

```bash
# Older
python inference_pipeline.py --adapter checkpoints/adapter_final.pt \
    --input input_images/face.jpg --mode pro --strength 1.2 --preserve_id 0.5

# Younger, with the real age of the person in the photo
python inference_pipeline.py --adapter checkpoints/adapter_final.pt \
    --input input_images/face.jpg --mode reg --source_age 45 --strength 1.0
```

| Flag | Default | Description |
|---|---|---|
| `--mode` | required | `pro` = older, `reg` = younger |
| `--strength` | `1.0` | edit strength α (try 0.5–2.0) |
| `--preserve_id` | `0.0` | 0 = edit every layer equally, 1 = leave bone structure unchanged |
| `--delta_max` | `3.0` | cap on ΔW per layer |
| `--source_age` | `30` | approximate age in the photo (SAM's age channel) |
| `--no_align` | off | skip alignment for images that are already FFHQ-cropped |

### 4. Run the live demo worker

```bash
pip install supabase python-dotenv
copy .env.example .env     # add your Supabase URL, service key and adapter path
python worker.py           # the site shows "GPU online"; Ctrl+C switches it to offline
```

### 5. Train the adapter

```bash
python train_adapter.py --data_dir datasets/ffhq_256 --epochs 10 --batch_size 4 --lr 1e-4 --use_lpips
# resume:  --resume checkpoints/adapter/<checkpoint>.pt
```

## Training strategy

The adapter is trained in latent space while the encoder and generator stay frozen. The loss combines:

- **latent delta prediction**: ΔW is supervised with SAM's age-conditioned latents as targets
- **identity preservation**: IR-SE50 cosine similarity between the input and the edited face
- **cycle consistency**: making a face older and then younger should return the original
- **perceptual regularisation**: LPIPS (optional, `--use_lpips`)
- **edit strength control**: keeps ΔW small and well-behaved for the frozen generator

The final layer is zero-initialised, so training starts from the identity mapping (ΔW = 0). Training at 256 × 256 is more stable and uses far less memory than 1024 × 1024. Checkpoints, including mid-epoch ones, are saved automatically.

## Recording the demo

```bash
pip install playwright imageio imageio-ffmpeg
python -m playwright install chromium
python web/record_demo.py --url https://YOUR-SITE.vercel.app --photo input_images/a.jpg --photo2 input_images/b.jpg
```

The recorder controls the live site and captures frames from Chrome's DevTools screencast. It cuts out every wait (upload, GPU render, image download) and writes `recordings/demo.mp4` (the full walkthrough) and `recordings/demo.gif` (highlights, under 10 MB).

## Limitations

- Works best on frontal, well-lit, aligned faces. Faces far from the FFHQ distribution need stronger alignment.
- Very large edits (high α, low `preserve_id`) can reduce identity fidelity.
- The generator is frozen, so ΔW must be clamped. SAM's own edits rely on per-image fine-tuning, which this pipeline doesn't use.
- The live demo processes one job at a time on a laptop GPU, and the queue is capped at 5.

## Roadmap

- [x] Web UI with live GPU status
- [x] Persistent inference engine and job queue
- [x] Automated demo recording
- [ ] Finer layer-wise latent control
- [ ] Stronger identity preservation for extreme edits
- [ ] Quantitative evaluation (age-shift error, ID similarity, FID)
- [ ] fp16 / TensorRT inference optimisation

## Tech stack

**ML:** Python · PyTorch · StyleGAN2 · SAM / pSp · IR-SE50 · DEX-VGG · LPIPS · MediaPipe · OpenCV · NumPy
**Web:** React · Vite · Tailwind CSS · Supabase (Postgres, Storage, RPC) · Vercel
**Tooling:** Playwright · imageio-ffmpeg

## Acknowledgements

Built on the work of [SAM](https://github.com/yuval-alaluf/SAM), [pSp](https://github.com/eladrich/pixel2style2pixel), [StyleGAN2](https://github.com/NVlabs/stylegan2) and its [PyTorch port](https://github.com/rosinality/stylegan2-pytorch), and DEX age estimation.

## ⚠️ Disclaimer

This project is for educational, research and portfolio use only. Don't use it to impersonate people or to manipulate images of anyone without their consent. Photos uploaded to the live demo are deleted automatically after 15 minutes.

## 👨‍💻 Author

**Pranjal Singh**, B.Tech CSE
Computer Vision · Generative AI · Deep Learning Systems

📧 pranjalpratap2580@gmail.com · 🌐 [LinkedIn](https://www.linkedin.com/in/pranjal-singh-19b980316/) · 💻 [GitHub](https://github.com/pranjxl)
