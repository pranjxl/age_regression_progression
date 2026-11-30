# engine.py
"""
Persistent inference engine for the web demo.

Loads SAM + StyleGAN2 + the trained LatentAdapter ONCE, then serves many
requests. The edit logic is identical to inference_pipeline.py (delta clamp,
coarse/mid/fine layer mask, clamp to [-5, 5]); it is just split so the encoder
runs once and the generator can be called several times (timeline mode).

DEX age regressor is optional (USE_DEX=1) and is only used to *display*
estimated ages and to auto-fill the source age. IR-SE50 is not loaded at all.
"""
import os
import time
import tempfile
from argparse import Namespace

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

import utils  # noqa: F401  (sets up sys.path for the vendored model code)
from models.psp import pSp
from models.dex_vgg import DEX_VGG
from models.stylegan2_pytorch.model import Generator
from train_adapter import LatentAdapter


def preprocess_age(x):
    x = (x + 1.0) / 2.0
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def age_from_logits(logits):
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    if logits.ndim == 1 or logits.shape[-1] == 1:
        return logits.view(-1)
    probs = F.softmax(logits, dim=-1)
    ages = torch.arange(logits.shape[-1], device=logits.device, dtype=probs.dtype)
    return (probs * ages).sum(dim=-1)


def extract_codes(enc_out, batch_size, device):
    if isinstance(enc_out, (list, tuple)):
        _, codes = enc_out
        if isinstance(codes, (list, tuple)):
            codes = codes[0]
    else:
        codes = enc_out
    return codes.to(device)
from ffhq_align import align_face


class AgeEngine:
    def __init__(self, models_dir="models", adapter_path="checkpoints/adapter_final.pt",
                 use_dex=True, fp16=False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = fp16 and self.device.type == "cuda"
        t0 = time.time()
        print(f"[ENGINE] device={self.device}")

        gen_ckpt = os.path.join(models_dir, "stylegan2-ffhq-config-f.pt")
        sam_ckpt = os.path.join(models_dir, "sam_ffhq_aging.pt")
        psp_ckpt = os.path.join(models_dir, "psp_ffhq_encode.pt")
        age_ckpt = os.path.join(models_dir, "dex_age_classifier.pth")

        # ── StyleGAN2 generator (same loading logic as utils.load_models) ──
        g = Generator(size=1024, style_dim=512, n_mlp=8)
        state = torch.load(gen_ckpt, map_location="cpu")
        if "g_ema" in state and isinstance(state["g_ema"], dict):
            g.load_state_dict(state["g_ema"], strict=False)
        elif "state_dict" in state:
            g.load_state_dict(state["state_dict"], strict=False)
        else:
            g.load_state_dict(state, strict=False)
        del state
        self.generator = g.to(self.device).eval()

        # ── SAM (with embedded pSp encoder) ──
        opts = Namespace(
            output_size=1024, checkpoint_path=sam_ckpt, stylegan_weights=gen_ckpt,
            device=self.device, start_from_latent_avg=False,
            start_from_encoded_w_plus=True, input_nc=4, pretrained_psp_path=psp_ckpt,
        )
        self.sam = pSp(opts).to(self.device).eval()
        try:
            self.sam_ch = self.sam.encoder.input_layer[0].in_channels
        except Exception:
            self.sam_ch = 3

        # ── Latent adapter ──
        self.adapter = LatentAdapter(
            n_styles=getattr(self.generator, "n_latent", 18),
            style_dim=getattr(self.generator, "style_dim", 512),
        )
        ckpt = torch.load(adapter_path, map_location="cpu")
        sd = ckpt.get("adapter_state", ckpt)
        if "mlp.3.weight" in sd and "mlp.2.weight" not in sd:
            sd = {k.replace("mlp.3.", "mlp.2."): v for k, v in sd.items()}
        self.adapter.load_state_dict(sd)
        self.adapter = self.adapter.to(self.device).eval()

        # ── Optional DEX age estimator (display only) ──
        self.dex = None
        if use_dex and os.path.exists(age_ckpt):
            dex = DEX_VGG()
            st = torch.load(age_ckpt, map_location="cpu")
            st = st.get("state_dict", st)
            st = {k[4:] if k.startswith("vgg.") else k: v for k, v in st.items()}
            dex.model.load_state_dict(st, strict=True)
            self.dex = dex.to(self.device).eval()

        self.to_tensor = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])
        self.gpu_name = (torch.cuda.get_device_name(0)
                         if self.device.type == "cuda" else "CPU")
        print(f"[ENGINE] ready in {time.time() - t0:.1f}s on {self.gpu_name} "
              f"(SAM channels={self.sam_ch}, DEX={'on' if self.dex else 'off'})")

    # ─────────────────────────────────────────────────────────────────────
    def align(self, pil_img: Image.Image):
        """FFHQ-style alignment. align_face expects a path, so use a temp file."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            tmp = f.name
        try:
            pil_img.convert("RGB").save(tmp)
            aligned = align_face(tmp, output_size=256)
        finally:
            os.remove(tmp)
        return aligned  # None if no face found

    @torch.no_grad()
    def estimate_age(self, img_t):
        """img_t: [1,3,H,W] in [-1,1]. Returns float age or None."""
        if self.dex is None:
            return None
        x = F.interpolate(img_t.float(), size=(224, 224), mode="bilinear", align_corners=False)
        return float(age_from_logits(self.dex(preprocess_age(x)))[0])

    @torch.no_grad()
    def _encode(self, inp, source_age):
        if self.sam_ch == 4:
            age_ch = torch.ones_like(inp[:, :1]) * (source_age / 100.0)
            sam_in = torch.cat([inp, age_ch], dim=1)
        else:
            sam_in = inp
        return extract_codes(self.sam(sam_in, return_latents=True), 1, self.device)

    @torch.no_grad()
    def _generate(self, codes, delta, alpha, preserve_id):
        layer_mask = torch.ones_like(codes)
        layer_mask[:, :4, :] = 1.0 - preserve_id
        layer_mask[:, 4:8, :] = 1.0 - preserve_id * 0.5
        final = torch.clamp(codes + alpha * delta * layer_mask, -5, 5)
        with torch.autocast("cuda", enabled=self.fp16):
            out = self.generator([final], input_is_latent=True)
        img = out[0] if isinstance(out, tuple) else out
        return img.float().clamp(-1, 1)  # [1,3,1024,1024]

    @staticmethod
    def to_pil(img_t, size=None):
        arr = ((img_t[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype("uint8")
        im = Image.fromarray(arr)
        return im.resize((size, size), Image.LANCZOS) if size else im

    # ─────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def run(self, pil_img, mode="pro", strength=1.0, preserve_id=0.0, delta_max=3.0,
            source_age=None, align=True, timeline=False, out_size=768):
        """
        Returns dict: aligned (PIL), outputs (list of (label, PIL)), meta (dict).
        mode: 'pro' (older) or 'reg' (younger).
        timeline=True → 5 frames from younger to older at the given strength.
        """
        t0 = time.time()
        aligned = self.align(pil_img) if align else None
        face_found = aligned is not None
        if aligned is None:
            aligned = pil_img.convert("RGB")

        inp = self.to_tensor(aligned).unsqueeze(0).to(self.device)
        est_in = self.estimate_age(inp)
        if source_age is None:
            source_age = est_in if est_in is not None else 30.0

        codes = self._encode(inp, source_age)
        delta = self.adapter(codes) - codes
        per_layer = delta.norm(dim=-1, keepdim=True)
        delta = delta * (per_layer.clamp(max=delta_max) / (per_layer + 1e-8))

        if timeline:
            s = strength
            alphas = [("Younger", -s), ("Slightly younger", -s / 2), ("Reconstruction", 0.0),
                      ("Slightly older", s / 2), ("Older", s)]
        else:
            sign = 1.0 if mode == "pro" else -1.0
            alphas = [("Older" if mode == "pro" else "Younger", sign * strength)]

        outputs, out_ages = [], []
        for label, a in alphas:
            img = self._generate(codes, delta, a, preserve_id)
            if self.dex is not None:
                small = F.interpolate(img, size=(256, 256), mode="bilinear", align_corners=False)
                out_ages.append(self.estimate_age(small))
            outputs.append((label, self.to_pil(img, out_size)))

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        meta = {
            "face_found": face_found,
            "source_age_used": round(float(source_age), 1),
            "estimated_input_age": None if est_in is None else round(est_in, 1),
            "estimated_output_ages": [None if a is None else round(a, 1) for a in out_ages] or None,
            "labels": [l for l, _ in outputs],
            "alphas": [round(a, 3) for _, a in alphas],
            "seconds": round(time.time() - t0, 2),
            "gpu": self.gpu_name,
        }
        return {"aligned": aligned, "outputs": outputs, "meta": meta}
