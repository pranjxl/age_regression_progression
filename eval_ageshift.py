# eval_ageshift.py
import csv
import glob
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from engine import AgeEngine

EVAL_DIR = r"data\eval_faces"
ADAPTER_CKPT = r"checkpoints\adapter\adapter_ep1_step30000.pt"
MODELS_DIR = "models"
OUT_CSV = "eval_results.csv"

STRENGTH = 1.0       # tests alphas: -1.0, -0.5, 0.0, +0.5, +1.0
PRESERVE_ID = 0.0    # match your default demo setting (try 0.3 later to compare)


def load_irse50(models_dir: str, device: torch.device):
    """Load IR-SE50 backbone from standard pSp/SAM repo paths."""
    Backbone = None
    for mod_path in ("models.model_irse", "models.encoders.model_irse"):
        try:
            mod = __import__(mod_path, fromlist=["Backbone"])
            Backbone = mod.Backbone
            break
        except ImportError:
            continue

    if Backbone is None:
        raise ImportError(
            "Could not import IR-SE50 Backbone. Check where Backbone is defined in models/."
        )

    ckpt_path = None
    for fname in ("model_ir_se50.pth", "ir_se50.pth", "model_ir_se50.pt"):
        candidate = os.path.join(models_dir, fname)
        if os.path.exists(candidate):
            ckpt_path = candidate
            break

    if ckpt_path is None:
        raise FileNotFoundError(
            f"IR-SE50 weights not found in {models_dir}/. "
            "Check the exact filename and add it to the list in load_irse50()."
        )

    net = Backbone(input_size=112, num_layers=50, drop_ratio=0.6, mode="ir_se")
    state = torch.load(ckpt_path, map_location="cpu")
    net.load_state_dict(state.get("state_dict", state), strict=False)
    print(f"[EVAL] Loaded IR-SE50 from {ckpt_path}")
    return net.to(device).eval()


ID_TRANSFORM = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])


@torch.no_grad()
def get_id_emb(irse50, pil_img: Image.Image, device: torch.device) -> torch.Tensor:
    # Standard FFHQ -> ArcFace/IR-SE50 center crop (matches pSp IDLoss)
    w, h = pil_img.size
    crop = pil_img.crop((int(w * 0.136), int(h * 0.136), int(w * 0.864), int(h * 0.864)))
    x = ID_TRANSFORM(crop).unsqueeze(0).to(device)
    emb = irse50(x)
    return F.normalize(emb.float(), p=2, dim=-1)


def main():
    engine = AgeEngine(
        models_dir=MODELS_DIR,
        adapter_path=ADAPTER_CKPT,
        use_dex=True,
        fp16=False,
    )
    irse50 = load_irse50(MODELS_DIR, engine.device)

    exts = ("*.png", "*.jpg", "*.jpeg", "*.webp")
    img_paths = sorted(
        p for ext in exts for p in glob.glob(os.path.join(EVAL_DIR, ext))
    )
    if not img_paths:
        raise RuntimeError(f"No images found in {EVAL_DIR}")

    print(f"[EVAL] Running on {len(img_paths)} images from {EVAL_DIR}...\n")

    rows = []
    stats = {}  # alpha -> dict of lists
    mono_5 = 0
    mono_3 = 0
    valid_faces = 0
    total_times = []

    for idx, path in enumerate(img_paths, 1):
        fname = os.path.basename(path)
        pil_img = Image.open(path).convert("RGB")
        res = engine.run(
            pil_img,
            strength=STRENGTH,
            preserve_id=PRESERVE_ID,
            align=True,
            timeline=True,
            out_size=256,
        )
        meta = res["meta"]
        if not meta["face_found"]:
            print(f"[{idx:02d}/{len(img_paths)}] {fname}: skipped (no face detected)")
            continue

        valid_faces += 1
        total_times.append(meta["seconds"])
        in_age = meta["estimated_input_age"]
        out_ages = meta["estimated_output_ages"]
        alphas = meta["alphas"]
        src_emb = get_id_emb(irse50, res["aligned"], engine.device)

        for (label, out_pil), alpha, out_age in zip(res["outputs"], alphas, out_ages):
            out_emb = get_id_emb(irse50, out_pil, engine.device)
            id_sim = float(F.cosine_similarity(src_emb, out_emb).item())
            delta = out_age - in_age

            if alpha not in stats:
                stats[alpha] = {"label": label, "delta": [], "id_sim": []}
            stats[alpha]["delta"].append(delta)
            stats[alpha]["id_sim"].append(id_sim)
            rows.append([fname, alpha, label, in_age, out_age, round(delta, 2), round(id_sim, 4), meta["seconds"]])

        # Strict 5-step monotonicity: -1.0 < -0.5 < 0.0 < +0.5 < +1.0
        if all(out_ages[i] < out_ages[i + 1] for i in range(len(out_ages) - 1)):
            mono_5 += 1
        # 3-step monotonicity: Younger (-1.0) < Reconstruction (0.0) < Older (+1.0)
        if out_ages[0] < out_ages[2] < out_ages[4]:
            mono_3 += 1

        print(
            f"[{idx:02d}/{len(img_paths)}] {fname} | in={in_age:.1f}y | "
            f"out={[round(a, 1) for a in out_ages]} | {meta['seconds']:.2f}s"
        )

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "alpha", "label", "in_age", "out_age", "delta_age", "id_cos_sim", "timeline_s"])
        w.writerows(rows)

    avg_timeline_s = np.mean(total_times)
    print("\n" + "=" * 68)
    print(f"Evaluated: {valid_faces}/{len(img_paths)} aligned faces | GPU: {engine.gpu_name}")
    print(f"Strict 5-step Monotonicity: {mono_5 / valid_faces * 100:.1f}% ({mono_5}/{valid_faces})")
    print(f"3-step Monotonicity (-s < 0 < +s): {mono_3 / valid_faces * 100:.1f}% ({mono_3}/{valid_faces})")
    print(f"Avg Latency: {avg_timeline_s:.2f}s per 5-frame timeline (~{avg_timeline_s / 5:.2f}s/frame)")
    print("=" * 68 + "\n")

    print("| Step | Alpha | Mean ΔAge (yrs) | Mean ID Cosine Sim |")
    print("| :--- | :---: | :---: | :---: |")
    for alpha in sorted(stats.keys()):
        d = stats[alpha]
        print(
            f"| {d['label']} | `{alpha:+.1f}` "
            f"| {np.mean(d['delta']):+.1f} ± {np.std(d['delta']):.1f} "
            f"| {np.mean(d['id_sim']):.3f} ± {np.std(d['id_sim']):.3f} |"
        )
    print(f"\nSaved per-image results to {OUT_CSV}")


if __name__ == "__main__":
    main()