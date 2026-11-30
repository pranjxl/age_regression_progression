# diagnose_samples.py
import os
import time
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from utils import load_models
import torch.nn.functional as F

# ====== Paths - change to your local files ======
SAMPLE_SRC  = "input_images/sample_src_ep1_step6000.png"
SAMPLE_AGED = "input_images/sample_src_ep1_step6000.png" # or corresponding aged file

# ====== Load models ======
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)
sam, generator, age_regressor, id_model, _ = load_models("models")
age_regressor = age_regressor.to(device).eval()
id_model      = id_model.to(device).eval()

# ====== Preprocessing helpers ======
to_tensor = transforms.ToTensor()

# Age regressor: expects ImageNet-normed 224x224 from [0,1]
def prep_for_age(pil_img):
    img = pil_img.convert("RGB")
    img = img.resize((224,224), Image.BILINEAR)
    t = to_tensor(img).to(device)            # [0,1]
    mean = torch.tensor([0.485,0.456,0.406], device=device).view(3,1,1)
    std  = torch.tensor([0.229,0.224,0.225], device=device).view(3,1,1)
    return (t - mean) / std                  # shape [3,224,224]

# ID model: training used [-1,1] 112x112
def prep_for_id(pil_img):
    img = pil_img.convert("RGB")
    img = img.resize((112,112), Image.BILINEAR)
    t = to_tensor(img).to(device)            # [0,1]
    t = (t - 0.5) / 0.5                      # -> [-1,1]
    return t

# Utility: load PIL image and metadata
def load_img(path):
    img = Image.open(path).convert("RGB")
    stat = os.stat(path)
    return img, {"path": path, "size": stat.st_size, "mtime": stat.st_mtime}

# ====== Inference helpers ======
@torch.no_grad()
def predict_age(tensor_im_batch):
    # batch of preprocessed images for age regressor [B,3,224,224]
    out = age_regressor(tensor_im_batch.unsqueeze(0))
    # age_regressor may return tuple (age_scalar, logits) or tensor
    if isinstance(out, (list,tuple)):
        age = out[0]
    else:
        age = out
    age = age.squeeze().cpu().numpy()
    return age

@torch.no_grad()
def embed_id(tensor_im_batch):
    # expects batch [B,3,112,112] in [-1,1]
    feat = id_model(tensor_im_batch.unsqueeze(0))
    feat = feat.squeeze()
    feat = feat / (feat.norm() + 1e-8)
    return feat.cpu().numpy()

# ====== Run diagnostics ======
def run_one(path):
    img, meta = load_img(path)
    age_in  = prep_for_age(img).to(device)
    id_in   = prep_for_id(img).to(device)
    pred_age = predict_age(age_in)
    id_vec   = embed_id(id_in)
    return {"age": float(np.array(pred_age).item()), "id_vec": id_vec, "meta": meta}

def cos_sim(a,b):
    a = a / (np.linalg.norm(a)+1e-8)
    b = b / (np.linalg.norm(b)+1e-8)
    return float(np.dot(a,b))

if not os.path.exists(SAMPLE_SRC):
    print("Missing SAMPLE_SRC:", SAMPLE_SRC)
if not os.path.exists(SAMPLE_AGED):
    print("Missing SAMPLE_AGED:", SAMPLE_AGED)

res_src  = run_one(SAMPLE_SRC)
res_aged = run_one(SAMPLE_AGED)

print("\n=== FILE METADATA ===")
for label, r in [("SRC",res_src), ("AGED",res_aged)]:
    m = r["meta"]
    print(f"{label}: {m['path']}  size={m['size']} bytes  mtime={time.ctime(m['mtime'])}")

print("\n=== AGE ESTIMATES ===")
print(f"SRC age_pred = {res_src['age']:.3f}")
print(f"AGED age_pred = {res_aged['age']:.3f}")
print(f"AGE delta  (aged - src) = {res_aged['age'] - res_src['age']:.3f}")

sim = cos_sim(res_src["id_vec"], res_aged["id_vec"])
print(f"\n=== ID similarity (cosine) between SRC and AGED ===\ncosine_sim = {sim:.4f}")
print("Interpretation: 1.0 = identical embeddings, lower = different identities")

# Extra: if you want LPIPS add below (if installed)
try:
    import lpips
    lp = lpips.LPIPS(net="vgg").to(device).eval()
    # LPIPS expects [-1,1]
    def to_lp(tensor_pil):
        t = to_tensor(tensor_pil).to(device)
        t = (t - 0.5) / 0.5
        return t.unsqueeze(0)
    lp_loss = lp(to_lp(Image.open(SAMPLE_SRC)), to_lp(Image.open(SAMPLE_AGED))).item()
    print(f"\nLPIPS (src, aged) = {lp_loss:.4f}")
except Exception:
    pass
