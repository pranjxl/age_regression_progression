# worker.py
"""
GPU worker for the live web demo.

    python worker.py            # site shows "GPU online" while this runs
    Ctrl+C                      # site switches to "offline" immediately

Talks to Supabase only through outbound HTTPS — no ports opened on your PC.
Config comes from a .env file next to this script (see .env.example).
"""
import io
import os
import sys
import time
import uuid
import signal
import threading
import traceback
from datetime import datetime, timedelta, timezone

from PIL import Image, ImageOps

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from supabase import create_client

SUPABASE_URL = os.environ.get("SUPABASE_URL")
SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
MODELS_DIR = os.environ.get("MODELS_DIR", "models")
ADAPTER_PATH = os.environ.get("ADAPTER_PATH", "checkpoints/adapter_final.pt")
USE_DEX = os.environ.get("USE_DEX", "1") == "1"
FP16 = os.environ.get("FP16", "0") == "1"
BUCKET = "faces"
POLL_SECONDS = 1.0
HEARTBEAT_SECONDS = 10
RETENTION_MINUTES = int(os.environ.get("RETENTION_MINUTES", "15"))

if not SUPABASE_URL or not SERVICE_KEY:
    sys.exit("Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in .env")

stop = threading.Event()


def now_iso():
    return datetime.now(timezone.utc).isoformat()


# ── Parameter sanitising (never trust the browser) ───────────────────────────
def clamp(v, lo, hi, default):
    try:
        return max(lo, min(hi, float(v)))
    except (TypeError, ValueError):
        return default


def clean_params(p):
    p = p or {}
    src = p.get("source_age")
    return {
        "mode": "reg" if p.get("mode") == "reg" else "pro",
        "strength": clamp(p.get("strength"), 0.1, 2.5, 1.0),
        "preserve_id": clamp(p.get("preserve_id"), 0.0, 1.0, 0.5),
        "delta_max": clamp(p.get("delta_max"), 0.5, 6.0, 3.0),
        "source_age": None if src in (None, "", "auto") else clamp(src, 1, 100, 30),
        "align": bool(p.get("align", True)),
        "timeline": bool(p.get("timeline", False)),
    }


def jpeg_bytes(img, quality=92):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()


# ── Heartbeat thread (own client, so long GPU jobs never drop "online") ─────
def heartbeat(gpu_name):
    hb = create_client(SUPABASE_URL, SERVICE_KEY)
    while not stop.is_set():
        try:
            hb.table("worker_status").update(
                {"last_seen": now_iso(), "gpu": gpu_name}).eq("id", 1).execute()
        except Exception as e:
            print(f"[HEARTBEAT] {e}")
        stop.wait(HEARTBEAT_SECONDS)


def go_offline(sb):
    try:
        sb.table("worker_status").update({"last_seen": None}).eq("id", 1).execute()
        print("[WORKER] marked offline")
    except Exception as e:
        print(f"[WORKER] could not mark offline: {e}")


# ── Cleanup: delete old jobs + files, and orphaned uploads ──────────────────
def cleanup(sb):
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=RETENTION_MINUTES)
    old = sb.table("jobs").select("id,input_path,result") \
        .lt("created_at", cutoff.isoformat()).limit(200).execute().data or []
    paths, ids = [], []
    for j in old:
        ids.append(j["id"])
        paths.append(j["input_path"])
        r = j.get("result") or {}
        if r.get("aligned"):
            paths.append(r["aligned"])
        paths += [o["path"] for o in r.get("outputs", [])]

    # uploads that never became a job
    for folder in ("inputs", "results"):
        try:
            for obj in sb.storage.from_(BUCKET).list(folder, {"limit": 1000}) or []:
                ts = obj.get("created_at")
                if ts and datetime.fromisoformat(ts.replace("Z", "+00:00")) < cutoff:
                    paths.append(f"{folder}/{obj['name']}")
        except Exception:
            pass

    paths = list(dict.fromkeys(p for p in paths if p))
    if paths:
        sb.storage.from_(BUCKET).remove(paths)
    if ids:
        sb.table("jobs").delete().in_("id", ids).execute()
    if paths or ids:
        print(f"[CLEANUP] removed {len(ids)} jobs, {len(paths)} files")


# ── Job processing ───────────────────────────────────────────────────────────
def claim_next(sb):
    rows = sb.table("jobs").select("id").eq("status", "pending") \
        .order("created_at").limit(1).execute().data
    if not rows:
        return None
    claimed = sb.table("jobs").update({"status": "processing", "started_at": now_iso()}) \
        .eq("id", rows[0]["id"]).eq("status", "pending").execute().data
    if not claimed:
        return None
    return sb.table("jobs").select("*").eq("id", rows[0]["id"]).single().execute().data


def process(sb, engine, job):
    jid = job["id"]
    params = clean_params(job.get("params"))
    print(f"[JOB] {jid[:8]} {params}")

    raw = sb.storage.from_(BUCKET).download(job["input_path"])
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    img.thumbnail((1600, 1600))  # phone photos can be huge; alignment doesn't need it

    res = engine.run(img, mode=params["mode"], strength=params["strength"],
                     preserve_id=params["preserve_id"], delta_max=params["delta_max"],
                     source_age=params["source_age"], align=params["align"],
                     timeline=params["timeline"])

    tag = uuid.uuid4().hex
    store = sb.storage.from_(BUCKET)
    opts = {"content-type": "image/jpeg", "upsert": "true"}
    aligned_path = f"results/{tag}_aligned.jpg"
    store.upload(aligned_path, jpeg_bytes(res["aligned"]), opts)
    outputs = []
    for i, (label, im) in enumerate(res["outputs"]):
        path = f"results/{tag}_{i}.jpg"
        store.upload(path, jpeg_bytes(im), opts)
        outputs.append({"label": label, "path": path})

    sb.table("jobs").update({
        "status": "done",
        "finished_at": now_iso(),
        "result": {"aligned": aligned_path, "outputs": outputs,
                   "meta": res["meta"], "params": params},
    }).eq("id", jid).execute()
    print(f"[JOB] {jid[:8]} done in {res['meta']['seconds']}s")


def main():
    from engine import AgeEngine  # heavy import after env check

    sb = create_client(SUPABASE_URL, SERVICE_KEY)
    engine = AgeEngine(models_dir=MODELS_DIR, adapter_path=ADAPTER_PATH,
                       use_dex=USE_DEX, fp16=FP16)

    # Jobs left 'processing' by a previous crash
    sb.table("jobs").update({"status": "error", "error": "Worker restarted"}) \
        .eq("status", "processing").execute()

    def handle_sig(*_):
        stop.set()
    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    threading.Thread(target=heartbeat, args=(engine.gpu_name,), daemon=True).start()
    print("[WORKER] online — waiting for jobs (Ctrl+C to stop)")

    last_cleanup = 0.0
    while not stop.is_set():
        try:
            if time.time() - last_cleanup > 60:
                cleanup(sb)
                last_cleanup = time.time()

            job = claim_next(sb)
            if job is None:
                stop.wait(POLL_SECONDS)
                continue
            try:
                process(sb, engine, job)
            except Exception as e:
                traceback.print_exc()
                msg = "Out of GPU memory — try again" if "out of memory" in str(e).lower() \
                    else f"{type(e).__name__}: {e}"[:300]
                sb.table("jobs").update({"status": "error", "error": msg,
                                         "finished_at": now_iso()}).eq("id", job["id"]).execute()
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        except Exception as e:  # network hiccup etc.
            print(f"[WORKER] loop error: {e}")
            stop.wait(3)

    go_offline(sb)


if __name__ == "__main__":
    main()
