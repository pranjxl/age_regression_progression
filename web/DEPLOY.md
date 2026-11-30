# Live demo: setup guide

```
Browser ──► Vercel (React site, free) ──► Supabase (jobs + images, free)
                                              ▲
                                              │  outbound HTTPS only
                              your PC: python worker.py  (RTX 3060)
```

- The site is always up. It shows **GPU online** only while `worker.py` is running on your PC.
- No ports are opened on your PC, and no credit card is needed anywhere.

New files added to the repo:

| File | What it does |
|---|---|
| `engine.py` | Loads SAM, StyleGAN2, the adapter and (optionally) DEX **once**. It uses the same edit math as `inference_pipeline.py` and adds a 5-frame timeline mode. |
| `worker.py` | Sends a heartbeat, picks up jobs, uploads results, and deletes uploads after 15 minutes. |
| `.env.example` | The worker settings. Copy it to `.env`. |
| `web/supabase/schema.sql` | Creates the tables, storage bucket, security rules and the 3 public functions. |
| `web/frontend/` | The React + Vite + Tailwind site. |

---

## 1. Supabase (about 5 minutes)

1. Create a free project at supabase.com. Sign in with GitHub; it doesn't ask for a card.
2. Open **SQL Editor → New query**, paste all of `web/supabase/schema.sql` and click **Run**.
3. Open **Project Settings → API (API Keys)** and copy these three values:
   - **Project URL**
   - **anon / publishable** key. This one goes in the website. It is safe to expose.
   - **service_role / secret** key. This one goes **only** in the worker's `.env` on your PC.

> ⚠️ The service_role key can bypass every security rule. Never put it in the frontend or commit it.

## 2. Worker on your PC

Run these in your existing project env (the one where `inference_pipeline.py` works):

```bash
pip install supabase python-dotenv
copy .env.example .env        # Windows (use cp on Linux/macOS)
```

Edit `.env`:

- Fill in `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY`.
- Set `ADAPTER_PATH` to your real checkpoint, e.g. `checkpoints/adapter_epoch_20.pt`.

Then start the worker:

```bash
python worker.py
```

You should see `[ENGINE] ready ...` and then `[WORKER] online`.

- Press **Ctrl+C** to stop. The site switches to offline right away.
- If you close the terminal without Ctrl+C, the site switches to offline within 30 seconds.

**If VRAM is tight (6 GB):**

- Set `USE_DEX=0`. You lose the estimated-age numbers but save memory.
- Try `FP16=1` for a faster generator. If you see errors from the custom CUDA ops, set it back to 0.

## 3. Frontend on Vercel (about 5 minutes)

1. Push the repo to GitHub.
2. On vercel.com, sign in with GitHub (Hobby plan, no card) and choose **Add New → Project** → this repo.
3. Set **Root Directory** to `web/frontend`. Vercel will detect Vite automatically.
4. Under **Environment Variables**, add:
   - `VITE_SUPABASE_URL` = your Project URL
   - `VITE_SUPABASE_ANON_KEY` = the anon / publishable key
5. Click **Deploy**. You'll get `https://<name>.vercel.app`. You can rename the project to something like `age-shift-pranjal` to get a cleaner URL for your resume.

**To run the site locally instead:**

```bash
cd web/frontend
cp .env.example .env   # fill in the two values
npm install
npm run dev
```

## Things to know

- **Supabase free projects pause after about a week without activity.** The worker's heartbeat counts as activity. If your PC stays off for longer than that, open the Supabase dashboard and click **Restore** before you send the link to anyone.
- **Built-in limits:** 5 MB per upload, at most 5 jobs in the queue, and everything is deleted after `RETENTION_MINUTES`.
- **Offline gallery:** the site shows `web/frontend/public/samples/results.png` when the worker is off. Replace it with your best before/after grid. Bigger, sharper examples make a better first impression.
- **Recording a video:** set **Timeline** mode with strength around 1.2–1.5. The filmstrip and drag slider look best on camera.

## Recording a demo (MP4 + GIF)

`web/record_demo.py` controls the live site with Playwright, records frames directly from Chrome, and **trims the loading waits** (worker check, upload, GPU render, image download). Each wait keeps a 0.8 s glimpse of "Rendering on RTX 3060…" so viewers can see the render happened on your GPU. It produces two separate files:

- `recordings/demo.mp4`: the full walkthrough (older → younger → timeline → advanced settings → pipeline section), 1440×900, 30 fps, H.264.
- `recordings/demo.gif`: a short highlight (upload → older + drag compare → timeline filmstrip). The script automatically lowers the size and fps until the file is under 9.5 MB.

```bash
pip install playwright imageio imageio-ffmpeg pillow numpy
python -m playwright install chromium

# worker.py must be running in another terminal
python web/record_demo.py --url https://<name>.vercel.app --photo input_images/a.jpg --photo2 input_images/b.jpg
```

Options:

- `--headed`: watch the browser while it records.
- `--gif-mb 8`: set a tighter size limit for the GIF.
- `--width/--height`: change the video size.

To change what goes into the GIF, edit the `with rec.gif():` blocks in `run_script()`. Anything wrapped in `with rec.cut():` is trimmed from both files.
