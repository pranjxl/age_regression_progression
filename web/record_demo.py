"""
record_demo.py — scripted demo recording of the live site → MP4 + GIF.

How it works
  • Drives the real site with Playwright (headless Chromium).
  • Captures frames straight from Chrome via the DevTools screencast
    (sharper than Playwright's built-in WebM recorder).
  • Every wait (worker online, upload, GPU render, image download) is marked
    as a CUT, so loading time is trimmed out of both outputs.
  • Sections wrapped in `rec.gif()` also go into the short GIF.
  • A fake cursor is injected so viewers can follow the clicks/drags.

Setup (once):
    pip install playwright imageio imageio-ffmpeg pillow numpy
    python -m playwright install chromium

Run (worker.py must be running so the site says "GPU online"):
    python web/record_demo.py --url https://your-site.vercel.app \
        --photo input_images/me.jpg --photo2 input_images/friend.jpg

Outputs:  recordings/demo.mp4   (full walkthrough, loading trimmed)
          recordings/demo.gif   (short highlight, kept under --gif-mb)
"""
import argparse
import base64
import bisect
import io
import os
import subprocess
import tempfile
import time
from contextlib import contextmanager

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

FAKE_CURSOR = """
(() => {
  const add = () => {
    if (document.getElementById('__demo_cursor')) return;
    const c = document.createElement('div');
    c.id = '__demo_cursor';
    Object.assign(c.style, {
      position: 'fixed', left: '0px', top: '0px', width: '22px', height: '22px',
      marginLeft: '-11px', marginTop: '-11px', borderRadius: '50%',
      border: '2px solid #ffd23f', background: 'rgba(255,210,63,.18)',
      boxShadow: '0 0 0 1px rgba(21,32,58,.9)', pointerEvents: 'none',
      zIndex: 2147483647, transition: 'transform .12s ease, background .12s ease',
    });
    document.body.appendChild(c);
    addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
    addEventListener('mousedown', () => { c.style.transform = 'scale(.7)'; c.style.background = 'rgba(255,210,63,.55)'; }, true);
    addEventListener('mouseup',   () => { c.style.transform = 'scale(1)';  c.style.background = 'rgba(255,210,63,.18)'; }, true);
  };
  if (document.body) add(); else addEventListener('DOMContentLoaded', add);
})();
"""


# ─────────────────────────────────────────────────────────────────────────────
class Recorder:
    """Collects screencast frames with timestamps plus cut / gif intervals."""

    def __init__(self, page, width, height):
        self.page = page
        self.frames = []          # (timestamp, jpeg bytes)
        self.cuts = []            # (t0, t1) removed from all outputs
        self.gif_spans = []       # (t0, t1) included in the GIF
        self.t_start = None
        self.t_end = None
        self.cdp = page.context.new_cdp_session(page)
        self.cdp.on("Page.screencastFrame", self._on_frame)
        self.size = (width, height)

    def _on_frame(self, ev):
        self.frames.append((ev["metadata"]["timestamp"], base64.b64decode(ev["data"])))
        try:
            self.cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
        except Exception:
            pass

    def start(self):
        w, h = self.size
        self.cdp.send("Page.startScreencast", {
            "format": "jpeg", "quality": 92, "maxWidth": w, "maxHeight": h, "everyNthFrame": 1,
        })
        self.page.wait_for_timeout(300)
        self.t_start = time.time()

    def stop(self):
        self.page.wait_for_timeout(400)
        self.t_end = time.time()
        self.cdp.send("Page.stopScreencast")

    @contextmanager
    def cut(self, keep_head=0.6):
        """Trim everything inside except the first `keep_head` seconds
        (so viewers briefly see 'Rendering on RTX 3060…')."""
        t0 = time.time()
        yield
        t1 = time.time()
        if t1 - (t0 + keep_head) > 0.05:
            self.cuts.append((t0 + keep_head, t1))

    @contextmanager
    def gif(self):
        t0 = time.time()
        yield
        self.gif_spans.append((t0, time.time()))

    # ── timeline helpers ────────────────────────────────────────────────
    def _subtract_cuts(self, spans):
        out = []
        for a, b in spans:
            pieces = [(a, b)]
            for c0, c1 in sorted(self.cuts):
                nxt = []
                for p0, p1 in pieces:
                    if c1 <= p0 or c0 >= p1:
                        nxt.append((p0, p1))
                    else:
                        if c0 > p0:
                            nxt.append((p0, c0))
                        if c1 < p1:
                            nxt.append((c1, p1))
                pieces = nxt
            out += [p for p in pieces if p[1] - p[0] > 0.04]
        return out

    def sample_times(self, spans, fps):
        times = []
        for a, b in self._subtract_cuts(spans):
            n = int((b - a) * fps)
            times += [a + i / fps for i in range(n)]
        return times

    def iter_frames(self, times, scale_to=None):
        """Yield RGB numpy frames: the latest captured frame at each time."""
        ts = [f[0] for f in self.frames]
        cache_idx, cache_img = None, None
        for t in times:
            i = max(0, bisect.bisect_right(ts, t) - 1)
            if i != cache_idx:
                im = Image.open(io.BytesIO(self.frames[i][1])).convert("RGB")
                if im.size != self.size:
                    im = im.resize(self.size, Image.LANCZOS)
                if scale_to:
                    im = im.resize(scale_to, Image.LANCZOS)
                cache_idx, cache_img = i, np.asarray(im)
            yield cache_img


# ─────────────────────────────────────────────────────────────────────────────
def glide(page, x, y, steps=28):
    page.mouse.move(x, y, steps=steps)


def center(locator):
    b = locator.bounding_box()
    return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2


def click(page, locator, pause=350):
    locator.scroll_into_view_if_needed()
    x, y = center(locator)
    glide(page, x, y)
    page.wait_for_timeout(120)
    page.mouse.click(x, y)
    page.wait_for_timeout(pause)


def set_slider(page, locator, value, vmin, vmax, thumb=18):
    """Drag a range input's thumb to `value` like a person would."""
    locator.scroll_into_view_if_needed()
    b = locator.bounding_box()
    cur = float(locator.input_value())
    span = b["width"] - thumb
    x0 = b["x"] + thumb / 2 + (cur - vmin) / (vmax - vmin) * span
    x1 = b["x"] + thumb / 2 + (value - vmin) / (vmax - vmin) * span
    y = b["y"] + b["height"] / 2
    glide(page, x0, y, steps=20)
    page.mouse.down()
    page.mouse.move(x1, y, steps=24)
    page.mouse.up()
    page.wait_for_timeout(300)


def smooth_scroll(page, dy, steps=30, per=16):
    for _ in range(steps):
        page.mouse.wheel(0, dy / steps)
        page.wait_for_timeout(per)


def wait_result(page, rec, timeout=300_000):
    """Wait for the render + image downloads, all inside a cut."""
    with rec.cut(keep_head=0.8):
        page.wait_for_selector("text=Download this frame", state="detached", timeout=10_000)
        page.wait_for_selector("text=Download this frame", timeout=timeout)
        page.wait_for_function(
            "() => [...document.querySelectorAll('section[aria-live] img')]"
            ".every(i => i.complete && i.naturalWidth > 0)", timeout=60_000)
        page.wait_for_timeout(250)


def sweep_compare(page):
    stage = page.get_by_role("slider", name="Compare original and edited")
    box = page.locator("section[aria-live] .aspect-square").first.bounding_box()
    y = box["y"] + box["height"] * 0.55
    x = lambda f: box["x"] + box["width"] * f
    glide(page, *center(stage))
    page.mouse.down()
    for f, steps in [(0.12, 40), (0.88, 70), (0.5, 35)]:
        page.mouse.move(x(f), y, steps=steps)
        page.wait_for_timeout(250)
    page.mouse.up()
    page.wait_for_timeout(500)


# ─────────────────────────────────────────────────────────────────────────────
def run_script(page, rec, photo, photo2):
    cta = page.locator("aside button.w-full")

    # 1. Hero, wait for "GPU online" (trimmed)
    with rec.cut(keep_head=0.0):
        page.wait_for_selector("text=GPU online", timeout=120_000)
        page.wait_for_timeout(1200)  # let the underline animation finish
    page.wait_for_timeout(1800)

    with rec.gif():
        # 2. Upload a photo
        page.set_input_files("input[type=file]", photo)
        page.wait_for_timeout(900)

        # 3. One edit → older
        click(page, page.get_by_role("radio", name="Older"))
        set_slider(page, page.locator("#strength"), 1.3, 0.2, 2.0)
        set_slider(page, page.locator("#preserve"), 0.6, 0.0, 1.0)
        click(page, cta, pause=50)
    wait_result(page, rec)
    with rec.gif():
        page.wait_for_timeout(700)
        sweep_compare(page)

    # 4. Younger (MP4 only)
    click(page, page.get_by_role("radio", name="Younger"))
    click(page, cta, pause=50)
    wait_result(page, rec)
    page.wait_for_timeout(600)
    sweep_compare(page)

    # 5. Timeline with the second photo
    if photo2:
        page.set_input_files("input[type=file]", photo2)
        page.wait_for_timeout(900)
    with rec.gif():
        click(page, page.get_by_role("radio", name="Timeline"))
        set_slider(page, page.locator("#strength"), 1.5, 0.2, 2.0)
        click(page, cta, pause=50)
    wait_result(page, rec)
    with rec.gif():
        page.wait_for_timeout(600)
        frames = page.locator(".film button")
        for i in range(frames.count()):
            click(page, frames.nth(i), pause=650)
    page.wait_for_timeout(500)
    sweep_compare(page)

    # 6. Show advanced settings + pipeline section, then back to top
    click(page, page.locator("summary", has_text="Advanced"), pause=900)
    smooth_scroll(page, 1300, steps=45)
    page.wait_for_timeout(2200)
    smooth_scroll(page, -2600, steps=45)
    page.wait_for_timeout(1500)


# ─────────────────────────────────────────────────────────────────────────────
def write_mp4(rec, path, fps):
    times = rec.sample_times([(rec.t_start, rec.t_end)], fps)
    w = imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=2,
                           ffmpeg_params=["-crf", "18", "-preset", "veryfast",
                                          "-movflags", "+faststart"], pixelformat="yuv420p")
    for fr in rec.iter_frames(times):
        w.append_data(fr)
    w.close()
    return len(times) / fps


def write_gif(rec, path, max_mb):
    spans = rec.gif_spans or [(rec.t_start, rec.t_end)]
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    W, H = rec.size
    for width, fps in [(960, 15), (840, 14), (760, 12), (680, 12), (600, 10), (520, 10)]:
        height = int(round(H * width / W / 2) * 2)
        times = rec.sample_times(spans, fps)
        with tempfile.TemporaryDirectory() as td:
            mid = os.path.join(td, "gif_src.mp4")
            w = imageio.get_writer(mid, fps=fps, codec="libx264", macro_block_size=2,
                                   ffmpeg_params=["-crf", "12", "-preset", "veryfast"], pixelformat="yuv420p")
            for fr in rec.iter_frames(times, scale_to=(width, height)):
                w.append_data(fr)
            w.close()
            vf = ("split[a][b];[a]palettegen=max_colors=192:stats_mode=diff[p];"
                  "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", mid,
                            "-filter_complex", vf, "-loop", "0", path], check=True)
        mb = os.path.getsize(path) / 1e6
        print(f"[GIF] {width}px @ {fps}fps, {len(times)/fps:.1f}s → {mb:.2f} MB")
        if mb <= max_mb:
            return mb
    print("[GIF] still above the limit — shorten the rec.gif() sections")
    return mb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--photo", required=True, help="photo for the older/younger edits")
    ap.add_argument("--photo2", help="optional different photo for the timeline")
    ap.add_argument("--out", default="recordings")
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--gif-mb", type=float, default=9.5)
    ap.add_argument("--headed", action="store_true", help="show the browser while recording")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not args.headed)
        ctx = browser.new_context(viewport={"width": args.width, "height": args.height},
                                  device_scale_factor=1)
        ctx.add_init_script(FAKE_CURSOR)
        page = ctx.new_page()
        page.goto(args.url, wait_until="networkidle")
        page.mouse.move(args.width * 0.7, args.height * 0.3)

        rec = Recorder(page, args.width, args.height)
        rec.start()
        try:
            run_script(page, rec, args.photo, args.photo2)
        finally:
            rec.stop()
            browser.close()

    print(f"[REC] {len(rec.frames)} frames captured, {len(rec.cuts)} waits trimmed "
          f"({sum(b - a for a, b in rec.cuts):.1f}s removed)")
    mp4 = os.path.join(args.out, "demo.mp4")
    secs = write_mp4(rec, mp4, args.fps)
    print(f"[MP4] {mp4}: {secs:.1f}s, {os.path.getsize(mp4)/1e6:.1f} MB")
    gif = os.path.join(args.out, "demo.gif")
    write_gif(rec, gif, args.gif_mb)
    print(f"[GIF] {gif}")


if __name__ == "__main__":
    main()
