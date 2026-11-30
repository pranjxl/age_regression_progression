import { useEffect, useRef, useState } from "react";
import { configured, getWorkerInfo, prepareImage, submitJob, getJob, publicUrl } from "./lib/api";
import Controls from "./components/Controls";
import CompareSlider from "./components/CompareSlider";

const GITHUB = import.meta.env.VITE_GITHUB_URL || "https://github.com/pranjxl/age_regression_progression";
const LINKEDIN = import.meta.env.VITE_LINKEDIN_URL || "https://www.linkedin.com/in/pranjal-singh-19b980316/";

const DEFAULTS = {
  mode: "pro",
  strength: 1.0,
  preserve_id: 0.5,
  delta_max: 3.0,
  source_age: "auto",
  align: true,
  timeline: false,
};

const PIPELINE = [
  ["Align", "MediaPipe landmarks warp the face into the FFHQ layout."],
  ["Encode", "SAM / pSp maps the face to an 18 × 512 W+ latent code."],
  ["Shift", "The trained latent adapter predicts ΔW; the code becomes W + αΔW."],
  ["Render", "The StyleGAN2 FFHQ generator turns the edited code back into a face."],
];

function useWorker() {
  const [info, setInfo] = useState({ online: false, gpu: null, queue: 0, loading: true });
  useEffect(() => {
    let alive = true;
    const tick = () =>
      getWorkerInfo()
        .then((d) => alive && setInfo({ ...d, loading: false }))
        .catch(() => alive && setInfo({ online: false, gpu: null, queue: 0, loading: false }));
    tick();
    const t = setInterval(tick, 8000);
    return () => { alive = false; clearInterval(t); };
  }, []);
  return info;
}

function StatusLight({ info }) {
  if (info.loading) return <span className="text-sm text-mist">Checking the GPU…</span>;
  return (
    <span className="inline-flex items-center gap-2.5 text-sm">
      <span
        className={`h-2.5 w-2.5 rounded-full ${
          info.online ? "sun-dot bg-sun" : "border border-sun-deep"
        }`}
        aria-hidden="true"
      />
      {info.online ? (
        <span className="text-sun">
          GPU online<span className="hidden text-mist sm:inline">{info.gpu ? `, ${info.gpu.replace(/^NVIDIA\s+/i, "")}` : ""}</span>
        </span>
      ) : (
        <span className="text-mist">GPU offline</span>
      )}
    </span>
  );
}

export default function App() {
  const worker = useWorker();
  const [params, setParams] = useState(DEFAULTS);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [phase, setPhase] = useState("idle"); // idle | uploading | queued | processing | done | error
  const [queuePos, setQueuePos] = useState(0);
  const [result, setResult] = useState(null);
  const [frame, setFrame] = useState(0);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const pollRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => () => clearTimeout(pollRef.current), []);

  const pick = (f) => {
    setError("");
    if (!f) return;
    if (!/^image\/(jpeg|png|webp)$/.test(f.type)) return setError("Use a JPG, PNG or WebP photo.");
    if (f.size > 15 * 1024 * 1024) return setError("That photo is over 15 MB. Choose a smaller one.");
    if (preview) URL.revokeObjectURL(preview);
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);
    setPhase("idle");
  };

  const poll = (id) => {
    getJob(id)
      .then((job) => {
        if (!job) throw new Error("The job expired. Run it again.");
        if (job.status === "done") {
          setResult(job.result);
          setFrame(job.result.outputs.length > 1 ? job.result.outputs.length - 1 : 0);
          setPhase("done");
          return;
        }
        if (job.status === "error") throw new Error(job.error || "The worker could not process this photo.");
        setPhase(job.status === "processing" ? "processing" : "queued");
        setQueuePos(job.queue_position || 0);
        pollRef.current = setTimeout(() => poll(id), 1200);
      })
      .catch((e) => { setError(e.message); setPhase("error"); });
  };

  const run = async () => {
    if (!file) return;
    setError("");
    setResult(null);
    setPhase("uploading");
    try {
      const blob = await prepareImage(file);
      const id = await submitJob(blob, params);
      setPhase("queued");
      poll(id);
    } catch (e) {
      setError(e.message);
      setPhase("error");
    }
  };

  const busy = ["uploading", "queued", "processing"].includes(phase);
  const canRun = configured && worker.online && file && !busy;
  const meta = result?.meta;
  const shortGpu = (g) => (g || "").replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "");
  const outputs = result?.outputs ?? [];
  const current = outputs[frame];

  const phaseText = {
    uploading: "Uploading the photo…",
    queued: queuePos > 0 ? `In the queue, ${queuePos} ahead of you…` : "Waiting for the GPU…",
    processing: `Rendering on ${worker.gpu || "the GPU"}…`,
  }[phase];

  const buttonText = params.timeline ? "Render the timeline" : params.mode === "pro" ? "Make it older" : "Make it younger";

  return (
    <div className="min-h-screen">
      <header className="mx-auto flex max-w-6xl items-center justify-between px-5 py-5 sm:px-8">
        <span className="relative inline-block pb-2 font-display text-xl font-bold tracking-tight">
          Age Shift
          <svg className="brand-underline absolute -bottom-0.5 left-[-4%] w-[108%]" viewBox="0 0 120 12" preserveAspectRatio="none" aria-hidden="true">
            <path d="M3 8.5 C 28 2.5, 58 2, 82 5.5 S 112 9.5, 117 4" fill="none" stroke="var(--color-sun)" strokeWidth="3.2" strokeLinecap="round" />
          </svg>
        </span>
        <StatusLight info={worker} />
      </header>

      <main className="mx-auto max-w-6xl px-5 pb-20 sm:px-8">
        <section className="pt-6 pb-10 sm:pt-10">
          <h1 className="max-w-3xl font-display text-4xl leading-[1.05] font-bold tracking-tight text-balance sm:text-6xl">
            Move a face through time without losing who it is.
          </h1>
          <p className="mt-5 max-w-2xl text-lg leading-relaxed text-mist">
            Upload a portrait and choose younger or older. The photo is encoded into StyleGAN2's latent
            space, shifted by a latent adapter I trained, and rendered back on my own GPU.
          </p>
        </section>

        {!worker.loading && !worker.online && (
          <div role="status" className="mb-8 rounded-md border border-sun-dim border-l-4 border-l-sun bg-ink-2 px-5 py-4 text-sm leading-relaxed text-mist">
            <span className="text-silver">The live demo is off right now.</span> The model runs on my laptop's
            RTX 3060, so it only works while I have the worker running. Results from earlier runs are shown below.
          </div>
        )}

        <div className="grid gap-8 lg:grid-cols-[360px_1fr] lg:gap-12">
          {/* ── Left: input + controls ── */}
          <aside className="space-y-6">
            <div
              onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => { e.preventDefault(); setDragging(false); pick(e.dataTransfer.files?.[0]); }}
              className={`relative flex aspect-[4/3] items-center justify-center overflow-hidden rounded-md border border-dashed transition-colors ${
                dragging ? "border-sun bg-ink-2" : "border-sun-deep/70 bg-ink-2/60 hover:border-sun"
              }`}
            >
              {preview ? (
                <img src={preview} alt="Your photo" className="h-full w-full object-cover" />
              ) : (
                <div className="px-6 text-center">
                  <p className="text-silver">Drop a portrait here</p>
                  <p className="mt-1 text-sm text-mist">A clear, front-facing face works best.</p>
                </div>
              )}
              <button
                type="button"
                onClick={() => inputRef.current?.click()}
                className="absolute bottom-3 right-3 rounded border border-sun-deep bg-ink/85 px-3 py-1.5 text-sm text-sun backdrop-blur hover:border-sun"
              >
                {preview ? "Change photo" : "Choose photo"}
              </button>
              <input
                ref={inputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                className="sr-only"
                onChange={(e) => pick(e.target.files?.[0])}
              />
            </div>

            <Controls params={params} setParams={setParams} />

            <button
              type="button"
              onClick={run}
              disabled={!canRun}
              className="w-full rounded-md bg-sun px-5 py-3.5 font-display text-lg font-bold text-ink transition-colors shadow-[0_0_0_1px_var(--color-sun-deep),0_6px_24px_-8px_rgba(255,210,63,.55)] hover:bg-sun-deep disabled:cursor-not-allowed disabled:bg-ink-3 disabled:text-mist disabled:shadow-none"
            >
              {busy ? "Working…" : buttonText}
            </button>
            {!worker.online && !worker.loading && (
              <p className="-mt-3 text-center text-xs text-mist">Available when the GPU is online.</p>
            )}
            {worker.online && !file && <p className="-mt-3 text-center text-xs text-mist">Choose a photo to start.</p>}
            {error && <p role="alert" className="text-sm text-alert">{error}</p>}
          </aside>

          {/* ── Right: stage ── */}
          <section aria-live="polite" className="min-w-0 rounded-lg border border-sun-dim p-2 sm:p-3">
            {result && current ? (
              <div className="space-y-4">
                <CompareSlider
                  before={publicUrl(result.aligned)}
                  after={publicUrl(current.path)}
                  beforeLabel="Original"
                  afterLabel={current.label}
                />

                {outputs.length > 1 && (
                  <div className="film overflow-x-auto rounded-sm">
                    <div className="grid min-w-[520px] grid-cols-5 gap-2">
                      {outputs.map((o, i) => (
                        <button
                          key={o.path}
                          type="button"
                          onClick={() => setFrame(i)}
                          aria-pressed={i === frame}
                          className={`overflow-hidden rounded-sm ring-2 transition ${
                            i === frame ? "ring-sun" : "ring-sun-dim opacity-70 hover:opacity-100 hover:ring-sun-deep"
                          }`}
                        >
                          <img src={publicUrl(o.path)} alt={o.label} className="aspect-square w-full object-cover" />
                          <span className="block bg-ink px-1 py-1 text-[11px] text-mist">
                            {o.label}
                            {meta?.estimated_output_ages?.[i] != null && `, ~${Math.round(meta.estimated_output_ages[i])}`}
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                <dl className="grid grid-cols-2 gap-x-6 gap-y-3 border-t border-sun-dim pt-4 text-sm sm:grid-cols-4">
                  {meta?.estimated_input_age != null && (
                    <div><dt className="text-mist">Estimated age in</dt><dd className="text-silver tabular-nums">~{Math.round(meta.estimated_input_age)} yrs</dd></div>
                  )}
                  {meta?.estimated_output_ages?.[frame] != null && (
                    <div><dt className="text-mist">Estimated age out</dt><dd className="text-silver tabular-nums">~{Math.round(meta.estimated_output_ages[frame])} yrs</dd></div>
                  )}
                  <div><dt className="text-mist">Edit</dt><dd className="text-silver tabular-nums">α = {meta?.alphas?.[frame]}</dd></div>
                  <div><dt className="text-mist">Render time</dt><dd className="text-silver tabular-nums">{meta?.seconds}s on {shortGpu(meta?.gpu)}</dd></div>
                </dl>
                {meta && !meta.face_found && (
                  <p className="text-sm text-alert">No face was detected, so the photo was used without alignment. Results may look off.</p>
                )}

                <a
                  href={`${publicUrl(current.path)}?download=age-shift-${current.label.toLowerCase().replace(/\s+/g, "-")}.jpg`}
                  className="inline-block rounded-md border border-sun-deep px-4 py-2 text-sm text-sun hover:border-sun hover:bg-sun hover:text-ink"
                >
                  Download this frame
                </a>
              </div>
            ) : busy ? (
              <div className="grid aspect-square w-full place-items-center rounded-md bg-ink-2">
                <div className="text-center">
                  <span className="sun-dot mx-auto mb-4 block h-3 w-3 rounded-full bg-sun" aria-hidden="true" />
                  <p className="text-silver">{phaseText}</p>
                  <p className="mt-1 text-sm text-mist">Usually a few seconds once the GPU picks it up.</p>
                </div>
              </div>
            ) : !worker.online && !worker.loading ? (
              <figure>
                <img src="/samples/results.png" alt="Earlier results: input faces with younger and older edits" className="w-full rounded-md" />
                <figcaption className="mt-3 text-sm text-mist">Earlier outputs from the same pipeline.</figcaption>
              </figure>
            ) : (
              <div className="grid aspect-square w-full place-items-center rounded-md bg-ink-2 px-8 text-center">
                <p className="max-w-sm text-mist">
                  Your result appears here. Drag across it to compare the original with the edited face.
                </p>
              </div>
            )}
          </section>
        </div>

        <section className="mt-24">
          <h2 className="font-display text-2xl font-bold tracking-tight sm:text-3xl">What happens to your photo</h2>
          <ol className="mt-8 grid gap-8 sm:grid-cols-2 lg:grid-cols-4">
            {PIPELINE.map(([t, d], i) => (
              <li key={t} className="border-t-2 border-sun-dim pt-4 first:border-sun">
                <span className="font-display text-sm text-sun">{i + 1}</span>
                <h3 className="mt-1 font-display text-lg font-bold">{t}</h3>
                <p className="mt-2 text-sm leading-relaxed text-mist">{d}</p>
              </li>
            ))}
          </ol>
          <p className="mt-8 max-w-2xl text-sm leading-relaxed text-mist">
            Uploads and results are deleted automatically after 15 minutes. Only upload photos you have the right to use.
            This is a research and portfolio demo.
          </p>
        </section>
      </main>

      <footer className="border-t border-sun-dim">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-5 py-6 text-sm text-mist sm:px-8">
          <span>Made by <span className="text-sun">Pranjal Singh</span></span>
          <span className="flex gap-5">
            <a href={GITHUB} className="hover:text-sun" target="_blank" rel="noreferrer">Source on GitHub</a>
            <a href={LINKEDIN} className="hover:text-sun" target="_blank" rel="noreferrer">LinkedIn</a>
          </span>
        </div>
      </footer>
    </div>
  );
}
