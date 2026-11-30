function Segmented({ value, onChange, options, label }) {
  return (
    <div role="radiogroup" aria-label={label} className="grid grid-cols-2 gap-1 rounded-md border border-sun-dim bg-ink p-1">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          onClick={() => onChange(o.value)}
          className={`rounded px-3 py-2 text-sm font-medium transition-colors ${
            value === o.value ? "bg-sun text-ink" : "text-mist hover:text-sun"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

function Slider({ id, label, hint, value, min, max, step, onChange, format = (v) => v, disabled }) {
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <label htmlFor={id} className="text-sm text-silver">{label}</label>
        <output htmlFor={id} className="text-sm tabular-nums text-mist">{format(value)}</output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        style={{ "--pct": `${((value - min) / (max - min)) * 100}%` }}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {hint && <p className="text-xs leading-relaxed text-mist">{hint}</p>}
    </div>
  );
}

export default function Controls({ params, setParams }) {
  const set = (k) => (v) => setParams((p) => ({ ...p, [k]: v }));

  return (
    <div className="space-y-5">
      <Segmented
        label="Output"
        value={params.timeline ? "timeline" : "single"}
        onChange={(v) => set("timeline")(v === "timeline")}
        options={[
          { value: "single", label: "One edit" },
          { value: "timeline", label: "Timeline" },
        ]}
      />

      {!params.timeline && (
        <Segmented
          label="Direction"
          value={params.mode}
          onChange={set("mode")}
          options={[
            { value: "reg", label: "Younger" },
            { value: "pro", label: "Older" },
          ]}
        />
      )}

      <Slider
        id="strength"
        label="Edit strength"
        value={params.strength}
        min={0.2}
        max={2}
        step={0.1}
        onChange={set("strength")}
        format={(v) => `α ${v.toFixed(1)}`}
        hint={params.timeline ? "The timeline runs from −α to +α in five frames." : null}
      />

      <Slider
        id="preserve"
        label="Keep face structure"
        value={params.preserve_id}
        min={0}
        max={1}
        step={0.05}
        onChange={set("preserve_id")}
        format={(v) => `${Math.round(v * 100)}%`}
        hint="Higher values protect the coarse layers (jaw, skull) and change mostly skin and hair."
      />

      <div>
        <div className="flex items-center justify-between">
          <span className="text-sm text-silver">Age in the photo</span>
          <label className="flex cursor-pointer items-center gap-2 text-sm text-mist">
            <input
              type="checkbox"
              className="h-4 w-4 accent-[var(--color-sun)]"
              checked={params.source_age === "auto"}
              onChange={(e) => set("source_age")(e.target.checked ? "auto" : 30)}
            />
            Estimate it
          </label>
        </div>
        {params.source_age !== "auto" && (
          <Slider
            id="source-age"
            label="Approximate age"
            value={params.source_age}
            min={5}
            max={90}
            step={1}
            onChange={set("source_age")}
            format={(v) => `${v} yrs`}
          />
        )}
      </div>

      <details className="group rounded-md border border-sun-dim px-4 py-3 open:border-sun-deep">
        <summary className="cursor-pointer text-sm text-mist group-open:text-sun">Advanced</summary>
        <div className="mt-4 space-y-5">
          <Slider
            id="delta-max"
            label="Max change per layer"
            value={params.delta_max}
            min={0.5}
            max={6}
            step={0.25}
            onChange={set("delta_max")}
            format={(v) => `‖ΔW‖ ≤ ${v}`}
            hint="Caps the adapter's delta on each W+ layer so the frozen generator stays stable."
          />
          <label className="flex cursor-pointer items-center gap-2 text-sm text-silver">
            <input
              type="checkbox"
              className="h-4 w-4 accent-[var(--color-sun)]"
              checked={params.align}
              onChange={(e) => set("align")(e.target.checked)}
            />
            Align the face first (turn off only for pre-cropped FFHQ images)
          </label>
        </div>
      </details>
    </div>
  );
}
