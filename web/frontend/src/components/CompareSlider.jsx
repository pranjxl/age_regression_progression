import { useRef, useState } from "react";

/** Before/after viewer: drag (or use arrow keys) to reveal the edited face. */
export default function CompareSlider({ before, after, beforeLabel = "Original", afterLabel }) {
  const [pos, setPos] = useState(50);
  const box = useRef(null);

  const move = (clientX) => {
    const r = box.current.getBoundingClientRect();
    setPos(Math.max(0, Math.min(100, ((clientX - r.left) / r.width) * 100)));
  };

  const onPointerDown = (e) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    move(e.clientX);
  };

  return (
    <div
      ref={box}
      className="relative aspect-square w-full select-none overflow-hidden rounded-md bg-ink-2 touch-none"
      onPointerDown={onPointerDown}
      onPointerMove={(e) => e.buttons === 1 && move(e.clientX)}
    >
      <img src={after} alt={afterLabel} className="absolute inset-0 h-full w-full object-cover" draggable={false} />
      <div className="absolute inset-0 overflow-hidden" style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}>
        <img src={before} alt={beforeLabel} className="h-full w-full object-cover" draggable={false} />
      </div>

      <div className="pointer-events-none absolute inset-y-0 w-0.5 bg-sun" style={{ left: `${pos}%` }} />
      <button
        type="button"
        role="slider"
        aria-label="Compare original and edited"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(pos)}
        onKeyDown={(e) => {
          if (e.key === "ArrowLeft") setPos((p) => Math.max(0, p - 5));
          if (e.key === "ArrowRight") setPos((p) => Math.min(100, p + 5));
        }}
        className="absolute top-1/2 grid h-10 w-10 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full border-2 border-sun bg-ink/85 text-sun backdrop-blur"
        style={{ left: `${pos}%` }}
      >
        <svg width="18" height="18" viewBox="0 0 18 18" fill="none" aria-hidden="true">
          <path d="M6 4 2 9l4 5M12 4l4 5-4 5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>

      <span className="absolute bottom-3 left-3 rounded border border-sun-dim bg-ink/80 px-2 py-1 text-xs text-silver">{beforeLabel}</span>
      <span className="absolute bottom-3 right-3 rounded border border-sun-deep bg-ink/80 px-2 py-1 text-xs text-sun">{afterLabel}</span>
    </div>
  );
}
