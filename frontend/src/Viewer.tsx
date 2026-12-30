import { useEffect, useRef, useState, type PointerEvent, type ReactNode } from "react";
import { pct, type Legend } from "./api";

export interface Layer {
  key: string; label: string; left: string; right: string; leftLabel: string; rightLabel: string;
  overlay?: string; legend?: Legend; note?: ReactNode;
}
interface Props {
  layers: Layer[]; width: number; height: number; metres: number | null; hint: string;
  picked?: { col: number; row: number }; onPick?: (col: number, row: number) => void;
  box?: number[]; onArea?: (box: number[]) => void;
}
const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

export default function Viewer({ layers, width: W, height: H, metres, hint, picked, onPick, box: area, onArea }: Props) {
  const frame = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 800, h: 560 });
  const [t, setT] = useState({ k: 1, x: 0, y: 0 });
  const [split, setSplit] = useState(0.5);
  const [key, setKey] = useState(layers[0].key);
  const [opacity, setOpacity] = useState(0.75);
  const [measuring, setMeasuring] = useState(false);
  const [draft, setDraft] = useState<number[]>();
  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const layer = layers.find((l) => l.key === key) ?? layers[0];
  const fitK = Math.min(size.w / W, size.h / H);

  const fit = (s = size) => {
    const k = Math.min(s.w / W, s.h / H);
    setT({ k, x: (s.w - W * k) / 2, y: (s.h - H * k) / 2 });
  };
  useEffect(() => {
    const el = frame.current!;
    const o = new ResizeObserver(() => {
      const s = { w: el.clientWidth, h: el.clientHeight };
      setSize(s);
      fit(s);
    });
    o.observe(el);
    return () => o.disconnect();
  }, [W, H]);

  const zoom = (f: number, cx = size.w / 2, cy = size.h / 2) =>
    setT((p) => {
      const k = clamp(p.k * f, fitK * 0.8, 24);
      return { k, x: cx - ((cx - p.x) * k) / p.k, y: cy - ((cy - p.y) * k) / p.k };
    });
  const zoomRef = useRef(zoom);
  zoomRef.current = zoom;
  useEffect(() => {
    // React attaches wheel listeners as passive, so the page would scroll
    const el = frame.current!;
    const f = (e: WheelEvent) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      zoomRef.current(Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.002)), e.clientX - r.left, e.clientY - r.top);
    };
    el.addEventListener("wheel", f, { passive: false });
    return () => el.removeEventListener("wheel", f);
  }, []);

  const at = (e: PointerEvent) => {
    const r = frame.current!.getBoundingClientRect();
    return [Math.floor((e.clientX - r.left - t.x) / t.k), Math.floor((e.clientY - r.top - t.y) / t.k)];
  };
  const down = (e: PointerEvent) => {
    if (e.button) return;
    drag.current = { x: e.clientX, y: e.clientY, moved: false };
    frame.current!.setPointerCapture(e.pointerId);
    if (measuring) { const [c, r] = at(e); setDraft([clamp(c, 0, W), clamp(r, 0, H), clamp(c, 0, W), clamp(r, 0, H)]); }
  };
  const move = (e: PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    if (measuring) { const [c, r] = at(e); setDraft((b) => b && [b[0], b[1], clamp(c, 0, W), clamp(r, 0, H)]); return; }
    const dx = e.clientX - d.x, dy = e.clientY - d.y;
    if (!d.moved && Math.hypot(dx, dy) < 4) return;
    Object.assign(d, { moved: true, x: e.clientX, y: e.clientY });
    setT((p) => ({ ...p, x: p.x + dx, y: p.y + dy }));
  };
  const up = (e: PointerEvent) => {
    const d = drag.current;
    drag.current = null;
    if (measuring) {
      if (draft && Math.abs(draft[2] - draft[0]) > 1 && Math.abs(draft[3] - draft[1]) > 1) { onArea?.(draft); setMeasuring(false); }
      setDraft(undefined);
      return;
    }
    if (!d || d.moved) return;
    const [col, row] = at(e);
    if (col >= 0 && row >= 0 && col < W && row < H) onPick?.(col, row);
  };
  const slide = (e: PointerEvent) => {
    if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
    const r = frame.current!.getBoundingClientRect();
    setSplit(clamp((e.clientX - r.left) / r.width, 0.02, 0.98));
  };
  const img = { position: "absolute", left: 0, top: 0, width: W, height: H, maxWidth: "none", imageRendering: "pixelated",
    transform: `translate(${t.x}px,${t.y}px) scale(${t.k})`, transformOrigin: "0 0" } as const;
  const scale = metres ? [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000].find((m) => (m / metres) * t.k > 60) ?? 100000 : 0;
  const shown = draft ?? area;
  const tag = "pointer-events-none absolute rounded bg-[#14232b]/85 px-2 text-xs text-white";

  return (
    <section className="card overflow-hidden">
      <div className="flex flex-wrap items-center gap-x-1 gap-y-1 border-b border-line px-2 py-1.5">
        <div role="group" aria-label="Layer" className="flex flex-wrap gap-1">
          {layers.map((l) => (
            <button key={l.key} aria-pressed={layer.key === l.key} onClick={() => setKey(l.key)}
              className={`rounded-md px-3 py-1.5 text-sm font-medium ${layer.key === l.key ? "bg-accent text-on-accent" : "hover:bg-ground"}`}>{l.label}</button>
          ))}
        </div>
        <span className="ml-auto flex gap-1">
          {onArea && <button className={`btn ${measuring ? "border-rust" : ""}`} aria-pressed={measuring} onClick={() => setMeasuring(!measuring)}>{measuring ? "Drag a box" : "Measure area"}</button>}
          <button className="btn w-9" aria-label="Zoom out" onClick={() => zoom(1 / 1.5)}>−</button>
          <button className="btn w-9" aria-label="Zoom in" onClick={() => zoom(1.5)}>+</button>
          <button className="btn" onClick={() => fit()}>Fit</button>
        </span>
      </div>
      <div ref={frame} onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={() => { drag.current = null; setDraft(undefined); }}
        className="relative h-[min(66vh,720px)] cursor-crosshair touch-none overflow-hidden bg-[#5d666b] select-none">
        <img src={layer.right} alt={layer.rightLabel} draggable={false} style={img} />
        {layer.overlay && <img src={layer.overlay} alt={`${layer.label} map`} draggable={false} style={{ ...img, opacity }} />}
        <div className="absolute inset-0" style={{ clipPath: `inset(0 ${(1 - split) * 100}% 0 0)` }}>
          <div className="absolute inset-0 bg-[#5d666b]" />
          <img src={layer.left} alt={layer.leftLabel} draggable={false} style={img} />
        </div>
        {shown && <span className="pointer-events-none absolute border-2 border-white shadow-[0_0_0_1.5px_#14232b]"
          style={{ left: t.x + Math.min(shown[0], shown[2]) * t.k, top: t.y + Math.min(shown[1], shown[3]) * t.k, width: Math.abs(shown[2] - shown[0]) * t.k, height: Math.abs(shown[3] - shown[1]) * t.k }} />}
        {picked && <span className="pointer-events-none absolute size-4 -translate-1/2 rounded-full border-2 border-white shadow-[0_0_0_1.5px_#14232b]"
          style={{ left: t.x + (picked.col + 0.5) * t.k, top: t.y + (picked.row + 0.5) * t.k }} />}
        <div role="slider" tabIndex={0} aria-label={`Compare ${layer.leftLabel} and ${layer.rightLabel}`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(split * 100)}
          onPointerDown={(e) => { e.stopPropagation(); e.currentTarget.setPointerCapture(e.pointerId); }} onPointerMove={slide} onPointerUp={(e) => e.stopPropagation()}
          onKeyDown={(e) => { const d = { ArrowLeft: -0.03, ArrowRight: 0.03 }[e.key]; if (d) setSplit((s) => clamp(s + d, 0.02, 0.98)); }}
          className={`absolute inset-y-0 w-8 -translate-x-1/2 cursor-ew-resize ${measuring ? "pointer-events-none" : ""}`} style={{ left: pct(split, 2) }}>
          <span className="absolute inset-y-0 left-1/2 w-0.5 -translate-x-1/2 bg-white" />
          <span className="absolute top-1/2 left-1/2 -translate-1/2 rounded bg-white px-1.5 py-1 text-xs font-bold text-[#14232b]">↔</span>
        </div>
        <span className={`${tag} top-2 left-2 py-0.5`}>{layer.leftLabel}</span>
        <span className={`${tag} top-2 right-2 py-0.5`}>{layer.rightLabel}</span>
        {metres && <span className={`${tag} bottom-2 left-2 pt-0.5 pb-1.5`}>{scale >= 1000 ? `${scale / 1000} km` : `${scale} m`}
          <span className="block h-1 border-x border-b border-white" style={{ width: (scale / metres) * t.k }} /></span>}
      </div>
      <div className="flex min-h-12 flex-wrap items-center gap-x-6 gap-y-2 px-3 py-2 text-sm text-soft">
        {layer.note ?? (layer.legend ? (
          <span className="flex items-center gap-2"><span>{layer.legend.min}</span>
            <span className="h-3 w-36 border border-line" style={{ background: `linear-gradient(90deg,${layer.legend.colors.join()})` }} />
            <span>{layer.legend.max}</span><span>{layer.legend.unit}</span></span>
        ) : <span>{hint}</span>)}
        {layer.overlay && <label className="flex items-center gap-2">Overlay strength
          <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(+e.target.value)} className="w-28 accent-teal" /></label>}
      </div>
    </section>
  );
}
