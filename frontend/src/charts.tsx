import { useState, type PointerEvent } from "react";
import { pct, type Point } from "./api";

const TEAL = "var(--teal)", RUST = "var(--rust)", GRID = "var(--line)", INK = "var(--ink)", SOFT = "var(--soft)", SHEET = "var(--sheet)";
const nice = (max: number) => { const p = 10 ** Math.floor(Math.log10(max)); return [1, 1.5, 2, 3, 4, 5, 6, 8, 10].map((m) => m * p).find((m) => m >= max)!; };

export function Key({ color, children, dash }: { color: string; children: React.ReactNode; dash?: boolean }) {
  return <span className="inline-flex items-center gap-1.5 text-sm text-soft"><svg width="18" height="8" aria-hidden><line x1="0" x2="18" y1="4" y2="4" stroke={color} strokeWidth="2.5" strokeDasharray={dash ? "4 3" : undefined} /></svg>{children}</span>;
}

/** Output spectrum with calibrated 90% intervals, beside the 10 m observation. */
export function Spectrum({ point }: { point: Point }) {
  const [hover, setHover] = useState<number>();
  const W = 290, H = 170, L = 38, B = 22;
  const top = nice(Math.max(...point.bands.map((b) => Math.max(b.input, b.sr + b.half_width)), 0.05));
  const x = (i: number) => L + 32 + i * ((W - L - 50) / 3), y = (v: number) => 8 + (H - B - 8) * (1 - Math.max(0, v) / top);
  const h = hover === undefined ? undefined : point.bands[hover];
  return (
    <figure className="mt-2">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={point.bands.map((b) => `${b.band}: input ${b.input}, output ${b.sr} plus or minus ${b.half_width}`).join("; ")}>
        {[0, 0.5, 1].map((f) => <g key={f}><line x1={L} x2={W} y1={y(f * top)} y2={y(f * top)} stroke={GRID} /><text x={L - 5} y={y(f * top) + 4} textAnchor="end" fontSize="11" fill={SOFT}>{+(f * top).toFixed(3)}</text></g>)}
        {point.bands.map((b, i) => (
          <g key={b.band} onPointerEnter={() => setHover(i)} onPointerLeave={() => setHover(undefined)}>
            <rect x={x(i) - 28} y={0} width={56} height={H} fill={hover === i ? "var(--ground)" : "transparent"} />
            <line x1={x(i) + 7} x2={x(i) + 7} y1={y(b.sr - b.half_width)} y2={y(b.sr + b.half_width)} stroke={TEAL} strokeWidth="2" />
            <circle cx={x(i) + 7} cy={y(b.sr)} r="4.5" fill={TEAL} stroke={SHEET} strokeWidth="1.5" />
            <rect x={x(i) - 12} y={y(b.input) - 4} width="8" height="8" fill={RUST} stroke={SHEET} strokeWidth="1" />
            <text x={x(i)} y={H - 5} textAnchor="middle" fontSize="12" fill={INK}>{b.band}</text>
          </g>
        ))}
      </svg>
      <figcaption className="min-h-10 text-sm text-soft">
        {h ? <>{h.band}: output {h.sr.toFixed(3)} ± {h.half_width.toFixed(3)}, original {h.input.toFixed(3)}</>
          : <><span className="mr-1 inline-block size-2.5" style={{ background: RUST }} />Original (10 m) <span className="mr-1 ml-3 inline-block size-2.5 rounded-full" style={{ background: TEAL }} />Output with 90% range</>}
      </figcaption>
    </figure>
  );
}

export interface Series { name: string; color: string; points: [number, number][]; dash?: boolean; dots?: boolean }

export function LineChart({ series, xLabel, yLabel, xMax = 1, yMax = 1, format = (v) => pct(v), label }: {
  series: Series[]; xLabel: string; yLabel: string; xMax?: number; yMax?: number; format?: (v: number) => string; label: string;
}) {
  const [at, setAt] = useState<number>();
  const W = 460, H = 290, L = 48, B = 42;
  const x = (v: number) => L + ((W - L - 22) * v) / xMax, y = (v: number) => 10 + (H - B - 10) * (1 - v / yMax);
  const xs = series[0].points.map((p) => p[0]);
  const move = (e: PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect(), v = ((((e.clientX - r.left) / r.width) * W - L) / (W - L - 22)) * xMax;
    setAt(xs.reduce((b, p, i) => (Math.abs(p - v) < Math.abs(xs[b] - v) ? i : b), 0));
  };
  return (
    <figure>
      <div className="mb-1 flex flex-wrap gap-x-4">{series.map((s) => <Key key={s.name} color={s.color} dash={s.dash}>{s.name}{at !== undefined && s.points[at] && <b className="text-ink">{format(s.points[at][1])}</b>}</Key>)}</div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={label} onPointerMove={move} onPointerLeave={() => setAt(undefined)}>
        {[0, 0.25, 0.5, 0.75, 1].map((f) => <g key={f} fontSize="12" fill={SOFT}><line x1={L} x2={W - 22} y1={y(f * yMax)} y2={y(f * yMax)} stroke={GRID} />
          <text x={L - 6} y={y(f * yMax) + 4} textAnchor="end">{pct(f * yMax)}</text><text x={x(f * xMax)} y={H - B + 18} textAnchor="middle">{pct(f * xMax)}</text></g>)}
        <text x={(W + L) / 2} y={H - 4} textAnchor="middle" fontSize="12" fill={INK}>{xLabel}</text>
        <text x={12} y={(H - B) / 2} textAnchor="middle" fontSize="12" fill={INK} transform={`rotate(-90 12 ${(H - B) / 2})`}>{yLabel}</text>
        {at !== undefined && <line x1={x(xs[at])} x2={x(xs[at])} y1={10} y2={H - B} stroke={SOFT} />}
        {series.map((s) => <g key={s.name}><polyline fill="none" stroke={s.color} strokeWidth="2" strokeDasharray={s.dash ? "5 4" : undefined} points={s.points.map((p) => `${x(p[0])},${y(p[1])}`).join(" ")} />
          {s.dots && s.points.map((p) => <circle key={p[0]} cx={x(p[0])} cy={y(p[1])} r="4" fill={s.color} stroke={SHEET} strokeWidth="2" />)}</g>)}
      </svg>
    </figure>
  );
}
