import { useState, type ReactNode } from "react";
import { api, BANDS, message, pct, type Job } from "./api";

const NAMES = { B02: "Blue", B03: "Green", B04: "Red", B08: "Near infrared" };

export function Row({ k, children }: { k: string; children: ReactNode }) {
  return <div className="flex justify-between gap-4 border-b border-line py-1.5 text-sm last:border-0"><dt className="text-soft">{k}</dt><dd className="text-right font-medium">{children}</dd></div>;
}

export function Setup({ job, onStart }: { job: Job; onStart: (j: Job) => void }) {
  const i = job.input;
  const [order, setOrder] = useState(i.band_order);
  const [scale, setScale] = useState(String(i.suggested_scale));
  const [offset, setOffset] = useState(String(i.suggested_offset));
  const [passes, setPasses] = useState(8);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const dup = new Set(order).size !== 4;
  const bad = !(Number(scale) > 0) || offset.trim() === "" || !Number.isFinite(Number(offset));

  const start = async () => {
    setBusy(true);
    try { onStart(await api.process({ job_id: job.id, passes, band_order: order, scale: Number(scale), offset: Number(offset) })); }
    catch (e) { setError(message(e)); setBusy(false); }
  };

  return (
    <div className="grid max-w-5xl gap-6 md:grid-cols-2">
      <section className="card p-5">
        <h2 className="mb-2 font-semibold">What is in this file</h2>
        <dl>
          <Row k="Size">{i.width} × {i.height} px, {(job.size / 1e6).toFixed(1)} MB</Row>
          <Row k="Bands">{i.count}, {i.dtype}</Row>
          <Row k="Pixel spacing">{+i.pixel_size[0].toFixed(6)} {i.units === "metre" ? "m" : i.units ?? "units"}</Row>
          <Row k="Coordinate system">{i.crs ?? "None"}</Row>
          <Row k="Centre">{i.center_lonlat ? `${i.center_lonlat[1]}°, ${i.center_lonlat[0]}°` : "Unknown"}</Row>
          <Row k="Valid pixels">{pct(i.valid_fraction, 1)}</Row>
          <Row k="Output">{i.width * 4} × {i.height * 4} px</Row>
        </dl>
        {i.warnings.map((w) => <p key={w} className="mt-3 border-l-3 border-rust pl-3 text-sm">{w}</p>)}
      </section>
      <form className="card p-5" onSubmit={(e) => { e.preventDefault(); start(); }}>
        <h2 className="mb-3 font-semibold">How to read it</h2>
        <div className="grid grid-cols-2 gap-3">
          {BANDS.map((b, k) => (
            <label key={b} className="text-sm"><span className="mb-1 block text-soft">{NAMES[b]} ({b})</span>
              <select className="field" value={order[k]} onChange={(e) => setOrder(order.map((v, n) => (n === k ? +e.target.value : v)))}>
                {Array.from({ length: i.count }, (_, n) => <option key={n} value={n + 1}>Band {n + 1}{i.band_descriptions[n] ? `: ${i.band_descriptions[n]}` : ""}</option>)}
              </select>
            </label>
          ))}
          <label className="text-sm"><span className="mb-1 block text-soft">Add to values</span>
            <input className="field" inputMode="numeric" value={offset} onChange={(e) => setOffset(e.target.value)} /></label>
          <label className="text-sm"><span className="mb-1 block text-soft">Then divide by</span>
            <input className="field" inputMode="numeric" value={scale} onChange={(e) => setScale(e.target.value)} /></label>
        </div>
        <label className="mt-4 block text-sm">
          <span className="flex justify-between"><span className="text-soft">Uncertainty passes</span><b>{passes}</b></span>
          <input type="range" min={2} max={18} value={passes} onChange={(e) => setPasses(+e.target.value)} className="w-full accent-teal" />
          <span className="text-soft">Error ranges were calibrated with 8. More passes take proportionally longer.</span>
        </label>
        {dup && <p className="mt-3 text-sm text-bad">Choose a different file band for each colour.</p>}
        {bad && <p className="mt-3 text-sm text-bad">Enter a number to add, and a divisor above zero.</p>}
        {(error || job.error) && <p role="alert" className="mt-3 text-sm text-bad">{error || job.error}</p>}
        <button className="btn-main mt-5" disabled={busy || dup || bad}>Super-resolve scene</button>
      </form>
    </div>
  );
}

const STAGES = ["queued", "loading model", "validating", "tiling", "super-resolution", "validating output", "rendering previews"];
const STAGE_LABEL: Record<string, string> = {
  queued: "Waiting for other scenes", "loading model": "Loading the model", validating: "Checking the input", tiling: "Planning tiles",
  "super-resolution": "Reconstructing and estimating uncertainty", "validating output": "Checking georeferencing", "rendering previews": "Rendering previews",
};

export function Progress({ job, onCancel }: { job: Job; onCancel: () => void }) {
  const [asked, setAsked] = useState(false);
  const at = STAGES.indexOf(job.stage);
  return (
    <section className="max-w-xl card p-5" aria-live="polite">
      <ol className="space-y-2">
        {STAGES.map((s, i) => (
          <li key={s} className={i === at ? "font-semibold" : i < at ? "text-soft" : "text-soft/60"}>
            <span className="inline-block w-6 text-teal">{i < at ? "✓" : i === at ? "▸" : ""}</span>{STAGE_LABEL[s]}
            {s === "super-resolution" && i === at && (
              <span className="mt-1.5 ml-6 block h-2 bg-ground" role="progressbar" aria-valuenow={Math.round(job.progress * 100)} aria-valuemin={0} aria-valuemax={100}>
                <span className="block h-full bg-teal transition-[width]" style={{ width: pct(job.progress) }} />
              </span>
            )}
          </li>
        ))}
      </ol>
      <button className="btn mt-5" disabled={asked} onClick={() => { setAsked(true); onCancel(); }}>{asked ? "Stopping after this tile" : "Cancel"}</button>
    </section>
  );
}
