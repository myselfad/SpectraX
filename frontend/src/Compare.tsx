import { useEffect, useState } from "react";
import { api, message, pct, type Change, type Job, type JobRow } from "./api";
import { title } from "./Home";
import { Row } from "./Scene";
import Viewer, { type Layer } from "./Viewer";

const when = (j: JobRow) => j.acquired ?? new Date(j.created * 1000).toLocaleDateString();

export default function Compare({ jobs, initial }: { jobs?: JobRow[]; initial: string[] }) {
  const done = (jobs ?? []).filter((j) => j.status === "completed");
  const [a, setA] = useState(initial[0] ?? "");
  const [b, setB] = useState(initial[1] ?? "");
  const [r, setR] = useState<Change>();
  const [job, setJob] = useState<Job>();
  const [error, setError] = useState("");
  const before = done.find((j) => j.id === a), after = done.find((j) => j.id === b);
  const ready = !!before && !!after;

  useEffect(() => {
    setR(undefined);
    setError("");
    if (!ready) return;
    let live = true;
    Promise.all([api.compare(a, b), api.status(b)]).then(([c, j]) => { if (live) { setR(c); setJob(j); } }).catch((e) => live && setError(message(e)));
    return () => { live = false; };
  }, [a, b, ready]);

  const others = (id: string) => { const s = done.find((j) => j.id === id); return done.filter((j) => j.id !== id && (!s || j.grid === s.grid)); };
  const paired = done.some((j) => others(j.id).length);
  const img = (id: string, l: string) => `/api/preview/${id}/${l}.png`;
  const ha = (v: number | null) => (v === null ? "" : ` (${v.toFixed(1)} ha)`);
  const labels = before && after && { leftLabel: `Before, ${when(before)}`, rightLabel: `After, ${when(after)}` };
  const layers: Layer[] = labels && r ? [
    { key: "change", label: "Reliable change", left: img(a, "sr_rgb"), right: img(b, "sr_rgb"), overlay: `/api/compare/${a}/${b}.png`, ...labels,
      note: <span className="flex gap-4">{(["gain", "loss"] as const).map((k) => <span key={k} className="flex items-center gap-1.5"><span className="size-3" style={{ background: r.colors[k] }} />Vegetation {k}</span>)}</span> },
    { key: "rgb", label: "True colour", left: img(a, "sr_rgb"), right: img(b, "sr_rgb"), ...labels },
    { key: "nir", label: "Infrared", left: img(a, "sr_nir"), right: img(b, "sr_nir"), ...labels },
    { key: "ndvi", label: "Vegetation (NDVI)", left: img(a, "sr_ndvi"), right: img(b, "sr_ndvi"), legend: job?.legends?.ndvi, ...labels },
  ] : [];

  return (
    <>
      <h1 className="text-2xl font-semibold">Compare two dates</h1>
      <p className="mt-1 max-w-[70ch] text-soft">Shows where vegetation changed, counting only changes larger than the error ranges of both images.</p>
      {jobs && !paired ? (
        <div className="card mt-6 max-w-2xl p-5"><h2 className="font-semibold">You need the same place on two dates</h2>
          <p className="mt-1 text-soft">Load a place from the map and run it. On its results page, use “Get earlier image” to fetch the matching image.</p>
          <a href="#" className="btn mt-4">Go to scenes</a></div>
      ) : (
        <div className="mt-5 flex flex-wrap items-end gap-3">
          <label className="w-72 text-sm"><span className="mb-1 block text-soft">Before</span>
            <select className="field" value={a} onChange={(e) => { setA(e.target.value); if (!others(e.target.value).some((j) => j.id === b)) setB(""); }}>
              <option value="">Choose a scene</option>{done.filter((j) => others(j.id).length).map((j) => <option key={j.id} value={j.id}>{title(j)}, {when(j)}</option>)}</select></label>
          <label className="w-72 text-sm"><span className="mb-1 block text-soft">After</span>
            <select className="field" value={b} disabled={!a} onChange={(e) => setB(e.target.value)}>
              <option value="">{a ? "Choose a scene" : "Choose the first scene"}</option>{a && others(a).map((j) => <option key={j.id} value={j.id}>{title(j)}, {when(j)}</option>)}</select></label>
          <button className="btn" disabled={!ready} onClick={() => { setA(b); setB(a); }}>Swap</button>
        </div>
      )}
      {error && <p role="alert" className="mt-4 text-bad">{error}</p>}
      {ready && !r && !error && <p className="mt-4 text-soft">Comparing scenes</p>}
      {r && job && (
        <div className="mt-5 grid gap-5 xl:grid-cols-[minmax(0,1fr)_330px]">
          <Viewer key={a + b} layers={layers} width={job.input.width * 4} height={job.input.height * 4} metres={job.input.units === "metre" ? job.input.pixel_size[0] / 4 : null} hint="Drag to pan, scroll to zoom, move the slider to compare." />
          <aside className="card self-start p-5">
            <h2 className="font-semibold">Vegetation change</h2>
            <p className="mt-1 text-4xl font-semibold">{pct(r.gain + r.loss, 1)}</p>
            <p className="mb-3 text-sm text-soft">of the area changed by more than the error.</p>
            <dl>
              <Row k="Gained vegetation">{pct(r.gain, 1)}{ha(r.gain_ha)}</Row>
              <Row k="Lost vegetation">{pct(r.loss, 1)}{ha(r.loss_ha)}</Row>
              <Row k="Too uncertain to count">{pct(r.rejected, 1)}</Row>
              <Row k="Mean NDVI">{r.ndvi_before.toFixed(2)} → {r.ndvi_after.toFixed(2)}</Row>
            </dl>
            <p className="mt-3 text-sm text-soft">A change counts when NDVI moves by more than {r.min_change} and by more than both 90% ranges combined. Those ranges cover sharpening errors. They do not cover haze, shadows or season, so compare similar times of year.</p>
          </aside>
        </div>
      )}
    </>
  );
}
