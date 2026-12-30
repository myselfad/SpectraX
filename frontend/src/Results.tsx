import { useEffect, useRef, useState } from "react";
import { api, BANDS, message, pct, type Job, type JobRow, type Point, type Region, type Report } from "./api";
import { Spectrum } from "./charts";
import { Row } from "./Scene";
import Viewer, { type Layer } from "./Viewer";

const FILES = [
  ["sr", "Super-resolved GeoTIFF", "4 bands, reflectance × 10000"], ["uncertainty", "Uncertainty GeoTIFF", "90% half-width per band"],
  ["reliability", "Reliability GeoTIFF", "Probability per pixel"], ["preview", "Preview image", "True-colour PNG"], ["report", "Validation report", "JSON, with all settings"],
];
const CHECKS: Record<string, string> = { crs: "Coordinate system", extent: "Extent", pixel_spacing: "Pixel spacing", dimensions: "Dimensions", band_count: "Bands" };

export default function Results({ job, jobs }: { job: Job; jobs: JobRow[] }) {
  const [report, setReport] = useState<Report>();
  const [legends, setLegends] = useState(job.legends ?? {});
  const [point, setPoint] = useState<Point>();
  const [error, setError] = useState("");
  const [area, setArea] = useState<Region>();
  const latest = useRef(0);
  useEffect(() => {
    api.results(job.id).then((r) => { setReport(r.report); setLegends(r.job.legends ?? {}); }).catch((e) => setError(message(e)));
  }, [job.id]);
  const pick = async (col: number, row: number) => {
    const n = ++latest.current;
    try { const p = await api.point(job.id, col, row); if (n === latest.current) { setPoint(p); setError(""); } } catch (e) { setError(message(e)); }
  };
  const measure = async (box: number[]) => {
    try { setArea(await api.region(job.id, box)); setError(""); } catch (e) { setError(message(e)); }
  };
  if (!report) return error ? <p role="alert" className="text-bad">{error}</p> : <p className="text-soft">Loading results</p>;
  const { reliability: r, uncertainty: u, observation_consistency: o, geospatial: g } = report;
  const m = report.input.crs && job.input.units === "metre" ? report.output.pixel_size[0] : null;
  const src = (l: string) => `/api/preview/${job.id}/${l}.png?v=${encodeURIComponent(report.created)}`;
  const names = { leftLabel: `Original, ${report.input.pixel_size[0]} m`, rightLabel: `SpectraX, ${report.output.pixel_size[0]} m grid` };
  const layers: Layer[] = [
    { key: "rgb", label: "True colour", left: src("input_rgb"), right: src("sr_rgb"), ...names },
    { key: "nir", label: "Infrared", left: src("input_nir"), right: src("sr_nir"), ...names },
    { key: "ndvi", label: "Vegetation (NDVI)", left: src("input_ndvi"), right: src("sr_ndvi"), legend: legends.ndvi, ...names },
    { key: "uncertainty", label: "Uncertainty", left: src("input_rgb"), right: src("sr_rgb"), overlay: src("uncertainty"), legend: legends.uncertainty, ...names, rightLabel: "Uncertainty" },
    { key: "reliability", label: "Reliability", left: src("input_rgb"), right: src("sr_rgb"), overlay: src("reliability"), legend: legends.reliability, ...names, rightLabel: "Reliability" },
  ];
  const f = report.familiarity;
  const strange = f && (f.unfamiliar >= 0.5 ? "This scene is unlike the training data" : f.more_unusual_than >= 0.9 || f.unfamiliar > 0 ? "This scene is unusual for the model" : "");
  const shares = [["High", r.high, "var(--high)"], ["Moderate", r.moderate, "var(--mid)"], ["Low", r.low, "var(--low)"]] as const;

  return (
    <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_330px]">
      <div className="min-w-0 space-y-5">
        <Viewer layers={layers} width={report.output.width} height={report.output.height} metres={m} picked={point} onPick={pick} box={area?.box} onArea={measure}
          hint="Click a pixel to see its spectrum. Drag to pan, scroll to zoom." />
        {area && <AreaPanel a={area} onClear={() => setArea(undefined)} />}
        <div className="grid gap-5 md:grid-cols-2">
          <section className="card p-5">
            <h2 className="font-semibold">Agreement with the original</h2>
            <p className="mb-2 text-sm text-soft">The output is blurred back to 10 m and compared with the input. A good match does not prove that the added detail is real.</p>
            <table className="w-full text-sm">
              <thead className="text-left text-soft"><tr><th className="py-1 font-normal">Band</th><th className="text-right font-normal">RMSE</th><th className="text-right font-normal">Bias</th><th className="text-right font-normal">90% range</th></tr></thead>
              <tbody>{BANDS.map((b) => <tr key={b} className="border-t border-line"><td className="py-1.5 font-medium">{b}</td><td className="text-right">{o.rmse[b].toFixed(4)}</td><td className="text-right">{o.bias[b].toFixed(4)}</td><td className="text-right">±{u.mean_half_width[b].toFixed(4)}</td></tr>)}</tbody>
            </table>
            <p className="mt-2 text-sm text-soft">In reflectance units. Mean spectral angle {o.sam_deg.toFixed(2)}°.</p>
          </section>
          <section className="card p-5">
            <h2 className="mb-2 font-semibold">How it was made</h2>
            <dl>
              <Row k="Grid">{report.input.pixel_size[0]} → {report.output.pixel_size[0]} m</Row>
              <Row k="Output size">{report.output.width} × {report.output.height} px</Row>
              <Row k="Time">{report.seconds.toFixed(1)} s on {report.model.device}</Row>
              <Row k="Uncertainty passes">{report.settings.passes}</Row>
              <Row k="Model">{report.model.checkpoint}, {(report.model.parameters / 1e6).toFixed(1)}M parameters</Row>
              <Row k="PSNR, SSIM, SAM, ERGAS">Not available, no valid reference</Row>
            </dl>
            <p className="mt-2 text-sm text-soft">See the <a className="text-teal underline" href="#benchmark">benchmark</a> for scores against real 2.5 m imagery.</p>
          </section>
        </div>
      </div>
      <aside className="space-y-5">
        <section className="card p-5">
          <h2 className="font-semibold">Reliability</h2>
          <p className="mt-1 text-4xl font-semibold">{pct(r.mean)}</p>
          <p className="text-sm text-soft">of pixels are expected to be within ±{r.tolerance} reflectance of the truth.</p>
          {f && strange && (
            <p className="mt-3 border-l-3 border-rust pl-3 text-sm"><b className="block">{strange}</b>
              {f.unfamiliar > 0 ? `${pct(f.unfamiliar)} of it falls outside what the model was trained on. ` : `It is more unusual than ${pct(f.more_unusual_than)} of the training regions. `}
              The estimate above has not been validated for places like this, so check added detail before using it.</p>
          )}
          <div className="mt-4 flex h-4 gap-0.5" aria-hidden>{shares.map(([n, v, c]) => v > 0.002 && <span key={n} title={`${n}: ${pct(v, 1)}`} style={{ width: pct(v, 2), background: c }} />)}</div>
          <dl className="mt-2">{shares.map(([n, v, c]) => (
            <div key={n} className="flex items-center gap-2 py-0.5 text-sm"><span className="size-3" style={{ background: c }} /><dt>{n} <span className="text-soft">{n === "High" ? "above 80%" : n === "Moderate" ? "50 to 80%" : "below 50%"}</span></dt><dd className="ml-auto font-medium">{pct(v, 1)}</dd></div>
          ))}</dl>
        </section>
        <section className="card p-5" aria-live="polite">
          <h2 className="font-semibold">Pixel spectrum</h2>
          {error && <p role="alert" className="text-sm text-bad">{error}</p>}
          {!point ? <p className="mt-1 text-sm text-soft">Click anywhere on the image to compare its spectrum with the original.</p>
            : point.nodata ? <p className="mt-1 text-sm text-soft">No data at this pixel.</p>
            : <><Spectrum point={point} />
              <dl className="mt-2"><Row k="Reliability">{pct(point.reliability)}</Row><Row k="NDVI">{point.ndvi.toFixed(2)}</Row>
                <Row k={point.crs ?? "Position"}>{point.x.toFixed(2)}, {point.y.toFixed(2)}</Row></dl></>}
        </section>
        {job.input.s2_id && job.input.acquired && <Earlier job={job} jobs={jobs} />}
        <section className="card p-5">
          <h2 className="mb-1 font-semibold">Download</h2>
          <ul>{FILES.map(([k, t, d]) => <li key={k} className="border-b border-line py-2 last:border-0"><a href={`/api/download/${job.id}/${k}`} className="font-medium text-teal hover:underline">{t}</a><span className="block text-sm text-soft">{d}</span></li>)}</ul>
        </section>
        <section className="card p-5">
          <h2 className="font-semibold">{g.passed ? "Georeferencing preserved" : "Georeferencing problem"}</h2>
          <ul className="mt-1 text-sm">{Object.entries(g.checks).map(([k, ok]) => <li key={k} className={ok ? "text-soft" : "font-medium text-bad"}><span className={ok ? "text-good" : ""}>{ok ? "✓" : "✕"}</span> {CHECKS[k]}</li>)}</ul>
        </section>
      </aside>
    </div>
  );
}

function AreaPanel({ a, onClear }: { a: Region; onClear: () => void }) {
  const ha = (v: number | null) => (v === null ? "" : `, ${v.toFixed(2)} ha`);
  const items = [["Area", a.area_ha === null ? "Unknown" : `${a.area_ha.toFixed(2)} ha`], ["Vegetation", pct(a.vegetation) + ha(a.vegetation_ha)],
    ["Water", pct(a.water) + ha(a.water_ha)], ["Mean NDVI", a.ndvi.toFixed(2)], ["Reliability", pct(a.reliability)]];
  return (
    <section className="card p-5" aria-live="polite">
      <div className="flex justify-between"><h2 className="font-semibold">Measured area</h2><button className="btn" onClick={onClear}>Clear</button></div>
      <dl className="mt-3 grid grid-cols-2 gap-4 sm:grid-cols-5">{items.map(([k, v]) => <div key={k}><dt className="text-sm text-soft">{k}</dt><dd className="font-semibold">{v}</dd></div>)}</dl>
      <p className="mt-3 text-sm text-soft">Vegetation is NDVI above 0.4, and water is where green is brighter than near infrared. These are simple rules, not a trained classifier.</p>
    </section>
  );
}

function Earlier({ job, jobs }: { job: Job; jobs: JobRow[] }) {
  const [before, setBefore] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const own = jobs.find((j) => j.id === job.id);
  const same = own ? jobs.filter((j) => j.id !== job.id && j.grid === own.grid && j.status === "completed" && j.acquired && j.acquired !== job.input.acquired) : [];
  const go = async () => {
    setBusy(true);
    try { location.hash = `scene/${(await api.earlier(job.id, before)).id}`; } catch (e) { setError(message(e)); setBusy(false); }
  };
  return (
    <section className="card p-5">
      <h2 className="font-semibold">Compare with another date</h2>
      {same.map((j) => {
        const pair = j.acquired! < job.input.acquired! ? [j.id, job.id] : [job.id, j.id];
        return <a key={j.id} href={`#compare/${pair.join("/")}`} className="mt-2 block font-medium text-teal hover:underline">See changes against {j.acquired}</a>;
      })}
      <form className="mt-3" onSubmit={(e) => { e.preventDefault(); go(); }}>
        <label className="text-sm"><span className="mb-1 block text-soft">Get an earlier image, taken before</span>
          <input type="date" className="field" max={job.input.acquired!} value={before} onChange={(e) => setBefore(e.target.value)} /></label>
        <button className="btn mt-3 w-full" disabled={busy}>{busy ? "Fetching image" : "Get earlier image"}</button>
      </form>
      {error && <p role="alert" className="mt-2 text-sm text-bad">{error}</p>}
    </section>
  );
}
