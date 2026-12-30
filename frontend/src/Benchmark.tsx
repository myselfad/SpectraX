import { useEffect, useState } from "react";
import { api, BANDS, message, pct, type Benchmark as B } from "./api";
import { LineChart } from "./charts";

const NAMES: Record<string, string> = { spectrax: "SpectraX, four bands", rgb_swinir_bicubic_nir: "RGB SwinIR + bicubic NIR", bicubic: "Bicubic" };
const COLS = [["psnr", "PSNR (dB)", 2, 1], ["ssim", "SSIM", 3, 1], ["sam_deg", "Spectral angle (°)", 2, -1], ["ergas", "ERGAS", 2, -1], ["detail_corr", "Detail correlation", 3, 1], ["rmse_B08", "NIR RMSE", 4, -1]] as const;
const TRACKS = { real: ["Real Sentinel-2", "Actual satellite input, compared with aerial imagery matched to its colour."], simulated: ["Simulated sensor", "Input made from the reference by the sensor model, so alignment is perfect."] } as const;

export default function Benchmark() {
  const [d, setD] = useState<B>();
  const [error, setError] = useState("");
  const [track, setTrack] = useState<"real" | "simulated">("real");
  useEffect(() => { api.benchmark().then(setD).catch((e) => setError(message(e))); }, []);
  if (!d) return <main className="p-6">{error ? <p role="alert" className="text-bad">{error}</p> : <p className="text-soft">Loading benchmark</p>}</main>;
  const t = d.tracks[track], order = ["bicubic", "rgb_swinir_bicubic_nir", "spectrax"].filter((m) => m in t.methods);
  const gain = d.tracks.real.gain_over.bicubic, u = d.uncertainty, rel = u.methods["reliability score"], mc = u.methods["MC DropPath only"];
  const curve = (c: number[]) => c.map((v, i) => [i / c.length, v] as [number, number]);

  return (
    <main className="mx-auto w-full max-w-6xl space-y-6 px-4 py-8 lg:px-8">
      <div>
        <h1 className="text-3xl leading-tight font-semibold">{gain.psnr_db >= 0 ? "+" : "−"}{Math.abs(gain.psnr_db).toFixed(2)} dB against bicubic on places the model never saw</h1>
        <p className="mt-2 max-w-[70ch] text-soft">
          Measured on {d.test_regions} real Sentinel-2 regions in {d.test_tiles} map tiles, at least {Math.floor(d.dataset.min_train_test_km)} km from any training region.
          95% interval {gain.ci95[0].toFixed(2)} to {gain.ci95[1].toFixed(2)} dB. {pct(gain.regions_improved)} of regions improved.
        </p>
      </div>
      <section className="card p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-lg font-semibold">Reconstruction quality</h2>
          <div role="group" aria-label="Test track" className="flex gap-1">{(["real", "simulated"] as const).map((k) => <button key={k} aria-pressed={track === k} onClick={() => setTrack(k)} className={`rounded-sm px-3 py-1.5 text-sm font-medium ${track === k ? "bg-accent text-on-accent" : "hover:bg-ground"}`}>{TRACKS[k][0]}</button>)}</div>
        </div>
        <p className="mb-3 text-sm text-soft">{TRACKS[track][1]} Best value in bold.</p>
        <div className="overflow-x-auto"><table className="w-full min-w-[680px] text-sm">
          <thead className="text-soft"><tr><th className="py-2 text-left font-normal">Method</th>{COLS.map(([k, n, , s]) => <th key={k} className="text-right font-normal">{n} {s > 0 ? "↑" : "↓"}</th>)}</tr></thead>
          <tbody>{order.map((m) => <tr key={m} className="border-t border-line"><td className="py-2 font-medium">{NAMES[m]}</td>{COLS.map(([k, , n, s]) => {
            const best = order.every((o) => s * t.methods[m][k] >= s * t.methods[o][k]);
            return <td key={k} className={`text-right ${best ? "font-bold" : ""}`}>{t.methods[m][k].toFixed(n)}</td>;
          })}</tr>)}</tbody>
        </table></div>
        <h3 className="mt-6 mb-1 font-semibold">PSNR by land cover</h3>
        <div className="overflow-x-auto"><table className="w-full min-w-[520px] text-sm">
          <thead className="text-soft"><tr><th className="py-2 text-left font-normal">Cover</th><th className="text-right font-normal">Regions</th>{order.map((m) => <th key={m} className="text-right font-normal">{NAMES[m]}</th>)}</tr></thead>
          <tbody>{Object.entries(t.by_cover).map(([c, v]) => <tr key={c} className="border-t border-line"><td className="py-2 font-medium first-letter:uppercase">{c}</td><td className="text-right">{v.regions}</td>{order.map((m) => <td key={m} className="text-right">{v[m].toFixed(2)}</td>)}</tr>)}</tbody>
        </table></div>
      </section>
      <div className="grid gap-6 md:grid-cols-2">
        <section className="card p-5">
          <h2 className="text-lg font-semibold">Does the reliability score mean what it says?</h2>
          <p className="mb-3 text-sm text-soft">Pixels grouped by predicted reliability. On the dashed line, the prediction is exactly right. Average gap: {pct(u.ece, 1)}.</p>
          <LineChart label="Predicted against observed reliability" xLabel="Predicted reliability" yLabel="Pixels within tolerance" series={[
            { name: "Observed", color: "var(--teal)", dots: true, points: u.reliability_bins.map((b) => [b.predicted, b.observed]) },
            { name: "Perfect", color: "var(--soft)", dash: true, points: u.reliability_bins.map((b) => [b.predicted, b.predicted]) }]} />
        </section>
        <section className="card p-5">
          <h2 className="text-lg font-semibold">Does it find the real errors?</h2>
          <p className="mb-3 text-sm text-soft">Average error left after hiding the least trusted pixels. A steeper fall is better.</p>
          <LineChart label="Error remaining as uncertain pixels are hidden" xLabel="Pixels hidden" yLabel="Error remaining" series={[
            { name: "Reliability score", color: "var(--teal)", points: curve(rel.curve) },
            { name: "MC DropPath only", color: "var(--rust)", points: curve(mc.curve) },
            { name: "Best possible", color: "var(--soft)", dash: true, points: curve(rel.oracle) }]} />
        </section>
      </div>
      <section className="card p-5">
        <h2 className="text-lg font-semibold">Error ranges and uncertainty signals</h2>
        <div className="mt-2 grid gap-8 md:grid-cols-2">
          <table className="w-full self-start text-sm"><thead className="text-soft"><tr><th className="py-2 text-left font-normal">Band</th><th className="text-right font-normal">Truth inside the 90% range</th></tr></thead>
            <tbody>{BANDS.map((b) => <tr key={b} className="border-t border-line"><td className="py-2 font-medium">{b}</td><td className="text-right">{pct(u.coverage[b], 1)}</td></tr>)}</tbody></table>
          <table className="w-full self-start text-sm"><thead className="text-soft"><tr><th className="py-2 text-left font-normal">Signal</th><th className="text-right font-normal">Rank correlation with error ↑</th><th className="text-right font-normal">AUSE ↓</th></tr></thead>
            <tbody>{Object.entries(u.methods).map(([k, v]) => <tr key={k} className="border-t border-line"><td className="py-2 font-medium first-letter:uppercase">{k}</td><td className="text-right">{v.spearman.toFixed(2)}</td><td className="text-right">{v.ause.toFixed(2)}</td></tr>)}</tbody></table>
        </div>
      </section>
      <section className="max-w-[75ch] text-sm text-soft">
        <h2 className="mb-1 text-base font-semibold text-ink">Limits of this test</h2>
        <p>All regions are in the contiguous United States, because the aerial reference is NAIP. Performance elsewhere, including India, has not been measured. The reference was colour-matched to Sentinel-2 at scales above about 50 m, so these scores judge fine detail and not absolute radiometry. PSNR and SSIM use a dynamic range of {d.peak}.</p>
      </section>
    </main>
  );
}
