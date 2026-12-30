import { useEffect, useState, type ReactNode } from "react";
import { api, message, pct, type Job, type JobRow, type Sample } from "./api";
import MapPicker from "./MapPicker";

const PLACES: [string, number, number][] = [
  ["Pune", 18.5204, 73.8567], ["Delhi", 28.6129, 77.2295], ["Mumbai", 19.0176, 72.8562], ["Bengaluru", 12.9716, 77.5946],
  ["Ludhiana farmland", 30.85, 75.75], ["Chilika coast", 19.72, 85.45], ["Sundarbans", 21.95, 88.9],
];

const Field = ({ label, children }: { label: string; children: ReactNode }) => (
  <label className="block text-sm"><span className="mb-1 block text-soft">{label}</span>{children}</label>
);

export default function Home({ jobs }: { jobs?: JobRow[] }) {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [progress, setProgress] = useState<number>();
  const [error, setError] = useState("");
  const [over, setOver] = useState(false);
  const [name, setName] = useState("Pune");
  const [lat, setLat] = useState("18.5204");
  const [lon, setLon] = useState("73.8567");
  const [size, setSize] = useState(2.56);
  const [before, setBefore] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => { api.samples().then(setSamples).catch(() => {}); }, []);

  const open = async (p: Promise<Job>) => {
    setError("");
    try { location.hash = `scene/${(await p).id}`; } catch (e) { setError(message(e)); } finally { setProgress(undefined); setBusy(false); }
  };
  const send = (f?: File) => {
    if (!f) return;
    setProgress(0);
    open(api.upload(f, setProgress));
  };
  const la = Number(lat), lo = Number(lon);
  const ok = lat.trim() !== "" && lon.trim() !== "" && Math.abs(la) <= 84 && Math.abs(lo) <= 180;
  const move = (a: string, o: string, n = "") => { setLat(a); setLon(o); setName(n); };

  return (
    <>
      <h1 className="text-3xl leading-tight font-semibold md:text-4xl">Sharper Sentinel-2 images, with the trust level of every pixel</h1>
      <p className="mt-3 max-w-[64ch] text-soft">Choose a place to turn its newest clear 10 m image into a 2.5 m grid. Each pixel gets an error range and a reliability estimate.</p>

      <section className="card mt-6 grid overflow-hidden lg:grid-cols-[minmax(0,1fr)_340px]" aria-label="Load a place">
        <div className="h-80 lg:h-[430px]"><MapPicker lat={la} lon={lo} sizeKm={size} onPick={(a, o) => move(String(a), String(o))} /></div>
        <form className="flex flex-col gap-3 border-line p-5 max-lg:border-t lg:border-l" onSubmit={(e) => { e.preventDefault(); setBusy(true); open(api.fetchPlace({ lat: la, lon: lo, size_km: size, before: before || undefined, label: name || `${la.toFixed(2)}_${lo.toFixed(2)}` })); }}>
          <Field label="Place">
            <select className="field" value={name} onChange={(e) => { const p = PLACES.find((x) => x[0] === e.target.value); if (p) move(String(p[1]), String(p[2]), p[0]); else setName(""); }}>
              {PLACES.map((p) => <option key={p[0]}>{p[0]}</option>)}<option value="">Point on the map</option>
            </select>
          </Field>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Latitude"><input className="field" inputMode="decimal" value={lat} onChange={(e) => move(e.target.value, lon)} /></Field>
            <Field label="Longitude"><input className="field" inputMode="decimal" value={lon} onChange={(e) => move(lat, e.target.value)} /></Field>
            <Field label="Area"><select className="field" value={size} onChange={(e) => setSize(+e.target.value)}>{[1.28, 2.56, 5.12].map((s) => <option key={s} value={s}>{s} km wide</option>)}</select></Field>
            <Field label="Taken before"><input type="date" className="field" value={before} onChange={(e) => setBefore(e.target.value)} /></Field>
          </div>
          <p className="text-sm text-soft">Leave the date empty for the newest image. Clouds are left blank.</p>
          <button className="btn-main mt-auto" disabled={busy || !ok}>{busy ? "Fetching image" : "Get scene"}</button>
          {!ok && <p className="text-sm text-bad">Enter a latitude from −84 to 84 and a longitude from −180 to 180.</p>}
        </form>
      </section>
      {error && <p role="alert" className="mt-3 font-medium text-bad">{error}</p>}

      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <label onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); if (progress === undefined) send(e.dataTransfer.files[0]); }}
          className={`flex cursor-pointer flex-col justify-center rounded-md border border-dashed p-6 focus-within:border-teal ${over ? "border-teal bg-sheet" : "border-soft hover:border-teal"}`}>
          <input type="file" accept=".tif,.tiff,image/tiff" className="sr-only" disabled={progress !== undefined} onChange={(e) => { send(e.target.files?.[0]); e.target.value = ""; }} />
          <span className="text-lg font-semibold">{progress === undefined ? "Upload your own GeoTIFF" : progress < 1 ? `Uploading, ${pct(progress)}` : "Checking the file"}</span>
          <span className="text-sm text-soft">Choose or drop one file with B02, B03, B04 and B08 at 10 m, ideally Level-2A.</span>
        </label>
        {samples.length > 0 && (
          <section className="card p-5">
            <h2 className="font-semibold">Samples from the test set</h2>
            <p className="text-sm text-soft">Places in the US the model never saw in training.</p>
            <ul className="mt-3 flex flex-wrap gap-2">{samples.map((s) => <li key={s.name}><button className="btn" title={s.description} onClick={() => open(api.useSample(s.name))}>{s.title}</button></li>)}</ul>
          </section>
        )}
      </div>

      <section className="mt-10">
        <h2 className="mb-3 text-xl font-semibold">Your scenes</h2>
        {jobs && !jobs.length && <p className="text-soft">Nothing here yet. Get a scene above and it will be kept here.</p>}
        <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-5">{jobs?.map((j) => <SceneCard key={j.id} j={j} />)}</ul>
      </section>
    </>
  );
}

const STATE: Record<string, string> = { ready: "Not run yet", queued: "Queued", failed: "Failed", cancelled: "Cancelled" };
export const title = (j: { filename: string }) => j.filename.replace(/(_\d{4}-\d\d-\d\d)?\.tiff?$/i, "").replaceAll("_", " ");

function SceneCard({ j }: { j: JobRow }) {
  const f = j.summary?.familiarity;
  return (
    <li>
      <a href={`#scene/${j.id}`} className="card block overflow-hidden hover:border-soft">
        <span className="block aspect-4/3 bg-ground">
          {j.status === "completed" && <img src={`/api/preview/${j.id}/sr_rgb.png`} alt="" loading="lazy" className="size-full object-cover" />}
        </span>
        <span className="block p-3">
          <span className="block truncate font-medium">{title(j)}</span>
          <span className="block text-sm text-soft">{j.acquired ? `Taken ${j.acquired}` : `Added ${new Date(j.created * 1000).toLocaleDateString()}`}</span>
          <span className={`mt-1 block text-sm ${j.status === "failed" ? "text-bad" : ""}`}>
            {j.status === "completed" ? `${pct(j.summary?.reliability ?? 0)} reliable` : j.status === "processing" ? `Running, ${pct(j.progress)}` : STATE[j.status]}
            {f && f.unfamiliar >= 0.5 && <span className="text-rust">, unfamiliar terrain</span>}
          </span>
        </span>
      </a>
    </li>
  );
}
