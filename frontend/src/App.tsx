import { useCallback, useEffect, useState } from "react";
import { api, message, type Job, type JobRow } from "./api";
import Benchmark from "./Benchmark";
import Compare from "./Compare";
import Home from "./Home";
import Results from "./Results";
import { Progress, Setup } from "./Scene";
import { ThemeSwitch } from "./theme";

const TABS = [["", "Scenes"], ["compare", "Compare"], ["benchmark", "Benchmark"]] as const;

function useHash() {
  const [h, set] = useState(location.hash.slice(1));
  useEffect(() => {
    const f = () => { set(location.hash.slice(1)); scrollTo(0, 0); };
    addEventListener("hashchange", f);
    return () => removeEventListener("hashchange", f);
  }, []);
  return h;
}

export default function App() {
  const route = useHash();
  const [jobs, setJobs] = useState<JobRow[]>();
  const [error, setError] = useState("");
  const refresh = useCallback(() => {
    api.jobs().then((j) => { setJobs(j); setError(""); }).catch((e) => setError(message(e)));
  }, []);
  useEffect(refresh, [refresh, route]);
  const page = route.split("/")[0];

  return (
    <div className="flex min-h-screen flex-col">
      <header className="border-b border-line bg-sheet">
        <div className="mx-auto flex max-w-[1500px] flex-wrap items-center gap-x-8 px-4 lg:px-8">
          <a href="#" className="flex items-center gap-2.5 py-3 text-lg font-bold" style={{ fontStretch: "116%" }}>
            <svg width="22" height="22" viewBox="0 0 16 16" aria-hidden><path fill="var(--mid)" d="M0 0h8v8H0z" /><path fill="var(--teal)" d="M8 0h4v4H8zM12 4h4v4h-4zM8 8h8v8H8z" /><path fill="var(--rust)" d="M0 8h8v8H0z" /></svg>
            SpectraX
          </a>
          <nav className="flex gap-6 text-sm font-medium max-sm:order-last max-sm:w-full">
            {TABS.map(([h, t]) => {
              const on = h ? page === h : page !== "compare" && page !== "benchmark";
              return <a key={t} href={`#${h}`} aria-current={on ? "page" : undefined}
                className={`-mb-px border-b-2 py-3.5 ${on ? "border-teal" : "border-transparent text-soft hover:text-ink"}`}>{t}</a>;
            })}
          </nav>
          <div className="ml-auto flex items-center gap-4 py-2">
            <a href="/docs" className="text-sm text-soft hover:text-ink max-sm:hidden">API</a>
            <ThemeSwitch />
          </div>
        </div>
      </header>
      {error && <p role="alert" className="border-b border-line bg-sheet px-4 py-2 text-bad lg:px-8">{error} <button className="underline" onClick={refresh}>Try again</button></p>}
        {page === "benchmark" ? <Benchmark /> : (
          <main className="mx-auto w-full max-w-[1500px] flex-1 px-4 py-6 lg:px-8">
            {page === "scene" ? <Scene key={route} id={route.slice(6)} jobs={jobs ?? []} onChange={refresh} />
              : page === "compare" ? <Compare key={route} jobs={jobs} initial={route.split("/").slice(1)} />
              : <Home jobs={jobs} />}
          </main>
        )}
    </div>
  );
}

function Scene({ id, jobs, onChange }: { id: string; jobs: JobRow[]; onChange: () => void }) {
  const [job, setJob] = useState<Job>();
  const [error, setError] = useState("");
  const [setup, setSetup] = useState(false);
  const running = job?.status === "queued" || job?.status === "processing";

  useEffect(() => { api.status(id).then(setJob).catch((e) => setError(message(e))); }, [id]);
  useEffect(() => {
    if (!running) return;
    const t = setInterval(() => {
      api.status(id).then((j) => {
        setJob(j);
        setError("");
        if (j.status !== "queued" && j.status !== "processing") onChange();
      }).catch((e) => setError(message(e)));
    }, 700);
    return () => clearInterval(t);
  }, [id, running, onChange]);

  const remove = async () => {
    if (!confirm(`Delete ${job?.filename} and its results from this server?`)) return;
    try { await api.remove(id); location.hash = ""; onChange(); } catch (e) { setError(message(e)); }
  };

  if (!job) return error ? <p role="alert" className="text-bad">{error}</p> : <p className="text-soft">Loading scene</p>;
  const c = job.input.center_lonlat;
  return (
    <>
      <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
        <div className="min-w-0">
          <a href="#" className="text-sm text-soft hover:text-ink">← All scenes</a>
          <h1 className="truncate text-2xl font-semibold">{job.filename.replace(/\.tiff?$/i, "").replaceAll("_", " ")}</h1>
          <p className="text-sm text-soft">{[job.input.acquired && `Taken ${job.input.acquired}`, c && `${c[1].toFixed(3)}°, ${c[0].toFixed(3)}°`, job.input.crs].filter(Boolean).join(", ")}</p>
        </div>
        {!running && (
          <div className="flex gap-2">
            {job.status === "completed" && <button className="btn" onClick={() => setSetup(!setup)}>{setup ? "Back to results" : "Run again"}</button>}
            <button className="btn text-bad" onClick={remove}>Delete</button>
          </div>
        )}
      </div>
      {error && <p role="alert" className="mb-4 text-bad">{error}</p>}
      {running ? <Progress job={job} onCancel={() => api.cancel(id).catch((e) => setError(message(e)))} />
        : job.status === "completed" && !setup ? <Results job={job} jobs={jobs} />
        : <Setup job={job} onStart={(j) => { setSetup(false); setJob(j); onChange(); }} />}
    </>
  );
}
