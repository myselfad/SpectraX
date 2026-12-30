export const BANDS = ["B02", "B03", "B04", "B08"] as const;
export type Band = (typeof BANDS)[number];
type PerBand = Record<Band, number>;

export interface SceneInfo {
  width: number; height: number; count: number; dtype: string; crs: string | null;
  pixel_size: [number, number]; units: string | null; bounds: number[]; center_lonlat: [number, number] | null;
  nodata: number | null; band_descriptions: (string | null)[]; band_order: number[]; band_order_source: string;
  percentiles: Record<Band, number[]>; valid_fraction: number; suggested_scale: number; suggested_offset: number;
  warnings: string[]; acquired?: string | null; s2_id?: string | null;
}
export interface Legend { min: number; max: number; unit: string; colors: string[] }
export type Status = "ready" | "queued" | "processing" | "completed" | "failed" | "cancelled";
export interface JobRow {
  id: string; filename: string; created: number; status: Status; stage: string; progress: number;
  acquired?: string | null; center?: [number, number] | null; width?: number; height?: number; grid?: string;
  summary?: { reliability: number; familiarity?: { unfamiliar: number; more_unusual_than: number } | null } | null;
}
export interface Job extends JobRow { size: number; input: SceneInfo; error: string | null; legends?: Record<string, Legend> }
export interface Report {
  created: string; seconds: number;
  model: { name: string; checkpoint: string; parameters: number; device: string; train_steps: number };
  settings: { passes: number; tile: number; overlap: number; seed: number; band_order: number[]; reflectance_scale: number; reflectance_offset: number };
  input: { width: number; height: number; pixel_size: [number, number]; crs: string | null };
  output: { width: number; height: number; pixel_size: [number, number]; factor: number };
  familiarity?: { blocks: number; unfamiliar: number; more_unusual_than: number } | null;
  geospatial: { passed: boolean; checks: Record<string, boolean> };
  uncertainty: { mean_half_width: PerBand; mean: number; max: number; mean_subnetwork_std: number };
  reliability: { mean: number; tolerance: number; low: number; moderate: number; high: number; histogram: number[]; limits: { low: number; high: number } };
  observation_consistency: { mae: PerBand; rmse: PerBand; bias: PerBand; mean_rmse: number; sam_deg: number };
}
export interface Point {
  col: number; row: number; x: number; y: number; crs: string | null; nodata: boolean; reliability: number; ndvi: number;
  bands: { band: Band; input: number; sr: number; half_width: number }[];
}
export interface Change {
  ndvi_before: number; ndvi_after: number; gain: number; loss: number; gain_ha: number | null; loss_ha: number | null;
  rejected: number; min_change: number; colors: { gain: string; loss: string };
}
export interface Region {
  box: [number, number, number, number]; area_ha: number | null; ndvi: number; reliability: number; high_reliability: number;
  vegetation: number; vegetation_ha: number | null; water: number; water_ha: number | null;
}
export interface Sample { name: string; title: string; description: string }
export interface MethodScores { psnr: number; ssim: number; sam_deg: number; ergas: number; detail_corr: number; consistency_rmse: number; [k: string]: number }
export interface Benchmark {
  date: string; test_regions: number; test_tiles: number; peak: number; train_steps: number; parameters: number;
  dataset: { source: string; splits: Record<string, number>; min_train_test_km: number };
  tracks: Record<"real" | "simulated", {
    methods: Record<string, MethodScores>;
    gain_over: Record<string, { psnr_db: number; ci95: [number, number]; regions_improved: number }>;
    by_cover: Record<string, Record<string, number>>;
  }>;
  uncertainty: {
    coverage: PerBand; ece: number; tolerance: number; regions: number; passes: number;
    reliability_bins: { predicted: number; observed: number; fraction: number }[];
    methods: Record<string, { spearman: number; ause: number; curve: number[]; oracle: number[] }>;
  };
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response;
  try {
    r = await fetch(`/api${path}`, init);
  } catch {
    throw new Error("The server is not responding. Check that the backend is running.");
  }
  if (!r.ok) {
    const d = await r.json().catch(() => null);
    throw new Error(typeof d?.detail === "string" ? d.detail : `The request failed (${r.status}).`);
  }
  return r.status === 204 ? (undefined as T) : r.json();
}

export const api = {
  jobs: () => call<JobRow[]>("/jobs"),
  samples: () => call<Sample[]>("/samples"),
  useSample: (n: string) => call<Job>(`/samples/${n}`, { method: "POST" }),
  fetchPlace: (body: { lon: number; lat: number; size_km: number; before?: string; label: string }) =>
    call<Job>("/fetch", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  status: (id: string) => call<Job>(`/status/${id}`),
  results: (id: string) => call<{ job: Job; report: Report }>(`/results/${id}`),
  point: (id: string, col: number, row: number) => call<Point>(`/results/${id}/point?col=${col}&row=${row}`),
  region: (id: string, b: number[]) => call<Region>(`/results/${id}/region?col0=${b[0]}&row0=${b[1]}&col1=${b[2]}&row1=${b[3]}`),
  compare: (a: string, b: string) => call<Change>(`/compare?before=${a}&after=${b}`),
  earlier: (id: string, before?: string) =>
    call<Job>(`/jobs/${id}/earlier`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ before: before || null }) }),
  cancel: (id: string) => call(`/cancel/${id}`, { method: "POST" }),
  remove: (id: string) => call<void>(`/jobs/${id}`, { method: "DELETE" }),
  benchmark: () => call<Benchmark>("/benchmark"),
  process: (body: object) =>
    call<Job>("/process", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  upload(file: File, onProgress: (f: number) => void) {
    // XHR because fetch cannot report upload progress
    return new Promise<Job>((resolve, reject) => {
      const x = new XMLHttpRequest();
      x.open("POST", "/api/upload");
      x.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
      x.onerror = () => reject(new Error("The upload failed. Check that the backend is running."));
      x.onload = () => {
        let d: any = null;
        try { d = JSON.parse(x.responseText); } catch { /* handled below */ }
        if (x.status === 201) resolve(d);
        else reject(new Error(typeof d?.detail === "string" ? d.detail : `The upload failed (${x.status}).`));
      };
      const f = new FormData();
      f.append("file", file);
      x.send(f);
    });
  },
};

export const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
export const pct = (v: number, d = 0) => `${(v * 100).toFixed(d)}%`;
