"""REST API.  uvicorn backend.main:app --port 8000"""

import json
import os
import re
import shutil
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from spectrax import __version__, analysis, fetch, geo, render

from .jobs import JobStore

ROOT = Path(__file__).resolve().parent.parent
MAX_UPLOAD = int(os.environ.get("SPECTRAX_MAX_UPLOAD_MB", 2048)) * 1024 * 1024
DOWNLOADS = {
    "sr": ("sr.tif", "image/tiff"), "uncertainty": ("uncertainty.tif", "image/tiff"),
    "reliability": ("reliability.tif", "image/tiff"), "report": ("report.json", "application/json"),
    "preview": ("sr_rgb.png", "image/png"),
}


class ProcessRequest(BaseModel):
    job_id: str
    passes: int = Field(8, ge=2, le=32)
    band_order: list[int] | None = Field(None, min_length=4, max_length=4)
    scale: float | None = Field(None, gt=0)
    offset: float | None = None


class FetchRequest(BaseModel):
    lon: float = Field(ge=-180, le=180)
    lat: float = Field(ge=-84, le=84)
    size_km: float = Field(2.56, ge=0.64, le=10.24)
    before: date | None = None
    label: str = Field("scene", max_length=60)


class EarlierRequest(BaseModel):
    before: date | None = None


def create_app(storage: Path | None = None, **store_kw) -> FastAPI:
    app = FastAPI(title="SpectraX", version=__version__)
    store = JobStore(storage or Path(os.environ.get("SPECTRAX_STORAGE", ROOT / "storage")), **store_kw)
    app.state.store = store
    samples = ROOT / "samples"

    def job_or_404(job_id: str, completed=False) -> dict:
        j = store.get(job_id)
        if j is None:
            raise HTTPException(404, "Job not found.")
        if completed and j["status"] != "completed":
            raise HTTPException(409, f"Job is {j['status']}, not completed.")
        return j

    def ingest(job_id: str, filename: str):
        try:
            info = geo.inspect(store.source(job_id))
        except geo.InputError as e:
            shutil.rmtree(store.dir(job_id))
            raise HTTPException(422, str(e)) from e
        return store.register(job_id, filename, asdict(info), store.source(job_id).stat().st_size)

    @app.get("/api/health")
    def health():
        ready = (ROOT / "weights/spectrax_x4.pt").exists() and (ROOT / "weights/calibration.json").exists()
        return dict(status="ok" if ready else "model missing", version=__version__)

    @app.get("/api/model")
    def model():
        return store.engine.info()

    @app.get("/api/benchmark")
    def benchmark():
        f = ROOT / "reports/benchmark.json"
        if not f.exists():
            raise HTTPException(404, "No benchmark has been run.")
        return json.loads(f.read_text())

    @app.post("/api/upload", status_code=201)
    def upload(file: UploadFile):
        job_id = store.new_id()
        size = 0
        with open(store.source(job_id), "wb") as f:
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    break
                f.write(chunk)
        if size > MAX_UPLOAD:
            shutil.rmtree(store.dir(job_id))
            raise HTTPException(413, f"The file is larger than {MAX_UPLOAD >> 20} MB.")
        return ingest(job_id, Path(file.filename or "scene.tif").name[:120])

    @app.get("/api/samples")
    def list_samples():
        f = samples / "samples.json"
        return json.loads(f.read_text()) if f.exists() else []

    @app.post("/api/samples/{name}", status_code=201)
    def use_sample(name: str):
        if name not in {s["name"] for s in list_samples()}:
            raise HTTPException(404, "Sample not found.")
        job_id = store.new_id()
        shutil.copy(samples / f"{name}.tif", store.source(job_id))
        return ingest(job_id, f"{name}.tif")

    def run_fetch(lon, lat, size_km, before, label, tile=None):
        job_id = store.new_id()
        try:
            got = fetch.fetch(lon, lat, store.source(job_id), size_km, before.isoformat() if before else None, tile)
        except (geo.InputError, fetch.FetchError) as e:
            shutil.rmtree(store.dir(job_id))
            raise HTTPException(422 if isinstance(e, geo.InputError) else 502, str(e)) from e
        except Exception:
            shutil.rmtree(store.dir(job_id))
            raise
        label = re.sub(r"[^\w-]+", "_", label).strip("_") or "scene"
        return ingest(job_id, f"{label}_{got['date']}.tif")

    @app.post("/api/fetch", status_code=201)
    def fetch_scene(req: FetchRequest):
        return run_fetch(req.lon, req.lat, req.size_km, req.before, req.label)

    @app.get("/api/jobs")
    def jobs():
        keys = ("id", "filename", "created", "status", "stage", "progress")
        rows = []
        for j in store.list():
            i = j["input"]
            row = {k: j.get(k) for k in keys}
            row.update(acquired=i.get("acquired"), center=i["center_lonlat"], width=i["width"], height=i["height"],
                       grid=f"{i['crs']}:{i['bounds']}")
            if j["status"] == "completed":
                row["summary"] = analysis.summary(store.dir(j["id"]))
            rows.append(row)
        return rows

    @app.post("/api/jobs/{job_id}/earlier", status_code=201)
    def earlier(job_id: str, req: EarlierRequest):
        """Fetch the same crop from an earlier date, on the same pixel grid."""
        i = job_or_404(job_id)["input"]
        if not i.get("s2_id") or not i.get("acquired") or i["width"] != i["height"] or not i["center_lonlat"]:
            raise HTTPException(422, "Only scenes loaded by location can be matched with an earlier date.")
        before = min(req.before or date.max, date.fromisoformat(i["acquired"]) - timedelta(days=1))
        lon, lat = i["center_lonlat"]
        km = i["width"] * i["pixel_size"][0] / 1000
        label = re.sub(r"_\d{4}-\d\d-\d\d$", "", Path(store.get(job_id)["filename"]).stem)
        return run_fetch(lon, lat, km, before, label, i["s2_id"].split("_")[1])

    @app.get("/api/compare")
    def compare(before: str, after: str):
        for j in (before, after):
            job_or_404(j, completed=True)
        out = store.dir(after) / f"change_{before}.png"
        try:
            r = analysis.change(store.dir(before), store.dir(after), out)
        except geo.InputError as e:
            raise HTTPException(422, str(e)) from e
        return dict(before=before, after=after, **r)

    @app.get("/api/compare/{before}/{after}.png")
    def compare_png(before: str, after: str):
        for j in (before, after):
            job_or_404(j, completed=True)
        f = store.dir(after) / f"change_{before}.png"
        if not f.exists():
            raise HTTPException(404, "Compare the scenes first.")
        return FileResponse(f)

    @app.get("/api/results/{job_id}/region")
    def region(job_id: str, col0: int, row0: int, col1: int, row1: int):
        job_or_404(job_id, completed=True)
        try:
            return analysis.region(store.dir(job_id), col0, row0, col1, row1)
        except geo.InputError as e:
            raise HTTPException(422, str(e)) from e

    @app.post("/api/process", status_code=202)
    def process(req: ProcessRequest):
        j = job_or_404(req.job_id)
        if req.band_order and (len(set(req.band_order)) != 4 or not all(1 <= b <= j["input"]["count"] for b in req.band_order)):
            raise HTTPException(422, "Band order must be four different band numbers present in the file.")
        try:
            store.submit(req.job_id, req.model_dump(exclude={"job_id"}))
        except RuntimeError as e:
            raise HTTPException(409, "This job is already running.") from e
        return store.get(req.job_id)

    @app.get("/api/status/{job_id}")
    def status(job_id: str):
        return job_or_404(job_id)

    @app.post("/api/cancel/{job_id}", status_code=202)
    def cancel(job_id: str):
        job_or_404(job_id)
        store.cancel(job_id)
        return dict(ok=True)

    @app.delete("/api/jobs/{job_id}", status_code=204)
    def delete(job_id: str):
        job_or_404(job_id)
        try:
            store.delete(job_id)
        except RuntimeError as e:
            raise HTTPException(409, "Cancel the job before deleting it.") from e

    @app.get("/api/results/{job_id}")
    def results(job_id: str):
        j = job_or_404(job_id, completed=True)
        return dict(job=j, report=json.loads((store.dir(job_id) / "report.json").read_text()))

    @app.get("/api/results/{job_id}/point")
    def point(job_id: str, col: Annotated[int, Query(ge=0)], row: Annotated[int, Query(ge=0)]):
        job_or_404(job_id, completed=True)
        d = store.dir(job_id)
        settings = json.loads((d / "report.json").read_text())["settings"]
        try:
            return render.point(d, store.source(job_id), settings, col, row)
        except geo.InputError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/api/preview/{job_id}/{layer}.png")
    def preview(job_id: str, layer: str):
        job_or_404(job_id, completed=True)
        if layer not in render.LAYERS:
            raise HTTPException(404, "Layer not found.")
        return FileResponse(store.dir(job_id) / f"{layer}.png")

    @app.get("/api/download/{job_id}/{file_type}")
    def download(job_id: str, file_type: str):
        j = job_or_404(job_id, completed=True)
        if file_type not in DOWNLOADS:
            raise HTTPException(404, "File type not found.")
        name, mime = DOWNLOADS[file_type]
        return FileResponse(store.dir(job_id) / name, media_type=mime,
                            filename=f"{Path(j['filename']).stem}_{name}")

    dist = ROOT / "frontend/dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True))
    return app


app = create_app()
