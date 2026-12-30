"""Job store and the single inference worker.

One worker on purpose: two scenes on one GPU compete for memory and finish no sooner.
State is a JSON file per job, so history survives a restart.
"""

import json
import logging
import queue
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from spectrax import geo, render
from spectrax.pipeline import Cancelled, Engine

log = logging.getLogger("spectrax")
ACTIVE = ("queued", "processing")


class JobStore:
    def __init__(self, root: Path, engine_factory=Engine):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.jobs: dict[str, dict] = {}
        self.cancel_flags: set[str] = set()
        self.queue: queue.Queue = queue.Queue()
        self.engine_factory = engine_factory
        self._engine = None
        self.engine_lock = threading.Lock()
        for f in root.glob("*/job.json"):
            try:
                j = json.loads(f.read_text())
            except json.JSONDecodeError:
                log.warning("skipping unreadable %s", f)
                continue
            if j["status"] in ACTIVE:
                j.update(status="failed", error="Interrupted by a server restart. Run it again.")
            self.jobs[j["id"]] = j
        threading.Thread(target=self._work, daemon=True).start()

    @property
    def engine(self) -> Engine:
        with self.engine_lock:
            if self._engine is None:
                self._engine = self.engine_factory()
            return self._engine

    def dir(self, job_id) -> Path:
        return self.root / job_id

    def source(self, job_id) -> Path:
        return self.dir(job_id) / "input.tif"

    def get(self, job_id: str) -> dict | None:
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            return None
        with self.lock:
            j = self.jobs.get(job_id)
            return dict(j) if j else None

    def list(self):
        with self.lock:
            return sorted((dict(j) for j in self.jobs.values()), key=lambda j: -j["created"])

    def update(self, job_id, persist=True, **kw):
        with self.lock:
            j = self.jobs.get(job_id)
            if j is None:
                return
            j.update(kw)
            if persist:
                tmp = self.dir(job_id) / "job.json.tmp"
                tmp.write_text(json.dumps(j))
                tmp.replace(self.dir(job_id) / "job.json")

    def new_id(self) -> str:
        i = uuid.uuid4().hex
        self.dir(i).mkdir()
        return i

    def register(self, job_id, filename, info: dict, size: int):
        with self.lock:
            self.jobs[job_id] = dict(
                id=job_id, filename=filename, size=size, created=time.time(), status="ready", stage="ready",
                progress=0.0, input=info, error=None,
            )
        self.update(job_id)
        return self.get(job_id)

    def submit(self, job_id, settings):
        with self.lock:
            if self.jobs[job_id]["status"] in ACTIVE:
                raise RuntimeError("already running")
            self.cancel_flags.discard(job_id)
            self.update(job_id, status="queued", stage="queued", progress=0.0, error=None, settings=settings)
        self.queue.put(job_id)

    def cancel(self, job_id):
        self.cancel_flags.add(job_id)

    def delete(self, job_id):
        with self.lock:
            if self.jobs[job_id]["status"] in ACTIVE:
                raise RuntimeError("still running")
            del self.jobs[job_id]
        shutil.rmtree(self.dir(job_id))

    def _work(self):
        while True:
            job_id = self.queue.get()
            try:
                self._run(job_id)
            except Cancelled:
                self.update(job_id, status="cancelled", stage="cancelled")
            except geo.InputError as e:
                self.update(job_id, status="failed", stage="failed", error=str(e))
            except Exception as e:
                log.exception("job %s failed", job_id)
                msg = "Ran out of memory." if "out of memory" in str(e).lower() else "Processing failed. See the server log."
                self.update(job_id, status="failed", stage="failed", error=msg)
            finally:
                self.cancel_flags.discard(job_id)

    def _run(self, job_id):
        def cancelled():
            return job_id in self.cancel_flags

        if cancelled():
            raise Cancelled
        self.update(job_id, status="processing", stage="loading model")
        engine, last = self.engine, 0.0

        def progress(stage, frac):
            nonlocal last
            if time.time() - last > 0.2 or frac in (0.0, 1.0):
                last = time.time()
                self.update(job_id, persist=False, stage=stage, progress=round(frac, 4))

        s = self.jobs[job_id]["settings"]
        out, src = self.dir(job_id), self.source(job_id)
        report = engine.process(src, out, progress=progress, cancelled=cancelled, **s)
        progress("rendering previews", 1.0)
        legends = render.render_all(out, src, report["settings"])
        self.update(job_id, status="completed", stage="completed", progress=1.0, legends=legends,
                    seconds=report["seconds"])
