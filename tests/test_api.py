import time

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app


@pytest.fixture
def client(engine, tmp_path):
    return TestClient(create_app(tmp_path / "store", engine_factory=lambda: engine))


def up(client, path):
    with open(path, "rb") as f:
        return client.post("/api/upload", files={"file": ("../../evil name.tif", f)})


def wait(client, job):
    for _ in range(300):
        s = client.get(f"/api/status/{job}").json()
        if s["status"] not in ("queued", "processing"):
            return s
        time.sleep(0.05)
    raise AssertionError("timeout")


def test_full_flow(client, scene):
    r = up(client, scene(40, 56))
    assert r.status_code == 201 and r.json()["filename"] == "evil name.tif"
    job = r.json()["id"]
    assert client.get(f"/api/results/{job}").status_code == 409
    assert client.post("/api/process", json=dict(job_id=job, passes=2)).status_code == 202
    s = wait(client, job)
    assert s["status"] == "completed", s
    res = client.get(f"/api/results/{job}").json()
    assert res["report"]["output"]["width"] == 224
    for layer in ("input_rgb", "sr_rgb", "sr_nir", "sr_ndvi", "uncertainty", "reliability"):
        assert client.get(f"/api/preview/{job}/{layer}.png").content[:4] == b"\x89PNG"
    p = client.get(f"/api/results/{job}/point", params=dict(col=10, row=20)).json()
    assert len(p["bands"]) == 4 and 0 <= p["reliability"] <= 1
    assert client.get(f"/api/results/{job}/point", params=dict(col=9999, row=0)).status_code == 422
    for kind in ("sr", "uncertainty", "reliability", "report", "preview"):
        d = client.get(f"/api/download/{job}/{kind}")
        assert d.status_code == 200 and len(d.content) > 100
    assert client.delete(f"/api/jobs/{job}").status_code == 204
    assert client.get(f"/api/status/{job}").status_code == 404


def test_rejections(client, scene, tmp_path):
    bad = tmp_path / "bad.tif"
    bad.write_bytes(b"nope")
    r = up(client, bad)
    assert r.status_code == 422 and "could not be read" in r.json()["detail"]
    assert client.get("/api/jobs").json() == []
    job = up(client, scene()).json()["id"]
    assert client.post("/api/process", json=dict(job_id=job, band_order=[1, 1, 2, 3])).status_code == 422
    assert client.post("/api/process", json=dict(job_id=job, passes=1)).status_code == 422
    assert client.get("/api/status/not-an-id").status_code == 404
    assert client.get(f"/api/preview/{job}/..%2Fjob.json").status_code == 404


def test_history_survives_restart(engine, scene, tmp_path):
    a = TestClient(create_app(tmp_path / "s", engine_factory=lambda: engine))
    job = up(a, scene()).json()["id"]
    a.app.state.store.update(job, status="processing")
    b = TestClient(create_app(tmp_path / "s", engine_factory=lambda: engine))
    s = b.get(f"/api/status/{job}").json()
    assert s["status"] == "failed" and "restart" in s["error"]
