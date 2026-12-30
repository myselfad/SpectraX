"""Write demo scenes from held-out test regions to samples/."""

import json
from pathlib import Path

import rasterio
from rasterio.transform import from_origin

from spectrax import BANDS
from spectrax.data import PairCache

PICKS = [
    ("ROI_0808", "farm_roads", "Farmland and roads", "Highway curve, tracks and crop fields"),
    ("ROI_2405", "forest_village", "Village in forest", "Houses along a road, dense canopy"),
    ("ROI_0904", "pivot_fields", "Circular irrigation", "Pivot fields and a straight road"),
    ("ROI_0023", "desert_channels", "Desert channels", "Dry terrain with little vegetation"),
]
cache, out = PairCache("data/cache", "test"), Path("samples")
out.mkdir(exist_ok=True)
rows = []
by_roi = {r["roi"]: r for r in cache.rois}
for roi, name, title, text in PICKS:
    r = by_roi[roi]
    a = cache.lr[r["index"]]
    grid = dict(crs=f"EPSG:{r['epsg']}", transform=from_origin(r["x0"], r["y0"], 10, 10), width=a.shape[2], height=a.shape[1])
    with rasterio.open(out / f"{name}.tif", "w", driver="GTiff", count=4, dtype="uint16", nodata=0, compress="deflate", **grid) as f:
        f.write(a)
        f.descriptions = BANDS
        f.update_tags(SOURCE="SEN2NAIP cross-sensor, CC-BY-4.0", S2_ID=r["s2_id"], ROI=r["roi"])
    rows.append(dict(name=name, title=title, description=text, s2_id=r["s2_id"], lon=round(r["lon"], 4), lat=round(r["lat"], 4)))
(out / "samples.json").write_text(json.dumps(rows, indent=2))
