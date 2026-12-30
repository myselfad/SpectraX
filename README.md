# SpectraX

**Reliability-aware multispectral super-resolution for Sentinel-2.**
SpectraX turns the 10 m blue, green, red and near-infrared bands into a 2.5 m grid, and says how far each output pixel can be trusted.

*Resolution without reliability is not intelligence.*

A personal project by [myselfad](https://github.com/myselfad), inspired by a Smart India Hackathon problem statement on satellite image super-resolution. Built with AI-assisted development.

## Results

349 real Sentinel-2 regions in 71 map tiles the model never saw:

| Method | PSNR (dB) ↑ | SSIM ↑ | Spectral angle (°) ↓ | ERGAS ↓ | Detail correlation ↑ | NIR RMSE ↓ |
|---|---|---|---|---|---|---|
| Bicubic | 27.51 | 0.678 | 2.25 | 3.72 | 0.510 | 0.0275 |
| Pretrained RGB SwinIR + bicubic NIR | 27.60 | 0.688 | 2.28 | 3.64 | 0.536 | 0.0275 |
| **SpectraX** | 28.33 | 0.727 | 2.03 | 3.34 | 0.607 | 0.0257 |

- **+0.82 dB over bicubic** (95% interval 0.72 to 0.92), better in 96% of regions. With simulated, perfectly aligned input the gain is 1.33 dB.
- **90% error ranges contain the truth 89.9 to 90.4% of the time**, depending on the band.
- **Reliability score:** average calibration error of 1.5 percentage points. It ranks pixel errors better than MC DropPath alone (rank correlation 0.51 against 0.45).

PSNR and SSIM use a dynamic range of 0.4 reflectance. Full numbers are in `reports/benchmark.json`.

## What it does

- **Four-band SwinIR.** NIR is reconstructed by the network, not interpolated. The network predicts a residual over bicubic, starting from pretrained RGB layers.
- **Real training pairs.** Sentinel-2 L2A inputs with 2.5 m NAIP aerial references (SEN2NAIP), split by map tile so test regions are at least 10 km from training regions.
- **Calibrated uncertainty.** A learned error scale and Monte Carlo DropPath are combined, then calibrated so that a 90% range is meant to contain the truth 90% of the time.
- **Reliability score.** A logistic model over five indicators, fitted on validation regions. It estimates the probability that a pixel is within ±0.02 reflectance.
- **Observation check.** The output is blurred back to 10 m with a sensor model and compared with the input.
- **Scenes of any height.** Overlapping tiles are blended and streamed to disk, one row of tiles at a time.
- **Familiarity check.** Flags scenes that do not resemble the training data, where the reliability score has not been validated.
- **Load any place.** Fetches the newest clear Sentinel-2 crop for a location from a public archive, with clouds and shadows masked.
- **Change between dates.** Fetches an earlier image on the same pixel grid and maps vegetation change, counting only changes larger than both error ranges combined.
- **Area measurement.** Draw a box to get its vegetation, water, NDVI and reliability.
- **Web app.** Light and dark themes. Pick a place on a map or upload, compare with a slider, inspect a pixel's spectrum with error bars, and download georeferenced GeoTIFFs.

## Run it

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cd frontend && npm install && npm run build && cd ..
.venv/bin/uvicorn backend.main:app --port 8000
```

Open http://localhost:8000 and choose a sample scene. API docs are at `/docs`. The server has no login, so keep it on localhost.

For frontend development, run `npm run dev` in `frontend/` alongside the backend.

## Reproduce the model

`data/`, `runs/`, `storage/` and `.venv` can be links to another drive if space is short.

Download `cross-sensor.zip` (2.2 GB) from [SEN2NAIP](https://huggingface.co/datasets/isp-uv-es/SEN2NAIP) and `001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth` from the [SwinIR releases](https://github.com/JingyunLiang/SwinIR/releases) into the paths below.

```bash
python -m spectrax.prepare --zip data/raw/sen2naip/cross-sensor.zip --out data/cache
python -m spectrax.train --config configs/m4_aligned.yaml
python -m spectrax.fit_scale --checkpoint runs/m4_aligned/best.pt --out weights/spectrax_x4.pt
python -m spectrax.calibrate
python -m spectrax.domain
python -m spectrax.benchmark --rgb data/raw/swinir/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth
```

The published checkpoint is step 10,000 of that run, about 75 minutes on an Apple M4.

**Train longer:** add `--resume runs/m4_aligned/last.pt --max-minutes 480` to the training command, then repeat every step after it. The server refuses a calibration file made for a different checkpoint.

**Train the full-size model:** use `configs/gpu_full.yaml` on a 16 GB CUDA GPU (Kaggle or Colab). It has six block groups instead of two, so it starts from the RGB weights and not from the small model.

## Design decisions

| Problem | Decision |
|---|---|
| Sentinel-2 has no 2.5 m ground truth | Use same-season aerial imagery. Bicubic-upsampled Sentinel-2 is never treated as truth. |
| Aerial references were offset by a median 4.2 m | Estimate one sub-pixel shift per region against the bicubic input, then correct it. At step 1,000 this raised the lead over bicubic on validation regions from 0.20 to 0.63 dB. |
| NAIP is 8-bit, not reflectance | Match gain and offset per band, plus a smooth field at 50 m scale. Finer detail comes only from NAIP. |
| Half-pixel shifts between grids | The sensor model uses an even-width kernel centred on the 10 m pixel. A test checks this. |
| Variance maps with tile seams | Each stochastic pass fixes one sub-network for the whole scene. |
| Uncertainty head stayed nearly constant | Train it as a second stage on the frozen network, with brightness as an input. |
| Post-2022 products have a +1000 offset | Detected on upload and suggested, never applied silently: the form shows it. |
| Uploaded scenes have no reference | PSNR, SSIM, SAM and ERGAS are shown as not available. |

## Limits

- 2.5 m is the output grid spacing. It is not verified ground resolution.
- All training and test regions are in the contiguous United States and mostly rural. Results for India, dense cities and open water are unmeasured.
- References are colour-matched to Sentinel-2 above about 50 m, so scores judge fine detail and not absolute radiometry.
- The 90% ranges hold on average over regions like the test set, not for every pixel or land cover.
- References are aligned to the Sentinel-2 input, so scores do not include Sentinel-2 geolocation error.
- Change maps account for sharpening error, not for haze, shadows or season. NDVI error treats the red and NIR ranges as independent.
- Vegetation and water areas use fixed index thresholds, not a trained classifier.
- Clouds are masked for scenes loaded by location, not for uploaded files.

## Layout

```
spectrax/   model, data, training, uncertainty, tiled inference
backend/    FastAPI app and job worker
frontend/   React, TypeScript, Tailwind
configs/    training configurations
reports/    benchmark results (JSON)
samples/    demo scenes from held-out test regions
tests/      unit, pipeline and API tests
```

## Credits

Map: OpenStreetMap contributors. Satellite images: contains modified Copernicus Sentinel data, through Earth Search.

SwinIR: Liang et al., 2021 (Apache-2.0). SEN2NAIP: Aybar et al., Scientific Data, 2024 (CC-BY-4.0); the files in `samples/` come from it.
