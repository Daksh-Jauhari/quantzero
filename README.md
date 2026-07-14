# QuantZero — Carbon-Aware AI Model Compression

QuantZero measures, then cuts, the **inference carbon footprint** of AI models — built for schools, NGOs, and clinics deploying on modest, edge-class hardware. It takes any PyTorch model, computes its carbon cost on your exact hardware and deployment country's electricity grid, compresses it with the **NeuroQuant** mixed-precision engine, and issues a verifiable **EcoInfer Certificate** documenting the before/after reduction.

It is **self-hosted** — the grid-intensity dataset is bundled, so the whole pipeline runs with **no internet connection required**.

> Research basis: **NeuroQuant — Neuroscience-Inspired Mixed-Precision Quantization for Deep Residual Networks** (Jauhari & Narenthiren, 2024). Paper repo: https://github.com/Daksh-Jauhari/Neuro_Quant_GRC

---

## Measure → Compress → Certify

1. **Measure** — profile any `nn.Module` (FLOPs per layer, cumulative FLOP share) and convert to grams of CO₂ using the deployment device's energy coefficients and the country's grid carbon intensity.
2. **Compress** — apply the NeuroQuant **cortical mixed-precision policy**: early/high-redundancy layers → INT8, mid layers → BF16, deep/semantic layers → FP32, assigned by cumulative FLOP share so it works on any architecture. Real per-channel INT8 (FBGEMM/QNNPACK) + BF16 casting — not fake quantization.
3. **Certify** — generate an EcoInfer Certificate PDF with before/after carbon, a Prediction Consistency Score, real-world equivalents, and honest ±25% empirical error bounds.

## NeuroQuant Optimisation Agent

An autonomous, goal-directed agent (`agent.py`, `POST /api/agent`) runs the whole pipeline hands-free from a single upload. Given the goal *maximise energy savings subject to a prediction-consistency floor*, it profiles the model, tries compression modes conservative→aggressive, **adapts** on the consistency it observes (escalating when the floor holds, backing off when it doesn't), selects the best configuration, sweeps every hardware profile, and issues the certificate — returning a full auditable reasoning trace. It orchestrates the existing NeuroQuant engine; it does not modify the policy.

## Validated results (ResNet-50 / ImageNet-1K)

| Mode | Energy saved | Top-1 accuracy change | Notes |
|---|---|---|---|
| `accuracy_preserving` | 21.98% | −0.24 pp (improvement) | Highest-accuracy tested config |
| `max_savings` | 48.44% | −0.20 pp (improvement) | ~2.2× the savings at negligible accuracy cost |

Both are Pareto-optimal among the tested configurations. Accuracy figures are ResNet-50-specific; energy savings on other architectures are estimated via the FLOPs proxy and the accuracy delta must be validated per model.

## Architecture

```
backend/app/
├── profiler.py      # FLOPs profiler via nn.Module forward hooks (execution order + cumulative FLOP share)
├── carbon.py        # FLOPs → energy → gCO₂; bundled EMBER/CEA grid table (~60 countries), hardware catalogue
├── compression.py   # NeuroQuant cortical policy + real INT8/BF16 quantization
├── certificate.py   # ReportLab EcoInfer Certificate PDF
├── agent.py         # NeuroQuant Optimisation Agent (autonomous plan→act→observe→adapt→certify)
└── main.py          # FastAPI app + all endpoints
```

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/library` | GET | Model catalogue, countries, hardware devices, compression modes |
| `/api/scan` | POST | Profile a model + compute baseline carbon |
| `/api/compress/{run_id}` | POST | Apply NeuroQuant, generate certificate + compressed model |
| `/api/agent` | POST | **Autonomous agent** — profile → optimise → sweep → certify, hands-free |
| `/api/fleet` | POST | Batch compress multiple models + fleet certificate |
| `/api/cache/warm` | GET | Pre-compute FLOPs for all library models |
| `/api/download/{run_id}/model` · `/certificate` | GET | Download compressed `.pt` / EcoInfer PDF |

## Quickstart

```bash
cd backend
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8000
```

The API serves at `http://localhost:8000` (interactive docs at `/docs`). A Next.js console frontend is available separately; the backend runs standalone via the endpoints above.

## Tech stack

FastAPI · PyTorch · torchvision · `torch.quantization` (FBGEMM/QNNPACK) · ReportLab · httpx (optional live EMBER API, with offline fallback).

## Responsible AI

Carbon figures are **proxy estimates** (FLOPs → reference-hardware energy → grid intensity), not direct power measurements — cross-referenced against MLPerf Inference v3.0 to ±20–30%. The certificate leads with the **before/after ratio** (so the dominant grid-intensity error cancels), prints ±25% bounds beside every figure, carries a methodology disclaimer on every page, and discloses the calibration data source. Estimates, honestly labelled — not false precision.

## License

MIT — see [LICENSE](LICENSE).

## Author

Daksh Jauhari · Podar Pearl School, Doha, Qatar · built for the India AI Impact Festival 2026.
