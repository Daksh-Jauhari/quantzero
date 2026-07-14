"""
QuantZero Backend API
======================
Pipeline: upload/select model → profile (FLOPs/params) → Carbon Score
(before) → NeuroQuant compression → Carbon Score (after) + prediction
consistency → EcoInfer Certificate + downloadable compressed model.

Endpoints
---------
GET  /api/library
    Returns model catalogue, supported countries, hardware devices, and
    compression modes.

POST /api/scan
    Profile a model and compute its "before" carbon score.
    Body (multipart/form-data):
      model_key    str   (optional) — key from /api/library models list
      file         file  (optional) — user-uploaded .pt full model
      country      str   (default "global average")
      hardware_key str   (default "raspberry_pi_4")
    One of model_key or file is required.
    For library models, profiling is served from the in-memory cache if
    /api/cache/warm has been called; otherwise it runs live.

POST /api/compress/{run_id}
    Run NeuroQuant compression on a previously scanned model.
    Body (multipart/form-data):
      mode  str  "accuracy_preserving" (default) | "max_savings"

POST /api/agent
    Run the autonomous NeuroQuant Optimisation Agent end-to-end from a single
    model: profile -> try compression modes conservative..aggressive -> adapt on
    prediction consistency -> select best config -> sweep hardware -> issue
    certificate. No per-step human input. Returns the full reasoning trace.
    Body (multipart/form-data):
      model_key/file, country, hardware_key, consistency_floor, sweep_hardware

POST /api/fleet
    Batch scan + compress for multiple library models.
    Body (JSON):
      {
        "models":       ["resnet50", "mobilenet_v3_small", ...],
        "country":      "india",
        "hardware_key": "raspberry_pi_4",
        "mode":         "accuracy_preserving",
        "fleet_name":   "My NGO Fleet"   (optional)
      }
    Returns per-model summaries + aggregate totals + fleet certificate link.

GET  /api/cache/warm
    Pre-compute FLOPs profiles for all library models and store them in
    memory. Subsequent /api/scan calls for library models return instantly.
    No body required.

GET  /api/download/{run_id}/model
    Download the compressed model (.pt).

GET  /api/download/{run_id}/certificate
    Download the EcoInfer Certificate (.pdf).

GET  /api/result/{run_id}
    Full JSON result for a run (excludes in-memory model objects).
"""
import os
import uuid
from typing import Any, Dict, List, Optional

import torch
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from . import agent, carbon, certificate, compression, models_library, profiler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "storage", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = FastAPI(
    title="QuantZero API",
    description="Carbon-aware AI model compression for schools, NGOs, and clinics.",
    version="1.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-memory stores
# ---------------------------------------------------------------------------

# Per-request run state (model object, profile, carbon scores, etc.)
RUNS: Dict[str, Dict[str, Any]] = {}

# Pre-computed profile + baseline carbon per library model key.
# Populated by GET /api/cache/warm. Keyed by model_key.
# Each entry: {"profile": ..., "size_before": ..., "loaded": bool}
MODEL_CACHE: Dict[str, Dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# /api/library
# ---------------------------------------------------------------------------

@app.get("/api/library")
def get_library():
    """Return the model catalogue, supported countries, hardware devices, and modes."""
    return {
        "models": [
            {
                "key": k,
                "label": v["label"],
                "input_shape": v["input_shape"],
                "category": v.get("category", "standard"),
            }
            for k, v in models_library.LIBRARY_MODELS.items()
        ],
        "countries": carbon.SUPPORTED_COUNTRIES,
        "hardware_devices": [
            {
                "key": k,
                "name": v["name"],
                "category": v["category"],
                "description": v["description"],
                "peak_gflops": v["peak_gflops"],
                "typical_inference_power_w": v["typical_inference_power_w"],
                "efficiency_uncertainty_pct": v["efficiency_uncertainty_pct"],
            }
            for k, v in carbon.HARDWARE_DEVICES.items()
        ],
        "default_hardware": carbon.DEFAULT_HARDWARE,
        "compression_modes": [
            {
                "key": k,
                "description": v["description"],
                "validated_energy_savings_pct": v["validated_energy_savings_pct"],
                "validated_accuracy_delta_pp": v["validated_accuracy_delta_pp"],
            }
            for k, v in compression.MODES.items()
        ],
        "cache_warmed": list(MODEL_CACHE.keys()),
    }


# ---------------------------------------------------------------------------
# /api/cache/warm
# ---------------------------------------------------------------------------

@app.get("/api/cache/warm")
def warm_cache():
    """
    Pre-compute FLOPs profiles for all library models.

    Runs each model once through the profiler with random-init weights (so no
    network download needed) and stores the profile in MODEL_CACHE. Subsequent
    /api/scan calls for these keys skip profiling and return immediately.

    Safe to call multiple times — already-cached models are skipped.
    """
    warmed = []
    skipped = []
    errors = []

    for key, spec in models_library.LIBRARY_MODELS.items():
        if key in MODEL_CACHE:
            skipped.append(key)
            continue
        try:
            # Use random-init for cache: we only need FLOPs, not real accuracy.
            # The actual pretrained model is loaded fresh in /api/scan.
            builder = spec["builder"]
            import inspect as _inspect
            uses_weights_api = "weights" in _inspect.signature(builder).parameters
            model = builder(weights=None) if uses_weights_api else builder(pretrained=False)
            model.eval()

            example_input = torch.randn(*spec["input_shape"])
            profile = profiler.profile_model(model, example_input)
            size_before = compression.model_state_size_bytes(model)

            MODEL_CACHE[key] = {
                "profile": profile,
                "size_before": size_before,
                "input_shape": spec["input_shape"],
            }
            warmed.append(key)
        except Exception as e:
            errors.append({"key": key, "error": str(e)})

    return {
        "warmed": warmed,
        "skipped_already_cached": skipped,
        "errors": errors,
        "total_cached": len(MODEL_CACHE),
    }


# ---------------------------------------------------------------------------
# /api/scan
# ---------------------------------------------------------------------------

@app.post("/api/scan")
async def scan(
    model_key: Optional[str] = Form(None),
    country: str = Form("india"),
    hardware_key: str = Form(carbon.DEFAULT_HARDWARE),
    file: Optional[UploadFile] = File(None),
):
    """Profile a model and compute its baseline carbon score."""
    # ── Load model ──────────────────────────────────────────────────────────
    if model_key:
        try:
            loaded = models_library.load_library_model(model_key)
        except ValueError as e:
            raise HTTPException(400, str(e))
        model_name = loaded["label"]
    elif file is not None:
        contents = await file.read()
        try:
            loaded = models_library.load_uploaded_model(
                contents, input_shape=(1, 3, 224, 224)
            )
        except ValueError as e:
            raise HTTPException(400, str(e))
        model_name = file.filename
    else:
        raise HTTPException(
            400,
            "Provide either model_key (library model) or file (uploaded .pt).",
        )

    model = loaded["model"]
    example_input = torch.randn(*loaded["input_shape"])

    # ── Profile — serve from cache for library models if warm ───────────────
    cache_hit = False
    if model_key and model_key in MODEL_CACHE:
        cached = MODEL_CACHE[model_key]
        profile = cached["profile"]
        size_before = cached["size_before"]
        cache_hit = True
    else:
        profile = profiler.profile_model(model, example_input)
        size_before = compression.model_state_size_bytes(model)

    # ── Baseline carbon (FP32) ──────────────────────────────────────────────
    fp32_policy = {layer["name"]: "fp32" for layer in profile["layers"]}
    energy_before = carbon.energy_proxy(profile["layers"], fp32_policy, profile["total_flops"])
    carbon_before = carbon.carbon_score(
        total_flops=profile["total_flops"],
        normalized_energy=energy_before["normalized_energy"],
        country=country,
        hardware_key=hardware_key,
    )

    run_id = str(uuid.uuid4())
    RUNS[run_id] = {
        "model": model,
        "example_input": example_input,
        "model_name": model_name,
        "country": country,
        "hardware_key": hardware_key,
        "profile": profile,
        "size_before": size_before,
        "carbon_before": carbon_before,
        "pretrained_loaded": loaded.get("pretrained_loaded", True),
    }

    return {
        "run_id": run_id,
        "model_name": model_name,
        "cache_hit": cache_hit,
        "pretrained_loaded": loaded.get("pretrained_loaded", True),
        "hardware_key": hardware_key,
        "hardware_name": carbon.HARDWARE_DEVICES.get(hardware_key, {}).get("name", hardware_key),
        "profile": {
            "total_params": profile["total_params"],
            "total_flops": profile["total_flops"],
            "num_layers": len(profile["layers"]),
        },
        "size_before_bytes": size_before,
        "carbon_before": carbon_before,
    }


# ---------------------------------------------------------------------------
# /api/compress/{run_id}
# ---------------------------------------------------------------------------

@app.post("/api/compress/{run_id}")
async def compress(
    run_id: str,
    mode: str = Form("max_savings"),
):
    """Apply NeuroQuant compression to a previously scanned model."""
    run = RUNS.get(run_id)
    if run is None:
        raise HTTPException(404, "Unknown run_id -- scan a model first.")
    if mode not in compression.MODES:
        raise HTTPException(400, f"Unknown mode '{mode}'. Choose from: {list(compression.MODES)}")

    model = run["model"]
    profile = run["profile"]
    country = run["country"]
    hardware_key = run.get("hardware_key", carbon.DEFAULT_HARDWARE)

    policy = compression.assign_precision_policy(profile["layers"], mode=mode)
    compressed_model = compression.apply_compression(model, profile["layers"], policy)

    energy_after = carbon.energy_proxy(profile["layers"], policy, profile["total_flops"])
    carbon_after = carbon.carbon_score(
        total_flops=profile["total_flops"],
        normalized_energy=energy_after["normalized_energy"],
        country=country,
        hardware_key=hardware_key,
    )
    size_after = compression.model_state_size_bytes(compressed_model)
    consistency = compression.prediction_consistency(model, compressed_model, run["example_input"])

    model_path = os.path.join(OUTPUT_DIR, f"{run_id}_compressed.pt")
    torch.save(compressed_model, model_path)

    cert_path = os.path.join(OUTPUT_DIR, f"{run_id}_certificate.pdf")
    certificate.generate_certificate(
        output_path=cert_path,
        model_name=run["model_name"],
        profile=profile,
        energy=energy_after,
        carbon_before=run["carbon_before"],
        carbon_after=carbon_after,
        size_before_bytes=run["size_before"],
        size_after_bytes=size_after,
        consistency=consistency,
        country=country,
        compression_mode=mode,
        mode_description=compression.MODES[mode]["description"],
    )

    run.update({
        "mode": mode,
        "policy": policy,
        "compressed": compressed_model,
        "energy_after": energy_after,
        "carbon_after": carbon_after,
        "size_after": size_after,
        "consistency": consistency,
        "model_path": model_path,
        "cert_path": cert_path,
    })

    mode_cfg = compression.MODES[mode]
    return {
        "run_id": run_id,
        "mode": mode,
        "mode_description": mode_cfg["description"],
        "policy_summary": _summarize_policy(policy),
        "size_before_bytes": run["size_before"],
        "size_after_bytes": size_after,
        "energy_savings_pct": energy_after["energy_savings_pct"],
        "carbon_before": run["carbon_before"],
        "carbon_after": carbon_after,
        "consistency": consistency,
        "paper_validation": {
            "validated_energy_savings_pct": mode_cfg["validated_energy_savings_pct"],
            "validated_accuracy_delta_pp": mode_cfg["validated_accuracy_delta_pp"],
            "validated_model": mode_cfg["validated_model"],
            "validated_dataset": mode_cfg["validated_dataset"],
            "note": (
                "These figures are from the NeuroQuant research paper (Jauhari & "
                "Narenthiren, 2024). They apply specifically to ResNet-50 on "
                "ImageNet-1K. For other architectures, energy savings are "
                "estimated via the FLOPs proxy; accuracy delta is unknown."
            ),
        },
        "download": {
            "model": f"/api/download/{run_id}/model",
            "certificate": f"/api/download/{run_id}/certificate",
        },
    }


# ---------------------------------------------------------------------------
# /api/agent  — autonomous NeuroQuant Optimisation Agent
# ---------------------------------------------------------------------------

@app.post("/api/agent")
async def agent_optimise(
    model_key: Optional[str] = Form(None),
    country: str = Form("india"),
    hardware_key: str = Form(carbon.DEFAULT_HARDWARE),
    consistency_floor: float = Form(99.0),
    sweep_hardware: bool = Form(True),
    file: Optional[UploadFile] = File(None),
):
    """
    Autonomously optimise a model end-to-end. The agent profiles it, walks the
    NeuroQuant compression modes from conservative to aggressive, adapts based
    on the prediction-consistency it observes, selects the best configuration
    for the goal (max savings subject to a consistency floor), sweeps hardware
    profiles, and issues the EcoInfer Certificate — with no input after upload.
    """
    # ── Load model (same contract as /api/scan) ─────────────────────────────
    if model_key:
        try:
            loaded = models_library.load_library_model(model_key)
        except ValueError as e:
            raise HTTPException(400, str(e))
        model_name = loaded["label"]
    elif file is not None:
        contents = await file.read()
        try:
            loaded = models_library.load_uploaded_model(contents, input_shape=(1, 3, 224, 224))
        except ValueError as e:
            raise HTTPException(400, str(e))
        model_name = file.filename
    else:
        raise HTTPException(400, "Provide either model_key (library model) or file (uploaded .pt).")

    if hardware_key not in carbon.HARDWARE_DEVICES:
        raise HTTPException(400, f"Unknown hardware_key '{hardware_key}'.")

    model = loaded["model"]
    example_input = torch.randn(*loaded["input_shape"])
    run_id = str(uuid.uuid4())

    try:
        result = agent.run_optimisation_agent(
            model=model,
            example_input=example_input,
            model_name=model_name,
            country=country,
            hardware_key=hardware_key,
            run_id=run_id,
            output_dir=OUTPUT_DIR,
            consistency_floor=consistency_floor,
            sweep_hardware=sweep_hardware,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # surface engine failures without leaking a stack trace
        raise HTTPException(500, f"Agent run failed: {e}")

    # Register the run so the existing download endpoints serve its artifacts.
    RUNS[run_id] = {
        "model": model,
        "model_name": model_name,
        "country": country,
        "hardware_key": hardware_key,
        "compressed": result["_compressed_model"],
        "model_path": result["_model_path"],
        "cert_path": result["_cert_path"],
        "mode": result["winner"]["mode"],
        "agent": True,
    }

    # Strip in-memory model objects (keys prefixed with "_") from the response.
    response = {k: v for k, v in result.items() if not k.startswith("_")}
    response["pretrained_loaded"] = loaded.get("pretrained_loaded", True)
    return response


# ---------------------------------------------------------------------------
# /api/fleet
# ---------------------------------------------------------------------------

class FleetRequest(BaseModel):
    models: List[str]
    country: str = "global average"
    hardware_key: str = carbon.DEFAULT_HARDWARE
    mode: str = "accuracy_preserving"
    fleet_name: str = "QuantZero Fleet"


@app.post("/api/fleet")
async def fleet(req: FleetRequest):
    """Batch scan + compress for multiple library models."""
    if req.mode not in compression.MODES:
        raise HTTPException(400, f"Unknown mode '{req.mode}'.")
    if not req.models:
        raise HTTPException(400, "Provide at least one model key.")
    unknown = [k for k in req.models if k not in models_library.LIBRARY_MODELS]
    if unknown:
        raise HTTPException(400, f"Unknown model keys: {unknown}.")

    fleet_id = str(uuid.uuid4())
    results = []
    errors = []

    for model_key in req.models:
        try:
            result = _fleet_process_one(model_key, req.country, req.hardware_key, req.mode, fleet_id)
            results.append(result)
        except Exception as e:
            errors.append({"model_key": model_key, "error": str(e)})

    total_before = sum(r["carbon_before_g"] for r in results)
    total_after = sum(r["carbon_after_g"] for r in results)
    fleet_savings_pct = (1 - total_after / total_before) * 100 if total_before else 0.0

    hw_name = carbon.HARDWARE_DEVICES.get(req.hardware_key, {}).get("name", req.hardware_key)
    fleet_cert_path = os.path.join(OUTPUT_DIR, f"{fleet_id}_fleet_certificate.pdf")
    cert_link = None
    try:
        certificate.generate_fleet_certificate(
            output_path=fleet_cert_path,
            fleet_name=req.fleet_name,
            country=req.country,
            hardware_name=hw_name,
            models=results,
        )
        cert_link = f"/api/fleet/certificate/{fleet_id}"
    except Exception as e:
        errors.append({"fleet_certificate": str(e)})
        fleet_cert_path = None

    RUNS[f"fleet_{fleet_id}"] = {"cert_path": fleet_cert_path, "fleet_name": req.fleet_name}

    return {
        "fleet_id": fleet_id,
        "fleet_name": req.fleet_name,
        "country": req.country,
        "hardware_key": req.hardware_key,
        "hardware_name": hw_name,
        "mode": req.mode,
        "models_processed": results,
        "errors": errors,
        "aggregate": {
            "total_models": len(results),
            "total_carbon_before_g_per_1000": total_before,
            "total_carbon_after_g_per_1000": total_after,
            "fleet_carbon_savings_pct": fleet_savings_pct,
        },
        "download": {"fleet_certificate": cert_link},
    }


def _fleet_process_one(model_key, country, hardware_key, mode, fleet_id):
    loaded = models_library.load_library_model(model_key)
    model = loaded["model"]
    example_input = torch.randn(*loaded["input_shape"])

    if model_key in MODEL_CACHE:
        profile = MODEL_CACHE[model_key]["profile"]
        size_before = MODEL_CACHE[model_key]["size_before"]
    else:
        profile = profiler.profile_model(model, example_input)
        size_before = compression.model_state_size_bytes(model)

    fp32_policy = {layer["name"]: "fp32" for layer in profile["layers"]}
    energy_before = carbon.energy_proxy(profile["layers"], fp32_policy, profile["total_flops"])
    carbon_before = carbon.carbon_score(
        total_flops=profile["total_flops"],
        normalized_energy=energy_before["normalized_energy"],
        country=country,
        hardware_key=hardware_key,
    )

    policy = compression.assign_precision_policy(profile["layers"], mode=mode)
    compressed_model = compression.apply_compression(model, profile["layers"], policy)
    energy_after = carbon.energy_proxy(profile["layers"], policy, profile["total_flops"])
    carbon_after = carbon.carbon_score(
        total_flops=profile["total_flops"],
        normalized_energy=energy_after["normalized_energy"],
        country=country,
        hardware_key=hardware_key,
    )
    size_after = compression.model_state_size_bytes(compressed_model)

    safe_key = model_key.replace("/", "_")
    model_path = os.path.join(OUTPUT_DIR, f"{fleet_id}_{safe_key}_compressed.pt")
    torch.save(compressed_model, model_path)

    return {
        "model_key": model_key,
        "name": loaded["label"],
        "compression_mode": mode,
        "total_flops": profile["total_flops"],
        "total_params": profile["total_params"],
        "size_before_bytes": size_before,
        "size_after_bytes": size_after,
        "carbon_before_g": carbon_before["carbon_g_per_1000_inferences"],
        "carbon_after_g": carbon_after["carbon_g_per_1000_inferences"],
        "carbon_after_min_g": carbon_after.get("carbon_g_min", carbon_after["carbon_g_per_1000_inferences"]),
        "carbon_after_max_g": carbon_after.get("carbon_g_max", carbon_after["carbon_g_per_1000_inferences"]),
        "energy_savings_pct": energy_after["energy_savings_pct"],
        "policy_summary": _summarize_policy(policy),
    }


# ---------------------------------------------------------------------------
# Fleet certificate download
# ---------------------------------------------------------------------------

@app.get("/api/fleet/certificate/{fleet_id}")
def download_fleet_certificate(fleet_id: str):
    run = RUNS.get(f"fleet_{fleet_id}")
    if run is None or not run.get("cert_path"):
        raise HTTPException(404, "Fleet certificate not found.")
    safe_name = run.get("fleet_name", "fleet").replace(" ", "_").replace("/", "-")
    return FileResponse(run["cert_path"], filename=f"{safe_name}_fleet_certificate.pdf", media_type="application/pdf")


# ---------------------------------------------------------------------------
# Download endpoints
# ---------------------------------------------------------------------------

@app.get("/api/download/{run_id}/model")
def download_model(run_id: str):
    run = RUNS.get(run_id)
    if run is None or "model_path" not in run:
        raise HTTPException(404, "Compressed model not found -- run /api/compress first.")
    safe_name = run["model_name"].replace(" ", "_").replace("/", "-")
    return FileResponse(run["model_path"], filename=f"{safe_name}_neuroquant.pt", media_type="application/octet-stream")


@app.get("/api/download/{run_id}/certificate")
def download_certificate(run_id: str):
    run = RUNS.get(run_id)
    if run is None or "cert_path" not in run:
        raise HTTPException(404, "Certificate not found -- run /api/compress first.")
    safe_name = run["model_name"].replace(" ", "_").replace("/", "-")
    return FileResponse(run["cert_path"], filename=f"{safe_name}_ecoinfer_certificate.pdf", media_type="application/pdf")


# ---------------------------------------------------------------------------
# Result inspection
# ---------------------------------------------------------------------------

@app.get("/api/result/{run_id}")
def result(run_id: str):
    run = RUNS.get(run_id)
    if run is None:
        raise HTTPException(404, "Unknown run_id.")
    _skip = {"model", "compressed", "example_input"}
    return JSONResponse({k: v for k, v in run.items() if k not in _skip})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _summarize_policy(policy: dict) -> dict:
    counts = {"int8": 0, "bf16": 0, "fp32": 0}
    for prec in policy.values():
        counts[prec] += 1
    return counts
