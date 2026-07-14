"""
Model Library + Upload Loading
================================
Two ways a model enters the pipeline:

  1. LIBRARY_MODELS: pre-wired torchvision architectures the user can pick
     from a dropdown with zero upload needed. Covers the range from
     ultra-light IoT models (ShuffleNetV2, MobileNetV3-Small) to the
     ResNet-50 that NeuroQuant's published research benchmark ran on.

  2. load_uploaded_model(): accepts a user-uploaded .pt/.pth file containing
     a full pickled nn.Module (torch.save(model), not state_dict). Loading a
     bare state_dict isn't supported -- the architecture can't be reconstructed
     from weights alone -- and this is reported clearly to the user.

Pretrained ImageNet weights are fetched from download.pytorch.org by
torchvision; if that's unreachable (restricted network, offline), we fall
back to random-initialized weights of the same architecture so the
FLOPs/params/compression pipeline still runs end to end. The fallback is
surfaced in the API response so it's never silently mistaken for a real
pretrained model.
"""
import inspect
import io
from typing import Any, Dict

import torch
import torch.nn as nn
import torchvision.models as tv_models

# ---------------------------------------------------------------------------
# Library catalogue
# ---------------------------------------------------------------------------
# Each entry describes the architecture, the torchvision builder, and the
# canonical input shape for profiling. Models are ordered roughly by
# parameter count so the dropdown reads naturally.
# ---------------------------------------------------------------------------

LIBRARY_MODELS: Dict[str, Dict[str, Any]] = {
    # --- Ultra-light: IoT / Raspberry Pi tier ---
    "shufflenet_v2_x0_5": {
        "label": "ShuffleNetV2-x0.5  (1.4 M params — ultra-light IoT / RPi)",
        "input_shape": (1, 3, 224, 224),
        "builder": tv_models.shufflenet_v2_x0_5,
        "category": "edge",
    },
    "mobilenet_v3_small": {
        "label": "MobileNetV3-Small  (2.5 M params — edge-optimised)",
        "input_shape": (1, 3, 224, 224),
        "builder": tv_models.mobilenet_v3_small,
        "category": "edge",
    },
    # --- Light: laptop / clinic tablet tier ---
    "mobilenet_v3_large": {
        "label": "MobileNetV3-Large  (5.5 M params — mobile / clinic tablet)",
        "input_shape": (1, 3, 224, 224),
        "builder": tv_models.mobilenet_v3_large,
        "category": "mobile",
    },
    "efficientnet_b0": {
        "label": "EfficientNet-B0  (5.3 M params — balanced accuracy/efficiency)",
        "input_shape": (1, 3, 224, 224),
        "builder": tv_models.efficientnet_b0,
        "category": "mobile",
    },
    # --- Standard: server / NGO workstation tier ---
    "resnet18": {
        "label": "ResNet-18  (11.7 M params — image classification)",
        "input_shape": (1, 3, 224, 224),
        "builder": tv_models.resnet18,
        "category": "standard",
    },
    "resnet34": {
        "label": "ResNet-34  (21.8 M params — image classification)",
        "input_shape": (1, 3, 224, 224),
        "builder": tv_models.resnet34,
        "category": "standard",
    },
    # --- Research benchmark: the exact model NeuroQuant was validated on ---
    "resnet50": {
        "label": "ResNet-50  (25.6 M params — NeuroQuant benchmark model ✓)",
        "input_shape": (1, 3, 224, 224),
        "builder": tv_models.resnet50,
        "category": "standard",
    },
}


def _try_pretrained(builder, uses_weights_api: bool):
    """
    Attempt to load pretrained ImageNet weights. Returns (model, loaded: bool).
    Falls back to random init if download.pytorch.org is unreachable.
    """
    try:
        model = builder(weights="DEFAULT") if uses_weights_api else builder(pretrained=True)
        return model, True
    except Exception:
        model = builder(weights=None) if uses_weights_api else builder(pretrained=False)
        return model, False


def load_library_model(key: str) -> Dict[str, Any]:
    if key not in LIBRARY_MODELS:
        raise ValueError(
            f"Unknown library model '{key}'. "
            f"Available: {list(LIBRARY_MODELS)}"
        )
    spec = LIBRARY_MODELS[key]
    builder = spec["builder"]
    uses_weights_api = "weights" in inspect.signature(builder).parameters

    model, pretrained_loaded = _try_pretrained(builder, uses_weights_api)
    model.eval()

    return {
        "model": model,
        "input_shape": spec["input_shape"],
        "label": spec["label"],
        "category": spec.get("category", "standard"),
        "pretrained_loaded": pretrained_loaded,
    }


def load_uploaded_model(file_bytes: bytes, input_shape) -> Dict[str, Any]:
    """
    Loads a user-uploaded .pt/.pth file. Expects a full pickled nn.Module
    (torch.save(model, path)). Raises ValueError with a clear user-facing
    message if the file contains a bare state_dict or something else entirely.
    """
    buf = io.BytesIO(file_bytes)
    try:
        obj = torch.load(buf, map_location="cpu", weights_only=False)
    except Exception as e:
        raise ValueError(f"Could not load file as a PyTorch model: {e}")

    if isinstance(obj, nn.Module):
        obj.eval()
        return {
            "model": obj,
            "input_shape": tuple(input_shape),
            "label": "Uploaded model",
            "category": "custom",
            "pretrained_loaded": True,
        }

    if isinstance(obj, dict):
        raise ValueError(
            "This file looks like a state_dict (weights only), not a full model. "
            "QuantZero needs architecture + weights together — save with "
            "torch.save(model, 'file.pt') instead of torch.save(model.state_dict(), 'file.pt')."
        )

    raise ValueError(
        f"Unsupported file contents: expected torch.nn.Module, got {type(obj).__name__}."
    )
