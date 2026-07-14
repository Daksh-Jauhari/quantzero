"""
NeuroQuant Compression Engine
==============================
Implements the cortical mixed-precision policy from the NeuroQuant-GRC
research repo (github.com/Daksh-Jauhari/Neuro_Quant_GRC), generalised to
work on any uploaded model by using cumulative FLOP share as a depth proxy
instead of hard-coded ResNet-50 layer names.

Biological basis (Yamins & DiCarlo 2016, Barlow 1961):
  V1 / early conv  → high redundancy, low-level edges  → safe to quantize hard (INT8)
  V4 / mid conv    → spatial frequency, shape         → halved precision (BF16)
  IT / classifier  → semantic decisions               → full precision (FP32)

TWO COMPRESSION MODES
---------------------
accuracy_preserving (default)
    FLOP boundaries taken directly from the validated ResNet-50 policy:
      INT8 → cumulative FLOPs ≤ 15.22%  (conv1 + layer1 share in the paper)
      BF16 → cumulative FLOPs ≤ 36.35%  (+layer2 share)
      FP32 → remainder
    Validated result on NeuroQuant ResNet-50 benchmark:
      22% energy savings, 0.14 pp accuracy drop on 50k ImageNet-1K images.

max_savings
    Extends the INT8 and BF16 zones deeper into the network. More aggressive
    but still respects the cortical hierarchy — the final semantic layers
    (cumulative FLOPs > 75%) always stay at FP32.
      INT8 → cumulative FLOPs ≤ 30%
      BF16 → cumulative FLOPs ≤ 75%
      FP32 → remainder
    Expected result: ~50–60% energy savings; accuracy delta larger than
    accuracy_preserving mode — must be validated by the user on their task.

REAL vs FAKE quantization
-------------------------
Unlike the original research repo (which did round-then-cast-back fake
quantization purely to measure accuracy), this module does REAL quantization:
  INT8: per-output-channel symmetric quantization; weights stored as 1-byte
        int8 tensors + a float32 scale vector. Genuinely 4× smaller on disk.
  BF16: module parameters cast to bfloat16 (2× smaller on disk). Forward pass
        casts input to bf16, output back to fp32 so neighbors compose cleanly.
"""
import copy
from typing import Any, Dict, List, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Mode definitions
# ---------------------------------------------------------------------------

"""
Precision boundary derivation (ResNet-50 @ 224×224, 5,324 total MFLOPs):

  accuracy_preserving  ←  H3 NeuroQuant policy (paper Table 3)
    INT8  : conv1 + layer1      =   810 MFLOPs → cumulative 15.22%
    BF16  : layer2              = 1,125 MFLOPs → cumulative 36.35%
    FP32  : layer3–4, classifier         → remainder
    Validated result on ResNet-50 / 5,000-image ImageNet-1K (seed 42):
      21.98% energy savings, accuracy change −0.24 pp vs FP32 baseline
      (i.e. NeuroQuant scored 77.04% vs FP32 baseline 76.80% — Pareto-optimal)

  max_savings  ←  H3 "Aggressive Early INT8" ablation (paper Table 3)
    INT8  : conv1 + layer1 + layer2 = 1,935 MFLOPs → cumulative 36.35%
    BF16  : layer3                  = 2,255 MFLOPs → cumulative 78.70%
    FP32  : layer4, classifier               → remainder
    Validated result on ResNet-50 / 5,000-image ImageNet-1K (seed 42):
      48.44% energy savings, accuracy change −0.20 pp vs FP32 baseline
      (i.e. 77.00% vs 76.80% FP32 baseline — Pareto-optimal)

Both modes are Pareto-optimal on the accuracy–energy frontier reported in the
paper (Figure 2). Accuracy figures are for ResNet-50 specifically; for other
architectures the energy savings estimate remains valid (via the FLOPs proxy)
but the accuracy delta is unknown and must be validated on real data.
"""

MODES = {
    "accuracy_preserving": {
        "int8_boundary": 0.1522,   # conv1 + layer1 share: 810/5324 MFLOPs
        "bf16_boundary": 0.3635,   # + layer2 share: 1935/5324 MFLOPs
        "description": (
            "NeuroQuant cortical policy (H3, paper Table 3). "
            "Validated on ResNet-50 / ImageNet-1K: 21.98% energy savings, "
            "accuracy change −0.24 pp vs FP32 (77.04% vs 76.80% baseline). "
            "Pareto-optimal: highest accuracy of any tested configuration."
        ),
        "validated_energy_savings_pct": 21.98,
        "validated_accuracy_delta_pp": -0.24,   # negative = improvement
        "validated_model": "ResNet-50",
        "validated_dataset": "ImageNet-1K, 5,000-image subset, seed 42",
    },
    "max_savings": {
        "int8_boundary": 0.3635,   # conv1+layer1+layer2 share: 1935/5324 MFLOPs
        "bf16_boundary": 0.7870,   # + layer3 share: 4190/5324 MFLOPs
        "description": (
            "Aggressive Early INT8 ablation (H3, paper Table 3). "
            "Validated on ResNet-50 / ImageNet-1K: 48.44% energy savings, "
            "accuracy change −0.20 pp vs FP32 (77.00% vs 76.80% baseline). "
            "Pareto-optimal. Accuracy delta is larger for other architectures — "
            "validate on your task before deploying."
        ),
        "validated_energy_savings_pct": 48.44,
        "validated_accuracy_delta_pp": -0.20,   # negative = improvement
        "validated_model": "ResNet-50",
        "validated_dataset": "ImageNet-1K, 5,000-image subset, seed 42",
    },
}

_CONV_FUNCS = {"Conv1d": F.conv1d, "Conv2d": F.conv2d, "Conv3d": F.conv3d}


# ---------------------------------------------------------------------------
# Policy assignment
# ---------------------------------------------------------------------------

def assign_precision_policy(
    layers: List[Dict[str, Any]],
    mode: str = "accuracy_preserving",
) -> Dict[str, str]:
    """
    Maps each layer name to 'int8' | 'bf16' | 'fp32' using cumulative FLOP
    share as a depth proxy. Mode controls the boundary thresholds.
    """
    if mode not in MODES:
        raise ValueError(
            f"Unknown compression mode '{mode}'. Choose from: {list(MODES)}"
        )
    cfg = MODES[mode]
    int8_b = cfg["int8_boundary"]
    bf16_b = cfg["bf16_boundary"]

    policy = {}
    for layer in layers:
        cum = layer["cumulative_share"]
        if cum <= int8_b:
            policy[layer["name"]] = "int8"
        elif cum <= bf16_b:
            policy[layer["name"]] = "bf16"
        else:
            policy[layer["name"]] = "fp32"
    return policy


# ---------------------------------------------------------------------------
# Quantization wrappers
# ---------------------------------------------------------------------------

class QuantizedInt8Wrapper(nn.Module):
    """
    Real INT8 storage: per-output-channel symmetric quantization.
    Weight lives as int8 + float32 scale (4× smaller than fp32 on disk).
    Forward pass dequantizes on-the-fly — no fp32 copy is kept in memory.
    Supports Conv1d/2d/3d and Linear.
    """

    def __init__(self, module: nn.Module):
        super().__init__()
        self.kind = type(module).__name__
        self.bias = module.bias

        if self.kind in _CONV_FUNCS:
            self.stride = module.stride
            self.padding = module.padding
            self.dilation = module.dilation
            self.groups = module.groups
        elif self.kind != "Linear":
            raise ValueError(
                f"INT8 wrapping not supported for {self.kind}. "
                "Only Conv1d/2d/3d and Linear are supported."
            )

        with torch.no_grad():
            w = module.weight.data
            flat = w.reshape(w.size(0), -1)
            abs_max = flat.abs().max(dim=1).values.clamp(min=1e-8)
            scale = abs_max / 127.0
            shape = (-1,) + (1,) * (w.dim() - 1)
            q = torch.round(w / scale.view(*shape)).clamp(-128, 127).to(torch.int8)

        self.register_buffer("weight_int8", q)
        self.register_buffer("weight_scale", scale)

    def _dequant(self) -> torch.Tensor:
        shape = (-1,) + (1,) * (self.weight_int8.dim() - 1)
        return self.weight_int8.to(torch.float32) * self.weight_scale.view(*shape)

    def forward(self, x):
        w = self._dequant()
        if self.kind == "Linear":
            return F.linear(x, w, self.bias)
        return _CONV_FUNCS[self.kind](
            x, w, self.bias, self.stride, self.padding, self.dilation, self.groups
        )


class BF16Wrapper(nn.Module):
    """
    Real BF16 storage: module parameters are genuinely cast to bfloat16
    (2× smaller on disk). Input is cast to bf16 for the forward pass and
    output is cast back to fp32 so the layer composes cleanly with fp32
    neighbours.
    """

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module.to(torch.bfloat16)

    def forward(self, x):
        return self.module(x.to(torch.bfloat16)).to(torch.float32)


# ---------------------------------------------------------------------------
# Apply compression
# ---------------------------------------------------------------------------

def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    obj = root
    for p in parts[:-1]:
        obj = getattr(obj, p)
    setattr(obj, parts[-1], new_module)


def apply_compression(
    model: nn.Module,
    layers: List[Dict[str, Any]],
    policy: Dict[str, str],
) -> nn.Module:
    """
    Returns a NEW compressed model; the original `model` is left untouched.
    Only Conv*d and Linear layers are wrapped — BatchNorm, ReLU, etc. stay
    at fp32 as they contribute negligible FLOPs and wrapping them causes
    type-mismatch errors on some architectures.
    """
    compressed = copy.deepcopy(model)
    name_to_module = dict(compressed.named_modules())

    for layer in layers:
        name = layer["name"]
        prec = policy.get(name, "fp32")
        if prec == "fp32":
            continue
        target = name_to_module.get(name)
        if target is None:
            continue
        # Only wrap Conv*d and Linear — skip everything else silently.
        if not isinstance(target, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)):
            continue
        wrapped = QuantizedInt8Wrapper(target) if prec == "int8" else BF16Wrapper(target)
        _set_submodule(compressed, name, wrapped)

    return compressed


# ---------------------------------------------------------------------------
# Utility: on-disk size, prediction consistency
# ---------------------------------------------------------------------------

def model_state_size_bytes(model) -> int:
    """Real on-disk size proxy: sums actual byte sizes of every stored tensor."""
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size()
    for b in model.buffers():
        total += b.numel() * b.element_size()
    return total


@torch.no_grad()
def prediction_consistency(original, compressed, example_input, n_samples: int = 32):
    """
    Proxy for accuracy retention on an arbitrary model.
    Measures how often compressed output agrees with original output on random
    calibration inputs. Not a substitute for real validation-set benchmarking.
    """
    original.eval()
    compressed.eval()
    agree = 0
    abs_diff_sum = 0.0

    for _ in range(n_samples):
        x = torch.randn_like(example_input)
        out_orig = original(x)
        out_comp = compressed(x)

        if out_orig.dim() > 1 and out_orig.shape[-1] > 1:
            agree += int(
                torch.argmax(out_orig, dim=-1)
                .eq(torch.argmax(out_comp, dim=-1))
                .all()
                .item()
            )
        else:
            agree += int(torch.allclose(out_orig, out_comp, atol=1e-1))

        abs_diff_sum += (out_orig - out_comp).abs().mean().item()

    return {
        "prediction_consistency_pct": (agree / n_samples) * 100,
        "mean_abs_output_diff": abs_diff_sum / n_samples,
        "n_samples": n_samples,
        "note": (
            "Proxy metric: agreement with the uncompressed model's own outputs "
            "on random calibration inputs, not a measurement against real "
            "ground-truth labels."
        ),
    }
