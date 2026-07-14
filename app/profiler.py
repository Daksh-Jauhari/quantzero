"""
Model Profiler
==============
Walks an arbitrary PyTorch model via forward hooks on every Conv1d/2d/3d and
Linear layer, measuring per-layer FLOPs for one real forward pass and
recording the *execution order* those layers fire in.

That execution-ordered, FLOP-weighted layer list is the foundation for two
downstream pieces:
  - carbon.py turns total FLOPs into a Carbon Score.
  - compression.py turns the per-layer cumulative FLOP share into the
    NeuroQuant-derived precision policy (which layers get INT8 / BF16 / FP32).

This generalizes what the original NeuroQuant-GRC research repo did by hand
for ResNet-50 (hardcoded conv1/layer1-4/classifier groups) so it works on
any architecture a user uploads.
"""
from typing import Any, Dict, List

import torch
import torch.nn as nn

FLOPPABLE_TYPES = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _conv_flops(module: nn.Module, inp, out) -> int:
    batch = inp[0].shape[0]
    out_spatial = 1
    for d in out.shape[2:]:
        out_spatial *= d
    kernel_flops = 1
    for d in module.weight.shape[1:]:
        kernel_flops *= d
    # 2x for multiply-add
    return int(2 * batch * out.shape[1] * out_spatial * kernel_flops)


def _linear_flops(module: nn.Module, inp, out) -> int:
    x = inp[0]
    batch = x.shape[0] if x.dim() > 1 else 1
    return int(2 * batch * module.in_features * module.out_features)


def profile_model(model: nn.Module, example_input: torch.Tensor) -> Dict[str, Any]:
    """
    Runs one forward pass to measure real per-layer FLOPs and capture the
    order layers actually execute in. Returns:
      {
        "total_flops": int,
        "total_params": int,
        "layers": [
          {"name": str, "flops": int, "params": int,
           "flop_share": float, "cumulative_share": float},
          ...
        ]  # in execution order
      }
    """
    model.eval()
    name_lookup = {m: n for n, m in model.named_modules()}

    order: List[nn.Module] = []
    flops_map: Dict[int, int] = {}
    handles = []

    def make_hook(module: nn.Module):
        def hook(mod, inp, out):
            if not inp or not isinstance(inp[0], torch.Tensor):
                return
            if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                f = _conv_flops(mod, inp, out)
            elif isinstance(mod, nn.Linear):
                f = _linear_flops(mod, inp, out)
            else:
                return
            mid = id(mod)
            if mid not in flops_map:
                order.append(mod)
                flops_map[mid] = 0
            flops_map[mid] += f
        return hook

    for m in model.modules():
        if isinstance(m, FLOPPABLE_TYPES):
            handles.append(m.register_forward_hook(make_hook(m)))

    with torch.no_grad():
        model(example_input)

    for h in handles:
        h.remove()

    total_flops = sum(flops_map.values()) or 1
    total_params = count_params(model)

    layers = []
    cum = 0
    for mod in order:
        f = flops_map[id(mod)]
        cum += f
        layers.append({
            "name": name_lookup.get(mod, str(id(mod))),
            "flops": f,
            "params": count_params(mod),
            "flop_share": f / total_flops,
            "cumulative_share": cum / total_flops,
        })

    return {
        "total_flops": total_flops,
        "total_params": total_params,
        "layers": layers,
    }
