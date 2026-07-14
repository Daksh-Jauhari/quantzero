"""
NeuroQuant Optimisation Agent
=============================
An autonomous, goal-directed agent that drives the full QuantZero pipeline
end-to-end from a single model upload — no per-step human input.

It is a classic sense–plan–act–observe–adapt agent (not an LLM chatbot): it
perceives the model via the profiler, plans a search over the NeuroQuant
compression modes, acts by compressing, observes prediction consistency and
carbon, and *adapts* its next move from what it observed. It does NOT modify
the NeuroQuant cortical policy — it orchestrates the existing engine
(`compression.MODES`) and selects the best configuration for the goal below.

GOAL
----
    Maximise inference energy/carbon savings while keeping prediction
    consistency at or above a safety floor (default 99%).

This is a constrained-optimisation objective, not a claim of Pareto
optimality: the agent returns the highest-saving configuration that still
satisfies the consistency constraint, and backs off to the safest
configuration (flagging the model as compression-sensitive) when no
configuration clears the floor.

DECISION POLICY (adaptive)
--------------------------
    1. Profile the model and measure the FP32 baseline carbon.
    2. Try modes from most conservative to most aggressive
       (accuracy_preserving -> max_savings).
    3. After each mode, OBSERVE its prediction consistency:
         - if it clears the floor AND a more aggressive mode remains,
           ESCALATE (the extra savings are likely worth trying);
         - if it FAILS the floor, STOP escalating — a more aggressive mode
           can only lower consistency further.
    4. SELECT the feasible configuration with the highest energy savings.
       If none is feasible, select the most behaviourally faithful one and
       raise a compression-sensitivity warning.
    5. SWEEP the winning configuration across every hardware profile to find
       where deployment yields the greatest *absolute* carbon saving.
    6. CERTIFY the winner (EcoInfer PDF + compressed .pt).

Every decision is recorded in `reasoning_trace` so the run is fully auditable.
"""
import os
from typing import Any, Dict, List, Optional

import torch

from . import carbon, certificate, compression, profiler

AGENT_GOAL = (
    "Maximise inference energy/carbon savings while keeping prediction "
    "consistency at or above the safety floor."
)

# Conservative -> aggressive. The agent walks this order and stops escalating
# the moment a mode fails the consistency floor.
DEFAULT_MODE_LADDER: List[str] = ["accuracy_preserving", "max_savings"]

DEFAULT_CONSISTENCY_FLOOR = 99.0  # percent agreement with the FP32 baseline


class _Trace:
    """Ordered log of the agent's reasoning, one entry per decision point."""

    def __init__(self) -> None:
        self.steps: List[Dict[str, Any]] = []

    def add(self, phase: str, thought: str,
            observation: Optional[str] = None,
            decision: Optional[str] = None) -> None:
        self.steps.append({
            "step": len(self.steps) + 1,
            "phase": phase,          # plan | perceive | act | observe | adapt | decide | certify
            "thought": thought,
            "observation": observation,
            "decision": decision,
        })


def _carbon_at(total_flops: int, normalized_energy: float,
               country: str, hardware_key: str) -> Dict[str, Any]:
    return carbon.carbon_score(
        total_flops=total_flops,
        normalized_energy=normalized_energy,
        country=country,
        hardware_key=hardware_key,
    )


def run_optimisation_agent(
    model: torch.nn.Module,
    example_input: torch.Tensor,
    model_name: str,
    country: str,
    hardware_key: str,
    run_id: str,
    output_dir: str,
    consistency_floor: float = DEFAULT_CONSISTENCY_FLOOR,
    sweep_hardware: bool = True,
    mode_ladder: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Run the full autonomous optimisation and return a structured result
    including the winning configuration, a per-mode comparison, an optional
    hardware sweep, download paths, and the complete reasoning trace.
    """
    trace = _Trace()
    ladder = [m for m in (mode_ladder or DEFAULT_MODE_LADDER) if m in compression.MODES]
    if not ladder:
        raise ValueError("No valid compression modes to explore.")

    trace.add(
        "plan",
        f"Goal: {AGENT_GOAL} Consistency floor = {consistency_floor:.1f}%. "
        f"Candidate modes (conservative to aggressive): {ladder}.",
        decision="Start with the most conservative mode and escalate only while the floor holds.",
    )

    # ── PERCEIVE: profile + FP32 baseline ──────────────────────────────────
    profile = profiler.profile_model(model, example_input)
    total_flops = profile["total_flops"]
    size_before = compression.model_state_size_bytes(model)
    fp32_policy = {layer["name"]: "fp32" for layer in profile["layers"]}
    energy_before = carbon.energy_proxy(profile["layers"], fp32_policy, total_flops)
    carbon_before = _carbon_at(total_flops, energy_before["normalized_energy"], country, hardware_key)

    trace.add(
        "perceive",
        f"Profiled {model_name}: {profile['total_params']:,} params, "
        f"{total_flops:,} FLOPs across {len(profile['layers'])} quantizable layers.",
        observation=(
            f"FP32 baseline on {carbon_before['hardware_device']['name']} in {country}: "
            f"{carbon_before['carbon_g_per_1000_inferences']:.4f} g CO2 / 1000 inferences."
        ),
    )

    # ── ACT + OBSERVE + ADAPT: walk the mode ladder ────────────────────────
    candidates: List[Dict[str, Any]] = []
    for i, mode in enumerate(ladder):
        policy = compression.assign_precision_policy(profile["layers"], mode=mode)
        compressed = compression.apply_compression(model, profile["layers"], policy)
        energy_after = carbon.energy_proxy(profile["layers"], policy, total_flops)
        carbon_after = _carbon_at(total_flops, energy_after["normalized_energy"], country, hardware_key)
        size_after = compression.model_state_size_bytes(compressed)
        consistency = compression.prediction_consistency(model, compressed, example_input)
        cons_pct = consistency["prediction_consistency_pct"]
        feasible = cons_pct >= consistency_floor
        counts = _policy_counts(policy)

        candidates.append({
            "mode": mode,
            "policy": policy,
            "policy_summary": counts,
            "compressed_model": compressed,
            "energy_after": energy_after,
            "carbon_after": carbon_after,
            "size_after_bytes": size_after,
            "consistency": consistency,
            "consistency_pct": cons_pct,
            "energy_savings_pct": energy_after["energy_savings_pct"],
            "feasible": feasible,
        })

        trace.add(
            "act",
            f"Applied NeuroQuant '{mode}': "
            f"{counts['int8']} INT8 / {counts['bf16']} BF16 / {counts['fp32']} FP32 layers.",
            observation=(
                f"Energy saving {energy_after['energy_savings_pct']:.1f}%, "
                f"consistency {cons_pct:.1f}% (floor {consistency_floor:.1f}%), "
                f"carbon {carbon_after['carbon_g_per_1000_inferences']:.4f} g/1000."
            ),
        )

        # ADAPT: decide whether to keep escalating.
        if not feasible:
            trace.add(
                "adapt",
                f"'{mode}' fell below the consistency floor. A more aggressive mode "
                f"would push more layers to INT8 and can only reduce consistency further.",
                decision="Stop escalating; do not try more aggressive modes.",
            )
            break
        if i < len(ladder) - 1:
            trace.add(
                "adapt",
                f"'{mode}' cleared the floor with "
                f"{cons_pct - consistency_floor:.1f} pp of margin.",
                decision=f"Escalate to the next, more aggressive mode: '{ladder[i + 1]}'.",
            )

    # ── DECIDE: pick the winner ────────────────────────────────────────────
    feasibles = [c for c in candidates if c["feasible"]]
    warning: Optional[str] = None
    if feasibles:
        winner = max(feasibles, key=lambda c: c["energy_savings_pct"])
        selection_reason = (
            "Highest energy saving among configurations that met the consistency floor."
        )
    else:
        winner = max(candidates, key=lambda c: c["consistency_pct"])
        selection_reason = (
            "No configuration met the consistency floor; selected the most "
            "behaviourally faithful configuration."
        )
        warning = (
            f"Compression-sensitive model: even the most conservative mode stayed below "
            f"the {consistency_floor:.1f}% consistency floor. Deploy only after independent "
            f"accuracy validation on your own task data."
        )

    trace.add(
        "decide",
        f"Selected '{winner['mode']}'. {selection_reason}",
        observation=(
            f"{winner['energy_savings_pct']:.1f}% energy saved at "
            f"{winner['consistency_pct']:.1f}% consistency."
        ),
        decision=f"Certify configuration '{winner['mode']}'.",
    )

    # ── HARDWARE SWEEP: where does deployment save the most absolute carbon? ─
    hardware_sweep: List[Dict[str, Any]] = []
    best_hardware: Optional[Dict[str, Any]] = None
    if sweep_hardware:
        win_energy = winner["energy_after"]["normalized_energy"]
        for hw_key in carbon.HARDWARE_DEVICES:
            before_hw = _carbon_at(total_flops, energy_before["normalized_energy"], country, hw_key)
            after_hw = _carbon_at(total_flops, win_energy, country, hw_key)
            before_g = before_hw["carbon_g_per_1000_inferences"]
            after_g = after_hw["carbon_g_per_1000_inferences"]
            hardware_sweep.append({
                "hardware_key": hw_key,
                "hardware_name": carbon.HARDWARE_DEVICES[hw_key]["name"],
                "carbon_before_g": before_g,
                "carbon_after_g": after_g,
                "absolute_saving_g": before_g - after_g,
                "savings_pct": (1 - after_g / before_g) * 100 if before_g else 0.0,
            })
        best_hardware = max(hardware_sweep, key=lambda h: h["absolute_saving_g"])
        trace.add(
            "observe",
            "Swept the winning configuration across all hardware profiles.",
            observation=(
                f"Greatest absolute carbon saving on {best_hardware['hardware_name']}: "
                f"{best_hardware['absolute_saving_g']:.4f} g CO2 / 1000 inferences."
            ),
        )

    # ── CERTIFY: write compressed model + EcoInfer certificate ─────────────
    model_path = os.path.join(output_dir, f"{run_id}_compressed.pt")
    torch.save(winner["compressed_model"], model_path)
    cert_path = os.path.join(output_dir, f"{run_id}_certificate.pdf")
    certificate.generate_certificate(
        output_path=cert_path,
        model_name=model_name,
        profile=profile,
        energy=winner["energy_after"],
        carbon_before=carbon_before,
        carbon_after=winner["carbon_after"],
        size_before_bytes=size_before,
        size_after_bytes=winner["size_after_bytes"],
        consistency=winner["consistency"],
        country=country,
        compression_mode=winner["mode"],
        mode_description=compression.MODES[winner["mode"]]["description"],
    )
    trace.add(
        "certify",
        "Generated the EcoInfer Certificate and saved the compressed model.",
        decision="Pipeline complete — no human input was required after upload.",
    )

    return {
        "run_id": run_id,
        "agent_goal": AGENT_GOAL,
        "consistency_floor": consistency_floor,
        "model_name": model_name,
        "country": country,
        "hardware_key": hardware_key,
        "hardware_name": carbon_before["hardware_device"]["name"],
        "profile": {
            "total_params": profile["total_params"],
            "total_flops": total_flops,
            "num_layers": len(profile["layers"]),
        },
        "size_before_bytes": size_before,
        "carbon_before": carbon_before,
        "modes_explored": [_public_candidate(c) for c in candidates],
        "winner": _public_winner(winner),
        "hardware_sweep": hardware_sweep,
        "best_hardware": best_hardware,
        "warning": warning,
        "reasoning_trace": trace.steps,
        "download": {
            "model": f"/api/download/{run_id}/model",
            "certificate": f"/api/download/{run_id}/certificate",
        },
        # Kept for the endpoint to register the run for downloads; stripped
        # from the JSON response there.
        "_compressed_model": winner["compressed_model"],
        "_model_path": model_path,
        "_cert_path": cert_path,
    }


def _policy_counts(policy: Dict[str, str]) -> Dict[str, int]:
    counts = {"int8": 0, "bf16": 0, "fp32": 0}
    for prec in policy.values():
        counts[prec] += 1
    return counts


def _public_candidate(c: Dict[str, Any]) -> Dict[str, Any]:
    """Candidate summary without in-memory model objects."""
    return {
        "mode": c["mode"],
        "policy_summary": c["policy_summary"],
        "energy_savings_pct": c["energy_savings_pct"],
        "consistency_pct": c["consistency_pct"],
        "feasible": c["feasible"],
        "carbon_after_g": c["carbon_after"]["carbon_g_per_1000_inferences"],
        "size_after_bytes": c["size_after_bytes"],
    }


def _public_winner(c: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "mode": c["mode"],
        "policy_summary": c["policy_summary"],
        "energy_savings_pct": c["energy_savings_pct"],
        "consistency_pct": c["consistency_pct"],
        "carbon_after": c["carbon_after"],
        "size_after_bytes": c["size_after_bytes"],
        "paper_validation": {
            "validated_energy_savings_pct": compression.MODES[c["mode"]]["validated_energy_savings_pct"],
            "validated_accuracy_delta_pp": compression.MODES[c["mode"]]["validated_accuracy_delta_pp"],
            "validated_model": compression.MODES[c["mode"]]["validated_model"],
            "validated_dataset": compression.MODES[c["mode"]]["validated_dataset"],
            "note": (
                "Validated figures are from the NeuroQuant paper (Jauhari & Narenthiren, "
                "2024) for ResNet-50 on ImageNet-1K. For other architectures, energy "
                "savings are FLOPs-proxy estimates and the accuracy delta is unverified."
            ),
        },
    }
