"""
Carbon Scoring Pipeline
=======================
Translates a model's FLOPs into a hardware-calibrated, range-bounded carbon
footprint figure tied to the real grid intensity of the deployment country.

Full data chain (every step is an explicit function below):

    FLOPs (from profiler.py)
      → normalized energy fraction E        [FLOPs-weighted precision proxy]
      → joules per inference                 [E × hardware energy/inference]
      → kWh                                  [joules / 3,600,000]
      → grams CO2                            [kWh × grid intensity gCO2/kWh]
      → confidence range                     [optimistic↔pessimistic hardware bounds]

Grid data: attempts a live EMBER API call first; falls back to the static
table below if the key is missing or the call fails.
"""
import os
from typing import Any, Dict, List, Optional, Tuple

import httpx

BITS = {"fp32": 32, "bf16": 16, "int8": 8}

# ---------------------------------------------------------------------------
# Hardware device catalogue
# ---------------------------------------------------------------------------
# Each device specifies:
#   peak_gflops                — published peak FP32 throughput (GFLOPS)
#   typical_inference_power_w  — typical system draw during inference (watts)
#   efficiency_uncertainty_pct — ±fraction for confidence interval, reflecting
#                                thermal throttling, batch-size variation, etc.
#
# Sources: manufacturer datasheets, Anandtech/Tom's Hardware benchmarks,
# MLPerf inference results, AWS/Azure instance spec pages.
# ---------------------------------------------------------------------------
HARDWARE_DEVICES: Dict[str, Dict[str, Any]] = {
    "raspberry_pi_4": {
        "name": "Raspberry Pi 4 Model B (ARM Cortex-A72, 4-core)",
        "peak_gflops": 13.5,
        "typical_inference_power_w": 6.0,
        "efficiency_uncertainty_pct": 0.40,
        "category": "edge_iot",
        "description": "Schools, NGOs, wildlife cameras, clinic IoT",
        "source": "RPi Foundation; NEON SIMD ~13.5 GFLOPS @ ~6 W system draw",
    },
    "jetson_nano": {
        "name": "NVIDIA Jetson Nano (128-core Maxwell, 5 W mode)",
        "peak_gflops": 128.0,
        "typical_inference_power_w": 5.0,
        "efficiency_uncertainty_pct": 0.35,
        "category": "edge_gpu",
        "description": "NVIDIA edge AI module — robotics, smart cameras",
        "source": "NVIDIA Jetson Nano datasheet; 128-core Maxwell GPU @ 5 W system TDP",
    },
    "laptop_cpu": {
        "name": "Laptop CPU (Intel Core i5/i7 12th-gen, typical)",
        "peak_gflops": 200.0,
        "typical_inference_power_w": 25.0,
        "efficiency_uncertainty_pct": 0.30,
        "category": "laptop",
        "description": "NGO staff workstation, student laptop",
        "source": "Intel ARK; ~200 GFLOPS AVX2 FP32 @ ~25 W inference TDP",
    },
    "desktop_cpu": {
        "name": "Desktop CPU (Intel Core i7/i9 or AMD Ryzen, typical)",
        "peak_gflops": 500.0,
        "typical_inference_power_w": 65.0,
        "efficiency_uncertainty_pct": 0.25,
        "category": "desktop",
        "description": "School computer lab, clinic server workstation",
        "source": "Intel/AMD ARK; ~500 GFLOPS AVX-512 FP32 @ ~65 W TDP",
    },
    "cloud_cpu": {
        "name": "Cloud CPU instance (AWS c5.xlarge / 4 vCPU equivalent)",
        "peak_gflops": 600.0,
        "typical_inference_power_w": 85.0,
        "efficiency_uncertainty_pct": 0.20,
        "category": "cloud",
        "description": "Hosted inference endpoint (cloud API deployment)",
        "source": "AWS/Azure instance benchmarks; ~600 GFLOPS per 4-vCPU Xeon @ ~85 W",
    },
}

DEFAULT_HARDWARE = "raspberry_pi_4"


def get_hardware_device(hardware_key: str) -> Dict[str, Any]:
    """Return device spec dict, falling back to RPi 4 for unknown keys."""
    dev = HARDWARE_DEVICES.get(hardware_key, HARDWARE_DEVICES[DEFAULT_HARDWARE])
    return {
        **dev,
        # Derived: FLOPs per joule at this device's published efficiency point
        "flops_per_joule": dev["peak_gflops"] * 1e9 / dev["typical_inference_power_w"],
    }


# ---------------------------------------------------------------------------
# Grid intensity table (gCO2/kWh) — IEA / EMBER 2023-24 annual averages.
# ---------------------------------------------------------------------------
GRID_INTENSITY: Dict[str, float] = {
    # ── Middle East ──────────────────────────────────────────────
    "qatar":                  493.0,
    "saudi arabia":           651.0,
    "united arab emirates":   470.0,
    "kuwait":                 620.0,
    "bahrain":                680.0,
    "iraq":                   580.0,
    "iran":                   540.0,
    # ── Asia-Pacific ─────────────────────────────────────────────
    "china":                  581.0,
    "india":                  713.0,
    "japan":                  450.0,
    "south korea":            415.0,
    "indonesia":              714.0,
    "malaysia":               680.0,
    "thailand":               499.0,
    "vietnam":                472.0,
    "philippines":            630.0,
    "pakistan":               380.0,
    "bangladesh":             590.0,
    "sri lanka":              410.0,
    "myanmar":                430.0,
    "australia":              520.0,
    "new zealand":             80.0,
    "singapore":              415.0,
    "taiwan":                 560.0,
    # ── Europe ───────────────────────────────────────────────────
    "norway":                  28.0,
    "sweden":                  15.0,
    "finland":                 85.0,
    "denmark":                155.0,
    "austria":                135.0,
    "switzerland":             25.0,
    "france":                  56.0,
    "spain":                  175.0,
    "portugal":               170.0,
    "italy":                  233.0,
    "germany":                386.0,
    "netherlands":            289.0,
    "belgium":                150.0,
    "united kingdom":         233.0,
    "ireland":                295.0,
    "poland":                 750.0,
    "czech republic":         480.0,
    "hungary":                230.0,
    "romania":                270.0,
    "greece":                 480.0,
    "turkey":                 480.0,
    "ukraine":                268.0,
    "russia":                 332.0,
    # ── Americas ─────────────────────────────────────────────────
    "united states":          379.0,
    "canada":                 150.0,
    "mexico":                 432.0,
    "brazil":                  96.0,
    "argentina":              316.0,
    "chile":                  280.0,
    "colombia":               180.0,
    "peru":                   205.0,
    "venezuela":              230.0,
    # ── Africa ───────────────────────────────────────────────────
    "south africa":           900.0,
    "nigeria":                380.0,
    "egypt":                  470.0,
    "ethiopia":                20.0,
    "kenya":                   50.0,
    "ghana":                  280.0,
    "morocco":                580.0,
    "tanzania":               280.0,
    "uganda":                  60.0,
    "zimbabwe":               540.0,
    # ── Global fallback ──────────────────────────────────────────
    "global average":         480.0,
}

_ALIASES: Dict[str, str] = {
    "uae": "united arab emirates",
    "uk": "united kingdom",
    "usa": "united states",
    "us": "united states",
    "korea": "south korea",
    "czechia": "czech republic",
}

EMBER_API_KEY = os.getenv("EMBER_API_KEY", "")


def _normalise_country(country: str) -> str:
    s = (country or "").strip().lower()
    return _ALIASES.get(s, s)


def get_grid_intensity(country: str) -> float:
    """gCO2/kWh — tries live EMBER API, falls back to static table."""
    key = _normalise_country(country)
    if EMBER_API_KEY:
        try:
            live = _ember_live_intensity(key)
            if live is not None:
                return live
        except Exception:
            pass
    return GRID_INTENSITY.get(key, GRID_INTENSITY["global average"])


def _ember_live_intensity(country_lower: str) -> Optional[float]:
    ISO2 = {
        "qatar": "QA", "saudi arabia": "SA", "united arab emirates": "AE",
        "china": "CN", "india": "IN", "japan": "JP", "south korea": "KR",
        "indonesia": "ID", "australia": "AU", "singapore": "SG",
        "norway": "NO", "sweden": "SE", "france": "FR", "germany": "DE",
        "united kingdom": "GB", "poland": "PL", "turkey": "TR",
        "united states": "US", "canada": "CA", "brazil": "BR",
        "south africa": "ZA", "egypt": "EG", "nigeria": "NG",
        "kenya": "KE", "ethiopia": "ET",
    }
    iso = ISO2.get(country_lower)
    if not iso:
        return None
    url = (
        f"https://api.ember-climate.org/v1/electricity-generation/yearly"
        f"?entity_code={iso}&series=Carbon+Intensity+of+Electricity"
        f"&api_key={EMBER_API_KEY}&limit=1&sort=-year"
    )
    resp = httpx.get(url, timeout=4.0)
    if resp.status_code != 200:
        return None
    data = resp.json().get("data", [])
    if not data:
        return None
    return float(data[0].get("value", 0)) or None


# ---------------------------------------------------------------------------
# Energy proxy
# ---------------------------------------------------------------------------

def energy_proxy(
    layers: List[Dict[str, Any]],
    precision_map: Dict[str, str],
    total_flops: int,
) -> Dict[str, float]:
    """
    FLOPs-weighted normalized energy proxy (NeuroQuant METHODS.md):
        E = Σ(FLOPs_i × bits_i/32) / Σ(FLOPs_i)
    """
    weighted = 0.0
    for layer in layers:
        prec = precision_map.get(layer["name"], "fp32")
        weighted += layer["flops"] * (BITS[prec] / 32)
    normalized_energy = weighted / total_flops if total_flops else 1.0
    return {
        "normalized_energy": normalized_energy,
        "energy_savings_pct": (1 - normalized_energy) * 100,
    }


# ---------------------------------------------------------------------------
# Real-world equivalents
# ---------------------------------------------------------------------------

def real_world_equivalents(carbon_g_per_1000_inferences: float) -> Dict[str, float]:
    """
    Human-legible comparisons. Reference factors (approximate):
      192 gCO2/km  — average petrol passenger car (EEA / IEA)
      21 kg CO2/yr — one mature tree absorbs (US Forest Service midpoint)
      10.5 kWh/day — average household electricity (IEA 2023) × global avg intensity
    """
    km_driven = carbon_g_per_1000_inferences / 192.0
    tree_years = carbon_g_per_1000_inferences / 21_000.0
    household_days = (
        carbon_g_per_1000_inferences / GRID_INTENSITY["global average"]
    ) / 10.5
    return {
        "km_driven_petrol_car": km_driven,
        "tree_years_to_offset": tree_years,
        "household_electricity_days": household_days,
    }


# ---------------------------------------------------------------------------
# Carbon score — single point estimate + confidence range
# ---------------------------------------------------------------------------

def _compute_carbon_g(
    total_flops: int,
    normalized_energy: float,
    grid_intensity: float,
    flops_per_joule: float,
) -> float:
    """Core calculation: FLOPs -> jouules -> kWh -> gCO2 per 1000 inferences."""
    energy_joules = (total_flops / flops_per_joule) * normalized_energy
    kwh_per_inference = energy_joules / 3_600_000
    return kwh_per_inference * grid_intensity * 1000


def carbon_score(
    total_flops: int,
    normalized_energy: float,
    country: str,
    hardware_key: str = DEFAULT_HARDWARE,
    live_grid_intensity: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Hardware-calibrated carbon score with confidence interval.

    Returns midpoint estimate plus [min, max] range derived from the device's
    published efficiency uncertainty — reflecting real-world variation due to
    thermal throttling, batch size, OS scheduling, etc.

    Confidence interpretation:
      carbon_g_min  — optimistic bound (device running at peak efficiency)
      carbon_g_max  — pessimistic bound (device running at reduced efficiency)
      carbon_g_per_1000_inferences — midpoint (published spec efficiency)
    """
    grid_intensity = (
        live_grid_intensity
        if live_grid_intensity is not None
        else get_grid_intensity(country)
    )
    device = get_hardware_device(hardware_key)
    u = device["efficiency_uncertainty_pct"]
    flops_per_joule_mid = device["flops_per_joule"]
    flops_per_joule_opt = flops_per_joule_mid * (1 + u)   # faster -> less energy
    flops_per_joule_pes = flops_per_joule_mid * (1 - u)   # slower -> more energy

    carbon_mid = _compute_carbon_g(total_flops, normalized_energy, grid_intensity, flops_per_joule_mid)
    carbon_min = _compute_carbon_g(total_flops, normalized_energy, grid_intensity, flops_per_joule_opt)
    carbon_max = _compute_carbon_g(total_flops, normalized_energy, grid_intensity, flops_per_joule_pes)

    energy_joules = (total_flops / flops_per_joule_mid) * normalized_energy

    return {
        "country": country,
        "grid_intensity_gco2_per_kwh": grid_intensity,
        "hardware_device": device,
        "energy_joules_per_inference": energy_joules,
        "kwh_per_inference": energy_joules / 3_600_000,
        # Point estimate
        "carbon_g_per_1000_inferences": carbon_mid,
        # Confidence interval
        "carbon_g_min": carbon_min,
        "carbon_g_max": carbon_max,
        "confidence_note": (
            f"Range reflects ±{int(u*100)}% hardware efficiency uncertainty "
            f"for {device['name']} under real-world inference conditions."
        ),
        "equivalents": real_world_equivalents(carbon_mid),
        "equivalents_range": {
            "min": real_world_equivalents(carbon_min),
            "max": real_world_equivalents(carbon_max),
        },
    }


SUPPORTED_COUNTRIES = sorted(GRID_INTENSITY.keys())
SUPPORTED_HARDWARE = list(HARDWARE_DEVICES.keys())
