"""Batch simulation of complete runs and dataset generation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .plant import Plant
from .scenario import Scenario, random_scenario

SPLIT_OFFSETS = {"train": 0, "val": 10_000, "test": 20_000, "sweep": 30_000}


def simulate(cfg: dict, scenario: Scenario, rng: np.random.Generator) -> pd.DataFrame:
    dt = 1.0 / cfg["sim"]["sample_rate_hz"]
    n = int(round(scenario.duration_s / dt))
    t = dt * np.arange(1, n + 1)
    pump, valve, area, xpos = scenario.commands(t)
    plant = Plant(cfg, rng)
    out = plant.step_chunk(pump, valve, area, xpos)
    df = pd.DataFrame(out)
    df.insert(0, "run_id", scenario.run_id)
    lk = scenario.leak
    df["leak_active"] = (area > 0).astype(int)
    df["leak_diameter_mm"] = lk.diameter_mm if lk else 0.0
    df["leak_position_m"] = lk.position_m if lk else np.nan
    df["leak_onset_s"] = lk.onset_s if lk else np.nan
    return df


def generate_split(cfg: dict, split: str, n_runs: int | None = None, seed: int | None = None,
                   **scenario_kwargs) -> pd.DataFrame:
    s = cfg["scenarios"]
    n_runs = n_runs if n_runs is not None else s[f"n_{split}"]
    seed = seed if seed is not None else s["seed"]
    frames = []
    for i in range(n_runs):
        rid = SPLIT_OFFSETS[split] + i
        sc, rng = random_scenario(cfg, rid, seed, **scenario_kwargs)
        frames.append(simulate(cfg, sc, rng))
    df = pd.concat(frames, ignore_index=True)
    df["split"] = split
    return df


def generate_sweep(cfg: dict) -> pd.DataFrame:
    """Fixed-size leaks on fresh seeds, for the smallest-detectable-leak study."""
    sw = cfg["detection"]["sensitivity_sweep"]
    frames = []
    rid = SPLIT_OFFSETS["sweep"]
    for d in sw["diameters_mm"]:
        for _ in range(sw["runs_per_size"]):
            sc, rng = random_scenario(cfg, rid, sw["seed"], force_leak_mm=d)
            frames.append(simulate(cfg, sc, rng))
            rid += 1
    df = pd.concat(frames, ignore_index=True)
    df["split"] = "sweep"
    return df
