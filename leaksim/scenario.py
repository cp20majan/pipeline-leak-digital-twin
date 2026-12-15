"""Random but reproducible operating scenarios for simulated runs."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class Leak:
    onset_s: float
    diameter_mm: float
    position_m: float
    ramp_s: float

    @property
    def area_m2(self) -> float:
        return np.pi * (self.diameter_mm / 1000.0) ** 2 / 4.0


@dataclass
class Scenario:
    run_id: int
    duration_s: float
    pump_events: list = field(default_factory=list)   # [(t, 0/1)]
    valve_events: list = field(default_factory=list)  # [(t, pct)], first at t=0
    leak: Leak | None = None

    def commands(self, t: np.ndarray):
        """Per-sample commands for time vector t (s)."""
        pump = np.zeros_like(t)
        for te, state in sorted(self.pump_events):
            pump[t >= te] = state
        valve = np.full_like(t, self.valve_events[0][1])
        for te, pct in sorted(self.valve_events):
            valve[t >= te] = pct
        area = np.zeros_like(t)
        xpos = 0.0
        if self.leak is not None:
            lk = self.leak
            frac = np.clip((t - lk.onset_s) / max(lk.ramp_s, 1e-9), 0.0, 1.0)
            frac[t < lk.onset_s] = 0.0
            area = lk.area_m2 * frac
            xpos = lk.position_m
        return pump, valve, area, xpos

    def to_dict(self):
        d = asdict(self)
        return d


def _rng_for(seed: int, run_id: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, run_id]))


def random_scenario(cfg: dict, run_id: int, seed: int,
                    force_leak_mm: float | None = None,
                    force_no_leak: bool = False) -> tuple[Scenario, np.random.Generator]:
    """Draw a scenario. Returns the scenario and the RNG to use for the plant
    (so plant noise is reproducible per run as well)."""
    s = cfg["scenarios"]
    rng = _rng_for(seed, run_id)
    dur = cfg["sim"]["run_duration_s"]
    t_start = rng.uniform(*s["pump_start_s"])
    pump = [(0.0, 0), (t_start, 1)]
    if rng.random() < s["pump_cycle_probability"]:
        lo, hi = (120.0, dur - 120.0) if dur >= 300 else (0.3 * dur, 0.6 * dur)
        t_stop = rng.uniform(lo, hi)
        pump += [(t_stop, 0), (t_stop + rng.uniform(*s["pump_off_duration_s"]), 1)]
    valve = [(0.0, float(rng.uniform(*s["valve_initial_pct"])))]
    for _ in range(rng.poisson(s["valve_changes_mean"])):
        lo, hi = (30.0, dur - 30.0) if dur >= 120 else (0.25 * dur, 0.75 * dur)
        valve.append((float(rng.uniform(lo, hi)), float(rng.uniform(*s["valve_range_pct"]))))
    leak = None
    has_leak = (force_leak_mm is not None) or (not force_no_leak and rng.random() < s["leak_probability"])
    # always consume the same random numbers so non-leak fields don't depend on the leak draw
    lo, hi = np.log(s["leak_diameter_mm"][0]), np.log(s["leak_diameter_mm"][1])
    d = float(np.exp(rng.uniform(lo, hi)))
    pos = float(rng.uniform(*s["leak_position_frac"])) * cfg["pipe"]["length_m"]
    onset = float(rng.uniform(*s["leak_onset_s"]))
    ramp = float(rng.uniform(*s["leak_ramp_s"]))
    if has_leak:
        leak = Leak(onset, force_leak_mm if force_leak_mm is not None else d, pos, ramp)
    return Scenario(run_id, dur, pump, sorted(valve), leak), rng
