"""Quasi-steady hydraulics of the rig.

Topology (horizontal, no elevation change):

    tank -> PUMP -> [PT1, FT] -- pipe segment 1 -- leak node (x) --
            pipe segment 2 -- [PT2] -> outlet valve -> tank (atmosphere)

Unknown: pump flow Q1. For a trial Q1:
    P1  = pump curve(Q1, speed)
    Px  = P1 - dp_friction(Q1, x)
    Ql  = Cd * A_leak * sqrt(2 Px / rho)        (leak to atmosphere)
    Q2  = Q1 - Ql
    P2  = Px - dp_friction(Q2, L - x)
    residual = P2 - dp_valve(Q2, opening)
The residual decreases monotonically in Q1, so bisection is robust. All
functions are vectorised over numpy arrays so one call can solve a whole
simulated run. Pressures are gauge, in Pa internally; flows in m^3/s.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PSI = 6894.757  # Pa per psi
LPM = 1.0 / 60000.0  # m^3/s per L/min


@dataclass
class HydraulicParams:
    rho: float
    mu: float
    length: float
    diameter: float
    roughness: float
    pump_shutoff: float  # Pa at full speed, zero flow
    pump_b: float  # Pa / (m^3/s)^2
    valve_kv_max: float  # m^3/s / sqrt(Pa)
    valve_rangeability: float
    leak_cd: float

    @property
    def area(self) -> float:
        return np.pi * self.diameter**2 / 4.0

    @classmethod
    def from_config(cls, cfg: dict) -> "HydraulicParams":
        p = cfg["pump"]
        shutoff = p["shutoff_pressure_psi"] * PSI
        rated_q = p["rated_flow_lpm"] * LPM
        rated_p = p["rated_pressure_psi"] * PSI
        b = (shutoff - rated_p) / rated_q**2
        kv = cfg["valve"]["kv_max_lpm_per_sqrt_psi"] * LPM / np.sqrt(PSI)
        return cls(
            rho=cfg["fluid"]["density_kg_m3"],
            mu=cfg["fluid"]["viscosity_pa_s"],
            length=cfg["pipe"]["length_m"],
            diameter=cfg["pipe"]["inner_diameter_m"],
            roughness=cfg["pipe"]["roughness_m"],
            pump_shutoff=shutoff,
            pump_b=b,
            valve_kv_max=kv,
            valve_rangeability=cfg["valve"]["rangeability"],
            leak_cd=cfg["leak"]["discharge_coefficient"],
        )


def friction_factor(re, rel_rough):
    """Darcy friction factor: laminar 64/Re, Swamee-Jain turbulent, linear blend 2000-4000."""
    re = np.maximum(np.asarray(re, dtype=float), 1e-9)
    lam = 64.0 / re
    turb = 0.25 / np.log10(rel_rough / 3.7 + 5.74 / re**0.9) ** 2
    w = np.clip((re - 2000.0) / 2000.0, 0.0, 1.0)
    return (1.0 - w) * lam + w * turb


def pipe_dp(q, length, hp: HydraulicParams):
    """Signed Darcy-Weisbach friction loss (Pa) for flow q (m^3/s) over `length` metres."""
    q = np.asarray(q, dtype=float)
    v = q / hp.area
    re = hp.rho * np.abs(v) * hp.diameter / hp.mu
    f = friction_factor(re, hp.roughness / hp.diameter)
    return f * (length / hp.diameter) * hp.rho * v * np.abs(v) / 2.0


def valve_kv(opening, hp: HydraulicParams):
    """Equal-percentage characteristic, tapered linearly to zero below 2% open."""
    o = np.clip(np.asarray(opening, dtype=float), 0.0, 1.0)
    kv = hp.valve_kv_max * hp.valve_rangeability ** (o - 1.0)
    return kv * np.minimum(1.0, o / 0.02)


def leak_coefficient(area_m2, hp: HydraulicParams):
    """Ql = C * sqrt(Px) with C = Cd * A * sqrt(2/rho)."""
    return hp.leak_cd * np.asarray(area_m2, dtype=float) * np.sqrt(2.0 / hp.rho)


def solve_steady(speed, opening, leak_area, leak_x, hp: HydraulicParams, iters: int = 60):
    """Vectorised steady-state solve. Inputs broadcast to a common shape.

    speed: pump speed fraction 0..1, opening: valve fraction 0..1,
    leak_area: m^2, leak_x: leak distance from pump (m).
    Returns dict of arrays (SI units).
    """
    speed, opening, leak_area, leak_x = np.broadcast_arrays(
        np.asarray(speed, float), np.asarray(opening, float),
        np.asarray(leak_area, float), np.asarray(leak_x, float))
    shut = hp.pump_shutoff * speed**2
    kv = np.maximum(valve_kv(opening, hp), 1e-15)
    cl = leak_coefficient(leak_area, hp)
    x = np.clip(leak_x, 0.0, hp.length)

    def evaluate(q1):
        p1 = shut - hp.pump_b * q1 * np.abs(q1)
        px = p1 - pipe_dp(q1, x, hp)
        ql = cl * np.sqrt(np.maximum(px, 0.0))
        q2 = q1 - ql
        p2 = px - pipe_dp(q2, hp.length - x, hp)
        resid = p2 - np.sign(q2) * (q2 / kv) ** 2
        return resid, p1, px, ql, q2, p2

    lo = np.zeros_like(speed)
    hi = np.sqrt(np.maximum(shut, 0.0) / hp.pump_b)  # pump run-out (P1 = 0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        r = evaluate(mid)[0]
        pos = r > 0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    q1 = 0.5 * (lo + hi)
    _, p1, px, ql, q2, p2 = evaluate(q1)
    off = shut <= 0
    zero = lambda a: np.where(off, 0.0, a)  # noqa: E731
    return {
        "q_in": zero(q1), "q_leak": zero(ql), "q_out": zero(q2),
        "p1": zero(p1), "p2": zero(p2), "px": zero(px),
    }
