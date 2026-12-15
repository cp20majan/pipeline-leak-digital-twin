"""Causal feature extraction from *measured* tags only.

Inputs per sample: pump_cmd, pump_running, valve_cmd_pct, PT1_psi, PT2_psi,
FT_lpm. No ground-truth column is used. Every feature at sample i depends
only on samples <= i, so the same logic runs in a streaming setting (the
dashboard re-implements it in JavaScript; tests check parity).

Definitions (n = samples since the last operating change, where a change
is any change of pump_cmd, pump_running or valve_cmd, and the first sample):
  ready      : pump_running and n >= settle_n
  reference  : mean of raw PT1/PT2/FT over settle_n <= n < settle_n + ref_n
  ref_valid  : n >= settle_n + ref_n
  smoothed   : trailing mean over smooth_n samples

Commissioning calibration: the FIRST valid reference of a run is assumed to
be leak-free (the rig is commissioned without a leak; in the simulated
scenarios leaks start >= 60 s after power-up). Two per-run correction
factors are taken from it and held for the rest of the run:
  k_fric  = measured (PT1-PT2) / nominal pipe friction drop at measured flow
  k_valve = measured PT2       / nominal valve drop at measured flow
Calibrated residuals then compare the live measurements with the corrected
model. With only an inlet flowmeter, a leak makes the outlet flow smaller
than the measured inflow, so PT2 falls below k_valve * (Q/Kv)^2 and the
pipe drop falls below k_fric * dp(Q). Unlike the reference deviation, these
residuals survive later valve moves and pump restarts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .hydraulics import PSI, HydraulicParams, pipe_dp, solve_steady, valve_kv

FEATURES = [
    "dQ_rel", "dP1", "dP2", "ref_valid",
    "rP1", "rP2", "rQ_rel",
    "fric_resid", "valve_resid", "d_fric_resid", "d_valve_resid",
    "cal_fric", "cal_valve", "cal_valid",
    "valve_cmd_pct", "t_since_change",
]


def detection_params(cfg: dict) -> dict:
    fs = cfg["sim"]["sample_rate_hz"]
    d = cfg["detection"]
    return {
        "smooth_n": int(round(d["smoothing_s"] * fs)),
        "settle_n": int(round(d["settle_s"] * fs)),
        "ref_n": int(round(d["reference_window_s"] * fs)),
        "persist_n": int(round(d["persistence_s"] * fs)),
        "dt": 1.0 / fs,
    }


def nominal_prediction(valve_pct: np.ndarray, hp: HydraulicParams):
    """Nominal-model (no leak, full speed) P1, P2 [psi] and Q [L/min] for valve commands."""
    u, inv = np.unique(np.round(np.asarray(valve_pct, float), 6), return_inverse=True)
    sol = solve_steady(1.0, u / 100.0, 0.0, 0.0, hp)
    return (sol["p1"][inv] / PSI, sol["p2"][inv] / PSI, sol["q_in"][inv] * 60000.0)


def _trailing_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Trailing mean over up to n samples. Summed oldest-to-newest with plain
    float adds (not cumsum) so the browser port can reproduce it bit-for-bit;
    measured values are quantised and often sit exactly on tree split points."""
    m = len(x)
    pad = np.concatenate([np.zeros(n - 1), x])
    acc = np.zeros(m)
    for j in range(n):
        acc = acc + pad[j:j + m]
    cnt = np.minimum(np.arange(1, m + 1), n)
    return acc / cnt


def run_features(run: pd.DataFrame, cfg: dict, hp: HydraulicParams | None = None) -> pd.DataFrame:
    """Features for one run (rows in time order)."""
    hp = hp or HydraulicParams.from_config(cfg)
    dp = detection_params(cfg)
    pc = run["pump_cmd"].to_numpy()
    pr = run["pump_running"].to_numpy()
    vc = run["valve_cmd_pct"].to_numpy(float)
    p1 = run["PT1_psi"].to_numpy(float)
    p2 = run["PT2_psi"].to_numpy(float)
    q = run["FT_lpm"].to_numpy(float)
    n = len(run)

    change = np.ones(n, bool)
    change[1:] = (pc[1:] != pc[:-1]) | (pr[1:] != pr[:-1]) | (vc[1:] != vc[:-1])
    seg = np.cumsum(change) - 1
    seg_start = np.flatnonzero(change)
    k = np.arange(n) - seg_start[seg]

    s1, s2, sq = (_trailing_mean(a, dp["smooth_n"]) for a in (p1, p2, q))

    win = (k >= dp["settle_n"]) & (k < dp["settle_n"] + dp["ref_n"])
    nseg = seg[-1] + 1
    cnt = np.bincount(seg[win], minlength=nseg)
    safe = np.maximum(cnt, 1)
    r1 = (np.bincount(seg[win], p1[win], nseg) / safe)[seg]
    r2 = (np.bincount(seg[win], p2[win], nseg) / safe)[seg]
    rq = (np.bincount(seg[win], q[win], nseg) / safe)[seg]
    ref_valid = (k >= dp["settle_n"] + dp["ref_n"]) & (pr == 1)
    ready = (k >= dp["settle_n"]) & (pr == 1)

    n1, n2, nq = nominal_prediction(vc, hp)
    q_m3s = sq / 60000.0
    fric = (s1 - s2) - pipe_dp(q_m3s, hp.length, hp) / PSI
    kv = np.maximum(valve_kv(vc / 100.0, hp), 1e-15)
    vres = s2 - (q_m3s / kv) ** 2 / PSI
    ref_q_m3s = rq / 60000.0
    ref_fric = (r1 - r2) - pipe_dp(ref_q_m3s, hp.length, hp) / PSI
    ref_vres = r2 - (ref_q_m3s / kv) ** 2 / PSI

    # commissioning calibration from the first valid reference of the run
    cal_valid = np.zeros(n)
    k_fric = k_valve = 1.0
    if ref_valid.any():
        i0 = int(np.argmax(ref_valid))
        dp_nom = pipe_dp(ref_q_m3s[i0], hp.length, hp) / PSI
        vd_nom = (ref_q_m3s[i0] / kv[i0]) ** 2 / PSI
        if dp_nom > 0.05 and vd_nom > 0.5:
            k_fric = (r1[i0] - r2[i0]) / dp_nom
            k_valve = r2[i0] / vd_nom
            cal_valid[i0:] = 1.0
    cal_valid *= ready
    cal_fric = cal_valid * ((s1 - s2) - k_fric * pipe_dp(q_m3s, hp.length, hp) / PSI)
    cal_valve = cal_valid * (s2 - k_valve * (q_m3s / kv) ** 2 / PSI)

    rv = ref_valid.astype(float)
    out = pd.DataFrame({
        "dQ_rel": rv * (sq - rq) / np.maximum(rq, 1.0),
        "dP1": rv * (s1 - r1),
        "dP2": rv * (s2 - r2),
        "ref_valid": rv,
        "rP1": s1 - n1,
        "rP2": s2 - n2,
        "rQ_rel": (sq - nq) / np.maximum(nq, 1.0),
        "fric_resid": fric,
        "valve_resid": vres,
        "d_fric_resid": rv * (fric - ref_fric),
        "d_valve_resid": rv * (vres - ref_vres),
        "cal_fric": cal_fric,
        "cal_valve": cal_valve,
        "cal_valid": cal_valid,
        "t_since_change": np.minimum(k * dp["dt"], 60.0),
    }, index=run.index)
    out["ready"] = ready.astype(int)
    return out


def add_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    hp = HydraulicParams.from_config(cfg)
    parts = [run_features(g, cfg, hp) for _, g in df.groupby("run_id", sort=False)]
    return df.join(pd.concat(parts))
