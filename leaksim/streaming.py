"""Real-time (sample-by-sample) runtime: plant + streaming features + detectors.

`StreamingFeatures` is the sample-at-a-time equivalent of
`features.run_features` (and of docs/js/detect.js). tests/test_streaming.py
checks it reproduces the batch features. Used by the Modbus server.
ALL DATA IS SIMULATED.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .config import REPO_ROOT
from .features import FEATURES, detection_params
from .hydraulics import PSI, HydraulicParams, pipe_dp, solve_steady, valve_kv
from .plant import Plant


class StreamingFeatures:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.hp = HydraulicParams.from_config(cfg)
        self.dp = detection_params(cfg)
        self._nom = {}
        self.reset()

    def reset(self):
        self.prev = None
        self.k = 0
        self.buf = {"p1": [], "p2": [], "q": []}
        self.acc = None
        self.ref = None
        self.cal_tried = False
        self.cal = None

    def _nominal(self, valve_pct: float):
        key = round(float(valve_pct), 6)
        if key not in self._nom:
            s = solve_steady(1.0, key / 100.0, 0.0, 0.0, self.hp)
            self._nom[key] = (float(s["p1"]) / PSI, float(s["p2"]) / PSI, float(s["q_in"]) * 60000.0)
        return self._nom[key]

    def _smooth(self, name: str, x: float) -> float:
        b = self.buf[name]
        b.append(x)
        if len(b) > self.dp["smooth_n"]:
            b.pop(0)
        acc = 0.0
        for v in b:  # oldest-to-newest, matching the batch implementation
            acc += v
        return acc / len(b)

    def update(self, s: dict) -> dict:
        dp, hp = self.dp, self.hp
        key = (s["pump_cmd"], s["pump_running"], s["valve_cmd_pct"])
        change = self.prev is None or key != self.prev
        self.prev = key
        if change:
            self.k = 0
            self.acc = [0.0, 0.0, 0.0, 0]
            self.ref = None
        else:
            self.k += 1
        k = self.k
        s1 = self._smooth("p1", s["PT1_psi"])
        s2 = self._smooth("p2", s["PT2_psi"])
        sq = self._smooth("q", s["FT_lpm"])
        if dp["settle_n"] <= k < dp["settle_n"] + dp["ref_n"]:
            self.acc[0] += s["PT1_psi"]; self.acc[1] += s["PT2_psi"]
            self.acc[2] += s["FT_lpm"]; self.acc[3] += 1
        if k >= dp["settle_n"] + dp["ref_n"] and self.ref is None and self.acc[3] > 0:
            n = self.acc[3]
            self.ref = (self.acc[0] / n, self.acc[1] / n, self.acc[2] / n)
        running = s["pump_running"] == 1
        ref_valid = running and self.ref is not None and k >= dp["settle_n"] + dp["ref_n"]
        ready = running and k >= dp["settle_n"]

        kv = max(float(valve_kv(s["valve_cmd_pct"] / 100.0, hp)), 1e-15)
        qm = sq / 60000.0
        fric = (s1 - s2) - float(pipe_dp(qm, hp.length, hp)) / PSI
        vres = s2 - (qm / kv) ** 2 / PSI
        ref_fric = ref_vres = 0.0
        if self.ref is not None:
            rq = self.ref[2] / 60000.0
            ref_fric = (self.ref[0] - self.ref[1]) - float(pipe_dp(rq, hp.length, hp)) / PSI
            ref_vres = self.ref[1] - (rq / kv) ** 2 / PSI
        if ref_valid and not self.cal_tried:
            self.cal_tried = True
            rq = self.ref[2] / 60000.0
            dp_nom = float(pipe_dp(rq, hp.length, hp)) / PSI
            vd_nom = (rq / kv) ** 2 / PSI
            if dp_nom > 0.05 and vd_nom > 0.5:
                self.cal = ((self.ref[0] - self.ref[1]) / dp_nom, self.ref[1] / vd_nom)
        cal_valid = 1.0 if (self.cal is not None and ready) else 0.0
        n1, n2, nq = self._nominal(s["valve_cmd_pct"])
        rv = 1.0 if ref_valid else 0.0
        r = self.ref or (0.0, 0.0, 0.0)
        f = {
            "dQ_rel": rv * (sq - r[2]) / max(r[2], 1.0),
            "dP1": rv * (s1 - r[0]),
            "dP2": rv * (s2 - r[1]),
            "ref_valid": rv,
            "rP1": s1 - n1, "rP2": s2 - n2, "rQ_rel": (sq - nq) / max(nq, 1.0),
            "fric_resid": fric, "valve_resid": vres,
            "d_fric_resid": rv * (fric - ref_fric), "d_valve_resid": rv * (vres - ref_vres),
            "cal_fric": (s1 - s2) - self.cal[0] * float(pipe_dp(qm, hp.length, hp)) / PSI if cal_valid else 0.0,
            "cal_valve": s2 - self.cal[1] * (qm / kv) ** 2 / PSI if cal_valid else 0.0,
            "cal_valid": cal_valid,
            "valve_cmd_pct": float(s["valve_cmd_pct"]),
            "t_since_change": min(k * dp["dt"], 60.0),
        }
        state = ("PUMP_OFF" if not running else "SETTLING" if k < dp["settle_n"]
                 else "ARMED" if ref_valid else "CAPTURING_REF")
        return {"f": f, "ready": int(ready), "state": state, "calibrated": self.cal is not None,
                "smoothed": (s1, s2, sq)}


STATE_CODES = {"PUMP_OFF": 0, "SETTLING": 1, "CAPTURING_REF": 2, "ARMED": 3}


class RigRuntime:
    """One simulated rig advanced one scan at a time, with both detectors."""

    def __init__(self, cfg: dict, seed: int = 0, model_path: str | Path | None = None):
        self.cfg = cfg
        self.dt = 1.0 / cfg["sim"]["sample_rate_hz"]
        bundle = joblib.load(model_path or REPO_ROOT / "models" / "detectors.joblib")
        self.model, self.ml_threshold = bundle["model"], bundle["threshold"]
        self.base_q, self.base_p = bundle["baseline"]["q_rel"], bundle["baseline"]["p2_psi"]
        self.persist_n = detection_params(cfg)["persist_n"]
        self.pump_cmd = 1
        self.valve_sp = 60.0
        self.reset(seed)

    def reset(self, seed: int | None = None):
        self.seed = seed if seed is not None else int(np.random.SeedSequence().entropy % 2**31)
        self.plant = Plant(self.cfg, np.random.default_rng(self.seed))
        self.fe = StreamingFeatures(self.cfg)
        self.leak = None  # (diameter_mm, x_m, onset_s, ramp_s)
        self.cnt_base = self.cnt_ml = 0
        self.last = None

    def inject_leak(self, diameter_mm: float, x_m: float, ramp_s: float = 2.0):
        self.leak = (float(diameter_mm), float(x_m), self.plant.t, float(ramp_s))

    def repair_leak(self):
        self.leak = None

    def _leak_area(self, t: float) -> tuple[float, float]:
        if self.leak is None:
            return 0.0, 0.0
        d, x, t0, ramp = self.leak
        frac = min(max((t - t0) / max(ramp, 1e-9), 0.0), 1.0)
        return np.pi * (d / 1000.0) ** 2 / 4.0 * frac, x

    def step(self) -> dict:
        area, x = self._leak_area(self.plant.t + self.dt)
        out = self.plant.step_chunk([self.pump_cmd], self.valve_sp, area, x)
        s = {k: (v[0].item() if hasattr(v[0], "item") else v[0]) for k, v in out.items()}
        o = self.fe.update(s)
        f = o["f"]
        base_cond = o["ready"] and f["ref_valid"] == 1 and (f["dQ_rel"] > self.base_q or f["dP2"] < -self.base_p)
        self.cnt_base = self.cnt_base + 1 if base_cond else 0
        p = 0.0
        if o["ready"]:
            p = float(self.model.predict_proba(np.array([[f[n] for n in FEATURES]]))[0, 1])
        self.cnt_ml = self.cnt_ml + 1 if p > self.ml_threshold else 0
        s.update({
            "ml_proba": p,
            "alarm_threshold": self.cnt_base >= self.persist_n,
            "alarm_ml": self.cnt_ml >= self.persist_n,
            "detector_state": o["state"],
            "calibrated": o["calibrated"],
            "leak_active": area > 0,
        })
        self.last = s
        return s
