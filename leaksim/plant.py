"""Plant model: actuators + quasi-steady hydraulics + lag + sensors.

`Plant.step_chunk` advances the plant over N samples given per-sample
commands. Batch runs call it once with the whole run; the real-time loop
calls it with N=1. Same code path, so both produce statistically identical
data.
"""
from __future__ import annotations

import copy

import numpy as np

from .hydraulics import HydraulicParams, PSI, solve_steady
from .sensors import ADS1115, PressureTransducer, PulseFlowMeter


class Plant:
    def __init__(self, cfg: dict, rng: np.random.Generator, nominal: bool = False):
        self.cfg = cfg
        self.dt = 1.0 / cfg["sim"]["sample_rate_hz"]
        self.nominal_hp = HydraulicParams.from_config(cfg)
        hp = copy.copy(self.nominal_hp)
        u = cfg["plant_uncertainty"]
        if not nominal:  # "as-built" rig differs from the nominal model
            hp.pump_shutoff *= 1 + rng.normal(0, u["pump_shutoff_sigma_pct"] / 100)
            hp.roughness *= float(np.exp(rng.normal(0, u["roughness_log_sigma"])))
            hp.valve_kv_max *= 1 + rng.normal(0, u["valve_kv_sigma_pct"] / 100)
            hp.valve_rangeability *= 1 + rng.normal(0, u["valve_rangeability_sigma_pct"] / 100)
            self.valve_offset = rng.normal(0, u["valve_position_offset_sigma_pct"] / 100)
            self.valve_repeat = u["valve_repeatability_pct"] / 100
        else:
            self.valve_offset = 0.0
            self.valve_repeat = 0.0
        self.rng = rng
        self.last_valve_cmd = None
        self.move_err = 0.0
        self.hp = hp
        p = cfg["pump"]
        self.tau_up, self.tau_down = p["spinup_tau_s"], p["coastdown_tau_s"]
        self.run_thresh = p["running_speed_threshold"]
        self.slew = cfg["valve"]["slew_pct_per_s"] / 100 * self.dt
        self.tau_h = cfg["hydraulics"]["lag_tau_s"]
        # state
        self.t = 0.0
        self.speed = 0.0
        self.valve = None  # initialised to first command (rig starts settled)
        self.lagged = np.zeros(3)  # q_in, p1, p2
        adc = ADS1115(cfg, rng)
        self.pt1 = PressureTransducer(cfg, rng, adc)
        self.pt2 = PressureTransducer(cfg, rng, adc)
        self.ft = PulseFlowMeter(cfg, rng, self.dt)

    def step_chunk(self, pump_cmd, valve_cmd_pct, leak_area_m2, leak_x_m):
        pump_cmd = np.atleast_1d(np.asarray(pump_cmd, float))
        n = pump_cmd.shape[0]
        valve_cmd = np.broadcast_to(np.asarray(valve_cmd_pct, float), (n,)) / 100.0
        leak_area = np.broadcast_to(np.asarray(leak_area_m2, float), (n,))
        leak_x = np.broadcast_to(np.asarray(leak_x_m, float), (n,))

        # actuators (sequential: first-order pump speed, rate-limited valve)
        a_up = 1 - np.exp(-self.dt / self.tau_up)
        a_dn = 1 - np.exp(-self.dt / self.tau_down)
        speed = np.empty(n)
        valve = np.empty(n)
        if self.valve is None:
            self.valve = float(np.clip(valve_cmd[0] + self.valve_offset, 0, 1))
        s, v = self.speed, self.valve
        for i in range(n):
            tgt = pump_cmd[i]
            s += (a_up if tgt > s else a_dn) * (tgt - s)
            if self.last_valve_cmd is not None and valve_cmd[i] != self.last_valve_cmd:
                self.move_err = self.rng.normal(0, self.valve_repeat)
            self.last_valve_cmd = valve_cmd[i]
            vt = np.clip(valve_cmd[i] + self.valve_offset + self.move_err, 0.0, 1.0)
            v += np.clip(vt - v, -self.slew, self.slew)
            speed[i], valve[i] = s, v
        self.speed, self.valve = s, v

        sol = solve_steady(speed, valve, leak_area, leak_x, self.hp)

        # first-order hydraulic lag on the observable quantities
        a_h = 1 - np.exp(-self.dt / self.tau_h)
        targets = np.stack([sol["q_in"], sol["p1"], sol["p2"]], axis=1)
        lagged = np.empty_like(targets)
        y = self.lagged.copy()
        for i in range(n):
            y += a_h * (targets[i] - y)
            lagged[i] = y
        self.lagged = y

        t = self.t + self.dt * np.arange(1, n + 1)
        self.t = float(t[-1])
        pt1, raw1 = self.pt1.sample(lagged[:, 1], t, speed)
        pt2, raw2 = self.pt2.sample(lagged[:, 2], t, speed)
        ft, pulses = self.ft.sample(lagged[:, 0])
        q_ratio = np.divide(sol["q_leak"], sol["q_in"], out=np.zeros(n), where=sol["q_in"] > 0)
        return {
            "t": t,
            "pump_cmd": pump_cmd.astype(int),
            "pump_running": (speed >= self.run_thresh).astype(int),
            "valve_cmd_pct": valve_cmd * 100.0,
            "PT1_psi": pt1, "PT2_psi": pt2, "FT_lpm": ft,
            "PT1_raw": raw1, "PT2_raw": raw2, "FT_pulses": pulses,
            # ground truth (not available to detectors)
            "true_speed": speed,
            "true_valve_pct": valve * 100.0,
            "true_P1_psi": lagged[:, 1] / PSI,
            "true_P2_psi": lagged[:, 2] / PSI,
            "true_Qin_lpm": lagged[:, 0] * 60000.0,
            "true_Qleak_lpm": sol["q_leak"] * 60000.0,
            "true_leak_frac": q_ratio,
        }
