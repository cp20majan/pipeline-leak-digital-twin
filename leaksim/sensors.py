"""Sensor and ADC models. All classes are stateful and process *chunks*
(arrays of any length, including 1), so the same code serves batch
simulation and the real-time loop used by the Modbus server.
"""
from __future__ import annotations

import numpy as np

from .hydraulics import PSI


class ADS1115:
    """16-bit ADS1115 conversion: volts -> signed raw code -> volts."""

    def __init__(self, cfg: dict, rng: np.random.Generator):
        a = cfg["sensors"]["adc"]
        self.fsr = a["pga_fsr_v"]
        self.lsb = self.fsr / 2 ** (a["bits"] - 1)  # 187.5 uV at +/-6.144 V
        self.max_code = 2 ** (a["bits"] - 1) - 1
        self.noise_lsb = a["noise_lsb"]
        self.rng = rng

    def convert(self, volts):
        volts = np.asarray(volts, float)
        code = np.round(volts / self.lsb + self.noise_lsb * self.rng.standard_normal(volts.shape))
        return np.clip(code, -self.max_code - 1, self.max_code).astype(np.int32)

    def to_volts(self, code):
        return np.asarray(code, float) * self.lsb


class PressureTransducer:
    """Ratiometric 0.5-4.5 V, 0-150 psi transducer read through an ADS1115.

    Per-run errors: calibration offset, span (gain) error, linear drift.
    Per-sample: white electrical noise and pump pulsation (~speed^2).
    The output is clamped to the 0..supply rail before conversion.
    """

    def __init__(self, cfg: dict, rng: np.random.Generator, adc: ADS1115):
        s = cfg["sensors"]["pressure"]
        self.range = s["range_psi"]
        self.v0, self.vspan, self.vdd = s["v_zero"], s["v_span"], s["supply_v"]
        fs = self.range
        self.offset = rng.normal(0, s["offset_sigma_pct_fs"] / 100 * fs)
        self.gain = 1.0 + rng.normal(0, s["gain_sigma_pct"] / 100)
        self.drift_rate = rng.normal(0, s["drift_sigma_psi_per_h"]) / 3600.0
        self.noise = s["noise_sigma_pct_fs"] / 100 * fs
        self.puls = s["pulsation_sigma_psi"]
        self.rng, self.adc = rng, adc

    def sample(self, p_pa, t_s, speed):
        p = np.asarray(p_pa, float) / PSI
        n = p.shape
        sensed = (p * self.gain + self.offset + self.drift_rate * np.asarray(t_s)
                  + self.noise * self.rng.standard_normal(n)
                  + self.puls * np.asarray(speed) ** 2 * self.rng.standard_normal(n))
        volts = np.clip(self.v0 + self.vspan * sensed / self.range, 0.0, self.vdd)
        raw = self.adc.convert(volts)
        psi = (self.adc.to_volts(raw) - self.v0) / self.vspan * self.range
        return psi, raw


class PulseFlowMeter:
    """Hall-effect pulse flowmeter with sliding-gate pulse counting.

    Rotor stalls below the low-flow cutoff. Per-run meter-factor error and
    per-sample repeatability scatter. Quantisation is 1 pulse per gate.
    """

    def __init__(self, cfg: dict, rng: np.random.Generator, dt: float):
        f = cfg["sensors"]["flow"]
        self.k = f["k_factor_pulses_per_l"]
        self.gate = f["gate_s"]
        self.gate_n = max(1, int(round(self.gate / dt)))
        self.gain = 1.0 + rng.normal(0, f["gain_sigma_pct"] / 100)
        self.rep = f["repeatability_pct"] / 100
        self.cutoff = f["low_flow_cutoff_lpm"]
        self.dt, self.rng = dt, rng
        self.vol_l = rng.uniform(0, 1) / self.k  # random rotor phase
        self.hist = np.full(self.gate_n, np.floor(self.vol_l * self.k))

    def sample(self, q_m3s):
        q_lpm = np.asarray(q_m3s, float) * 60000.0
        n = q_lpm.shape[0]
        q_eff = np.where(q_lpm < self.cutoff, 0.0,
                         q_lpm * self.gain * (1 + self.rep * self.rng.standard_normal(n)))
        vol = self.vol_l + np.cumsum(q_eff / 60.0 * self.dt)
        counts = np.floor(vol * self.k)
        full = np.concatenate([self.hist, counts])
        meas_lpm = (full[self.gate_n:] - full[:-self.gate_n]) / self.k / self.gate * 60.0
        self.vol_l = vol[-1]
        self.hist = full[-self.gate_n:]
        return meas_lpm, counts.astype(np.int64)
