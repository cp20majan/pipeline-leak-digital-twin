"""Leak detectors: a reference-deviation threshold baseline and an ML model.

Both only raise alarms when `ready` (pump running and settled after the last
operating change) and both require the condition to persist for
`persist_n` consecutive samples.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .evaluate import event_metrics
from .features import FEATURES, detection_params


def persist(cond: np.ndarray, run_id: np.ndarray, n: int) -> np.ndarray:
    """True where `cond` has been true for >= n consecutive samples within a run."""
    cond = np.asarray(cond, bool)
    out = np.zeros_like(cond)
    run_id = np.asarray(run_id)
    starts = np.flatnonzero(np.r_[True, run_id[1:] != run_id[:-1]])
    ends = np.r_[starts[1:], len(cond)]
    for s, e in zip(starts, ends):
        c = cond[s:e].astype(np.int64)
        # length of current run of Trues
        idx = np.arange(len(c))
        last_false = np.maximum.accumulate(np.where(c == 0, idx, -1))
        out[s:e] = (idx - last_false) >= n
    return out


class ThresholdDetector:
    """Alarm if flow rises by > q_rel OR PT2 drops by > p2_psi versus the
    reference captured after the last operating change."""

    def __init__(self, q_rel: float = 0.03, p2_psi: float = 1.0):
        self.q_rel, self.p2_psi = q_rel, p2_psi

    def condition(self, f: pd.DataFrame) -> np.ndarray:
        valid = (f["ready"].to_numpy() == 1) & (f["ref_valid"].to_numpy() == 1)
        return valid & ((f["dQ_rel"].to_numpy() > self.q_rel) | (f["dP2"].to_numpy() < -self.p2_psi))

    def alarms(self, f: pd.DataFrame, cfg: dict) -> np.ndarray:
        return persist(self.condition(f), f["run_id"].to_numpy(), detection_params(cfg)["persist_n"])

    def tune(self, f: pd.DataFrame, cfg: dict,
             q_grid=(0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1, 1e9),
             p_grid=(0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 1e9)):
        best = None
        for q, p in itertools.product(q_grid, p_grid):
            if q > 1e8 and p > 1e8:
                continue
            self.q_rel, self.p2_psi = q, p
            m = event_metrics(f, self.alarms(f, cfg), cfg)
            key = (m["f1"], -m["false_alarms"])
            if best is None or key > best[0]:
                best = (key, q, p)
        _, self.q_rel, self.p2_psi = best
        return self


class CalibratedResidualDetector(ThresholdDetector):
    """Physics threshold: alarm if PT2 is more than `valve_psi` below the
    commissioning-calibrated valve model at the measured inflow, or the pipe
    pressure drop is more than `fric_psi` below the calibrated friction model.
    Included to separate the value of the physics features from the ML."""

    def __init__(self, valve_psi: float = 1.0, fric_psi: float = 1.0):
        self.valve_psi, self.fric_psi = valve_psi, fric_psi

    def condition(self, f: pd.DataFrame) -> np.ndarray:
        valid = (f["ready"].to_numpy() == 1) & (f["cal_valid"].to_numpy() == 1)
        return valid & ((f["cal_valve"].to_numpy() < -self.valve_psi)
                        | (f["cal_fric"].to_numpy() < -self.fric_psi))

    def tune(self, f: pd.DataFrame, cfg: dict,
             v_grid=(0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 1e9),
             f_grid=(0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 1e9)):
        best = None
        for v, fr in itertools.product(v_grid, f_grid):
            if v > 1e8 and fr > 1e8:
                continue
            self.valve_psi, self.fric_psi = v, fr
            m = event_metrics(f, self.alarms(f, cfg), cfg)
            key = (m["f1"], -m["false_alarms"])
            if best is None or key > best[0]:
                best = (key, v, fr)
        _, self.valve_psi, self.fric_psi = best
        return self


class MLDetector:
    """Gradient-boosted trees on per-sample causal features; alarm when the
    predicted leak probability exceeds `threshold` for persist_n samples."""

    def __init__(self, cfg: dict):
        m = cfg["detection"]["ml"]
        self.cfg = cfg
        self.model = HistGradientBoostingClassifier(
            max_iter=m["max_iter"], learning_rate=m["learning_rate"],
            max_leaf_nodes=m["max_leaf_nodes"], min_samples_leaf=m["min_samples_leaf"],
            l2_regularization=m["l2_regularization"], random_state=0)
        self.threshold = 0.5

    def fit(self, f: pd.DataFrame):
        sub = self.cfg["detection"]["train_subsample"]
        tr = f[f["ready"] == 1].iloc[::sub]
        self.model.fit(tr[FEATURES].to_numpy(), tr["leak_active"].to_numpy())
        return self

    def proba(self, f: pd.DataFrame) -> np.ndarray:
        p = self.model.predict_proba(f[FEATURES].to_numpy())[:, 1]
        return np.where(f["ready"].to_numpy() == 1, p, 0.0)

    def alarms(self, f: pd.DataFrame, proba: np.ndarray | None = None) -> np.ndarray:
        p = self.proba(f) if proba is None else proba
        return persist(p > self.threshold, f["run_id"].to_numpy(),
                       detection_params(self.cfg)["persist_n"])

    def tune_threshold(self, f: pd.DataFrame, grid=None):
        """Pick the probability threshold maximising event-level F1 on a
        held-out *validation* split (never the test split)."""
        p = self.proba(f)
        grid = grid if grid is not None else np.r_[np.arange(0.3, 0.95, 0.05), 0.97, 0.98, 0.99, 0.995, 0.998, 0.999]
        best = None
        for th in grid:
            self.threshold = th
            m = event_metrics(f, self.alarms(f, p), self.cfg)
            key = (m["f1"], -m["false_alarms"])
            if best is None or key > best[0]:
                best = (key, th)
        self.threshold = float(best[1])
        return self
