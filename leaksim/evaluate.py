"""Event-level evaluation of alarm sequences.

Per run:
  * leak run detected  : an alarm episode STARTS while the leak is active
    (true positive). An alarm that was already on before the leak began is a
    false alarm and does not count as detection. Delay = first such alarm
    start - leak onset.
  * false alarm        : an alarm episode (rising edge) that starts while no
    leak is active.
  * missed leak        : leak run never detected.
precision = TP / (TP + false alarms), recall = TP / leak runs.
False-alarm rate is per hour of pump running time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def per_run_events(df: pd.DataFrame, alarm: np.ndarray, cfg: dict) -> pd.DataFrame:
    dt = 1.0 / cfg["sim"]["sample_rate_hz"]
    d = pd.DataFrame({
        "run_id": df["run_id"].to_numpy(),
        "t": df["t"].to_numpy(),
        "alarm": np.asarray(alarm, bool),
        "leak": df["leak_active"].to_numpy() == 1,
        "running": df["pump_running"].to_numpy() == 1,
    })
    rows = []
    for rid, g in d.groupby("run_id", sort=False):
        a = g["alarm"].to_numpy()
        leak = g["leak"].to_numpy()
        rise = a & ~np.r_[False, a[:-1]]
        fa = int(np.sum(rise & ~leak))
        has_leak = bool(leak.any())
        hit = rise & leak
        detected = bool(hit.any())
        delay = np.nan
        if detected:
            onset = g["t"].to_numpy()[np.argmax(leak)]
            delay = g["t"].to_numpy()[np.argmax(hit)] - onset
        rows.append({"run_id": rid, "has_leak": has_leak, "detected": detected,
                     "delay_s": delay, "false_alarms": fa,
                     "run_hours": g["running"].sum() * dt / 3600.0})
    ev = pd.DataFrame(rows)
    meta = df.groupby("run_id", sort=False).agg(
        leak_diameter_mm=("leak_diameter_mm", "first"),
        leak_position_m=("leak_position_m", "first"),
    ).reset_index()
    # leak size as a fraction of inflow, only while the pump runs with the leak open
    m = (df["pump_running"] == 1) & (df["leak_active"] == 1)
    size = df[m].groupby("run_id").agg(leak_frac=("true_leak_frac", "median"),
                                       leak_lpm=("true_Qleak_lpm", "median")).reset_index()
    meta = meta.merge(size, on="run_id", how="left")
    return ev.merge(meta, on="run_id")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def summarize(ev: pd.DataFrame) -> dict:
    leak_runs = int(ev["has_leak"].sum())
    tp = int((ev["has_leak"] & ev["detected"]).sum())
    fa = int(ev["false_alarms"].sum())
    hours = float(ev["run_hours"].sum())
    precision = tp / (tp + fa) if (tp + fa) else float("nan")
    recall = tp / leak_runs if leak_runs else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if leak_runs and (tp + fa) and (precision + recall) > 0 else 0.0)
    delays = ev.loc[ev["detected"] & ev["has_leak"], "delay_s"]
    smallest = ev.loc[ev["detected"] & ev["has_leak"], "leak_diameter_mm"]
    return {
        "runs": int(len(ev)), "leak_runs": leak_runs, "detected": tp,
        "precision": precision, "recall": recall, "f1": f1,
        "precision_ci95": wilson(tp, tp + fa), "recall_ci95": wilson(tp, leak_runs),
        "false_alarms": fa, "pump_running_hours": hours,
        "false_alarms_per_hour": fa / hours if hours else float("nan"),
        "runs_with_false_alarm": int((ev["false_alarms"] > 0).sum()),
        "delay_median_s": float(delays.median()) if len(delays) else float("nan"),
        "delay_p90_s": float(delays.quantile(0.9)) if len(delays) else float("nan"),
        "smallest_detected_mm": float(smallest.min()) if len(smallest) else float("nan"),
    }


def event_metrics(df: pd.DataFrame, alarm: np.ndarray, cfg: dict) -> dict:
    return summarize(per_run_events(df, alarm, cfg))


def recall_by_size(ev: pd.DataFrame) -> pd.DataFrame:
    g = ev[ev["has_leak"]].groupby("leak_diameter_mm")
    ci = [wilson(int(x.sum()), len(x)) for _, x in g["detected"]]
    return pd.DataFrame({
        "runs": g.size(),
        "recall": g["detected"].mean(),
        "recall_ci_lo": [c[0] for c in ci],
        "recall_ci_hi": [c[1] for c in ci],
        "median_delay_s": g["delay_s"].median(),
        "median_leak_pct_of_flow": g["leak_frac"].median() * 100,
        "median_leak_lpm": g["leak_lpm"].median(),
        "false_alarms": g["false_alarms"].sum(),
    }).reset_index()


def smallest_detectable(table: pd.DataFrame, target: float) -> float:
    """Smallest diameter from which recall >= target for it and every larger size."""
    t = table.sort_values("leak_diameter_mm")
    ok = (t["recall"] >= target).to_numpy()
    for i in range(len(t)):
        if ok[i:].all():
            return float(t["leak_diameter_mm"].iloc[i])
    return float("nan")
