"""Train/tune both detectors and evaluate them on held-out runs.

Splits are by simulation run (run_id), never by sample:
  train (140 runs) -> fit ML model; tune baseline thresholds (with val)
  val   (40 runs)  -> pick ML probability threshold
  test  (100 runs) -> report metrics (touched once, at the end)
  sweep (160 runs, separate seed, fixed leak sizes) -> smallest detectable leak

ALL DATA IS SIMULATED.
Usage: python scripts/train_evaluate.py [--data data/]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from leaksim import load_config  # noqa: E402
from leaksim.detectors import CalibratedResidualDetector, MLDetector, ThresholdDetector  # noqa: E402
from leaksim.evaluate import (per_run_events, recall_by_size,  # noqa: E402
                              smallest_detectable, summarize)
from leaksim.features import FEATURES, add_features  # noqa: E402
from leaksim.simulator import generate_split, generate_sweep  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def load_or_generate(cfg, data_dir: Path, split: str) -> pd.DataFrame:
    for ext, reader in ((".parquet", pd.read_parquet), (".csv.gz", pd.read_csv)):
        p = data_dir / f"{split}{ext}"
        if p.exists():
            return reader(p)
    print(f"  {split}: no cached file, simulating...")
    return generate_sweep(cfg) if split == "sweep" else generate_split(cfg, split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    cfg = load_config()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    t0 = time.time()

    data = {}
    for split in ["train", "val", "test", "sweep"]:
        df = load_or_generate(cfg, Path(args.data), split)
        data[split] = add_features(df, cfg)
        print(f"{split}: {data[split].run_id.nunique()} runs  ({time.time()-t0:.0f}s)")

    # leakage guard: no run appears in more than one split
    ids = [set(d.run_id.unique()) for d in data.values()]
    assert all(not (a & b) for i, a in enumerate(ids) for b in ids[i + 1:]), "run overlap"

    # --- baseline: tune thresholds on train+val -------------------------------
    trval = pd.concat([data["train"], data["val"]], ignore_index=True)
    base = ThresholdDetector().tune(trval, cfg)
    print(f"baseline tuned: q_rel={base.q_rel}, p2_psi={base.p2_psi}  ({time.time()-t0:.0f}s)")
    phys = CalibratedResidualDetector().tune(trval, cfg)
    print(f"calibrated-residual tuned: valve_psi={phys.valve_psi}, fric_psi={phys.fric_psi}")

    # --- ML: fit on train, threshold on val -----------------------------------
    ml = MLDetector(cfg).fit(data["train"])
    ml.tune_threshold(data["val"])
    print(f"ML threshold={ml.threshold:.2f}  ({time.time()-t0:.0f}s)")
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"model": ml.model, "threshold": ml.threshold, "features": FEATURES,
                 "baseline": {"q_rel": base.q_rel, "p2_psi": base.p2_psi},
                "calibrated_residual": {"valve_psi": phys.valve_psi, "fric_psi": phys.fric_psi}},
                ROOT / "models" / "detectors.joblib")

    results = {"note": "ALL DATA IS SIMULATED. Metrics describe detector behaviour on a model of a rig.",
               "baseline_params": {"q_rel": base.q_rel, "p2_psi": base.p2_psi},
               "calibrated_residual_params": {"valve_psi": phys.valve_psi, "fric_psi": phys.fric_psi},
               "ml_threshold": ml.threshold}
    tables = {}
    for split in ["val", "test", "sweep"]:
        f = data[split]
        for name, alarm in (("baseline", base.alarms(f, cfg)),
                            ("calibrated_residual", phys.alarms(f, cfg)),
                            ("ml", ml.alarms(f))):
            ev = per_run_events(f, alarm, cfg)
            results.setdefault(split, {})[name] = summarize(ev)
            if split == "sweep":
                tab = recall_by_size(ev)
                tables[name] = tab
                tgt = cfg["detection"]["sensitivity_sweep"]["recall_target"]
                d = smallest_detectable(tab, tgt)
                row = tab[tab.leak_diameter_mm == d]
                results["sweep"][name]["smallest_detectable_mm"] = d
                results["sweep"][name]["smallest_detectable_recall_target"] = tgt
                results["sweep"][name]["smallest_detectable_leak_pct_of_flow"] = (
                    float(row.median_leak_pct_of_flow.iloc[0]) if len(row) else float("nan"))
                results["sweep"][name]["smallest_detectable_leak_lpm"] = (
                    float(row.median_leak_lpm.iloc[0]) if len(row) else float("nan"))
                results["sweep"][name]["recall_by_size"] = tab.to_dict(orient="records")
            if split == "test":
                ev.to_csv(out / f"test_events_{name}.csv", index=False)

    # sample-level ranking quality of ML probability on test (ready samples)
    from sklearn.metrics import average_precision_score, roc_auc_score
    f = data["test"][data["test"]["ready"] == 1]
    p = ml.proba(f)
    results["test"]["ml"]["sample_roc_auc"] = float(roc_auc_score(f.leak_active, p))
    results["test"]["ml"]["sample_avg_precision"] = float(average_precision_score(f.leak_active, p))

    with open(out / "metrics.json", "w") as fh:
        json.dump(results, fh, indent=2, default=float)

    # plot recall vs size
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, tab in tables.items():
        ax[0].plot(tab.leak_diameter_mm, tab.recall, "o-", label=NAMES[name])
        ax[0].fill_between(tab.leak_diameter_mm, tab.recall_ci_lo, tab.recall_ci_hi, alpha=0.12)
        ax[1].plot(tab.leak_diameter_mm, tab.median_delay_s, "o-", label=NAMES[name])
    ax[0].axhline(cfg["detection"]["sensitivity_sweep"]["recall_target"], color="grey", ls="--")
    ax[0].set_xscale("log"); ax[1].set_xscale("log")
    ax[0].set_xlabel("leak orifice diameter (mm)"); ax[0].set_ylabel("recall (sweep runs)")
    ax[1].set_xlabel("leak orifice diameter (mm)"); ax[1].set_ylabel("median detection delay (s)")
    ax[0].legend(); ax[1].legend()
    fig.suptitle("SIMULATED sensitivity sweep (20 unseen runs per size)")
    fig.tight_layout(); fig.savefig(out / "recall_vs_size.png", dpi=110)

    write_markdown(results, tables, out / "RESULTS.md")
    print(f"done in {time.time()-t0:.0f}s")
    for split in ("val", "test"):
        for name, m in results[split].items():
            print(split, name, {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()})


def fmt(x, nd=2):
    if isinstance(x, (tuple, list)):
        return f"[{fmt(x[0], nd)}, {fmt(x[1], nd)}]"
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


NAMES = {"baseline": "threshold baseline", "calibrated_residual": "calibrated-residual threshold",
         "ml": "ML (gradient boosting)"}


def write_markdown(r, tables, path):
    names = list(r["test"].keys())
    lines = ["# Results (SIMULATED DATA)", "",
             "All numbers come from simulated runs of a modelled rig. They are not field results.",
             "Regenerate with `python scripts/generate_dataset.py && python scripts/train_evaluate.py`.", "",
             "## Test split (100 unseen runs, random leaks 0.3-3 mm, random operation)", "",
             "| metric | " + " | ".join(NAMES[n] for n in names) + " |",
             "|---" * (len(names) + 1) + "|"]
    for key, label, nd in [("leak_runs", "leak runs", 0), ("detected", "detected", 0),
                           ("precision", "precision (event)", 3), ("precision_ci95", "precision 95% CI", 2),
                           ("recall", "recall (event)", 3), ("recall_ci95", "recall 95% CI", 2),
                           ("f1", "F1", 3), ("false_alarms", "false alarms", 0),
                           ("false_alarms_per_hour", "false alarms / pump-hour", 2),
                           ("runs_with_false_alarm", "runs with >=1 false alarm", 0),
                           ("delay_median_s", "median detection delay (s)", 1),
                           ("delay_p90_s", "90th pct detection delay (s)", 1),
                           ("smallest_detected_mm", "smallest leak detected (mm)", 2)]:
        lines.append(f"| {label} | " + " | ".join(fmt(r["test"][n][key], nd) for n in names) + " |")
    m = r["test"]["ml"]
    lines += ["", f"ML sample-level ROC AUC (ready samples): {fmt(m.get('sample_roc_auc'), 3)}, "
              f"average precision: {fmt(m.get('sample_avg_precision'), 3)}", "",
              "Tuned parameters: baseline " + json.dumps(r["baseline_params"]) +
              "; calibrated residual " + json.dumps(r["calibrated_residual_params"]) +
              f"; ML probability threshold {r['ml_threshold']}", "",
              "## Smallest detectable leak (sensitivity sweep, 20 unseen runs per size)", "",
              f"Defined as the smallest diameter at which recall >= "
              f"{r['sweep']['baseline']['smallest_detectable_recall_target']:.0%} for that size and all larger sizes. "
              "This statistic is fragile: one run more or less at a single size can move it by a "
              "whole size step. Read it together with the per-size table and its intervals.", ""]
    for name in names:
        s = r["sweep"][name]
        lines.append(f"- **{NAMES[name]}**: {fmt(s['smallest_detectable_mm'])} mm "
                     f"(~{fmt(s['smallest_detectable_leak_pct_of_flow'], 1)}% of inflow, "
                     f"~{fmt(s['smallest_detectable_leak_lpm'], 2)} L/min); "
                     f"false alarms in sweep: {s['false_alarms']} "
                     f"({fmt(s['false_alarms_per_hour'], 2)}/pump-hour)")
    lines += ["", "| diameter (mm) | leak % of inflow | " +
              " | ".join(f"{NAMES[n]} recall" for n in names) + " | " +
              " | ".join(f"{NAMES[n]} median delay (s)" for n in names) + " |",
              "|---" * (2 + 2 * len(names)) + "|"]
    t0 = tables[names[0]]
    for i in range(len(t0)):
        lines.append(f"| {t0.leak_diameter_mm[i]:g} | {fmt(t0.median_leak_pct_of_flow[i], 1)} | " +
                     " | ".join(f"{fmt(tables[n].recall[i])} [{fmt(tables[n].recall_ci_lo[i])}-{fmt(tables[n].recall_ci_hi[i])}]"
                                for n in names) + " | " +
                     " | ".join(fmt(tables[n].median_delay_s[i], 1) for n in names) + " |")
    lines += ["", "Brackets: 95% Wilson interval. With 20 runs per size, differences of "
              "less than ~0.2 in recall between detectors are not statistically meaningful.", "",
              "![recall vs size](recall_vs_size.png)", ""]
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
