"""Export config + trained model for the static dashboard (docs/).

Writes docs/config.json (from config.yaml, plus derived nominal hydraulic
parameters and tuned detector settings) and docs/model.json (the gradient
boosting trees in a compact array form evaluated by docs/js/detect.js).
Run after scripts/train_evaluate.py.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from leaksim import load_config  # noqa: E402
from leaksim.features import FEATURES, detection_params  # noqa: E402
from leaksim.hydraulics import HydraulicParams  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def export_trees(model) -> dict:
    trees = []
    for it in model._predictors:
        nodes = it[0].nodes
        trees.append({
            "f": nodes["feature_idx"].astype(int).tolist(),
            "t": [float(x) for x in nodes["num_threshold"]],
            "l": nodes["left"].astype(int).tolist(),
            "r": nodes["right"].astype(int).tolist(),
            "leaf": nodes["is_leaf"].astype(int).tolist(),
            "v": [float(x) for x in nodes["value"]],
            "m": nodes["missing_go_to_left"].astype(int).tolist(),
        })
    return {"baseline": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}


def predict_exported(exp: dict, X: np.ndarray) -> np.ndarray:
    """Reference evaluator of the exported format (mirrors detect.js)."""
    raw = np.full(len(X), exp["baseline"])
    for t in exp["trees"]:
        for i, x in enumerate(X):
            n = 0
            while not t["leaf"][n]:
                v = x[t["f"][n]]
                go_left = t["m"][n] if np.isnan(v) else v <= t["t"][n]
                n = t["l"][n] if go_left else t["r"][n]
            raw[i] += t["v"][n]
    return 1.0 / (1.0 + np.exp(-raw))


def main():
    cfg = load_config()
    bundle = joblib.load(ROOT / "models" / "detectors.joblib")
    assert bundle["features"] == FEATURES
    web = dict(cfg)
    web["derived"] = {
        "nominal_hydraulics": asdict(HydraulicParams.from_config(cfg)),
        "detection": detection_params(cfg),
        "baseline": bundle["baseline"],
        "calibrated_residual": bundle.get("calibrated_residual"),
        "ml_threshold": bundle["threshold"],
        "features": FEATURES,
    }
    out = ROOT / "docs"
    (out / "config.json").write_text(json.dumps(web, indent=1))
    exp = export_trees(bundle["model"])
    exp["features"] = FEATURES
    (out / "model.json").write_text(json.dumps(exp, separators=(",", ":")))
    # self-check against sklearn on random feature vectors
    rng = np.random.default_rng(0)
    X = rng.normal(0, 2, (200, len(FEATURES)))
    X[:, FEATURES.index("valve_cmd_pct")] = rng.uniform(30, 95, 200)
    ref = bundle["model"].predict_proba(X)[:, 1]
    got = predict_exported(exp, X)
    err = float(np.max(np.abs(ref - got)))
    assert err < 1e-9, err
    print(f"wrote docs/config.json, docs/model.json ({len(exp['trees'])} trees, max |dp|={err:.1e})")


if __name__ == "__main__":
    main()
