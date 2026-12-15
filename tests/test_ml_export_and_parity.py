"""ML model export (docs/model.json) and Python<->JavaScript parity."""
import json
import shutil
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pytest

from leaksim.detectors import MLDetector, ThresholdDetector
from leaksim.features import FEATURES, add_features
from leaksim.simulator import generate_split

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "detectors.joblib"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run scripts/train_evaluate.py first")


def test_exported_model_matches_sklearn():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from export_web import predict_exported
    bundle = joblib.load(MODEL)
    exp = json.loads((ROOT / "docs" / "model.json").read_text())
    assert exp["features"] == FEATURES
    rng = np.random.default_rng(1)
    X = rng.normal(0, 2, (100, len(FEATURES)))
    np.testing.assert_allclose(predict_exported(exp, X), bundle["model"].predict_proba(X)[:, 1], atol=1e-9)


def test_web_config_in_sync_with_yaml(cfg):
    web = json.loads((ROOT / "docs" / "config.json").read_text())
    for k in cfg:
        assert web[k] == cfg[k], f"docs/config.json is stale for '{k}'; run scripts/export_web.py"
    bundle = joblib.load(MODEL)
    assert web["derived"]["ml_threshold"] == bundle["threshold"]
    assert web["derived"]["baseline"] == bundle["baseline"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_detectors_match_python(cfg, tmp_path):
    bundle = joblib.load(MODEL)
    ml = MLDetector(cfg); ml.model = bundle["model"]; ml.threshold = bundle["threshold"]
    base = ThresholdDetector(**bundle["baseline"])
    df = add_features(generate_split(cfg, "test", n_runs=2, seed=4242), cfg)
    cols = ["pump_cmd", "pump_running", "valve_cmd_pct", "PT1_psi", "PT2_psi", "FT_lpm"]
    for _, g in df.groupby("run_id"):
        samples = [{"pump_cmd": int(r[0]), "pump_running": int(r[1]), "valve_cmd_pct": float(r[2]),
                    "PT1_psi": float(r[3]), "PT2_psi": float(r[4]), "FT_lpm": float(r[5])}
                   for r in g[cols].to_numpy()]
        p = tmp_path / "in.json"
        p.write_text(json.dumps({"samples": samples}))
        out = json.loads(subprocess.check_output(["node", str(ROOT / "tests" / "js_parity_runner.js"), str(p)]))
        np.testing.assert_allclose(np.array(out["features"]), g[FEATURES].to_numpy(), atol=1e-9)
        assert out["ready"] == g.ready.tolist()
        proba = ml.proba(g)
        np.testing.assert_allclose(out["proba"], proba, atol=1e-9)
        assert np.array_equal(np.array(out["ml_alarm"], bool), ml.alarms(g, proba))
        assert np.array_equal(np.array(out["base_alarm"], bool), base.alarms(g, cfg))


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_plant_physics_matches_python(cfg):
    script = """
    const S = require(process.argv[1]); const cfg = require(process.argv[2]);
    const hp = S.nominalHydraulics(cfg);
    const out = [];
    for (const [o, d, x] of [[0.4, 0, 0], [0.6, 1.0, 20], [0.85, 3.0, 45]]) {
      const s = S.solveSteady(1.0, o, Math.PI * Math.pow(d / 1000, 2) / 4, x, hp);
      out.push([s.q_in, s.p1, s.p2, s.q_leak]);
    }
    console.log(JSON.stringify(out));
    """
    res = json.loads(subprocess.check_output(["node", "-e", script, str(ROOT / "docs/js/sim.js"),
                                              str(ROOT / "docs/config.json")]))
    from leaksim.hydraulics import HydraulicParams, solve_steady
    hp = HydraulicParams.from_config(cfg)
    for (o, d, x), js in zip([(0.4, 0, 0), (0.6, 1.0, 20), (0.85, 3.0, 45)], res):
        s = solve_steady(1.0, o, np.pi * (d / 1000) ** 2 / 4, x, hp)
        np.testing.assert_allclose(js, [float(s[k]) for k in ("q_in", "p1", "p2", "q_leak")], rtol=1e-9)
