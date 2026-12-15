// Feeds recorded measured tags through docs/js/detect.js and prints features,
// probabilities and alarms as JSON. Used by tests/test_js_parity.py.
const fs = require("fs");
const path = require("path");
const D = require(path.join(__dirname, "..", "docs", "js", "detect.js"));
const inp = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const cfg = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "docs", "config.json"), "utf8"));
const model = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "docs", "model.json"), "utf8"));
const fe = new D.FeatureEngine(cfg);
const base = new D.ThresholdBaseline(cfg);
const ml = new D.GBModel(model, cfg.derived.ml_threshold, cfg.derived.detection.persist_n);
const out = { features: [], ready: [], proba: [], ml_alarm: [], base_alarm: [] };
for (const s of inp.samples) {
  const o = fe.update(s);
  const v = fe.vector(o.f);
  const m = ml.update(o, v);
  out.features.push(v); out.ready.push(o.ready);
  out.proba.push(m.p); out.ml_alarm.push(m.alarm ? 1 : 0);
  out.base_alarm.push(base.update(o) ? 1 : 0);
}
process.stdout.write(JSON.stringify(out));
