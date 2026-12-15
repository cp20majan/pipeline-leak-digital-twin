/* Streaming port of leaksim/features.py + detectors.py.
 * FeatureEngine.update(sample) must reproduce the batch Python features
 * sample-for-sample (checked by tests/test_js_parity.py).
 */
(function (root) {
  "use strict";
  const Sim = (typeof module !== "undefined" && module.exports) ? require("./sim.js") : root.LeakSim;
  const PSI = Sim.PSI;

  class FeatureEngine {
    constructor(cfg) {
      this.cfg = cfg;
      this.hp = Sim.nominalHydraulics(cfg);
      this.dp = cfg.derived.detection;
      this.features = cfg.derived.features;
      this.nomCache = new Map();
      this.reset();
    }
    reset() {
      this.prev = null; this.k = 0;
      this.buf = { p1: [], p2: [], q: [] };
      this.acc = null; this.ref = null; this.calTried = false; this.cal = null;
    }
    nominal(valvePct) {
      const key = Math.round(valvePct * 1e6) / 1e6;
      if (!this.nomCache.has(key)) {
        const s = Sim.solveSteady(1.0, key / 100, 0, 0, this.hp);
        this.nomCache.set(key, { p1: s.p1 / PSI, p2: s.p2 / PSI, q: s.q_in * 60000 });
      }
      return this.nomCache.get(key);
    }
    smooth(name, x) {
      // summed oldest-to-newest each step (no running sum) to match Python bit-for-bit
      const b = this.buf[name];
      b.push(x);
      if (b.length > this.dp.smooth_n) b.shift();
      let acc = 0;
      for (const v of b) acc += v;
      return acc / b.length;
    }
    update(s) {
      const dp = this.dp, hp = this.hp;
      const change = this.prev === null || s.pump_cmd !== this.prev.pump_cmd ||
        s.pump_running !== this.prev.pump_running || s.valve_cmd_pct !== this.prev.valve_cmd_pct;
      this.prev = s;
      if (change) { this.k = 0; this.acc = { p1: 0, p2: 0, q: 0, n: 0 }; this.ref = null; }
      else this.k += 1;
      const k = this.k;
      const s1 = this.smooth("p1", s.PT1_psi), s2 = this.smooth("p2", s.PT2_psi), sq = this.smooth("q", s.FT_lpm);
      if (k >= dp.settle_n && k < dp.settle_n + dp.ref_n) {
        this.acc.p1 += s.PT1_psi; this.acc.p2 += s.PT2_psi; this.acc.q += s.FT_lpm; this.acc.n += 1;
      }
      if (k >= dp.settle_n + dp.ref_n && this.ref === null && this.acc.n > 0) {
        this.ref = { p1: this.acc.p1 / this.acc.n, p2: this.acc.p2 / this.acc.n, q: this.acc.q / this.acc.n };
      }
      const running = s.pump_running === 1;
      const refValid = running && this.ref !== null && k >= dp.settle_n + dp.ref_n;
      const ready = running && k >= dp.settle_n;

      const kv = Math.max(Sim.valveKv(s.valve_cmd_pct / 100, hp), 1e-15);
      const qM = sq / 60000;
      const fric = (s1 - s2) - Sim.pipeDp(qM, hp.length, hp) / PSI;
      const vres = s2 - Math.pow(qM / kv, 2) / PSI;
      let refFric = 0, refVres = 0;
      if (this.ref) {
        const rq = this.ref.q / 60000;
        refFric = (this.ref.p1 - this.ref.p2) - Sim.pipeDp(rq, hp.length, hp) / PSI;
        refVres = this.ref.p2 - Math.pow(rq / kv, 2) / PSI;
      }
      // commissioning calibration from the first valid reference
      if (refValid && !this.calTried) {
        this.calTried = true;
        const rq = this.ref.q / 60000;
        const dpNom = Sim.pipeDp(rq, hp.length, hp) / PSI;
        const vdNom = Math.pow(rq / kv, 2) / PSI;
        if (dpNom > 0.05 && vdNom > 0.5) {
          this.cal = { kf: (this.ref.p1 - this.ref.p2) / dpNom, kvl: this.ref.p2 / vdNom };
        }
      }
      const calValid = (this.cal !== null && ready) ? 1 : 0;
      const nom = this.nominal(s.valve_cmd_pct);
      const rv = refValid ? 1 : 0;
      const r = this.ref || { p1: 0, p2: 0, q: 0 };
      const f = {
        dQ_rel: rv * (sq - r.q) / Math.max(r.q, 1),
        dP1: rv * (s1 - r.p1),
        dP2: rv * (s2 - r.p2),
        ref_valid: rv,
        rP1: s1 - nom.p1,
        rP2: s2 - nom.p2,
        rQ_rel: (sq - nom.q) / Math.max(nom.q, 1),
        fric_resid: fric,
        valve_resid: vres,
        d_fric_resid: rv * (fric - refFric),
        d_valve_resid: rv * (vres - refVres),
        cal_fric: calValid ? (s1 - s2) - this.cal.kf * Sim.pipeDp(qM, hp.length, hp) / PSI : 0,
        cal_valve: calValid ? s2 - this.cal.kvl * Math.pow(qM / kv, 2) / PSI : 0,
        cal_valid: calValid,
        valve_cmd_pct: s.valve_cmd_pct,
        t_since_change: Math.min(k * dp.dt, 60),
      };
      return {
        f, ready: ready ? 1 : 0,
        state: !running ? "PUMP OFF" : (k < dp.settle_n ? "SETTLING" : (rv ? "ARMED" : "CAPTURING REF")),
        calibrated: this.cal !== null,
        smoothed: { p1: s1, p2: s2, q: sq }, ref: this.ref,
      };
    }
    vector(f) { return this.features.map((n) => f[n]); }
  }

  class Persistence {
    constructor(n) { this.n = n; this.count = 0; }
    update(cond) { this.count = cond ? this.count + 1 : 0; return this.count >= this.n; }
    reset() { this.count = 0; }
  }

  class ThresholdBaseline {
    constructor(cfg) {
      this.q_rel = cfg.derived.baseline.q_rel; this.p2_psi = cfg.derived.baseline.p2_psi;
      this.p = new Persistence(cfg.derived.detection.persist_n);
    }
    update(out) {
      const f = out.f;
      const cond = out.ready === 1 && f.ref_valid === 1 && (f.dQ_rel > this.q_rel || f.dP2 < -this.p2_psi);
      return this.p.update(cond);
    }
  }

  class GBModel {
    constructor(model, threshold, persistN) {
      this.m = model; this.threshold = threshold; this.p = new Persistence(persistN);
    }
    proba(x) {
      let raw = this.m.baseline;
      for (const t of this.m.trees) {
        let n = 0;
        while (!t.leaf[n]) {
          const v = x[t.f[n]];
          const left = Number.isNaN(v) ? t.m[n] === 1 : v <= t.t[n];
          n = left ? t.l[n] : t.r[n];
        }
        raw += t.v[n];
      }
      return 1 / (1 + Math.exp(-raw));
    }
    update(out, vec) {
      const p = out.ready === 1 ? this.proba(vec) : 0;
      return { p, alarm: this.p.update(p > this.threshold) };
    }
  }

  const api = { FeatureEngine, ThresholdBaseline, GBModel, Persistence };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.LeakDetect = api;
})(typeof window !== "undefined" ? window : globalThis);
