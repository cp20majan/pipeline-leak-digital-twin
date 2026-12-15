/* Browser port of leaksim (hydraulics.py, sensors.py, plant.py).
 * SIMULATED DATA ONLY. Same equations as the Python package; random numbers
 * come from a seeded JS generator, so traces are statistically (not
 * bit-for-bit) equivalent to the Python simulator.
 * Works as a classic <script> (exposes window.LeakSim) and under Node.
 */
(function (root) {
  "use strict";
  const PSI = 6894.757;

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  class RNG {
    constructor(seed) { this.u = mulberry32(seed); this.spare = null; }
    uniform(a = 0, b = 1) { return a + (b - a) * this.u(); }
    normal(mu = 0, sigma = 1) {
      if (this.spare !== null) { const s = this.spare; this.spare = null; return mu + sigma * s; }
      let u1 = 0; while (u1 === 0) u1 = this.u();
      const u2 = this.u(), r = Math.sqrt(-2 * Math.log(u1));
      this.spare = r * Math.sin(2 * Math.PI * u2);
      return mu + sigma * r * Math.cos(2 * Math.PI * u2);
    }
  }

  // ---------------- hydraulics (mirror of hydraulics.py) ----------------
  function frictionFactor(re, relRough) {
    re = Math.max(re, 1e-9);
    const lam = 64 / re;
    const turb = 0.25 / Math.pow(Math.log10(relRough / 3.7 + 5.74 / Math.pow(re, 0.9)), 2);
    const w = Math.min(Math.max((re - 2000) / 2000, 0), 1);
    return (1 - w) * lam + w * turb;
  }
  function area(hp) { return Math.PI * hp.diameter * hp.diameter / 4; }
  function pipeDp(q, length, hp) {
    const v = q / area(hp);
    const re = hp.rho * Math.abs(v) * hp.diameter / hp.mu;
    const f = frictionFactor(re, hp.roughness / hp.diameter);
    return f * (length / hp.diameter) * hp.rho * v * Math.abs(v) / 2;
  }
  function valveKv(opening, hp) {
    const o = Math.min(Math.max(opening, 0), 1);
    return hp.valve_kv_max * Math.pow(hp.valve_rangeability, o - 1) * Math.min(1, o / 0.02);
  }
  function solveSteady(speed, opening, leakArea, leakX, hp, iters = 60) {
    const shut = hp.pump_shutoff * speed * speed;
    if (shut <= 0) return { q_in: 0, q_leak: 0, q_out: 0, p1: 0, p2: 0, px: 0 };
    const kv = Math.max(valveKv(opening, hp), 1e-15);
    const cl = hp.leak_cd * leakArea * Math.sqrt(2 / hp.rho);
    const x = Math.min(Math.max(leakX, 0), hp.length);
    const ev = (q1) => {
      const p1 = shut - hp.pump_b * q1 * Math.abs(q1);
      const px = p1 - pipeDp(q1, x, hp);
      const ql = cl * Math.sqrt(Math.max(px, 0));
      const q2 = q1 - ql;
      const p2 = px - pipeDp(q2, hp.length - x, hp);
      return { r: p2 - Math.sign(q2) * Math.pow(q2 / kv, 2), p1, px, ql, q2, p2 };
    };
    let lo = 0, hi = Math.sqrt(shut / hp.pump_b);
    for (let i = 0; i < iters; i++) {
      const mid = 0.5 * (lo + hi);
      if (ev(mid).r > 0) lo = mid; else hi = mid;
    }
    const q1 = 0.5 * (lo + hi), e = ev(q1);
    return { q_in: q1, q_leak: e.ql, q_out: e.q2, p1: e.p1, p2: e.p2, px: e.px };
  }

  // ---------------- sensors (mirror of sensors.py) ----------------
  class ADS1115 {
    constructor(cfg, rng) {
      const a = cfg.sensors.adc;
      this.lsb = a.pga_fsr_v / Math.pow(2, a.bits - 1);
      this.maxCode = Math.pow(2, a.bits - 1) - 1;
      this.noise = a.noise_lsb; this.rng = rng;
    }
    convert(v) {
      const c = Math.round(v / this.lsb + this.noise * this.rng.normal());
      return Math.min(Math.max(c, -this.maxCode - 1), this.maxCode);
    }
  }
  class PressureTransducer {
    constructor(cfg, rng, adc) {
      const s = cfg.sensors.pressure;
      this.range = s.range_psi; this.v0 = s.v_zero; this.vspan = s.v_span; this.vdd = s.supply_v;
      this.offset = rng.normal(0, s.offset_sigma_pct_fs / 100 * this.range);
      this.gain = 1 + rng.normal(0, s.gain_sigma_pct / 100);
      this.drift = rng.normal(0, s.drift_sigma_psi_per_h) / 3600;
      this.noise = s.noise_sigma_pct_fs / 100 * this.range;
      this.puls = s.pulsation_sigma_psi; this.rng = rng; this.adc = adc;
    }
    sample(pPa, t, speed) {
      const p = pPa / PSI;
      const sensed = p * this.gain + this.offset + this.drift * t +
        this.noise * this.rng.normal() + this.puls * speed * speed * this.rng.normal();
      const v = Math.min(Math.max(this.v0 + this.vspan * sensed / this.range, 0), this.vdd);
      const raw = this.adc.convert(v);
      return { psi: (raw * this.adc.lsb - this.v0) / this.vspan * this.range, raw };
    }
  }
  class PulseFlowMeter {
    constructor(cfg, rng, dt) {
      const f = cfg.sensors.flow;
      this.k = f.k_factor_pulses_per_l; this.gate = f.gate_s;
      this.gateN = Math.max(1, Math.round(this.gate / dt));
      this.gain = 1 + rng.normal(0, f.gain_sigma_pct / 100);
      this.rep = f.repeatability_pct / 100; this.cutoff = f.low_flow_cutoff_lpm;
      this.dt = dt; this.rng = rng;
      this.vol = rng.uniform() / this.k;
      this.hist = new Array(this.gateN).fill(Math.floor(this.vol * this.k));
      this.pulses = this.hist[0];
    }
    sample(qM3s) {
      const lpm = qM3s * 60000;
      const qEff = lpm < this.cutoff ? 0 : lpm * this.gain * (1 + this.rep * this.rng.normal());
      this.vol += qEff / 60 * this.dt;
      const c = Math.floor(this.vol * this.k);
      const old = this.hist.shift(); this.hist.push(c); this.pulses = c;
      return (c - old) / this.k / this.gate * 60;
    }
  }

  function nominalHydraulics(cfg) {
    return Object.assign({}, cfg.derived.nominal_hydraulics);
  }

  // ---------------- plant (mirror of plant.py) ----------------
  class Plant {
    constructor(cfg, seed) {
      const rng = new RNG(seed);
      this.cfg = cfg; this.rng = rng;
      this.dt = 1 / cfg.sim.sample_rate_hz;
      const hp = nominalHydraulics(cfg), u = cfg.plant_uncertainty;
      hp.pump_shutoff *= 1 + rng.normal(0, u.pump_shutoff_sigma_pct / 100);
      hp.roughness *= Math.exp(rng.normal(0, u.roughness_log_sigma));
      hp.valve_kv_max *= 1 + rng.normal(0, u.valve_kv_sigma_pct / 100);
      hp.valve_rangeability *= 1 + rng.normal(0, u.valve_rangeability_sigma_pct / 100);
      this.valveOffset = rng.normal(0, u.valve_position_offset_sigma_pct / 100);
      this.valveRepeat = u.valve_repeatability_pct / 100;
      this.moveErr = 0; this.lastValveCmd = null;
      this.hp = hp;
      const p = cfg.pump;
      this.tauUp = p.spinup_tau_s; this.tauDn = p.coastdown_tau_s; this.runThresh = p.running_speed_threshold;
      this.slew = cfg.valve.slew_pct_per_s / 100 * this.dt;
      this.tauH = cfg.hydraulics.lag_tau_s;
      this.t = 0; this.speed = 0; this.valve = null; this.lag = [0, 0, 0];
      const adc = new ADS1115(cfg, rng);
      this.pt1 = new PressureTransducer(cfg, rng, adc);
      this.pt2 = new PressureTransducer(cfg, rng, adc);
      this.ft = new PulseFlowMeter(cfg, rng, this.dt);
      this.leak = null; // {diameter_mm, x_m, onset_s, ramp_s}
    }
    injectLeak(diameterMm, xM, rampS = 2) {
      this.leak = { diameter_mm: diameterMm, x_m: xM, onset_s: this.t, ramp_s: rampS };
    }
    repairLeak() { this.leak = null; }
    leakArea() {
      if (!this.leak) return 0;
      const L = this.leak, a = Math.PI * Math.pow(L.diameter_mm / 1000, 2) / 4;
      const frac = Math.min(Math.max((this.t - L.onset_s) / Math.max(L.ramp_s, 1e-9), 0), 1);
      return this.t >= L.onset_s ? a * frac : 0;
    }
    step(pumpCmd, valveCmdPct) {
      const dt = this.dt, vc = valveCmdPct / 100;
      if (this.valve === null) this.valve = Math.min(Math.max(vc + this.valveOffset, 0), 1);
      const aUp = 1 - Math.exp(-dt / this.tauUp), aDn = 1 - Math.exp(-dt / this.tauDn);
      this.speed += (pumpCmd > this.speed ? aUp : aDn) * (pumpCmd - this.speed);
      if (this.lastValveCmd !== null && vc !== this.lastValveCmd) this.moveErr = this.rng.normal(0, this.valveRepeat);
      this.lastValveCmd = vc;
      const vt = Math.min(Math.max(vc + this.valveOffset + this.moveErr, 0), 1);
      this.valve += Math.min(Math.max(vt - this.valve, -this.slew), this.slew);
      this.t += dt;
      const area = this.leakArea();
      const sol = solveSteady(this.speed, this.valve, area, this.leak ? this.leak.x_m : 0, this.hp);
      const aH = 1 - Math.exp(-dt / this.tauH);
      const tg = [sol.q_in, sol.p1, sol.p2];
      for (let i = 0; i < 3; i++) this.lag[i] += aH * (tg[i] - this.lag[i]);
      const s1 = this.pt1.sample(this.lag[1], this.t, this.speed);
      const s2 = this.pt2.sample(this.lag[2], this.t, this.speed);
      const ft = this.ft.sample(this.lag[0]);
      return {
        t: this.t, pump_cmd: pumpCmd ? 1 : 0,
        pump_running: this.speed >= this.runThresh ? 1 : 0,
        valve_cmd_pct: valveCmdPct,
        PT1_psi: s1.psi, PT2_psi: s2.psi, FT_lpm: ft,
        PT1_raw: s1.raw, PT2_raw: s2.raw, FT_pulses: this.ft.pulses,
        true_speed: this.speed, true_valve_pct: this.valve * 100,
        true_P1_psi: this.lag[1] / PSI, true_P2_psi: this.lag[2] / PSI,
        true_Qin_lpm: this.lag[0] * 60000, true_Qleak_lpm: sol.q_leak * 60000,
        leak_active: area > 0 ? 1 : 0,
      };
    }
  }

  const api = { PSI, RNG, frictionFactor, pipeDp, valveKv, solveSteady, Plant, nominalHydraulics };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.LeakSim = api;
})(typeof window !== "undefined" ? window : globalThis);
