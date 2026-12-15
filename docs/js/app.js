/* Dashboard controller: runs the simulated plant + detectors in the browser.
 * SIMULATED DATA ONLY - nothing here talks to hardware.
 */
(async function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const [cfg, model] = await Promise.all([
    fetch("config.json").then((r) => r.json()),
    fetch("model.json").then((r) => r.json()),
  ]);
  const D = window.LeakDetect, S = window.LeakSim;
  const dt = 1 / cfg.sim.sample_rate_hz;
  const HIST_S = 600, HIST_N = HIST_S * cfg.sim.sample_rate_hz;
  const L = cfg.pipe.length_m;

  let plant, fe, base, ml, hist, pumpCmd, valveSp, alarms, injected, seed;

  function newRig() {
    seed = (Math.random() * 2 ** 31) >>> 0;
    plant = new S.Plant(cfg, seed);
    fe = new D.FeatureEngine(cfg);
    base = new D.ThresholdBaseline(cfg);
    ml = new D.GBModel(model, cfg.derived.ml_threshold, cfg.derived.detection.persist_n);
    hist = [];
    alarms = new Map();
    injected = null;
    pumpCmd = 1; valveSp = Number($("valve-sp").value);
    $("seed").textContent = seed;
    $("journal").innerHTML = "";
    $("leak-info").innerHTML = "";
    log("New simulated rig instance (random calibration errors and as-built deviations). Pump start commanded.");
  }

  // ---------------- alarms (ISA-18.2 style states) ----------------
  const ALARM_DEFS = {
    LEAK_THR: { desc: "Leak suspected - threshold baseline", pri: 1 },
    LEAK_ML: { desc: "Leak suspected - ML model", pri: 1 },
    PT2_LO: { desc: "PT2 low pressure (< 10 psi)", pri: 2 },
    FT_LO: { desc: "FT low flow (< 5 L/min) with pump running", pri: 2 },
    PT1_HI: { desc: "PT1 high pressure (> 68 psi)", pri: 3 },
  };
  function setAlarm(tag, active, t) {
    const a = alarms.get(tag);
    if (active && (!a || a.state === "RTN")) {
      if (!a || a.state === "RTN") alarms.set(tag, { tag, t, state: "UNACK", acked: false });
      log(`${fmtT(t)} ALARM ${tag}: ${ALARM_DEFS[tag].desc}`);
    } else if (!active && a && a.state !== "RTN") {
      a.state = "RTN"; a.rtn = t;
      log(`${fmtT(t)} RTN   ${tag}`);
      if (a.acked) alarms.delete(tag);
    }
  }
  function ack(tag) {
    const a = alarms.get(tag); if (!a) return;
    a.acked = true;
    if (a.state === "RTN") alarms.delete(tag); else a.state = "ACK";
    log(`${fmtT(plant.t)} ACK   ${tag}`);
    renderAlarms();
  }
  function renderAlarms() {
    const rows = [...alarms.values()].sort((a, b) => ALARM_DEFS[a.tag].pri - ALARM_DEFS[b.tag].pri || b.t - a.t);
    $("alarm-body").innerHTML = rows.map((a) => {
      const cls = a.state === "UNACK" ? "a-unack" : a.state === "ACK" ? "a-ack" : "a-rtn";
      const st = a.state === "UNACK" ? "ACTIVE / UNACK" : a.state === "ACK" ? "ACTIVE / ACK" : "RTN / UNACK";
      return `<tr class="${cls}"><td>${fmtT(a.t)}</td><td>${a.tag}</td><td>${ALARM_DEFS[a.tag].desc}</td>` +
        `<td class="pri-${ALARM_DEFS[a.tag].pri}">${ALARM_DEFS[a.tag].pri}</td><td>${st}</td>` +
        `<td>${a.acked ? "" : `<button class="btn small" data-ack="${a.tag}">ACK</button>`}</td></tr>`;
    }).join("") || `<tr><td colspan="6" style="color:var(--dim)">No active alarms</td></tr>`;
  }
  $("alarm-body").addEventListener("click", (e) => { const t = e.target.dataset.ack; if (t) ack(t); });
  $("btn-ackall").onclick = () => [...alarms.keys()].forEach(ack);

  function log(msg) {
    const li = document.createElement("li"); li.textContent = msg;
    const j = $("journal"); j.prepend(li);
    while (j.children.length > 200) j.lastChild.remove();
  }
  const fmtT = (t) => `${t.toFixed(1)} s`;

  // ---------------- one scan ----------------
  function scan() {
    const s = plant.step(pumpCmd, valveSp);
    const o = fe.update(s);
    const b = base.update(o);
    const m = ml.update(o, fe.vector(o.f));
    const rec = { t: s.t, p1: s.PT1_psi, p2: s.PT2_psi, q: s.FT_lpm, p: m.p, b, ml: m.alarm,
      truth: s.leak_active, s, o };
    hist.push(rec); if (hist.length > HIST_N) hist.shift();

    setAlarm("LEAK_THR", b, s.t);
    setAlarm("LEAK_ML", m.alarm, s.t);
    setAlarm("PT2_LO", s.pump_running && o.ready && o.smoothed.p2 < 10, s.t);
    setAlarm("FT_LO", s.pump_running && o.ready && o.smoothed.q < 5, s.t);
    setAlarm("PT1_HI", o.smoothed.p1 > 68, s.t);

    if (injected) {
      for (const [k, on] of [["thr", b], ["ml", m.alarm]]) {
        if (on && injected[k] === null && s.leak_active) injected[k] = s.t - injected.t0;
      }
    }
    return rec;
  }

  // ---------------- rendering ----------------
  function render(rec) {
    const s = rec.s, o = rec.o;
    $("clock").textContent = fmtT(s.t);
    $("v-pt1").textContent = `${s.PT1_psi.toFixed(1)} psi`;
    $("v-pt2").textContent = `${s.PT2_psi.toFixed(1)} psi`;
    $("v-ft").textContent = `${s.FT_lpm.toFixed(1)} L/min`;
    $("v-valve").textContent = `${valveSp.toFixed(0)}%`;
    $("pump").classList.toggle("on", s.pump_running === 1);
    $("v-pump").textContent = s.pump_running ? "RUNNING" : (pumpCmd ? "STARTING" : "STOPPED");
    document.querySelectorAll(".pipe:not(.return)").forEach((p) => p.classList.toggle("flowing", s.FT_lpm > 1));
    const lm = $("leak-marker");
    if (plant.leak) {
      lm.style.display = ""; lm.setAttribute("transform", `translate(${200 + 440 * plant.leak.x_m / L},0)`);
      $("leak-label").textContent = `LEAK ${plant.leak.diameter_mm} mm (simulated)`;
    } else lm.style.display = "none";

    $("d-state").textContent = o.state;
    $("d-cal").textContent = o.calibrated ? "done (first steady state)" : "pending";
    $("d-ref").textContent = o.ref ? `${o.ref.p2.toFixed(2)} psi / ${o.ref.q.toFixed(2)} L/min` : "-";
    $("d-dev").textContent = o.f.ref_valid ? `${(100 * o.f.dQ_rel).toFixed(2)} % / ${o.f.dP2.toFixed(2)} psi` : "-";
    $("lamp-base").classList.toggle("on", rec.b);
    $("lamp-ml").classList.toggle("on", rec.ml);
    $("d-prob").textContent = rec.p.toFixed(3);
    $("pbar-fill").style.width = `${100 * rec.p}%`;
    $("pbar-thr").style.left = `${100 * cfg.derived.ml_threshold}%`;
    if (injected) {
      const f = (v) => v === null ? `<span class="bad">not yet</span>` : `<span class="good">${v.toFixed(1)} s</span>`;
      $("leak-info").innerHTML = `Injected ${injected.d} mm at ${injected.x} m, t=${fmtT(injected.t0)}.<br>` +
        `Detection delay: threshold ${f(injected.thr)}, ML ${f(injected.ml)}`;
    }
    renderAlarms();
    drawTrends();
  }

  function setupCanvas(c) {
    const r = window.devicePixelRatio || 1, w = c.clientWidth, h = Number(c.getAttribute("height"));
    if (c.width !== Math.round(w * r)) { c.width = Math.round(w * r); c.height = Math.round(h * r); c.style.height = h + "px"; }
    const g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
    return { g, w, h };
  }
  function drawTrends() {
    const win = Number($("trend-win").value);
    if (!hist.length) return;
    const tEnd = hist[hist.length - 1].t, tStart = tEnd - win;
    const data = hist.filter((r) => r.t >= tStart);
    const step = Math.max(1, Math.floor(data.length / 900));
    const pad = { l: 38, r: 38, t: 8, b: 18 };

    // trend 1: pressures + flow
    let { g, w, h } = setupCanvas($("trend1"));
    g.clearRect(0, 0, w, h);
    const X = (t) => pad.l + (w - pad.l - pad.r) * (t - tStart) / win;
    const pMax = 80, qMax = 60;
    const Yp = (v) => pad.t + (h - pad.t - pad.b) * (1 - v / pMax);
    const Yq = (v) => pad.t + (h - pad.t - pad.b) * (1 - v / qMax);
    shadeTruth(g, data, X, pad.t, h - pad.b);
    grid(g, w, h, pad, X, tStart, win, [0, 20, 40, 60, 80].map((v) => [Yp(v), v]), [0, 15, 30, 45, 60].map((v) => [Yq(v), v]));
    line(g, data, step, X, (r) => Yp(r.p1), getVar("--pt1"));
    line(g, data, step, X, (r) => Yp(r.p2), getVar("--pt2"));
    line(g, data, step, X, (r) => Yq(r.q), getVar("--ft"));

    // trend 2: ML probability
    ({ g, w, h } = setupCanvas($("trend2")));
    g.clearRect(0, 0, w, h);
    const Y2 = (v) => pad.t + (h - pad.t - pad.b) * (1 - v);
    shadeTruth(g, data, X, pad.t, h - pad.b);
    grid(g, w, h, pad, X, tStart, win, [0, 0.5, 1].map((v) => [Y2(v), v]), []);
    g.strokeStyle = "#fff"; g.setLineDash([4, 4]); g.beginPath();
    g.moveTo(pad.l, Y2(cfg.derived.ml_threshold)); g.lineTo(w - pad.r, Y2(cfg.derived.ml_threshold)); g.stroke(); g.setLineDash([]);
    line(g, data, step, X, (r) => Y2(r.p), getVar("--prob"));
  }
  const getVar = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  function shadeTruth(g, data, X, y0, y1) {
    g.fillStyle = "rgba(224,69,58,.18)";
    let s = null;
    for (const r of data) {
      if (r.truth && s === null) s = r.t;
      if (!r.truth && s !== null) { g.fillRect(X(s), y0, X(r.t) - X(s), y1 - y0); s = null; }
    }
    if (s !== null) g.fillRect(X(s), y0, X(data[data.length - 1].t) - X(s), y1 - y0);
  }
  function grid(g, w, h, pad, X, tStart, win, yl, yr) {
    g.strokeStyle = "#40464c"; g.fillStyle = "#9aa3ab"; g.font = "10px sans-serif"; g.lineWidth = 1;
    for (const [y, v] of yl) { g.beginPath(); g.moveTo(pad.l, y); g.lineTo(w - pad.r, y); g.stroke(); g.fillText(String(v), 4, y + 3); }
    for (const [y, v] of yr) g.fillText(String(v), w - pad.r + 6, y + 3);
    const dtick = win <= 60 ? 10 : win <= 180 ? 30 : 60;
    for (let t = Math.ceil(tStart / dtick) * dtick; t <= tStart + win; t += dtick) {
      if (t < 0) continue;
      const x = X(t); g.beginPath(); g.moveTo(x, pad.t); g.lineTo(x, h - pad.b); g.stroke();
      g.fillText(`${t}s`, x - 10, h - 4);
    }
  }
  function line(g, data, step, X, Y, color) {
    g.strokeStyle = color; g.lineWidth = 1.4; g.beginPath();
    for (let i = 0; i < data.length; i += step) {
      const r = data[i]; i === 0 ? g.moveTo(X(r.t), Y(r)) : g.lineTo(X(r.t), Y(r));
    }
    g.stroke();
  }

  // ---------------- controls ----------------
  $("btn-start").onclick = () => { pumpCmd = 1; log(`${fmtT(plant.t)} CMD  pump start`); };
  $("btn-stop").onclick = () => { pumpCmd = 0; log(`${fmtT(plant.t)} CMD  pump stop`); };
  $("valve-sp").oninput = (e) => { $("valve-sp-out").textContent = `${e.target.value}%`; };
  $("btn-valve").onclick = () => { valveSp = Number($("valve-sp").value); log(`${fmtT(plant.t)} CMD  valve SP ${valveSp}%`); };
  $("leak-pos").oninput = (e) => { $("leak-pos-out").textContent = `${e.target.value} m`; };
  $("btn-leak").onclick = () => {
    const d = Number($("leak-size").value), x = Number($("leak-pos").value);
    plant.injectLeak(d, x, 2.0);
    injected = { d, x, t0: plant.t, thr: null, ml: null };
    log(`${fmtT(plant.t)} TEST leak injected: ${d} mm orifice at ${x} m (simulated)`);
  };
  $("btn-repair").onclick = () => { plant.repairLeak(); injected = null; $("leak-info").innerHTML = ""; log(`${fmtT(plant.t)} TEST leak repaired`); };
  $("btn-reset").onclick = () => newRig();

  // ---------------- main loop ----------------
  newRig();
  setInterval(() => {
    const speed = Number($("speed").value);
    let rec = null;
    for (let i = 0; i < speed; i++) rec = scan();
    if (rec) render(rec);
  }, dt * 1000);
  window.__dashboard = { get plant() { return plant; }, get hist() { return hist; }, scan };
})();
