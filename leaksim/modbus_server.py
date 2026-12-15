"""Modbus TCP server exposing the simulated rig's tags (e.g. for Ignition).

Run:  python -m leaksim.modbus_server [--port 5020] [--seed 1]

The process runs the simulated rig in real time (10 Hz scan) and publishes
measurements, detector outputs and alarms. Writes from the client (pump
command, valve setpoint, leak injection) are applied on the next scan.
ALL VALUES ARE SIMULATED. The register map is in docs/modbus_tag_map.md and
in TAGS below (single source; the markdown is generated from it).

Addresses below are 0-based protocol addresses. In Ignition with default
(one-based) addressing, protocol address N is written as e.g. HR{N+1}.
Float32 values occupy two registers, high word first (big-endian, "ABCD").
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import struct

from .config import load_config
from .modbus_tcp import ModbusTcpServer, RegisterBank
from .streaming import STATE_CODES, RigRuntime

log = logging.getLogger("leaksim.modbus")

# (table, address, name, type, scale/units, access, description)
TAGS = [
    ("IR", 0, "PT1_psi", "float32", "psi", "R", "Pump discharge pressure (PT1)"),
    ("IR", 2, "PT2_psi", "float32", "psi", "R", "Line end pressure (PT2)"),
    ("IR", 4, "FT_lpm", "float32", "L/min", "R", "Pump discharge flow (FT)"),
    ("IR", 6, "ML_leak_probability", "float32", "0..1", "R", "ML model leak probability"),
    ("IR", 8, "sim_time_s", "float32", "s", "R", "Simulation clock since rig reset"),
    ("IR", 10, "PT1_raw", "int16", "ADS1115 code", "R", "Raw ADC code, PT1 channel"),
    ("IR", 11, "PT2_raw", "int16", "ADS1115 code", "R", "Raw ADC code, PT2 channel"),
    ("IR", 12, "PT1_x100", "uint16", "psi x100", "R", "PT1 scaled integer"),
    ("IR", 13, "PT2_x100", "uint16", "psi x100", "R", "PT2 scaled integer"),
    ("IR", 14, "FT_x100", "uint16", "L/min x100", "R", "FT scaled integer"),
    ("IR", 15, "ML_prob_x1000", "uint16", "x1000", "R", "ML probability scaled integer"),
    ("IR", 16, "detector_state", "uint16", "enum", "R", "0 pump off, 1 settling, 2 capturing reference, 3 armed"),
    ("IR", 17, "heartbeat", "uint16", "count", "R", "Increments every scan (wraps at 65535)"),
    ("IR", 18, "valve_sp_x10_readback", "uint16", "% x10", "R", "Valve setpoint in use"),
    ("IR", 30, "SIM_true_leak_lpm", "float32", "L/min", "R", "SIMULATION GROUND TRUTH: actual leak flow (not measurable on a real rig)"),
    ("DI", 0, "pump_running", "bool", "", "R", "Pump run feedback"),
    ("DI", 1, "alarm_leak_threshold", "bool", "", "R", "Leak alarm, threshold baseline"),
    ("DI", 2, "alarm_leak_ml", "bool", "", "R", "Leak alarm, ML model"),
    ("DI", 3, "alarm_leak_any", "bool", "", "R", "Either leak alarm"),
    ("DI", 4, "calibrated", "bool", "", "R", "Commissioning calibration captured"),
    ("DI", 5, "simulated_data", "bool", "", "R", "Always 1: all values are simulated"),
    ("DI", 6, "SIM_leak_present", "bool", "", "R", "SIMULATION GROUND TRUTH: a leak is injected"),
    ("CO", 0, "pump_cmd", "bool", "", "RW", "Pump run command (1 = run)"),
    ("CO", 1, "inject_leak", "bool", "", "W", "Write 1 to inject a leak using HR1/HR2 (auto-resets)"),
    ("CO", 2, "repair_leak", "bool", "", "W", "Write 1 to remove the leak (auto-resets)"),
    ("CO", 3, "reset_rig", "bool", "", "W", "Write 1 for a new simulated rig instance (auto-resets)"),
    ("HR", 0, "valve_sp_x10", "uint16", "% x10", "RW", "Outlet valve setpoint, 0-1000 (e.g. 600 = 60.0 %)"),
    ("HR", 1, "leak_diameter_x100", "uint16", "mm x100", "RW", "Leak orifice for next injection (150 = 1.5 mm)"),
    ("HR", 2, "leak_position_x10", "uint16", "m x10", "RW", "Leak distance from pump for next injection (300 = 30.0 m)"),
]

SIZE = 64


def f32(x: float) -> list[int]:
    hi, lo = struct.unpack(">HH", struct.pack(">f", float(x)))
    return [hi, lo]


def u16(x: float) -> int:
    return int(min(max(round(x), 0), 65535))


def i16(x: int) -> int:
    return int(x) & 0xFFFF


class RigModbus:
    def __init__(self, cfg: dict, seed: int = 1, unit_id: int | None = None):
        self.cfg = cfg
        self.unit = unit_id if unit_id is not None else cfg["modbus"]["unit_id"]
        self.rig = RigRuntime(cfg, seed=seed)
        self.bank = RegisterBank(
            SIZE,
            writable_coils=[a for t, a, *_r, acc, _d in TAGS if t == "CO" and "W" in acc],
            writable_hr=[a for t, a, *_r, acc, _d in TAGS if t == "HR" and "W" in acc])
        self.beat = 0
        self._set("CO", 0, [1])
        self._set("HR", 0, [600, 150, 300])

    def _table(self, table):
        return {"CO": self.bank.co, "DI": self.bank.di, "HR": self.bank.hr, "IR": self.bank.ir}[table]

    def _set(self, table, addr, values):
        values = list(values)
        self._table(table)[addr:addr + len(values)] = values

    def _get(self, table, addr, count=1):
        return self._table(table)[addr:addr + count]

    def apply_writes(self):
        rig = self.rig
        rig.pump_cmd = 1 if self._get("CO", 0)[0] else 0
        rig.valve_sp = min(max(self._get("HR", 0)[0] / 10.0, 0.0), 100.0)
        if self._get("CO", 1)[0]:
            d, x = self._get("HR", 1, 2)
            rig.inject_leak(d / 100.0, min(max(x / 10.0, 0.0), self.cfg["pipe"]["length_m"]))
            log.info("leak injected: %.2f mm at %.1f m (simulated)", d / 100.0, x / 10.0)
            self._set("CO", 1, [0])
        if self._get("CO", 2)[0]:
            rig.repair_leak(); log.info("leak repaired"); self._set("CO", 2, [0])
        if self._get("CO", 3)[0]:
            rig.reset(); log.info("rig reset, seed %s", rig.seed); self._set("CO", 3, [0])

    def publish(self, s: dict):
        self.beat = (self.beat + 1) % 65536
        ir = (f32(s["PT1_psi"]) + f32(s["PT2_psi"]) + f32(s["FT_lpm"]) + f32(s["ml_proba"]) + f32(s["t"]) +
              [i16(s["PT1_raw"]), i16(s["PT2_raw"]),
               u16(s["PT1_psi"] * 100), u16(s["PT2_psi"] * 100), u16(s["FT_lpm"] * 100),
               u16(s["ml_proba"] * 1000), STATE_CODES[s["detector_state"]], self.beat,
               u16(self.rig.valve_sp * 10)])
        self._set("IR", 0, ir)
        self._set("IR", 30, f32(s["true_Qleak_lpm"]))
        a_t, a_m = bool(s["alarm_threshold"]), bool(s["alarm_ml"])
        self._set("DI", 0, [int(s["pump_running"]), int(a_t), int(a_m), int(a_t or a_m),
                            int(s["calibrated"]), 1, int(self.rig.leak is not None)])

    def scan(self):
        self.apply_writes()
        s = self.rig.step()
        self.publish(s)
        return s

    async def run_loop(self):
        dt = self.rig.dt
        loop = asyncio.get_running_loop()
        nxt = loop.time()
        while True:
            self.scan()
            nxt += dt
            await asyncio.sleep(max(0.0, nxt - loop.time()))


def tag_map_markdown() -> str:
    lines = ["# Modbus TCP tag map (simulated rig)", "",
             "Generated from `leaksim/modbus_server.py` (`TAGS`). **All values are simulated.**", "",
             "* Default endpoint: TCP port 5020 (see `config.yaml` → `modbus`). Any unit id is answered (single device); configure 1 in Ignition.",
             "* Address = 0-based protocol address. Ignition (default one-based addressing) "
             "uses address + 1, e.g. protocol HR 0 → `HR1`.",
             "* Float32 = two registers, high word first (big-endian, ABCD). In Ignition use the "
             "`IRF`/`HRF` prefixes (e.g. `[Rig]IRF1` for PT1_psi) with *Reverse Word Order* off.",
             "* int16 values use `IR` with a signed type; uint16 scaled values use `IRUS`/`HRUS`.", "",
             "| Table | Address | Ignition address | Tag | Type | Units | Access | Description |",
             "|---|---|---|---|---|---|---|---|"]
    prefix = {"IR": "IR", "HR": "HR", "DI": "DI", "CO": "C"}
    for t, a, name, typ, units, acc, desc in TAGS:
        p = prefix[t] + ("F" if typ == "float32" and t in ("IR", "HR") else
                         "US" if typ == "uint16" else "")
        lines.append(f"| {t} | {a}{'-' + str(a + 1) if typ == 'float32' else ''} | {p}{a + 1} | "
                     f"{name} | {typ} | {units} | {acc} | {desc} |")
    lines += ["", "## Connecting Ignition (not tested against a live Ignition gateway here)", "",
              "1. Start the server: `python -m leaksim.modbus_server --port 5020`.",
              "2. Gateway → Config → OPC UA → Device Connections → Create new device → "
              "*Modbus TCP*. Hostname = machine running the server, Port = 5020.",
              "3. Leave *Zero Based Addressing* unchecked (default) and *Reverse Word Order* "
              "unchecked, so the Ignition addresses in the table above apply as written.",
              "4. Create OPC tags with item paths like `ns=1;s=[Rig]IRF1` (PT1_psi), "
              "`ns=1;s=[Rig]DI3` (alarm_leak_ml), `ns=1;s=[Rig]HRUS1` (valve setpoint x10), "
              "`ns=1;s=[Rig]C2` (inject leak).",
              "5. Poll at 100-500 ms. `heartbeat` (IR17 / `IRUS18`) should increment every scan.", ""]
    return "\n".join(lines) + "\n"


async def serve(host: str, port: int, seed: int):
    cfg = load_config()
    srv = RigModbus(cfg, seed=seed)
    log.info("SIMULATED rig on modbus tcp %s:%d (any unit id; seed %d)", host, port, seed)
    task = asyncio.create_task(srv.run_loop())
    try:
        await ModbusTcpServer(srv.bank, host, port).serve_forever()
    finally:
        task.cancel()


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default=cfg["modbus"]["host"])
    ap.add_argument("--port", type=int, default=cfg["modbus"]["port"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--write-tag-map", metavar="PATH", help="write the markdown tag map and exit")
    args = ap.parse_args()
    if args.write_tag_map:
        with open(args.write_tag_map, "w") as fh:
            fh.write(tag_map_markdown())
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    asyncio.run(serve(args.host, args.port, args.seed))


if __name__ == "__main__":
    main()
