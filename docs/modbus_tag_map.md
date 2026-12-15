# Modbus TCP tag map (simulated rig)

Generated from `leaksim/modbus_server.py` (`TAGS`). **All values are simulated.**

* Default endpoint: TCP port 5020 (see `config.yaml` → `modbus`). Any unit id is answered (single device); configure 1 in Ignition.
* Address = 0-based protocol address. Ignition (default one-based addressing) uses address + 1, e.g. protocol HR 0 → `HR1`.
* Float32 = two registers, high word first (big-endian, ABCD). In Ignition use the `IRF`/`HRF` prefixes (e.g. `[Rig]IRF1` for PT1_psi) with *Reverse Word Order* off.
* int16 values use `IR` with a signed type; uint16 scaled values use `IRUS`/`HRUS`.

| Table | Address | Ignition address | Tag | Type | Units | Access | Description |
|---|---|---|---|---|---|---|---|
| IR | 0-1 | IRF1 | PT1_psi | float32 | psi | R | Pump discharge pressure (PT1) |
| IR | 2-3 | IRF3 | PT2_psi | float32 | psi | R | Line end pressure (PT2) |
| IR | 4-5 | IRF5 | FT_lpm | float32 | L/min | R | Pump discharge flow (FT) |
| IR | 6-7 | IRF7 | ML_leak_probability | float32 | 0..1 | R | ML model leak probability |
| IR | 8-9 | IRF9 | sim_time_s | float32 | s | R | Simulation clock since rig reset |
| IR | 10 | IR11 | PT1_raw | int16 | ADS1115 code | R | Raw ADC code, PT1 channel |
| IR | 11 | IR12 | PT2_raw | int16 | ADS1115 code | R | Raw ADC code, PT2 channel |
| IR | 12 | IRUS13 | PT1_x100 | uint16 | psi x100 | R | PT1 scaled integer |
| IR | 13 | IRUS14 | PT2_x100 | uint16 | psi x100 | R | PT2 scaled integer |
| IR | 14 | IRUS15 | FT_x100 | uint16 | L/min x100 | R | FT scaled integer |
| IR | 15 | IRUS16 | ML_prob_x1000 | uint16 | x1000 | R | ML probability scaled integer |
| IR | 16 | IRUS17 | detector_state | uint16 | enum | R | 0 pump off, 1 settling, 2 capturing reference, 3 armed |
| IR | 17 | IRUS18 | heartbeat | uint16 | count | R | Increments every scan (wraps at 65535) |
| IR | 18 | IRUS19 | valve_sp_x10_readback | uint16 | % x10 | R | Valve setpoint in use |
| IR | 30-31 | IRF31 | SIM_true_leak_lpm | float32 | L/min | R | SIMULATION GROUND TRUTH: actual leak flow (not measurable on a real rig) |
| DI | 0 | DI1 | pump_running | bool |  | R | Pump run feedback |
| DI | 1 | DI2 | alarm_leak_threshold | bool |  | R | Leak alarm, threshold baseline |
| DI | 2 | DI3 | alarm_leak_ml | bool |  | R | Leak alarm, ML model |
| DI | 3 | DI4 | alarm_leak_any | bool |  | R | Either leak alarm |
| DI | 4 | DI5 | calibrated | bool |  | R | Commissioning calibration captured |
| DI | 5 | DI6 | simulated_data | bool |  | R | Always 1: all values are simulated |
| DI | 6 | DI7 | SIM_leak_present | bool |  | R | SIMULATION GROUND TRUTH: a leak is injected |
| CO | 0 | C1 | pump_cmd | bool |  | RW | Pump run command (1 = run) |
| CO | 1 | C2 | inject_leak | bool |  | W | Write 1 to inject a leak using HR1/HR2 (auto-resets) |
| CO | 2 | C3 | repair_leak | bool |  | W | Write 1 to remove the leak (auto-resets) |
| CO | 3 | C4 | reset_rig | bool |  | W | Write 1 for a new simulated rig instance (auto-resets) |
| HR | 0 | HRUS1 | valve_sp_x10 | uint16 | % x10 | RW | Outlet valve setpoint, 0-1000 (e.g. 600 = 60.0 %) |
| HR | 1 | HRUS2 | leak_diameter_x100 | uint16 | mm x100 | RW | Leak orifice for next injection (150 = 1.5 mm) |
| HR | 2 | HRUS3 | leak_position_x10 | uint16 | m x10 | RW | Leak distance from pump for next injection (300 = 30.0 m) |

## Connecting Ignition (not tested against a live Ignition gateway here)

1. Start the server: `python -m leaksim.modbus_server --port 5020`.
2. Gateway → Config → OPC UA → Device Connections → Create new device → *Modbus TCP*. Hostname = machine running the server, Port = 5020.
3. Leave *Zero Based Addressing* unchecked (default) and *Reverse Word Order* unchecked, so the Ignition addresses in the table above apply as written.
4. Create OPC tags with item paths like `ns=1;s=[Rig]IRF1` (PT1_psi), `ns=1;s=[Rig]DI3` (alarm_leak_ml), `ns=1;s=[Rig]HRUS1` (valve setpoint x10), `ns=1;s=[Rig]C2` (inject leak).
5. Poll at 100-500 ms. `heartbeat` (IR17 / `IRUS18`) should increment every scan.

