import asyncio
import struct
import threading

import pytest

from leaksim.modbus_tcp import ModbusTcpServer, RegisterBank, handle_pdu

MODEL_OK = __import__("pathlib").Path(__file__).resolve().parent.parent.joinpath("models/detectors.joblib").exists()


def test_pdu_read_write_and_exceptions():
    bank = RegisterBank(16, writable_coils=[0, 1], writable_hr=[0, 1, 2])
    bank.ir[2:4] = [0x4248, 0x0000]  # 50.0 as float32
    r = handle_pdu(bank, bytes([4]) + struct.pack(">HH", 2, 2))
    assert r[:2] == bytes([4, 4]) and struct.unpack(">f", r[2:6])[0] == 50.0
    assert handle_pdu(bank, bytes([5]) + struct.pack(">HH", 1, 0xFF00)) == bytes([5]) + struct.pack(">HH", 1, 0xFF00)
    assert bank.co[1] == 1
    r = handle_pdu(bank, bytes([1]) + struct.pack(">HH", 0, 8))
    assert r == bytes([1, 1, 0b10])
    handle_pdu(bank, bytes([16]) + struct.pack(">HHB", 0, 3, 6) + struct.pack(">3H", 600, 150, 300))
    assert bank.hr[:3] == [600, 150, 300]
    assert handle_pdu(bank, bytes([6]) + struct.pack(">HH", 9, 1)) == bytes([0x86, 2])   # read-only
    assert handle_pdu(bank, bytes([3]) + struct.pack(">HH", 10, 10)) == bytes([0x83, 2])  # out of range
    assert handle_pdu(bank, bytes([3]) + struct.pack(">HH", 0, 0)) == bytes([0x83, 3])
    assert handle_pdu(bank, bytes([43, 14, 1, 0])) == bytes([0xAB, 1])                     # unsupported
    assert handle_pdu(bank, bytes([5]) + struct.pack(">HH", 0, 0x1234)) == bytes([0x85, 3])


@pytest.mark.skipif(not MODEL_OK, reason="run scripts/train_evaluate.py first")
def test_live_server_with_pymodbus_client(cfg):
    from pymodbus.client import ModbusTcpClient

    from leaksim.modbus_server import RigModbus

    srv = RigModbus(cfg, seed=7)
    for _ in range(300):  # 30 s of simulated time: pump started and detectors armed
        srv.scan()
    loop = asyncio.new_event_loop()
    tcp = ModbusTcpServer(srv.bank, "127.0.0.1", 0)
    server = loop.run_until_complete(tcp.start())
    port = server.sockets[0].getsockname()[1]
    th = threading.Thread(target=loop.run_forever, daemon=True)
    th.start()
    try:
        c = ModbusTcpClient("127.0.0.1", port=port)
        assert c.connect()
        ir = c.read_input_registers(0, count=19, device_id=1).registers
        pt1 = struct.unpack(">f", struct.pack(">HH", *ir[0:2]))[0]
        assert 40 < pt1 < 75 and ir[12] == round(pt1 * 100)
        di = c.read_discrete_inputs(0, count=7, device_id=1).bits
        assert di[0] and di[5]  # pump running, simulated-data flag
        # inject a 3 mm leak over Modbus, then run the scan loop
        c.write_registers(1, [300, 250], device_id=1)
        c.write_coil(1, True, device_id=1)
        for _ in range(150):
            srv.scan()
        assert srv.rig.leak is not None and srv.rig.leak[0] == 3.0
        assert not c.read_coils(1, count=1, device_id=1).bits[0]  # auto-reset
        di = c.read_discrete_inputs(0, count=7, device_id=1).bits
        assert di[6]                      # ground-truth leak flag
        assert di[1] or di[2]             # at least one detector alarmed on a 3 mm leak
        c.write_coil(0, False, device_id=1)
        for _ in range(100):
            srv.scan()
        assert not c.read_discrete_inputs(0, count=1, device_id=1).bits[0]
        c.close()
    finally:
        async def shutdown():
            server.close()
            await server.wait_closed()
            for t in asyncio.all_tasks():
                if t is not asyncio.current_task():
                    t.cancel()
        asyncio.run_coroutine_threadsafe(shutdown(), loop).result(5)
        loop.call_soon_threadsafe(loop.stop)
        th.join(2)
        loop.close()
