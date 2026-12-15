"""Minimal, dependency-free Modbus TCP server (asyncio).

Why not pymodbus' server? Its datastore API is mid-migration (3.x context
classes are deprecated for v4 and no longer accept live updates), so a
~150-line implementation of the public Modbus TCP spec is more robust for a
process image that changes every scan. pymodbus is still used as an
independent *client* in the tests.

Supported function codes: 1, 2, 3, 4, 5, 6, 15, 16. Any unit id is
accepted (single device). Addresses are 0-based protocol addresses.
"""
from __future__ import annotations

import asyncio
import logging
import struct

log = logging.getLogger("leaksim.modbus_tcp")

ILLEGAL_FUNCTION, ILLEGAL_ADDRESS, ILLEGAL_VALUE = 1, 2, 3


class RegisterBank:
    """Process image: coils, discrete inputs, holding and input registers."""

    def __init__(self, size: int = 64, writable_coils=None, writable_hr=None):
        self.co = [0] * size
        self.di = [0] * size
        self.hr = [0] * size
        self.ir = [0] * size
        self.size = size
        self.writable_coils = set(writable_coils if writable_coils is not None else range(size))
        self.writable_hr = set(writable_hr if writable_hr is not None else range(size))


def _pack_bits(bits) -> bytes:
    out = bytearray((len(bits) + 7) // 8)
    for i, b in enumerate(bits):
        if b:
            out[i // 8] |= 1 << (i % 8)
    return bytes(out)


def _unpack_bits(data: bytes, n: int) -> list[int]:
    return [(data[i // 8] >> (i % 8)) & 1 for i in range(n)]


def handle_pdu(bank: RegisterBank, pdu: bytes) -> bytes:
    """Process one request PDU and return the response PDU."""
    if not pdu:
        return bytes([0x80, ILLEGAL_FUNCTION])
    fc = pdu[0]

    def exc(code):
        return bytes([fc | 0x80, code])

    try:
        if fc in (1, 2, 3, 4):
            start, qty = struct.unpack(">HH", pdu[1:5])
            limit = 2000 if fc in (1, 2) else 125
            if not 1 <= qty <= limit:
                return exc(ILLEGAL_VALUE)
            if start + qty > bank.size:
                return exc(ILLEGAL_ADDRESS)
            if fc in (1, 2):
                table = bank.co if fc == 1 else bank.di
                data = _pack_bits(table[start:start + qty])
                return bytes([fc, len(data)]) + data
            table = bank.hr if fc == 3 else bank.ir
            data = struct.pack(f">{qty}H", *[v & 0xFFFF for v in table[start:start + qty]])
            return bytes([fc, len(data)]) + data
        if fc == 5:
            addr, val = struct.unpack(">HH", pdu[1:5])
            if val not in (0x0000, 0xFF00):
                return exc(ILLEGAL_VALUE)
            if addr not in bank.writable_coils:
                return exc(ILLEGAL_ADDRESS)
            bank.co[addr] = 1 if val == 0xFF00 else 0
            return pdu[:5]
        if fc == 6:
            addr, val = struct.unpack(">HH", pdu[1:5])
            if addr not in bank.writable_hr:
                return exc(ILLEGAL_ADDRESS)
            bank.hr[addr] = val
            return pdu[:5]
        if fc == 15:
            start, qty, nbytes = struct.unpack(">HHB", pdu[1:6])
            if not 1 <= qty <= 1968 or nbytes != (qty + 7) // 8 or len(pdu) < 6 + nbytes:
                return exc(ILLEGAL_VALUE)
            if any(a not in bank.writable_coils for a in range(start, start + qty)):
                return exc(ILLEGAL_ADDRESS)
            bank.co[start:start + qty] = _unpack_bits(pdu[6:6 + nbytes], qty)
            return pdu[:5]
        if fc == 16:
            start, qty, nbytes = struct.unpack(">HHB", pdu[1:6])
            if not 1 <= qty <= 123 or nbytes != 2 * qty or len(pdu) < 6 + nbytes:
                return exc(ILLEGAL_VALUE)
            if any(a not in bank.writable_hr for a in range(start, start + qty)):
                return exc(ILLEGAL_ADDRESS)
            bank.hr[start:start + qty] = list(struct.unpack(f">{qty}H", pdu[6:6 + nbytes]))
            return pdu[:5]
    except struct.error:
        return exc(ILLEGAL_VALUE)
    return exc(ILLEGAL_FUNCTION)


class ModbusTcpServer:
    def __init__(self, bank: RegisterBank, host: str = "0.0.0.0", port: int = 5020):
        self.bank, self.host, self.port = bank, host, port
        self.server: asyncio.AbstractServer | None = None

    async def _client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        peer = writer.get_extra_info("peername")
        log.info("client connected %s", peer)
        try:
            while True:
                hdr = await reader.readexactly(7)
                tid, pid, length, unit = struct.unpack(">HHHB", hdr)
                if pid != 0 or not 2 <= length <= 254:
                    break
                pdu = await reader.readexactly(length - 1)
                resp = handle_pdu(self.bank, pdu)
                writer.write(struct.pack(">HHHB", tid, 0, len(resp) + 1, unit) + resp)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionResetError):
            pass
        finally:
            log.info("client disconnected %s", peer)
            writer.close()

    async def start(self):
        self.server = await asyncio.start_server(self._client, self.host, self.port)
        return self.server

    async def serve_forever(self):
        if self.server is None:
            await self.start()
        async with self.server:
            await self.server.serve_forever()
