"""アイコムのネットワーク方式で答える、偽の無線機。"""

import asyncio
import struct

RIG = 0xA4


class _Port(asyncio.DatagramProtocol):
    def __init__(self, radio, kind):
        self.radio, self.kind = radio, kind
        self.seq, self.sent, self.peer, self.you = 1, {}, None, 0
        self.disconnected = 0

    def connection_made(self, transport):
        self.transport = transport

    def send(self, packet, lose=False):
        packet = bytearray(packet)
        struct.pack_into("<IHHII", packet, 0, len(packet), 0, self.seq & 0xFFFF, 99, self.you)
        self.sent[self.seq & 0xFFFF] = bytes(packet)
        self.seq += 1
        if not lose:
            self.transport.sendto(bytes(packet), self.peer)

    def datagram_received(self, data, addr):
        self.peer = addr
        kind, seq, self.you = struct.unpack_from("<HHI", data, 4)
        if kind in (3, 6) and not self.radio.silent:
            self.transport.sendto(struct.pack("<IHHII", 16, 4 if kind == 3 else 6, 0, 99, self.you), addr)
        elif kind == 1 and self.radio.resends and seq in self.sent:
            self.transport.sendto(self.sent[seq], addr)
        elif kind == 5:
            self.disconnected += 1
        elif kind == 0 and len(data) > 16:
            getattr(self.radio, f"on_{self.kind}")(self, data)


class FakeIcom:
    def __init__(self):
        self.silent, self.resends = False, True
        self.login_error = self.status_error = 0
        self.freq_khz, self.mode, self.filter, self.pitch, self.meter = 7014.0, 0x03, 0x09, 128, 120
        self.switches = {0x10: 0, 0x11: 0}
        self.civ_seen, self.tokens, self.tx_enable, self.sound_seen = [], [], None, []

    async def __aenter__(self):
        loop = asyncio.get_running_loop()
        for base in range(52000, 60000, 7):
            made = []
            try:
                for i, kind in enumerate(("ctrl", "civ", "sound")):
                    t, p = await loop.create_datagram_endpoint(
                        lambda kind=kind: _Port(self, kind), local_addr=("127.0.0.1", base + i)
                    )
                    made.append(p)
                break
            except OSError:
                for p in made:
                    p.transport.close()
        self.port = base
        self.ctrl, self.civ, self.sound = made
        return self

    async def __aexit__(self, *exc):
        for p in (self.ctrl, self.civ, self.sound):
            p.transport.close()

    def on_ctrl(self, port, data):
        if len(data) == 0x80:
            self.login = data
            reply = bytearray(0x60)
            struct.pack_into("<I", reply, 0x1C, 0xABCD)
            struct.pack_into("<I", reply, 0x30, self.login_error)
            port.send(reply)
        elif len(data) == 0x40:
            self.tokens.append(data[0x15])
            if data[0x15] == 2:
                about = bytearray(0x90)
                about[0x40:0x46] = b"IC-705"
                port.send(about)
        elif len(data) == 0x90:
            self.tx_enable = data[0x71]
            status = bytearray(0x50)
            struct.pack_into("<I", status, 0x30, self.status_error)
            if not self.status_error:
                struct.pack_into(">H", status, 0x42, self.port + 1)
                struct.pack_into(">H", status, 0x46, self.port + 2)
            port.send(status)

    def on_civ(self, port, data):
        if len(data) <= 0x16:
            return
        body = data[0x15:][4:-1]
        self.civ_seen.append(body.hex())
        if body == b"\x03":
            self.answer(b"\x03" + self.bcd(self.freq_khz))
        elif body == b"\x04":
            self.answer(bytes([0x04, self.mode, 1]))
        elif body == b"\x1a\x03":
            self.answer(b"\x1a\x03" + bytes([self.filter]))
        elif body in (b"\x14\x09", b"\x15\x02"):
            value = self.pitch if body[0] == 0x14 else self.meter
            self.answer(body + bytes.fromhex(f"{value:04d}"))
        elif body[0] == 0x27 and len(body) == 2:
            self.answer(body + bytes([self.switches[body[1]]]))
        elif body[0] == 0x27:
            self.switches[body[1]] = body[2]
            self.answer(b"\xfb")

    def on_sound(self, port, data):
        self.sound_seen.append(data)

    @staticmethod
    def bcd(khz):
        return bytes.fromhex(f"{round(khz * 1000):010d}")[::-1]

    def answer(self, body, to=0xE1):
        frame = b"\xfe\xfe" + bytes([to, RIG]) + body + b"\xfd"
        self.civ.send(bytes(0x10) + b"\xc1" + struct.pack("<H", len(frame)) + bytes(2) + frame)

    def wave(self, center, half, levels, mode=0, out=0):
        self.answer(b"\x27\x00\x00\x01\x01" + bytes([mode]) + self.bcd(center) + self.bcd(half) + bytes([out]) + levels)

    def play(self, value, lose=False):
        self.sound.send(bytes(0x18) + struct.pack("<h", value) * 320, lose)
