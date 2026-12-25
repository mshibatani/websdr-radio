import array
import io
import wave

from fakes import adpcm_encode, sine

from internet_radio.audio import (
    ImaAdpcmDecoder,
    RingBuffer,
    WavRecorder,
    be16_to_le16,
    wav_bytes,
)


def _samples(pcm: bytes) -> list[int]:
    a = array.array("h")
    a.frombytes(pcm)
    return a.tolist()


def test_adpcm_decode_follows_signal_across_frames():
    original = sine(4096)
    state = [0, 0]
    decoder = ImaAdpcmDecoder()
    decoded: list[int] = []
    # フレームをまたいでも状態が引き継がれること
    for i in range(0, len(original), 512):
        decoded += _samples(decoder.decode(adpcm_encode(original[i : i + 512], state)))
    assert len(decoded) == len(original)
    # 立ち上がりの後は元の波形によく追従する
    err = max(abs(a - b) for a, b in zip(original[256:], decoded[256:]))
    assert err < 800


def test_be16_to_le16():
    assert be16_to_le16(b"\x01\x02\xff\xfe") == b"\x02\x01\xfe\xff"
    assert be16_to_le16(b"\x01\x02\x03") == b"\x02\x01"  # 端数は捨てる


def test_ring_buffer_keeps_only_recent_audio():
    ring = RingBuffer(sample_rate=100, max_seconds=1)  # 200バイトまで
    for i in range(10):
        ring.append(bytes([i]) * 50)
    assert 200 <= len(ring) < 250
    tail = ring.tail(120)
    assert tail == bytes([7]) * 20 + bytes([8]) * 50 + bytes([9]) * 50


def test_ring_buffer_returns_what_it_has():
    # E6: 足りなければあるだけ返す
    ring = RingBuffer(sample_rate=100, max_seconds=10)
    ring.append(b"\x01\x00" * 10)
    assert ring.last_seconds(5, 100) == b"\x01\x00" * 10
    assert RingBuffer(100).last_seconds(1, 100) == b""


def test_wav_bytes_header():
    data = wav_bytes(b"\x00\x00" * 100, 12001.135)
    with wave.open(io.BytesIO(data)) as w:
        assert w.getframerate() == 12001
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getnframes() == 100


def test_wav_recorder(tmp_path):
    rec = WavRecorder(tmp_path / "sub" / "a.wav", 12000)
    rec.write(b"\x01\x00" * 6000)
    assert rec.seconds == 0.5
    rec.close()
    with wave.open(str(tmp_path / "sub" / "a.wav")) as w:
        assert w.getnframes() == 6000
