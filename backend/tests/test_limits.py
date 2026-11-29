"""Hostile or oversized media must be refused with a clear message, not crash the service or exhaust its memory."""
import io
import os
import struct
import tempfile
import zlib

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app import common
from app.dominance import model
from app.main import app

client = TestClient(app)


def _png_bomb(width, height):
    """A valid PNG a few hundred KB big that claims to be width x height pixels."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    z, row, out = zlib.compressobj(9), b"\x00" * (width + 1), bytearray()
    for _ in range(height):
        out += z.compress(row)
    out += z.flush()
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", bytes(out)) + chunk(b"IEND", b""))


def _avi(n_frames, w=64, h=64):
    path = os.path.join(tempfile.mkdtemp(), "v.avi")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (w, h))
    rng = np.random.default_rng(0)
    for _ in range(n_frames):
        vw.write(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
    vw.release()
    with open(path, "rb") as f:
        return f.read()


def _npz(**arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _predict(data, name):
    url = client.post("/uploads", files={"file": (name, io.BytesIO(data))}).json()["file_url"]
    return client.post("/dominance/predict", json={"videos": [{"file_url": url, "view": "RCA"}]})


def test_a_decompression_bomb_image_is_refused_with_a_clear_message():
    r = _predict(_png_bomb(12000, 12000), "bomb.png")
    assert r.status_code == 422


def test_a_video_with_too_many_frames_is_refused(monkeypatch):
    monkeypatch.setattr(common, "MAX_VIDEO_FRAMES", 5)
    r = _predict(_avi(12), "run.avi")
    assert r.status_code == 422 and "frames" in r.json()["detail"]


def test_videos_with_huge_frames_are_refused(monkeypatch):
    monkeypatch.setattr(common, "MAX_FRAME_PIXELS", 100)
    r = _predict(_avi(5), "run.avi")
    assert r.status_code == 422 and "larger" in r.json()["detail"]


def test_an_npz_that_would_unpack_to_too_much_is_refused_before_it_is_loaded(monkeypatch):
    monkeypatch.setattr(model, "MAX_NPZ_BYTES", 1000)
    r = _predict(_npz(pixel_array=np.zeros((50, 64, 64), np.uint8)), "study.npz")
    assert r.status_code == 422 and "larger" in r.json()["detail"]


def test_an_npz_without_the_expected_array_is_refused():
    r = _predict(_npz(other=np.zeros((3, 8, 8), np.uint8)), "study.npz")
    assert r.status_code == 422 and "pixel_array" in r.json()["detail"]


def test_a_reasonable_npz_is_still_accepted(monkeypatch):
    monkeypatch.setattr(model, "_model_available", lambda: False)
    monkeypatch.setattr(model, "_session", None)
    assert _predict(_npz(pixel_array=np.zeros((20, 64, 64), np.uint8)), "study.npz").status_code == 200
