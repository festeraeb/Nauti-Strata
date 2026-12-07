"""Unit and protocol tests for cross-platform zero-copy Vision SHM IPC, capability fallback,
EXIF orientation parsing, and header-only image dimension inspection."""
import contextlib
import io
import os
import struct
import sys
import tempfile
import threading
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.server import Service, StrataEngine, Vision
from serve.server_parts import vision_shm as vshm

try:
    from PIL import Image
except ImportError:
    Image = None


def _build_exif_jpeg(endian: bytes, orientation: int) -> bytes:
    """Construct a minimal valid JPEG with APP1 Exif IFD0 Orientation tag (0x0112)."""
    end = "<" if endian == b"II" else ">"
    tiff = bytearray()
    tiff += endian
    tiff += struct.pack(end + "HI", 42, 8)
    tiff += struct.pack(end + "H", 1)
    val_field = struct.pack(end + "HH", orientation, 0)
    tiff += struct.pack(end + "HHI", 0x0112, 3, 1) + val_field
    tiff += struct.pack(end + "I", 0)
    app1_payload = b"Exif\x00\x00" + bytes(tiff)
    app1 = b"\xff\xe1" + struct.pack(">H", 2 + len(app1_payload)) + app1_payload
    sof0 = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, 200, 100, 1) + b"\x01\x11\x00"
    return b"\xff\xd8" + app1 + sof0 + b"\xff\xd9"


class TestFastImageParsing(unittest.TestCase):
    def test_jpeg_exif_rotated_little_and_big_endian(self):
        for endian in (b"II", b"MM"):
            for orient in (0, 1):
                data = _build_exif_jpeg(endian, orient)
                self.assertIs(Vision._jpeg_exif_rotated(data), False, (endian, orient))
            for orient in range(2, 9):
                data = _build_exif_jpeg(endian, orient)
                self.assertIs(Vision._jpeg_exif_rotated(data), True, (endian, orient))

    def test_jpeg_exif_rotated_no_exif_and_malformed(self):
        plain = b"\xff\xd8\xff\xc0\x00\x0b\x08\x00\x64\x00\x50\x01\x01\x11\x00\xff\xd9"
        self.assertIs(Vision._jpeg_exif_rotated(plain), False)
        self.assertIsNone(Vision._jpeg_exif_rotated(b"\x89PNG\r\n\x1a\n"))
        self.assertIsNone(Vision._jpeg_exif_rotated(b"\xff\xd8\xff\xe1\x00\x10Exif"))

    def test_image_size_fast_headers(self):
        png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 1234, 567) + b"\x08\x02\x00\x00\x00"
        self.assertEqual(Vision._image_size_fast(png), (1234, 567))
        self.assertEqual(Vision._image_size_fast(b"GIF89a" + struct.pack("<HH", 320, 240)), (320, 240))
        self.assertEqual(Vision._image_size_fast(b"GIF87a" + struct.pack("<HH", 64, 32)), (64, 32))
        bmp40 = b"BM" + b"\x00" * 12 + struct.pack("<Iii", 40, 800, -600)
        self.assertEqual(Vision._image_size_fast(bmp40), (800, 600))
        bmp12 = b"BM" + b"\x00" * 12 + struct.pack("<IHH", 12, 400, 300) + b"\x00" * 4
        self.assertEqual(Vision._image_size_fast(bmp12), (400, 300))
        jpg = _build_exif_jpeg(b"II", 1)
        self.assertEqual(Vision._image_size_fast(jpg), (100, 200))
        self.assertIsNone(Vision._image_size_fast(b"RIFF\x00\x00\x00\x00WEBP"))

    def test_normalize_works_without_pillow_for_standard_headers(self):
        png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 800, 600) + b"\x08\x02\x00\x00\x00"
        jpg = _build_exif_jpeg(b"MM", 1)
        with mock.patch.dict(sys.modules, {"PIL": None, "PIL.Image": None}):
            self.assertIs(Vision.normalize(png, (1024, 1024)), png)
            self.assertIs(Vision.normalize(jpg, (1024, 1024)), jpg)

    @unittest.skipIf(Image is None, "Pillow is not installed")
    def test_pillow_exif_parity(self):
        im = Image.new("RGB", (64, 48), (10, 20, 30))
        for orient in range(1, 9):
            out = io.BytesIO()
            exif = Image.Exif()
            exif[0x0112] = orient
            im.save(out, format="JPEG", exif=exif)
            raw = out.getvalue()
            self.assertEqual(Vision._jpeg_exif_rotated(raw), orient != 1, f"orientation={orient}")


class _FakeShmEntry:
    """In-memory stand-in for VisionShmEntry verifying refcount/evict/read_bytes semantics."""

    def __init__(self, name: str, data: bytes, key16: str, tokens: int):
        self.name = name
        self._data = data
        self.nbytes = len(data)
        self.key16 = key16
        self.tokens = tokens
        self.refcount = 0
        self.evicted = False
        self.closed = False

    def retain(self) -> None:
        assert not self.closed
        self.refcount += 1

    def release(self) -> None:
        if self.refcount > 0:
            self.refcount -= 1
        if self.evicted and self.refcount == 0:
            self.close()

    def mark_evicted(self) -> None:
        self.evicted = True
        if self.refcount == 0:
            self.close()

    def close(self) -> None:
        self.closed = True

    def read_bytes(self) -> bytes:
        assert not self.closed
        return self._data


class TestVisionShmHelpers(unittest.TestCase):
    def test_next_shm_name_length_and_uniqueness(self):
        n1 = vshm.next_shm_name("sv")
        n2 = vshm.next_shm_name("sv_in")
        self.assertNotEqual(n1, n2)
        if os.name == "nt":
            self.assertTrue(n1.startswith("Local\\sv_"))
            self.assertTrue(n2.startswith("Local\\sv_in_"))
        else:
            self.assertTrue(n1.startswith("/sv_"))
            self.assertLessEqual(len(n1), 30)
            self.assertLessEqual(len(n2), 30)

    def test_shm_ref_retain_release_and_eviction(self):
        e1 = _FakeShmEntry("sv_a", b"AAA", "0123456789abcdef", 10)
        e2 = _FakeShmEntry("sv_b", b"BBBB", "fedcba9876543210", 20)
        ref = vshm.VisionShmRef([e1, e2])
        self.assertEqual(str(ref), "shm:sv_a:3,sv_b:4")
        self.assertEqual(e1.refcount, 1)
        self.assertEqual(e2.refcount, 1)

        e1.mark_evicted()
        self.assertFalse(e1.closed)
        ref.release()
        ref.release()
        self.assertTrue(e1.closed)
        self.assertFalse(e2.closed)
        self.assertEqual(e2.refcount, 0)

    def test_write_mixed_temporary(self):
        e = _FakeShmEntry("sv_mix", b"SVE1_PART1_", "aaaaaaaaaaaaaaaa", 4)
        with tempfile.TemporaryDirectory() as td:
            p2 = Path(td) / "part2.sve"
            p2.write_bytes(b"SVE1_PART2")
            out = Path(td) / "combined.sve"
            with mock.patch.object(vshm, "VisionShmEntry", _FakeShmEntry):
                vshm.write_mixed_temporary(out, [e, p2])
            self.assertEqual(out.read_bytes(), b"SVE1_PART1_SVE1_PART2")


class TestVisionLifecycleAndPrepare(unittest.TestCase):
    def test_format_gen_line_with_and_without_embeddings(self):
        self.assertEqual(
            StrataEngine._format_gen_line("GEN", 64, " seed=1", [10, 20]),
            "GEN 64 seed=1 10,20",
        )
        self.assertEqual(
            StrataEngine._format_gen_line(
                "GEN", 32, " image_pad=100 img_keys=abcd", [1, 2], embeddings="shm:/sv_1:64", slot=3,
            ),
            "GENI 3 32 image_pad=100 img_keys=abcd shm:/sv_1:64 1,2",
        )
        self.assertEqual(
            StrataEngine._format_gen_line(
                "BGEN", 16, " img_keys=aa,bb", [5, 6], embeddings="shm:/a:10,/b:20", slot=2,
            ),
            "BGENI 2 16 img_keys=aa,bb shm:/a:10,/b:20 5,6",
        )

    def test_vision_close_preserves_cache_while_shutdown_evicts(self):
        with tempfile.TemporaryDirectory() as td:
            v = Vision.__new__(Vision)
            v.lock = threading.Lock()
            v.proc = None
            v.error = None
            v.supports_shm = True
            v._in_shm = mock.MagicMock()
            e1 = _FakeShmEntry("sv_keep", b"1234", "1111222233334444", 8)
            v.cache = OrderedDict([("k1", (e1, 8))])
            v.dir = Path(td)

            # close() (called on unload) must keep cache entries intact
            v.close()
            self.assertFalse(e1.evicted)
            self.assertFalse(e1.closed)
            self.assertIn("k1", v.cache)

            # shutdown() must close _in_shm and evict cache entries
            with mock.patch("serve.server.VisionShmEntry", _FakeShmEntry):
                v.shutdown()
            self.assertTrue(e1.evicted)
            self.assertTrue(e1.closed)
            self.assertEqual(len(v.cache), 0)

    def test_service_prepare_zero_copy_vs_fallback(self):
        v = Vision.__new__(Vision)
        v.supports_shm = True
        v.max_size = None
        e1 = _FakeShmEntry("Local\\sv_1", b"SVE_DATA_1", "1111222233334444", 16)
        e2 = _FakeShmEntry("Local\\sv_2", b"SVE_DATA_2", "5555666677778888", 16)

        with tempfile.TemporaryDirectory() as td:
            v.dir = Path(td)
            v.all_cached = lambda imgs: True
            v.encode_all = lambda imgs, cancel=None: [(e1, 4), (e2, 4)]

            svc = Service.__new__(Service)
            svc.vision = v
            svc.mcp = None
            svc.preserve_thinking = False
            svc.drop_oldest = False
            svc.truncate_middle = False
            svc.fit_max_tokens = True
            svc.hy4 = False
            svc.offline = True
            svc.image_marks = ("<|image_pad|>", "<|vision_start|>", None)
            svc.embeddings = threading.local()
            svc.warm_stop = threading.Event()
            svc._turn = lambda cancel=None: contextlib.nullcontext()
            svc._vision_up = lambda cancel=None: None
            svc._note_unreadable_tool_images = lambda msgs, cancel=None: {}
            svc.restore_reasoning = lambda msgs: msgs
            # Prompt with two images marked by <|vision_start|><|image_pad|>
            # Token ids: vision_start=101, image_pad=100, text=10, 20
            svc.encode_prompt = lambda msgs, tools, kw: [10, 101, 100, 101, 100, 20]
            svc.tok = SimpleNamespace(
                encode=lambda s, parse_special=False: (
                    [100] if s == "<|image_pad|>" else [101] if s == "<|vision_start|>" else [99]
                )
            )
            svc.engine = SimpleNamespace(info={"vision_shm": True}, max_context=4096)

            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": "data:image/png;base64,AAAA"},
                        {"type": "image", "source": "data:image/png;base64,BBBB"},
                    ],
                }
            ]

            # 1) Zero-copy path when engine.info["vision_shm"] is True
            with mock.patch("serve.server.VisionShmEntry", _FakeShmEntry), \
                 mock.patch.object(vshm, "VisionShmEntry", _FakeShmEntry), \
                 mock.patch("serve.server.write_temporary") as wt:
                ids, _, _ = svc.prepare(msgs, [], {}, 128)
                self.assertEqual(ids.count(100), 8)
                self.assertIsInstance(svc.embeddings.path, vshm.VisionShmRef)
                self.assertEqual(str(svc.embeddings.path), "shm:Local\\sv_1:10,Local\\sv_2:10")
                self.assertEqual(svc.embeddings.keys, ["1111222233334444", "5555666677778888"])
                wt.assert_not_called()
                svc.drop_embeddings()
                self.assertIsNone(svc.embeddings.path)
                self.assertEqual(e1.refcount, 0)
                self.assertEqual(e2.refcount, 0)

            # 2) Fallback path when engine does not advertise vision_shm (e.g. MockEngine / old binary)
            svc.engine.info = {}
            with mock.patch("serve.server.VisionShmEntry", _FakeShmEntry), \
                 mock.patch.object(vshm, "VisionShmEntry", _FakeShmEntry):
                ids2, _, _ = svc.prepare(msgs, [], {}, 128)
                self.assertEqual(ids2.count(100), 8)
                self.assertIsInstance(svc.embeddings.path, Path)
                self.assertEqual(svc.embeddings.path.read_bytes(), b"SVE_DATA_1SVE_DATA_2")
                self.assertEqual(svc.embeddings.keys, ["1111222233334444", "5555666677778888"])
                tmp_path = svc.embeddings.path
                svc.drop_embeddings()
                self.assertFalse(tmp_path.exists())


if __name__ == "__main__":
    unittest.main()
