"""Test the private clipboard bridge and Windows ownership using memory-only fakes."""
import ctypes
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request
from PIL import Image
from test_preferences import module


def picture(mode="RGBA", size=(3, 2), colour=(10, 20, 30, 0), **options):
    """A PNG whose first pixel is red, the others `colour`, transparent by default."""
    image = Image.new(mode, size, colour)
    image.putpixel((0, 0), (255, 0, 0, 255)[:len(image.getbands())])
    stream = io.BytesIO()
    image.save(stream, "PNG", dpi=(300, 300), **options)
    return stream.getvalue()


class Kernel:
    def __init__(self):
        self.buffers, self.freed = {}, []
    def GlobalAlloc(self, flags, size):
        handle = len(self.buffers) + 10
        self.buffers[handle] = ctypes.create_string_buffer(size)
        return handle
    def GlobalLock(self, handle):
        return ctypes.addressof(self.buffers[handle]) if handle in self.buffers else 0
    def GlobalUnlock(self, handle):
        return 1
    def GlobalSize(self, handle):
        return ctypes.sizeof(self.buffers[handle]) if handle in self.buffers else 0
    def GlobalFree(self, handle):
        self.freed.append(handle)


class User:
    def __init__(self, busy=False, wrong=False, full=False):
        self.busy, self.wrong, self.full, self.emptied, self.closed = busy, wrong, full, False, False
        self.owner, self.destroyed, self.held = None, None, {}
    def RegisterClipboardFormatW(self, name):
        return {"PNG": 49911}[name]
    def CreateWindowExW(self, *args):
        return 123
    def DestroyWindow(self, owner):
        self.destroyed = owner
        return 1
    def OpenClipboard(self, owner):
        self.owner = owner
        return not self.busy
    def CloseClipboard(self):
        self.closed = True
        return 1
    def EmptyClipboard(self):
        self.emptied = True
        return 1
    def SetClipboardData(self, kind, handle):
        if self.full and self.held:
            return 0
        self.held[kind] = handle
        return handle
    def GetClipboardData(self, kind):
        return 0 if self.wrong else self.held.get(kind, 0)


class NativeClipboardTests(unittest.TestCase):
    def clipboard(self, **options):
        result = object.__new__(module.WindowsClipboard)
        result.kernel, result.user = Kernel(), User(**options)
        return result

    def test_exact_unicode_and_newline_write_is_verified_before_unlocking(self):
        value = module.clipboard_bytes("科研资料\nvalue,4.5")
        clipboard = self.clipboard()
        self.assertTrue(clipboard.write(value))
        self.assertEqual(clipboard.user.owner, 123)
        self.assertTrue(clipboard.user.closed)
        self.assertEqual(clipboard.user.destroyed, 123)
        self.assertEqual(clipboard.kernel.freed, [])
        self.assertEqual(clipboard.kernel.buffers[10].raw, value)

    def test_busy_clipboard_is_never_cleared_and_untransferred_allocation_is_freed(self):
        clipboard = self.clipboard(busy=True)
        self.assertFalse(clipboard.write(module.clipboard_bytes("synthetic")))
        self.assertFalse(clipboard.user.emptied)
        self.assertEqual(clipboard.kernel.freed, [10])
        self.assertEqual(clipboard.user.destroyed, 123)

    def test_failed_readback_cannot_report_success_or_free_transferred_memory(self):
        clipboard = self.clipboard(wrong=True)
        self.assertFalse(clipboard.write(module.clipboard_bytes("synthetic")))
        self.assertTrue(clipboard.user.closed)
        self.assertEqual(clipboard.kernel.freed, [])

    def test_text_validation_rejects_embedded_nulls_surrogates_and_size_overflow(self):
        for value in (None, "a\0b", "\ud800", "x" * 65536):
            with self.subTest(value_type=type(value).__name__), self.assertRaises(ValueError):
                module.clipboard_bytes(value)


    def test_picture_is_offered_as_png_and_as_a_bitmap_on_white(self):
        png = picture()
        clipboard = self.clipboard()
        self.assertTrue(clipboard.write_image(png, module.clipboard_bitmap(png)))
        # The order in which programs are offered the formats.
        self.assertEqual(list(clipboard.user.held), [49911, 8])
        stored = {kind: clipboard.kernel.buffers[handle].raw for kind, handle in clipboard.user.held.items()}
        self.assertEqual(stored[49911], png)
        header = struct.unpack("<IiiHHIIiiII", stored[8][:40])
        # 24 bits, bottom up, at 300 dpi, which gives the size it is pasted at.
        self.assertEqual(header, (40, 3, 2, 1, 24, 0, 24, 11811, 11811, 0, 0))
        white, red = b"\xff\xff\xff", b"\0\0\xff"
        self.assertEqual(stored[8][40:], white * 3 + b"\0" * 3 + red + white * 2 + b"\0" * 3)
        self.assertEqual(clipboard.kernel.freed, [])

    def test_picture_that_cannot_be_placed_leaves_the_clipboard_or_reports_failure(self):
        png = picture()
        busy = self.clipboard(busy=True)
        self.assertFalse(busy.write_image(png, module.clipboard_bitmap(png)))
        self.assertFalse(busy.user.emptied)
        self.assertEqual(busy.kernel.freed, [10, 11])
        # The clipboard owns what it took; only the rest is freed.
        full = self.clipboard(full=True)
        self.assertFalse(full.write_image(png, module.clipboard_bitmap(png)))
        self.assertEqual(full.kernel.freed, [11])
        self.assertFalse(self.clipboard(wrong=True).write_image(png, module.clipboard_bitmap(png)))

    def test_only_a_whole_single_png_of_a_bounded_size_is_a_picture(self):
        png = picture()
        broken = bytearray(png); broken[len(png) // 2] ^= 0xFF
        jpeg = io.BytesIO(); Image.new("RGB", (3, 2)).save(jpeg, "JPEG")
        huge = png[:16] + struct.pack(">II", 100_000, 100_000) + png[24:]
        frames = picture(save_all=True, append_images=[Image.new("RGBA", (3, 2), "blue")])
        for name, value in {"empty": b"", "text": b"PNG", "jpeg": jpeg.getvalue(), "cut": png[:-20], "more after it": png + b"MZ",
                "broken": bytes(broken), "huge": huge, "animated": frames}.items():
            with self.subTest(name), self.assertRaises(ValueError):
                module.clipboard_bitmap(value)


class ClipboardHttpTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.target = Path(self.directory.name) / "preferences.json"
        self.service = module.Preferences(self.target, "http://127.0.0.1:42001", "test-profile")
        self.bridge = self.service.descriptor()

    def tearDown(self):
        self.service.close()
        self.directory.cleanup()

    def request(self, value=None, *, raw=None, path="/clipboard/write", origin=None, token=None, method="POST", kind="application/json"):
        headers = {"Content-Type": kind, "Origin": origin or self.service.origin,
            "X-LabViz-Desktop": token or self.bridge["token"]}
        data = raw if raw is not None else json.dumps({"text": "科研资料\nline 2"} if value is None else value).encode()
        request = urllib.request.Request(self.bridge["url"].removesuffix("/preferences") + path,
            data=data if method == "POST" else None, headers=headers, method=method)
        try:
            response = urllib.request.urlopen(request, timeout=4)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.status, dict(response.headers), json.load(response)

    def test_only_exact_origin_token_and_post_path_can_write(self):
        with patch.object(module, "write_clipboard_text", return_value=True) as write:
            status, headers, _ = self.request(origin="https://example.invalid")
            self.assertEqual(status, 403)
            self.assertNotIn("Access-Control-Allow-Origin", headers)
            self.assertEqual(self.request(token="wrong")[0], 403)
            self.assertEqual(self.request(path="/clipboard/write/extra")[0], 403)
            self.assertEqual(self.request(method="GET")[0], 403)
            write.assert_not_called()

    def test_success_and_busy_results_never_echo_or_persist_the_copied_text(self):
        with patch.object(module, "write_clipboard_text", return_value=True) as write:
            status, headers, result = self.request()
            self.assertEqual((status, result), (200, {"copied": True, "verified": True}))
            self.assertEqual(headers["Cache-Control"], "no-store")
            write.assert_called_once_with("科研资料\nline 2")
        with patch.object(module, "write_clipboard_text", return_value=False):
            self.assertEqual(self.request()[::2], (409, {"copied": False, "verified": False}))
        self.assertFalse(self.target.exists())
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    def test_bad_schema_text_and_oversized_bodies_never_reach_windows(self):
        with patch.object(module, "write_clipboard_text", return_value=True) as write:
            for value in ({"text": 1}, {"text": "a\0b"}, {"text": "x", "extra": True}, {"text": "x" * 65536}):
                self.assertEqual(self.request(value)[0], 400)
            self.assertEqual(self.request(raw=b"x" * (module.CLIPBOARD_BODY_LIMIT + 1))[0], 413)
            write.assert_not_called()

    def test_picture_takes_the_same_origin_and_token_and_a_png_only(self):
        png = picture()
        send = lambda raw=png, kind="image/png", **options: self.request(raw=raw, kind=kind, path="/clipboard/image", **options)
        with patch.object(module, "write_clipboard_image", return_value=True) as write:
            self.assertEqual(send(origin="https://example.invalid")[0], 403)
            self.assertEqual(send(token="wrong")[0], 403)
            self.assertEqual(send(kind="application/json")[0], 400)
            self.assertEqual(send(raw=b"not a picture")[0], 400)
            with patch.dict(module.CLIPBOARD, {"/clipboard/image": ("image/png", len(png) - 1, 2, module.copy_image)}):
                self.assertEqual(send()[0], 413)
            write.assert_not_called()
            self.assertEqual(send()[::2], (200, {"copied": True, "verified": True}))
            write.assert_called_once_with(png, module.clipboard_bitmap(png))
            write.return_value = False
            self.assertEqual(send()[::2], (409, {"copied": False, "verified": False}))
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
