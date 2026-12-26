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

ROOT = Path(__file__).resolve().parents[1]


def picture(mode="RGBA", size=(3, 2), colour=(10, 20, 30, 0), **options):
    """A PNG whose first pixel is red, the others `colour`, transparent by default."""
    image = Image.new(mode, size, colour)
    image.putpixel((0, 0), (255, 0, 0, 255)[:len(image.getbands())])
    stream = io.BytesIO()
    image.save(stream, "PNG", dpi=(300, 300), **options)
    return stream.getvalue()


def sheet(rows, before="", styles='<Style ss:ID="s62"><NumberFormat ss:Format="0.0"/></Style>'):
    """A copied range as Excel 16 writes it."""
    return f"""<?xml version="1.0"?>{before}
<?mso-application progid="Excel.Sheet"?>
<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet"
 xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet">
 <Styles>{styles}</Styles>
 <Worksheet ss:Name="Sheet1">
  <Table ss:ExpandedColumnCount="3" ss:ExpandedRowCount="6" ss:DefaultRowHeight="13.8">
   <Column ss:Index="2" ss:Width="63"/>
{rows}
  </Table>
 </Worksheet>
</Workbook>
""".encode()


# "WT" over two columns; an empty row; a note on a cell; a date, a truth value and an error, which are no numbers.
RANGE = sheet("""   <Row><Cell ss:MergeAcross="1"><Data ss:Type="String">WT</Data></Cell><Cell><Data ss:Type="Number">2025</Data></Cell></Row>
   <Row>
    <Cell ss:StyleID="s62"><Data ss:Type="Number">4.123456</Data><Comment ss:Author="x"><ss:Data
      xmlns="http://www.w3.org/TR/REC-html40"><Font>7.7</Font></ss:Data></Comment></Cell>
    <Cell ss:Index="3" ss:Formula="=1/3"><Data ss:Type="Number">0.33333333333333331</Data></Cell>
   </Row>
   <Row ss:Index="4"><Cell><Data ss:Type="DateTime">2025-12-09T12:00:00.000</Data></Cell><Cell><Data ss:Type="Number">-1.2345E-5</Data></Cell></Row>
   <Row ss:Span="1"/>
   <Row><Cell><Data ss:Type="Boolean">1</Data></Cell><Cell><Data ss:Type="Error">#N/A</Data></Cell><Cell><Data ss:Type="Number">5</Data></Cell></Row>""")
NUMBERS = [[0, 2, "2025"], [1, 0, "4.123456"], [1, 2, "0.33333333333333331"], [3, 1, "-1.2345E-5"], [6, 2, "5"]]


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
        return {"PNG": 49911, "XML Spreadsheet": 49912}[name]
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

    def test_numbers_of_a_copied_range_keep_every_digit_and_their_place(self):
        self.assertEqual(module.SheetNumbers().read(RANGE), NUMBERS)
        self.assertEqual(module.SheetNumbers().read(sheet("")), [])
        entity = '<!DOCTYPE x [<!ENTITY a "9">]>'
        number = '<Row><Cell><Data ss:Type="Number">4&a;</Data></Cell></Row>'
        for name, value in {"document type": sheet(number, entity), "cut": RANGE[:-40], "no place": sheet('<Row ss:Index="x"/>'), "not XML": b"4.1",
                "unknown encoding": RANGE.replace(b'version="1.0"', b'version="1.0" encoding="foo"', 1)}.items():
            with self.subTest(name), self.assertRaises(ValueError):
                module.SheetNumbers().read(value)

    def test_numbers_shown_in_thousands_are_left_as_they_are_shown(self):
        """950.4 in the format 0.000, reads 0.950: its digits would be a thousand times what is shown."""
        cell = '<Cell{}><Data ss:Type="Number">{}</Data></Cell>'.format
        styles = "".join(f'<Style ss:ID="{name}"{more}>{f'<NumberFormat ss:Format="{shape}"/>' if shape else ""}</Style>' for name, more, shape in (
            ("k", "", "0.000,"), ("grouped", "", "#,##0.0"), ("M", "", "[&gt;=1000000]0.0,,&quot;M&quot;;0"), ("k2", ' ss:Parent="k"', ""), ("own", ' ss:Parent="k"', "0.0")))
        # Its own format counts, else that of its row, else that of its column.
        rows = ('<Column ss:Index="2" ss:Span="1" ss:StyleID="k"/>'
            + "<Row>" + cell("", 1) + cell("", 2) + cell(' ss:StyleID="grouped"', 3) + cell("", 4) + "</Row>"
            + "<Row>" + cell(' ss:StyleID="k"', 5) + cell(' ss:Index="4" ss:StyleID="M"', 6) + cell(' ss:StyleID="k2"', 7) + cell(' ss:StyleID="own"', 8) + "</Row>"
            + '<Row ss:StyleID="k">' + cell("", 9) + cell(' ss:StyleID="grouped"', 10) + "</Row>")
        self.assertEqual(module.SheetNumbers().read(sheet(rows, styles=styles)), [[0, 0, "1"], [0, 2, "3"], [0, 3, "4"], [1, 5, "8"], [2, 1, "10"]])

    def copied(self, text, rows=RANGE, **options):
        clipboard = self.clipboard(**options)
        # What follows the end of a format is not part of it.
        for kind, value in ((module.CF_UNICODETEXT, (text + "\0?").encode("utf-16-le")), (49912, rows + b"\0?")):
            handle = clipboard.kernel.GlobalAlloc(0, len(value))
            clipboard.kernel.buffers[handle].raw = value
            clipboard.user.held[kind] = handle
        return clipboard

    def test_copied_range_is_read_only_while_it_is_the_one_that_was_pasted(self):
        clipboard = self.copied("WT\t2\u00a0025\r\n4.1\t\t0.3\r\n")
        self.assertEqual(clipboard.sheet("WT\t2 025\n4.1\t\t0.3\n"), RANGE)
        self.assertEqual((clipboard.user.owner, clipboard.user.closed, clipboard.user.emptied), (None, True, False))
        self.assertIsNone(clipboard.sheet("WT\t2 025\n4.2\t\t0.3\n"))
        self.assertTrue(clipboard.user.closed)
        with patch.object(module, "CLIPBOARD_SHEET_LIMIT", 100):
            self.assertIsNone(clipboard.sheet("WT\t2 025\n4.1\t\t0.3\n"))
        # A page that was given nothing is told nothing, whatever a clipboard without text holds.
        self.assertIsNone(self.copied(" ").sheet(" \n"))
        del clipboard.user.held[49912]  # not copied in Excel
        self.assertIsNone(clipboard.sheet("WT\t2 025\n4.1\t\t0.3\n"))
        with patch.object(module.time, "sleep") as wait:
            busy = self.copied("4.1", busy=True)
            self.assertIsNone(busy.sheet("4.1"))
            self.assertEqual((wait.call_count, busy.user.closed), (10, False))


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

    def test_pasted_text_is_answered_with_the_numbers_behind_it(self):
        text = "科研资料\t2025\n4.1\t\t0.3"
        send = lambda raw=text.encode(), kind="text/plain;charset=UTF-8", **options: self.request(raw=raw, kind=kind, path="/clipboard/numbers", **options)
        with patch.object(module, "read_clipboard_sheet", return_value=RANGE) as read:
            self.assertEqual(send(origin="https://example.invalid")[0], 403)
            self.assertEqual(send(token="wrong")[0], 403)
            self.assertEqual(send(method="GET")[0], 403)
            self.assertEqual(send(kind="application/json")[0], 400)
            self.assertEqual(send(raw=b"\xff")[0], 400)
            with patch.dict(module.CLIPBOARD, {"/clipboard/numbers": ("text/plain", 5, 2, module.held_numbers)}):
                self.assertEqual(send()[0], 413)
            read.assert_not_called()
            status, headers, answer = send()
            self.assertEqual((status, headers["Cache-Control"], answer), (200, "no-store", {"numbers": NUMBERS}))
            read.assert_called_once_with(text)
            read.return_value = None  # copied in another program, or no longer there
            self.assertEqual(send()[::2], (200, {"numbers": []}))
            read.return_value = RANGE[:-40]
            self.assertEqual(send()[0], 400)
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])
        contract = json.loads((ROOT / "contracts/desktop-v1.json").read_text(encoding="utf-8"))["pastedNumbers"]
        self.assertEqual((contract["maximumTextBytes"], contract["maximumSheetBytes"]), (module.CLIPBOARD_TABLE_LIMIT, module.CLIPBOARD_SHEET_LIMIT))


if __name__ == "__main__":
    unittest.main()
