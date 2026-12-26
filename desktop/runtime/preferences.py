"""Persist a bounded set of desktop preferences behind an exact-origin token."""

from __future__ import annotations

import hmac
import json
import os
import re
import ctypes
from ctypes import wintypes
import io
import secrets
import struct
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from xml.parsers import expat

from session import atomic

KEYS = {"labviz:user-preferences:v1", "labviz:v23:interface-mode:v1"}
FIELDS = {
    "appearance": {"system", "light", "dark"},
    "figureLanguage": {"same", "en", "zh"},
    "fontFamily": {"Arial", "Times New Roman"},
    "sizePreset": {"single-column", "double-column", "a4", "custom"},
    "unit": {"mm", "cm", "in"},
    "dpi": {300, 600},
    "grayscalePreview": {True, False},
}
CLIPBOARD_BODY_LIMIT = 262144
CLIPBOARD_TEXT_LIMIT = 131072
# A figure at 300 dpi is well under 1 MB; the decoded picture is what needs the memory.
CLIPBOARD_IMAGE_LIMIT = 16 * 1024 * 1024
CLIPBOARD_IMAGE_PIXELS = 32_000_000
# The text of a pasted table, and the same table as Excel holds it: 36 MB for 100,000 rows of three columns.
CLIPBOARD_TABLE_LIMIT = 16 * 1024 * 1024
CLIPBOARD_SHEET_LIMIT = 64 * 1024 * 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_END = b"\0\0\0\0IEND\xaeB`\x82"
CF_UNICODETEXT, CF_DIB = 13, 8
SHEET = "urn:schemas-microsoft-com:office:spreadsheet "


def clipboard_bytes(text: str) -> bytes:
    if not isinstance(text, str) or "\0" in text:
        raise ValueError("Clipboard text is invalid")
    encoded = text.encode("utf-16-le") + b"\0\0"
    if len(encoded) > CLIPBOARD_TEXT_LIMIT:
        raise ValueError("Clipboard text exceeds the supported size")
    return encoded


def clipboard_bitmap(png: bytes) -> bytes:
    """The picture of a whole, single PNG as a CF_DIB: 24 bits, on white, at its own resolution.

    Programs that do not know the "PNG" format take this one; without transparency none of them
    can show it on black.
    """
    if not isinstance(png, bytes) or not png.startswith(PNG_SIGNATURE) or not png.endswith(PNG_END):
        raise ValueError("Clipboard image is not a PNG")
    if png[12:16] != b"IHDR":
        raise ValueError("Clipboard image is not a PNG")
    width, height = struct.unpack(">II", png[16:24])
    if not 0 < width * height <= CLIPBOARD_IMAGE_PIXELS:
        raise ValueError("Clipboard image exceeds the supported size")
    # Loaded only when a figure is copied: the controller stays small while it waits.
    from PIL import Image

    try:
        with Image.open(io.BytesIO(png), formats=("PNG",)) as image:
            image.verify()
        with Image.open(io.BytesIO(png), formats=("PNG",)) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Clipboard image has several frames")
            dpi = image.info.get("dpi", (96, 96))
            picture = image.convert("RGBA")
    except (OSError, SyntaxError, struct.error, Image.DecompressionBombError) as error:
        raise ValueError("Clipboard image cannot be read") from error
    ground = Image.new("RGB", picture.size, "white")
    ground.paste(picture, mask=picture)
    # Rows run from the bottom up, each filled to four bytes.
    pixels = ground.tobytes("raw", "BGR", (width * 3 + 3) & ~3, -1)
    per_metre = [round(value / 0.0254) for value in dpi]
    return struct.pack("<IiiHHIIiiII", 40, width, height, 1, 24, 0, len(pixels), *per_metre, 0, 0) + pixels


class SheetNumbers:
    """The numbers of a range copied in Excel, with every digit, each as [row, column, number].

    Excel puts them on the clipboard as "XML Spreadsheet". The text beside it, all that a page is
    given, holds what the cells show: 4.1 for 4.123456. Another program made it, so XML with a
    document type is refused. A number shown in thousands, 950.4 as "0.950", is left out: what is
    shown is meant.
    """

    #: A comma behind the digits of a format divides by a thousand; one between them only parts them.
    THOUSANDS = re.compile(r"[0#?],+(?![,0#?])")

    def __init__(self):
        self.found: list[list] = []
        self.style: str | None = None  # the one being read
        self.scaled: set[str | None] = set()
        self.row_style: str | None = None
        self.column_styles: list[tuple[range, str]] = []
        self.skip = False
        self.row = self.column = self.next_row = self.next_column = 0
        self.digits: list[str] | None = None  # of the number being read

    def read(self, sheet: bytes) -> list[list]:
        parser = expat.ParserCreate(namespace_separator=" ")
        parser.buffer_text = True
        parser.StartDoctypeDeclHandler = self.refuse
        parser.StartElementHandler = self.start
        parser.CharacterDataHandler = self.characters
        parser.EndElementHandler = self.end
        try:
            parser.Parse(sheet, True)
        except (expat.ExpatError, LookupError) as error:  # not XML, or in an unknown encoding
            raise ValueError("Clipboard table cannot be read") from error
        return self.found

    def refuse(self, *_args) -> None:
        raise ValueError("Clipboard table has a document type")

    def start(self, name: str, attributes: dict[str, str]) -> None:
        # Empty rows and cells are left out; what follows them says where it stands.
        index, style = attributes.get(SHEET + "Index"), attributes.get(SHEET + "StyleID")
        if name == SHEET + "Row":
            self.row = int(index) - 1 if index else self.next_row
            self.next_row = self.row + 1 + int(attributes.get(SHEET + "Span", 0))
            self.next_column, self.row_style = 0, style
        elif name == SHEET + "Cell":
            self.column = int(index) - 1 if index else self.next_column
            self.next_column = self.column + 1 + int(attributes.get(SHEET + "MergeAcross", 0))
            style = style or self.row_style or next((of for columns, of in self.column_styles if self.column in columns), "Default")
            self.skip = style in self.scaled
        elif name == SHEET + "Data" and attributes.get(SHEET + "Type") == "Number" and not self.skip:
            self.digits = []
        elif name == SHEET + "Column":  # before the first row
            first = int(index) - 1 if index else self.next_column
            self.next_column = first + 1 + int(attributes.get(SHEET + "Span", 0))
            if style:
                self.column_styles.append((range(first, self.next_column), style))
        elif name == SHEET + "Style":
            self.style = attributes.get(SHEET + "ID")
            if attributes.get(SHEET + "Parent") in self.scaled:
                self.scaled.add(self.style)
        elif name == SHEET + "NumberFormat" and (shape := attributes.get(SHEET + "Format")):
            (self.scaled.add if self.THOUSANDS.search(shape) else self.scaled.discard)(self.style)

    def characters(self, text: str) -> None:
        if self.digits is not None:
            self.digits.append(text)

    def end(self, _name: str) -> None:
        if self.digits is not None:
            self.found.append([self.row, self.column, "".join(self.digits)])
            self.digits = None


class WindowsClipboard:
    def __init__(self):
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        for name, arguments, result in (
            ("CreateWindowExW", [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND,
                wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID], wintypes.HWND),
            ("DestroyWindow", [wintypes.HWND], wintypes.BOOL),
            ("OpenClipboard", [wintypes.HWND], wintypes.BOOL),
            ("CloseClipboard", [], wintypes.BOOL),
            ("EmptyClipboard", [], wintypes.BOOL),
            ("SetClipboardData", [wintypes.UINT, wintypes.HANDLE], wintypes.HANDLE),
            ("GetClipboardData", [wintypes.UINT], wintypes.HANDLE),
            ("RegisterClipboardFormatW", [wintypes.LPCWSTR], wintypes.UINT),
        ):
            function = getattr(self.user, name)
            function.argtypes, function.restype = arguments, result
        for name, arguments, result in (
            ("GlobalAlloc", [wintypes.UINT, ctypes.c_size_t], wintypes.HANDLE),
            ("GlobalLock", [wintypes.HANDLE], ctypes.c_void_p),
            ("GlobalUnlock", [wintypes.HANDLE], wintypes.BOOL),
            ("GlobalSize", [wintypes.HANDLE], ctypes.c_size_t),
            ("GlobalFree", [wintypes.HANDLE], wintypes.HANDLE),
        ):
            function = getattr(self.kernel, name)
            function.argtypes, function.restype = arguments, result

    def write(self, encoded: bytes) -> bool:
        return self.write_formats([(CF_UNICODETEXT, encoded)])

    def write_image(self, png: bytes, bitmap: bytes) -> bool:
        registered = self.user.RegisterClipboardFormatW("PNG")
        # The best format comes first: programs take the first one they know.
        return bool(registered) and self.write_formats([(registered, png), (CF_DIB, bitmap)])

    def write_formats(self, formats: list[tuple[int, bytes]]) -> bool:
        # A message-only window supplies a real owner without displaying UI.
        # OpenClipboard(NULL) followed by EmptyClipboard cannot SetClipboardData.
        owner = self.user.CreateWindowExW(0, "STATIC", "", 0, 0, 0, 0, 0,
            wintypes.HWND(-3), None, None, None)
        if not owner:
            return False
        # Handles the clipboard has not taken over yet.
        own, opened, copied = [], False, False
        try:
            # All the memory is ready before the clipboard is touched.
            for _, encoded in formats:
                handle = self.kernel.GlobalAlloc(0x42, len(encoded))
                if handle:
                    own.append(handle)
                pointer = self.kernel.GlobalLock(handle) if handle else None
                if not pointer:
                    return False
                try:
                    ctypes.memmove(pointer, encoded, len(encoded))
                finally:
                    self.kernel.GlobalUnlock(handle)
            # Failure to acquire the clipboard must leave its existing data intact.
            if not self.user.OpenClipboard(owner):
                return False
            opened = True
            if not self.user.EmptyClipboard():
                return False
            for kind, _ in formats:
                if not self.user.SetClipboardData(kind, own[0]):
                    return False
                own.pop(0)
            copied = all(self.holds(kind, encoded) for kind, encoded in formats)
        finally:
            if opened and not self.user.CloseClipboard():
                copied = False
            for handle in own:
                self.kernel.GlobalFree(handle)
            self.user.DestroyWindow(owner)
        return copied

    def holds(self, kind: int, encoded: bytes) -> bool:
        """Whether the open clipboard gives back exactly these bytes."""
        return (self.read(kind) or b"").startswith(encoded)

    def read(self, kind: int, limit: int | None = None) -> bytes | None:
        """What the open clipboard holds of this kind, with whatever follows its end."""
        observed = self.user.GetClipboardData(kind)
        size = self.kernel.GlobalSize(observed) if observed else 0
        if not size or (limit and size > limit):
            return None
        pointer = self.kernel.GlobalLock(observed)
        if not pointer:
            return None
        try:
            return ctypes.string_at(pointer, size)
        finally:
            self.kernel.GlobalUnlock(observed)

    def sheet(self, pasted: str) -> bytes | None:
        """The copied range as Excel holds it, while the clipboard still has the text that was pasted.

        So a page learns no more of the clipboard than the digits of what it was given.
        """
        if not pasted.split():
            return None
        for _ in range(10):
            if self.user.OpenClipboard(None):
                break
            time.sleep(0.02)  # another program is looking at it
        else:
            return None
        try:
            text = (self.read(CF_UNICODETEXT, 2 * CLIPBOARD_TABLE_LIMIT) or b"").decode("utf-16-le", "replace").partition("\0")[0]
            # A browser may write line ends and fixed spaces in another way.
            if text.split() != pasted.split():
                return None
            sheet = self.read(self.user.RegisterClipboardFormatW("XML Spreadsheet"), CLIPBOARD_SHEET_LIMIT)
            return sheet and sheet.partition(b"\0")[0]
        finally:
            self.user.CloseClipboard()


def write_clipboard_text(text: str) -> bool:
    encoded = clipboard_bytes(text)
    if os.name != "nt":
        return False
    return WindowsClipboard().write(encoded)


def write_clipboard_image(png: bytes, bitmap: bytes) -> bool:
    if os.name != "nt":
        return False
    return WindowsClipboard().write_image(png, bitmap)


def read_clipboard_sheet(pasted: str) -> bytes | None:
    if os.name != "nt":
        return None
    return WindowsClipboard().sheet(pasted)


def copy_text(body: bytes) -> bool:
    value = json.loads(body)
    if not isinstance(value, dict) or set(value) != {"text"}:
        raise ValueError("Unknown clipboard request fields")
    clipboard_bytes(value["text"])
    return write_clipboard_text(value["text"])


def copy_image(body: bytes) -> bool:
    return write_clipboard_image(body, clipboard_bitmap(body))


def held_numbers(body: bytes) -> list[list]:
    """The numbers behind the text of a paste; none where it did not come from Excel."""
    sheet = read_clipboard_sheet(body.decode())
    return SheetNumbers().read(sheet) if sheet else []


# What each clipboard address takes: the type of the body, its limit, seconds to send it, and what does the work.
CLIPBOARD = {
    "/clipboard/write": ("application/json", CLIPBOARD_BODY_LIMIT, 2, copy_text),
    "/clipboard/image": ("image/png", CLIPBOARD_IMAGE_LIMIT, 10, copy_image),
    "/clipboard/numbers": ("text/plain", CLIPBOARD_TABLE_LIMIT, 10, held_numbers),
}


def windows_language() -> str:
    """The language of the interface before the user has chosen one: that of Windows itself."""
    if os.name != "nt":
        return "en"
    language = ctypes.WinDLL("kernel32").GetUserDefaultUILanguage()
    return "zh" if language & 0x3FF == 0x04 else "en"  # LANG_CHINESE, in any region


def checked(value: dict, profile_id: str) -> dict:
    if not isinstance(value, dict) or set(value) != {"format", "profileId", "locale", "storage"}:
        raise ValueError("Unknown desktop preference fields")
    if value["format"] != "labviz-desktop-preferences-v1" or value["profileId"] != profile_id or value["locale"] not in ("en", "zh"):
        raise ValueError("Desktop preference identity differs")
    storage = value["storage"]
    if not isinstance(storage, dict) or not set(storage) <= KEYS:
        raise ValueError("Only application preferences can be stored")
    for key, text in storage.items():
        if not isinstance(text, str) or len(text) > 4096:
            raise ValueError("Desktop preference value is too large")
        if key.endswith("interface-mode:v1"):
            if text not in ("classic", "overview"):
                raise ValueError("Unknown interface mode")
        else:
            parsed = json.loads(text)
            if not isinstance(parsed, dict) or set(parsed) != set(FIELDS):
                raise ValueError("Unknown user preference fields")
            for field, choices in FIELDS.items():
                item = parsed[field]
                if field == "grayscalePreview" and type(item) is not bool:
                    raise ValueError("Grayscale must be boolean")
                if field == "dpi" and type(item) is not int:
                    raise ValueError("DPI must be an integer")
                if item not in choices:
                    raise ValueError("Unknown user preference value")
    return value


PARTS = ("session", "maintenance", "workbook-links", "updates", "clipboard", "preferences")
STOPS = {"failed": "service-failed", "sleep-blocked": "sleep-blocked"}


def moment(seconds: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def stops(lifecycle: Path | None) -> list[dict]:
    """When the services failed or could not sleep. The messages in that log stay there: they can name files."""
    found = []
    if lifecycle is None:
        return found
    try:
        with lifecycle.open("rb") as stream:
            stream.seek(max(0, lifecycle.stat().st_size - 65536))
            lines = stream.read().splitlines()
    except OSError:
        return found
    for line in lines:
        try:
            event = json.loads(line)
            code, seconds = STOPS.get(event["event"]), event["utcSeconds"]
            if code:
                found.append({"time": moment(seconds), "code": code, "status": 0, "place": "", "count": 1})
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError, OSError):
            continue  # The first line may be cut.
    return found[-10:]


class Preferences:
    def __init__(self, path: Path, origin: str, profile_id: str):
        self.path = path
        self.origin = origin
        self.profile_id = profile_id
        self.token = secrets.token_urlsafe(32)
        self.generation = uuid.uuid4().hex
        self.lock = threading.Lock()
        self.warning = None
        self.session = None
        self.maintenance = None
        self.workbook_links = None
        self.updates = None
        self.lifecycle = None
        self.problems = deque(maxlen=20)
        self.value = {"format": "labviz-desktop-preferences-v1", "profileId": profile_id, "locale": windows_language(), "storage": {}}
        if path.is_symlink() or path.is_junction():
            raise ValueError("Linked preference files are not supported")
        if path.exists():
            try:
                if path.stat().st_size > 8192:
                    raise ValueError("Existing preferences exceed the supported size")
                self.value = checked(json.loads(path.read_text(encoding="utf-8")), profile_id)
            except (ValueError, TypeError):
                self.warning = "Existing preferences could not be loaded; the original file was retained."
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:
                return

            def headers_for_origin(self) -> bool:
                return self.headers.get("Origin") == service.origin

            def noted(self, status: int, code) -> None:
                """For a problem report: a code and a part of the program, never the address or a text."""
                part = next((part for part in PARTS if self.path.startswith("/" + part)), "other")
                service.problems.append({"time": moment(time.time()), "code": code if isinstance(code, str) else "desktop-request",
                                         "status": status, "place": f"{self.command} /{part}", "count": 1})

            def respond(self, status: int, value: dict) -> None:
                if status >= 400 and self.headers_for_origin():
                    self.noted(status, value.get("code"))
                body = json.dumps(value).encode()
                self.send_response(status)
                if self.headers_for_origin():
                    self.send_header("Access-Control-Allow-Origin", service.origin)
                    self.send_header("Vary", "Origin")
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                    self.send_header("Access-Control-Allow-Headers", "Content-Type, X-LabViz-Desktop")
                self.send_header("Content-Type", "application/json")
                self.send_header('Cache-Control', 'no-store')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_OPTIONS(self) -> None:
                self.respond(200 if (self.path == "/preferences" or self.path in CLIPBOARD or self.path.startswith(('/session/', '/maintenance/', '/workbook-links', '/updates')) or self.path == '/problems') and self.headers_for_origin() else 403, {})

            def handed_on(self) -> bool:
                part = (service.workbook_links if self.path.startswith('/workbook-links')
                        else service.updates if self.path.startswith('/updates') else None)
                if not (part and self.headers_for_origin() and hmac.compare_digest(self.headers.get('X-LabViz-Desktop', ''), service.token)):
                    return False
                self.session_timeout()
                part.handle(self)
                return True

            def do_GET(self) -> None:
                if self.handed_on():
                    return
                if self.path == '/problems' and self.headers_for_origin() and hmac.compare_digest(self.headers.get('X-LabViz-Desktop', ''), service.token):
                    self.respond(200, {"problems": sorted([*stops(service.lifecycle), *service.problems], key=lambda entry: entry["time"])})
                    return
                if service.maintenance and self.path.startswith('/maintenance/') and self.headers_for_origin() and hmac.compare_digest(self.headers.get('X-LabViz-Desktop', ''), service.token):
                    self.session_timeout()
                    service.maintenance.handle(self)
                    return
                if service.session and self.path.startswith('/session/') and self.headers_for_origin() and hmac.compare_digest(self.headers.get('X-LabViz-Desktop', ''), service.token):
                    self.session_timeout()
                    service.session.handle(self)
                else:
                    self.respond(403, {})

            def session_timeout(self):
                self.connection.settimeout(30)

            def deny_post(self):
                # Drain small rejected requests before closing on Windows; otherwise
                # an unread request body can reset the connection before the 403 arrives.
                self.connection.settimeout(1)
                try:
                    count=int(self.headers.get('Content-Length','0'))
                    if 0 < count <= 8192:self.rfile.read(count)
                except (OSError, ValueError):
                    pass
                self.respond(403, {'saved':False})

            def do_POST(self) -> None:
                if self.path in CLIPBOARD:
                    if not self.headers_for_origin() or not hmac.compare_digest(self.headers.get('X-LabViz-Desktop', ''), service.token):
                        self.deny_post()
                        return
                    kind, limit, seconds, work = CLIPBOARD[self.path]
                    self.connection.settimeout(seconds)
                    try:
                        count = int(self.headers.get('Content-Length', '0'))
                        if not 0 < count <= limit:
                            if count > 0:
                                try:
                                    self.rfile.read(min(count, limit * 2))
                                except OSError:
                                    pass
                            self.respond(413, {'copied': False, 'verified': False})
                            return
                        if self.headers.get('Content-Type', '').split(';')[0].strip().lower() != kind:
                            raise ValueError('Unexpected clipboard content type')
                        body = self.rfile.read(count)
                        if len(body) != count:
                            raise ValueError('Incomplete clipboard request')
                        done = work(body)
                        if isinstance(done, list):
                            self.respond(200, {'numbers': done})
                        else:
                            self.respond(200 if done else 409, {'copied': done, 'verified': done})
                    except (ValueError, TypeError, OSError):
                        self.respond(400, {'copied': False, 'verified': False})
                    return
                if self.handed_on():
                    return
                if service.maintenance and self.path.startswith('/maintenance/') and self.headers_for_origin() and hmac.compare_digest(self.headers.get('X-LabViz-Desktop', ''), service.token):
                    self.session_timeout()
                    service.maintenance.handle(self)
                    return
                if service.session and self.path.startswith('/session/') and self.headers_for_origin() and hmac.compare_digest(self.headers.get('X-LabViz-Desktop', ''), service.token):
                    self.session_timeout()
                    service.session.handle(self)
                    return
                if self.path != "/preferences" or not self.headers_for_origin() or not hmac.compare_digest(self.headers.get("X-LabViz-Desktop", ""), service.token):
                    self.deny_post()
                    return
                try:
                    count = int(self.headers.get("Content-Length", "0"))
                    if not 0 < count <= 8192:
                        # Drain bounded rejected bodies before closing on
                        # Windows, so the caller can receive the 413 response.
                        if count > 0:
                            self.connection.settimeout(1)
                            try:
                                self.rfile.read(min(count, 65536))
                            except OSError:
                                pass
                        self.respond(413, {"saved": False})
                        return
                    value = checked(json.loads(self.rfile.read(count)), service.profile_id)
                    with service.lock:
                        if service.warning and service.path.exists():
                            retained = service.path.with_name(service.path.name + ".invalid-" + uuid.uuid4().hex)
                            atomic(retained, service.path.read_bytes())
                        atomic(service.path, json.dumps(value).encode())
                        service.value = value
                        service.warning = None
                    self.respond(200, {"saved": True})
                except (ValueError, TypeError, OSError):
                    self.respond(400, {"saved": False})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def descriptor(self) -> dict:
        return {"url": f"http://127.0.0.1:{self.server.server_port}/preferences", "token": self.token, "generation":self.generation, "initial": self.value, "warning": self.warning}

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
