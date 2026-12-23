"""Persist a bounded set of desktop preferences behind an exact-origin token."""

from __future__ import annotations

import hmac
import json
import os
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
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_END = b"\0\0\0\0IEND\xaeB`\x82"
CF_UNICODETEXT, CF_DIB = 13, 8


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
        observed = self.user.GetClipboardData(kind)
        if not observed or self.kernel.GlobalSize(observed) < len(encoded):
            return False
        pointer = self.kernel.GlobalLock(observed)
        if not pointer:
            return False
        try:
            return ctypes.string_at(pointer, len(encoded)) == encoded
        finally:
            self.kernel.GlobalUnlock(observed)


def write_clipboard_text(text: str) -> bool:
    encoded = clipboard_bytes(text)
    if os.name != "nt":
        return False
    return WindowsClipboard().write(encoded)


def write_clipboard_image(png: bytes, bitmap: bytes) -> bool:
    if os.name != "nt":
        return False
    return WindowsClipboard().write_image(png, bitmap)


def copy_text(body: bytes) -> bool:
    value = json.loads(body)
    if not isinstance(value, dict) or set(value) != {"text"}:
        raise ValueError("Unknown clipboard request fields")
    clipboard_bytes(value["text"])
    return write_clipboard_text(value["text"])


def copy_image(body: bytes) -> bool:
    return write_clipboard_image(body, clipboard_bitmap(body))


# What each clipboard address takes: the type of the body, its limit, seconds to send it, and what copies it.
CLIPBOARD = {
    "/clipboard/write": ("application/json", CLIPBOARD_BODY_LIMIT, 2, copy_text),
    "/clipboard/image": ("image/png", CLIPBOARD_IMAGE_LIMIT, 10, copy_image),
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
                    kind, limit, seconds, copy = CLIPBOARD[self.path]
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
                        copied = copy(body)
                        self.respond(200 if copied else 409, {'copied': copied, 'verified': copied})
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
                        temporary = service.path.with_name(service.path.name + ".new-" + uuid.uuid4().hex)
                        with temporary.open("x", encoding="utf-8") as stream:
                            json.dump(value, stream)
                            stream.flush()
                            os.fsync(stream.fileno())
                        if service.warning and service.path.exists():
                            retained = service.path.with_name(service.path.name + ".invalid-" + uuid.uuid4().hex)
                            os.replace(service.path, retained)
                        os.replace(temporary, service.path)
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
