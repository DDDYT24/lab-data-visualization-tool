"""Follow workbooks the user keeps editing in another program.

The page never learns where a workbook lies: it sees an opaque id, the file name and a state.
The path is kept in the profile only. No refusal, log line or response carries it, so an
OSError, whose text names the file, never leaves this module.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import io
import json
import msvcrt
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import threading
import time
from urllib.parse import parse_qs, urlsplit
import uuid
import zipfile

from session import MAX_FILE, atomic, encoded, io_path, unlinked

FORMAT = "labviz-desktop-workbook-links-v1"
ROUTE = "/workbook-links"
EXTENSIONS = ("xlsx", "xlsm", "csv", "tsv", "txt")
ARCHIVES = (".xlsx", ".xlsm")
MAX_LINKS = 100  # The API answers for at most 100 projects at once.
MAX_RECORDS = 8 * 1024 * 1024
INTERVAL = 1.0  # One question to the file system per linked file and second.
QUIET = 0.3
PAUSES = (0.05, 0.15, 0.3, 0.6)
FOLLOW_FOR = 120.0  # Longer than the minute to which a hidden page's timers are slowed.
IDENTIFIER = re.compile("[a-f0-9]{32}")
PROJECT = re.compile("[a-zA-Z0-9-]{1,128}")
DIGEST = re.compile("[a-f0-9]{64}")

TEXTS = {
    "workbook-dialog-unavailable": (
        "This LabViz window cannot choose a workbook. Install the current version of LabViz.",
        "当前的 LabViz 窗口无法选择工作簿，请安装最新版本的 LabViz。",
    ),
    "workbook-dialog-open": (
        "The window for choosing a workbook is already open.",
        "选择工作簿的窗口已经打开。",
    ),
    "workbook-type": (
        "Choose an XLSX, XLSM, CSV, TSV or TXT file.",
        "请选择 XLSX、XLSM、CSV、TSV 或 TXT 文件。",
    ),
    "workbook-too-large": (
        "The file is larger than 50 MB.",
        "文件超过 50 MB。",
    ),
    "workbook-not-found": (
        "The file was moved, renamed or deleted. Locate it to keep the link.",
        "文件已被移动、重命名或删除。请重新定位文件以保留链接。",
    ),
    "workbook-locked": (
        "Another program is using the file or still saving it. LabViz keeps trying.",
        "其他程序正在使用或保存此文件，LabViz 会继续尝试读取。",
    ),
    "workbook-incomplete": (
        "The file is empty or not a complete workbook. It may still be being saved, or be protected by a password.",
        "文件为空或不是完整的工作簿，可能尚未保存完成，或设有密码。",
    ),
    "workbook-unreadable": (
        "The file could not be read. Check that you may open it and that its drive is connected.",
        "无法读取文件，请检查访问权限以及所在磁盘是否已连接。",
    ),
    "workbook-link-unknown": (
        "This workbook is no longer linked.",
        "此工作簿已不再链接。",
    ),
    "workbook-link-limit": (
        "LabViz can follow 100 workbooks. Unlink one first.",
        "LabViz 最多可跟踪 100 个工作簿，请先取消一个链接。",
    ),
    "workbook-link-not-saved": (
        "The link could not be saved. Check the free space on the disk and try again.",
        "无法保存链接，请检查磁盘剩余空间后重试。",
    ),
    "workbook-links-damaged": (
        "The saved workbook links could not be read. Link the workbooks again.",
        "无法读取已保存的工作簿链接，请重新链接工作簿。",
    ),
    "workbook-project-unknown": (
        "Save the project before linking a workbook to it.",
        "请先保存项目，再链接工作簿。",
    ),
    "workbook-request": (
        "The request for a linked workbook could not be handled.",
        "无法处理此工作簿链接请求。",
    ),
}


class Refusal(Exception):
    def __init__(self, code, seen=None):
        super().__init__(code)
        self.code = code
        self.seen = seen  # The version refused for what it holds: not read again until it changes.


def described(code):
    english, chinese = TEXTS[code]
    return {"code": code, "message": {"en": english, "zh": chinese}}


def file_refusal(error):
    code = getattr(error, "winerror", None)
    if code in (2, 3):  # File or folder not found.
        return Refusal("workbook-not-found")
    if code in (32, 33):  # Sharing violation, locked region.
        return Refusal("workbook-locked")
    return Refusal("workbook-unreadable")


def version(status):
    if not stat.S_ISREG(status.st_mode):
        raise Refusal("workbook-not-found")
    return status.st_mtime_ns, status.st_size


def current(path):
    try:
        return version(os.stat(io_path(path)))
    except OSError as error:
        raise file_refusal(error) from None


def shared(path):
    """Open for reading without standing in the way of the program that saves the file.

    Python's open() does not share deletion, so a save by replacement, which is how Excel
    saves, would fail in Excel while the file is being read here.
    """
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    kernel.CreateFileW.restype = wintypes.HANDLE
    generic_read, share_all, open_existing, sequential = 0x80000000, 0x7, 3, 0x08000000
    handle = kernel.CreateFileW(
        str(io_path(path)), generic_read, share_all, None, open_existing, sequential, None
    )
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    return os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY), "rb")


def attempt(path, wait):
    """The bytes of one finished save, or a refusal. Nothing of the content is interpreted."""
    try:
        with shared(path) as stream:
            before = version(os.fstat(stream.fileno()))
            if before[1] > MAX_FILE:
                raise Refusal("workbook-too-large", before)
            data = stream.read(MAX_FILE + 1)
            after = version(os.fstat(stream.fileno()))
    except OSError as error:
        raise file_refusal(error) from None
    if before != after or len(data) != after[1]:
        raise Refusal("workbook-locked")
    if path.suffix.lower() in ARCHIVES:
        # The directory of the archive is written last, so a half-written workbook has none.
        complete = zipfile.is_zipfile(io.BytesIO(data))
    else:
        # Text has no such end. A file still being written changes again shortly.
        complete = bool(data)
        wait(QUIET)
    if current(path) != after:
        raise Refusal("workbook-locked")
    if not complete:
        raise Refusal("workbook-incomplete", after)
    return data, after


def settled(path, wait, pauses=PAUSES):
    """A save replaces or rewrites the file, so a first refusal is often over within a second."""
    for pause in pauses:
        try:
            return attempt(path, wait)
        except Refusal as refusal:
            if refusal.code == "workbook-too-large":
                raise
        wait(pause)
    return attempt(path, wait)


def chosen_path(value):
    if not isinstance(value, str) or len(value) > 32000 or "\0" in value:
        raise Refusal("workbook-type")
    path = PureWindowsPath(value)
    if (not path.is_absolute() or ".." in path.parts
            or path.suffix.lower().removeprefix(".") not in EXTENSIONS):
        raise Refusal("workbook-type")
    return Path(value)


class Watch:
    """What is known about one linked file. `look` is the only place that reads it."""

    def __init__(self, path):
        self.path = path
        self.reading = threading.Lock()
        self.stopped = threading.Event()
        self.looked = threading.Event()
        self.copy = None  # The last good copy: its hash, size and time of saving.
        self.problem = None
        self.seen = None
        self.recheck = None

    def look(self):
        with self.reading:
            try:
                now = current(self.path)
            except Refusal:
                now = None
            due = self.recheck is not None and time.monotonic() >= self.recheck
            if now is None or now != self.seen or due:
                try:
                    self.read()
                except Refusal:
                    pass  # Kept in `problem`, which every report carries.
            self.looked.set()

    def read(self):
        # A problem already reported is not worth a series of tries every second.
        try:
            data, seen = settled(self.path, self.stopped.wait, () if self.problem else PAUSES)
        except Refusal as refusal:
            self.problem, self.seen, self.recheck = refusal.code, refusal.seen, None
            raise
        # Some drives (FAT) keep the time of saving in whole seconds: a second save within the
        # same one can look like the first, so such a file is read once more.
        coarse = seen != self.seen and seen[0] % 1_000_000_000 == 0
        self.recheck = time.monotonic() + 3 if coarse else None
        self.copy = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
            "savedUtcSeconds": seen[0] / 1e9,
        }
        self.seen, self.problem = seen, None
        return data

    def content(self):
        with self.reading:
            return self.read(), self.copy["sha256"]


class Dialog:
    """Ask the native window for a file or folder. The page can ask for the dialog, never for a path."""

    def __init__(self, emit):
        self.emit = emit
        self.asking = threading.Lock()
        self.answered = threading.Event()
        self.identifier = None
        self.path = None

    def ask(self):
        return self.show("choose-workbook", extensions=list(EXTENSIONS))

    def ask_folder(self, title):
        return self.show("choose-folder", title=title)

    def show(self, kind, **fields):
        if not self.asking.acquire(blocking=False):
            raise Refusal("workbook-dialog-open")
        try:
            self.answered.clear()
            self.path, self.identifier = None, uuid.uuid4().hex
            self.emit(kind, requestId=self.identifier, **fields)
            self.answered.wait()
            return self.path
        finally:
            self.identifier = None
            self.asking.release()

    def answer(self, value):
        if self.identifier is not None and value.get("requestId") == self.identifier:
            self.path = value.get("path")
            self.answered.set()

    def cancel(self):
        self.answered.set()


class WorkbookLinks:
    def __init__(self, path, bases, dialog=None, interval=INTERVAL, follow_for=FOLLOW_FOR):
        self.path, self.bases, self.dialog = unlinked(path), bases, dialog
        self.interval, self.follow_for = interval, follow_for
        self.lock = threading.RLock()
        self.damaged = False
        self.closed = False
        self.records = self.load()
        self.watches = {}
        self.deadlines = {}
        self.forget_deleted({record["projectId"] for record in self.records.values()})

    def load(self):
        if not self.path.exists():
            return {}
        try:
            if self.path.stat().st_size > MAX_RECORDS:
                raise ValueError("Too many workbook links")
            value = json.loads(self.path.read_bytes())
            if set(value) != {"format", "links"} or value["format"] != FORMAT:
                raise ValueError("Unknown workbook links")
            records = {}
            for record in value["links"]:
                if (set(record) != {"id", "projectId", "path", "taken"}
                        or not IDENTIFIER.fullmatch(record["id"])
                        or not PROJECT.fullmatch(record["projectId"])
                        or not (record["taken"] is None or DIGEST.fullmatch(record["taken"]))):
                    raise ValueError("Unknown workbook link")
                chosen_path(record["path"])
                records[record["id"]] = record
            if len(records) > MAX_LINKS:
                raise ValueError("Too many workbook links")
            return records
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, Refusal):
            self.damaged = True  # The file is set aside, not lost, when the next link is saved.
            return {}

    def save(self, records):
        """Called with the lock held."""
        if self.closed:  # The services were restarted: a newer instance owns the file.
            raise Refusal("workbook-request")
        try:
            if self.damaged and self.path.exists():
                aside = self.path.with_name(self.path.name + ".invalid-" + uuid.uuid4().hex)
                os.replace(io_path(self.path), io_path(aside))
            atomic(self.path, encoded({"format": FORMAT, "links": list(records.values())}))
        except OSError:
            raise Refusal("workbook-link-not-saved") from None
        self.records, self.damaged = records, False

    def forget_deleted(self, projects):
        """Links of a project that no longer exists go with it, and the path with them."""
        if not projects:
            return
        try:
            known = self.bases(sorted(projects))
            with self.lock:
                kept = {key: record for key, record in self.records.items()
                        if record["projectId"] not in projects
                        or known[record["projectId"]] is not None}
                gone = set(self.records) - set(kept)
                if gone:
                    self.save(kept)
                for identifier in gone:
                    self.stop(identifier)
        except (OSError, ValueError, KeyError, Refusal):
            pass  # Not known now. Asked again when the project is closed or LabViz starts.

    def drop_foreign_shares(self, known):
        """For a restored backup, which may be somebody else's: asking a network share for a file
        signs the user in there, so only shares are followed that a workbook was chosen from here."""
        with self.lock:
            kept = {key: record for key, record in self.records.items()
                    if record["path"] in known
                    or not PureWindowsPath(record["path"]).drive.startswith("\\\\")}
            if len(kept) < len(self.records):
                self.save(kept)

    def follow(self, identifier, project, watch):
        while not watch.stopped.is_set():
            watch.look()
            with self.lock:
                expired = time.monotonic() >= self.deadlines.get(project, 0)
                if expired and self.watches.get(identifier) is watch:
                    del self.watches[identifier]
            if expired:
                self.forget_deleted({project})
                return
            watch.stopped.wait(self.interval)

    def start(self, identifier, project, watch):
        self.watches[identifier] = watch
        threading.Thread(target=self.follow, args=(identifier, project, watch), daemon=True).start()

    def record(self, identifier):
        record = self.records.get(identifier) if isinstance(identifier, str) else None
        if record is None:
            raise Refusal("workbook-link-unknown")
        return record

    def watch(self, record):
        """Look after a file as long as somebody asks about its project. Lock held."""
        if self.closed:
            raise Refusal("workbook-request")
        self.deadlines[record["projectId"]] = time.monotonic() + self.follow_for
        watch = self.watches.get(record["id"])
        if watch is None:
            watch = Watch(Path(record["path"]))
            self.start(record["id"], record["projectId"], watch)
        return watch

    def report(self, record, watch):
        watch.looked.wait(1)  # A first look at a local file is over by then.
        copy, problem = watch.copy, watch.problem
        if not watch.looked.is_set():
            state = "checking"
        elif problem == "workbook-not-found":
            state = "not-found"
        elif problem or copy is None:
            state = "unreadable"
        else:
            state = "linked" if copy["sha256"] == record["taken"] else "changed"
        return {
            "id": record["id"],
            "projectId": record["projectId"],
            "name": PureWindowsPath(record["path"]).name,
            "state": state,
            "problem": described(problem) if problem else None,
            "copy": copy,
            "taken": record["taken"],
        }

    def list(self, project):
        with self.lock:
            followed = [(record, self.watch(record)) for record in self.records.values()
                        if record["projectId"] == project]
        return {
            "canChoose": self.dialog is not None,
            "problem": described("workbook-links-damaged") if self.damaged else None,
            "links": [self.report(record, watch) for record, watch in followed],
        }

    def choose(self, project, identifier=None):
        """Link a workbook to a project, or give an existing link its file back."""
        if self.dialog is None:
            raise Refusal("workbook-dialog-unavailable")
        with self.lock:
            if identifier is not None:
                project = self.record(identifier)["projectId"]
            elif len(self.records) >= MAX_LINKS:
                raise Refusal("workbook-link-limit")
        if self.bases([project])[project] is None:
            raise Refusal("workbook-project-unknown")
        selected = self.dialog.ask()
        if selected is None:
            return {"link": None}
        path = chosen_path(selected)
        watch = Watch(path)
        watch.look()
        if watch.problem:
            raise Refusal(watch.problem)
        with self.lock:
            if self.closed:
                raise Refusal("workbook-request")
            if identifier is None:
                # The same file again is the same link, not a second one to keep in step.
                identifier = next((key for key, record in self.records.items()
                                   if record["projectId"] == project
                                   and PureWindowsPath(record["path"]) == PureWindowsPath(path)),
                                  uuid.uuid4().hex)
                taken = self.records.get(identifier, {}).get("taken")
            else:
                taken = self.record(identifier)["taken"]
            record = {"id": identifier, "projectId": project, "path": str(path), "taken": taken}
            self.save({**self.records, identifier: record})
            self.stop(identifier)
            self.deadlines[project] = time.monotonic() + self.follow_for
            self.start(identifier, project, watch)
        return {"link": self.report(record, watch)}

    def content(self, identifier):
        with self.lock:
            watch = self.watch(self.record(identifier))
        return watch.content()

    def take(self, identifier, digest):
        """The project now holds this content: it is what later saves are compared with."""
        if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
            raise Refusal("workbook-request")
        with self.lock:
            record = {**self.record(identifier), "taken": digest}
            self.save({**self.records, identifier: record})
            watch = self.watch(record)
        return {"link": self.report(record, watch)}

    def unlink(self, identifier):
        with self.lock:
            self.record(identifier)
            self.save({key: r for key, r in self.records.items() if key != identifier})
            self.stop(identifier)
        return {"id": identifier, "state": "unlinked"}

    def stop(self, identifier):
        watch = self.watches.pop(identifier, None)
        if watch:
            watch.stopped.set()

    def close(self):
        with self.lock:
            self.closed = True
            for identifier in list(self.watches):
                self.stop(identifier)
        if self.dialog:
            self.dialog.cancel()

    def handle(self, handler):
        """Called only after the exact Origin and random token have been checked."""
        try:
            data = None
            if handler.command == "GET":
                route = urlsplit(handler.path)
                if route.path == ROUTE:
                    result = self.list(parse_qs(route.query)["projectId"][0])
                else:
                    _, _, identifier, action = route.path.split("/")
                    if action != "content":
                        raise ValueError("Unknown workbook request")
                    data, digest = self.content(identifier)
            else:
                count = int(handler.headers.get("Content-Length", "0"))
                raw = handler.rfile.read(max(0, min(count, 4097)))
                if not 0 < count <= 4096 or len(raw) != count:
                    raise ValueError("Invalid workbook request size")
                value = json.loads(raw)
                action, fields = handler.path.removeprefix(ROUTE + "/"), set(value)
                if action == "choose" and fields == {"projectId"} and PROJECT.fullmatch(value["projectId"]):
                    result = self.choose(value["projectId"])
                elif action == "locate" and fields == {"id"}:
                    result = self.choose(None, value["id"])
                elif action == "take" and fields == {"id", "sha256"}:
                    result = self.take(value["id"], value["sha256"])
                elif action == "unlink" and fields == {"id"}:
                    result = self.unlink(value["id"])
                else:
                    raise ValueError("Unknown workbook request")
        except Refusal as refusal:
            handler.respond(404 if refusal.code == "workbook-link-unknown" else 409, described(refusal.code))
            return
        except (ValueError, KeyError, TypeError, OSError):
            handler.respond(400, described("workbook-request"))
            return
        if data is None:
            handler.respond(200, result)
            return
        handler.send_response(200)
        handler.send_header("Access-Control-Allow-Origin", handler.headers["Origin"])
        handler.send_header("Access-Control-Expose-Headers", "X-LabViz-SHA256")
        handler.send_header("X-LabViz-SHA256", digest)
        handler.send_header("Content-Type", "application/octet-stream")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)
