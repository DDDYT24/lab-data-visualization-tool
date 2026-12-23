"""Ask GitHub for the versions of LabViz, when the user clicks or has turned the setting on.

The only request LabViz makes to another computer by itself. It is the same for everybody: it
names no version, no computer and no user. The answer is untrusted: its size, time and form are
bounded, only version numbers and dates are read from it, and the link is made here from a
version that was understood. Nothing is downloaded.
"""

from __future__ import annotations

from datetime import datetime
import http.client
import json
import re
import threading
import time
import urllib.error
import urllib.request

from session import atomic, encoded, unlinked

ROUTE = "/updates"
FORMAT = "labviz-desktop-update-check-v1"
REPOSITORY = "DDDYT24/lab-data-visualization-tool"
# The list instead of "releases/latest", which leaves pre-releases out. Whoever runs one would
# otherwise have to ask a question of their own, and so tell GitHub that they do.
ADDRESS = f"https://api.github.com/repos/{REPOSITORY}/releases?per_page=20"
PAGES = f"https://github.com/{REPOSITORY}/releases/tag/"
HEADERS = {"Accept": "application/vnd.github+json", "User-Agent": "LabViz"}  # GitHub refuses requests without a User-Agent.
MAX_ANSWER = 2 * 1024 * 1024
WAIT = 10.0  # Seconds for one step of the connection,
DEADLINE = 20.0  # and for the whole answer.
DAY = 24 * 3600.0
NUMBER = "(0|[1-9][0-9]{0,3})"
VERSION = re.compile(rf"v?{NUMBER}\.{NUMBER}\.{NUMBER}(?:-(alpha|beta|rc)\.{NUMBER})?")

TEXTS = {
    "update-unreachable": (
        "GitHub could not be reached. Check the internet connection and try again.",
        "无法连接 GitHub，请检查网络连接后重试。",
    ),
    "update-answer": (
        "GitHub did not give the list of versions. Try again later.",
        "GitHub 没有返回版本列表，请稍后重试。",
    ),
    "update-setting-not-saved": (
        "The setting could not be saved. Check the free space on the disk and try again.",
        "无法保存设置，请检查磁盘剩余空间后重试。",
    ),
    "update-request": (
        "The request for the update check could not be handled.",
        "无法处理此更新检查请求。",
    ),
}


def described(code):
    english, chinese = TEXTS[code]
    return {"code": code, "message": {"en": english, "zh": chinese}}


def parsed(text):
    """A version as a value that sorts: 2.10 above 2.9, and a pre-release below its release."""
    match = VERSION.fullmatch(text)
    if match is None:
        return None
    major, minor, patch, stage, count = match.groups()
    numbers = (int(major), int(minor), int(patch))
    return (*numbers, 0, stage, int(count)) if stage else (*numbers, 1)


class Direct(urllib.request.HTTPRedirectHandler):
    """The question goes to the address above and to no other."""

    def redirect_request(self, *_):
        return None


def ask(address=ADDRESS):
    opener = urllib.request.build_opener(Direct)
    opener.addheaders = []
    end = time.monotonic() + DEADLINE
    with opener.open(urllib.request.Request(address, headers=HEADERS), timeout=WAIT) as response:
        data = bytearray()
        while part := response.read1(65536):
            data += part
            if len(data) > MAX_ANSWER:
                raise ValueError("The answer is too large")
            if time.monotonic() > end:
                raise TimeoutError("The answer takes too long")
    return bytes(data)


def newest(answer, previews):
    """The highest version in the list, or None when it has none for this user."""
    releases = json.loads(answer.decode("utf-8"))
    if not isinstance(releases, list):
        raise ValueError("Not a list of releases")
    known, found = False, []
    for release in releases:
        tag, draft, preview, published = (release[key] for key in ("tag_name", "draft", "prerelease", "published_at"))
        if not isinstance(tag, str) or type(draft) is not bool or type(preview) is not bool:
            raise ValueError("Not a release")
        version = parsed(tag)
        if draft or version is None:
            continue
        known = True
        date = datetime.strptime(published, "%Y-%m-%dT%H:%M:%SZ").date().isoformat()
        if previews or not (preview or version[3] == 0):
            found.append((version, tag, date))
    if not known:
        raise ValueError("No version in the list")
    return max(found, default=None)


class UpdateCheck:
    def __init__(self, path, version, ask=ask):
        self.path, self.version, self.ask = path, version, ask
        self.running = parsed(version)
        if self.running is None:
            raise ValueError("This version of LabViz has no number")
        self.checking = threading.Lock()  # One question at a time.
        self.asked = None
        self.result = None
        self.automatic = self.load()

    def load(self):
        """Off unless a whole file says on: without a clear answer nothing is asked."""
        try:
            return json.loads(unlinked(self.path).read_bytes()) == {"format": FORMAT, "automatic": True}
        except (OSError, ValueError):
            return False

    def save(self, automatic):
        # A file of its own in the session folder: V2.5.0 refuses a preference it does not know,
        # and carries this folder whole through its backups and a rollback.
        atomic(self.path, encoded({"format": FORMAT, "automatic": automatic}))
        self.automatic = automatic

    def check(self):
        self.checking.acquire()
        self.run()

    def run(self):
        """Holds `checking` from before it starts, so that no question is missed or asked twice."""
        try:
            self.asked = time.monotonic()
            best = newest(self.ask(), previews=self.running[3] == 0)
            if best and best[0] > self.running:
                self.result = {"outcome": "newer", "version": best[1].removeprefix("v"),
                               "published": best[2], "url": PAGES + best[1]}
            else:
                self.result = {"outcome": "current"}
        except urllib.error.HTTPError as error:
            error.close()
            self.result = {"outcome": "failed", "problem": described("update-answer")}
        except (OSError, http.client.HTTPException):
            self.result = {"outcome": "failed", "problem": described("update-unreachable")}
        except (ValueError, KeyError, TypeError, RecursionError):
            self.result = {"outcome": "failed", "problem": described("update-answer")}
        finally:
            self.checking.release()

    def status(self):
        """What is known. With the setting on, this asks once after a start and then once a day."""
        due = self.asked is None or time.monotonic() - self.asked >= DAY
        if self.automatic and due and self.checking.acquire(blocking=False):
            threading.Thread(target=self.run, daemon=True).start()
        return {"version": self.version, "automatic": self.automatic,
                "checking": self.checking.locked(), "result": self.result}

    def handle(self, handler):
        """Called only after the exact Origin and random token have been checked."""
        try:
            action = (handler.command, handler.path.removeprefix(ROUTE))
            if action == ("POST", "/check"):
                self.check()
            elif action == ("POST", "/automatic"):
                count = int(handler.headers.get("Content-Length", "0"))
                value = json.loads(handler.rfile.read(max(0, min(count, 256))))
                if set(value) != {"automatic"} or type(value["automatic"]) is not bool:
                    raise ValueError("Unknown update setting")
                try:
                    self.save(value["automatic"])
                except OSError:
                    handler.respond(409, described("update-setting-not-saved"))
                    return
            elif action != ("GET", ""):
                raise ValueError("Unknown update request")
        except (ValueError, TypeError, OSError):
            handler.respond(400, described("update-request"))
            return
        handler.respond(200, self.status())
