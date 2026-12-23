"""The update check: what is asked, when, and what an answer that nobody vouches for can do.

GitHub is a server of this test on this computer. Nothing here opens another connection.
"""

from __future__ import annotations

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
import controller
from preferences import Preferences
import updates
from updates import UpdateCheck, ask, parsed


def release(tag, *, preview=False, draft=False, published="2027-01-05T09:30:00Z", **more):
    return {"tag_name": tag, "prerelease": preview, "draft": draft, "published_at": published,
            "html_url": "https://evil.example/" + tag, "body": "<script>alert(1)</script>", **more}


class Stand(BaseHTTPRequestHandler):
    """GitHub, as far as the update check can tell."""

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.server.seen.append((self.path, dict(self.headers.items())))
        self.server.answer(self)


def answers(body, status=200, **headers):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()

    def answer(handler):
        handler.send_response(status)
        for name, value in headers.items():
            handler.send_header(name, value)
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        try:
            handler.wfile.write(data)
        except OSError:
            pass  # An answer over the bound is not read to its end.
    return answer


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Stand)
        self.server.seen, self.server.answer = [], answers([release("v2.7.0")])
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.address = f"http://127.0.0.1:{self.server.server_port}/releases"
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.profile = Path(folder.name).resolve()
        (self.profile / "session").mkdir()
        self.store = self.profile / "session/update-check.json"
        self.service = Preferences(self.profile / "preferences.json", "http://127.0.0.1:42001", "test")
        self.addCleanup(self.service.close)
        self.start()

    def start(self, version="2.7.0"):
        self.service.updates = UpdateCheck(self.store, version, lambda: ask(self.address))

    def call(self, route="", value=None, method=None, **headers):
        request = urllib.request.Request(
            self.service.descriptor()["url"].replace("/preferences", "/updates" + route),
            data=None if value is None else json.dumps(value).encode(), method=method,
            headers={"Origin": self.service.origin, "X-LabViz-Desktop": self.service.token, **headers})
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            with error:
                return error.code, json.load(error)

    def check(self):
        status, value = self.call("/check", method="POST")
        self.assertEqual(status, 200, value)
        self.assertFalse(value["checking"])
        return value["result"]

    def finished(self):
        end = time.monotonic() + 10
        while time.monotonic() < end:
            value = self.call()[1]
            if not value["checking"]:
                return value
            time.sleep(0.02)
        self.fail("The check did not end")

    def offered(self, *releases, version="2.7.0"):
        self.start(version)
        self.server.answer = answers(list(releases))
        result = self.check()
        return result.get("version") if result["outcome"] == "newer" else result["outcome"]

    # When something is asked

    def test_nothing_is_asked_without_the_click_or_the_setting(self):
        for _ in range(3):
            status, value = self.call()
            self.assertEqual((status, value), (200, {"version": "2.7.0", "automatic": False, "checking": False, "result": None}))
        self.start()
        self.call()
        self.assertEqual(self.server.seen, [])
        self.assertFalse(self.store.exists())

    def test_a_damaged_or_unknown_setting_is_off(self):
        for content in ("", "{", "[]", '{"automatic": true}', '{"format": "labviz-desktop-update-check-v2", "automatic": true}',
                        '{"format": "labviz-desktop-update-check-v1", "automatic": "yes"}', "\ud800".encode("utf-8", "surrogatepass")):
            self.store.write_bytes(content if isinstance(content, bytes) else content.encode())
            self.start()
            self.assertFalse(self.call()[1]["automatic"], content)
        self.assertEqual(self.server.seen, [])

    def test_the_setting_asks_once_after_a_start_and_then_once_a_day(self):
        self.assertTrue(self.call("/automatic", {"automatic": True})[1]["automatic"])
        self.assertEqual(self.finished()["result"], {"outcome": "current"})
        self.finished()
        self.assertEqual(len(self.server.seen), 1)
        self.start()  # Also a restart of LabViz.
        self.assertTrue(self.finished()["automatic"])
        self.finished()
        self.assertEqual(len(self.server.seen), 2)
        self.service.updates.asked -= updates.DAY
        self.finished()
        self.assertEqual(len(self.server.seen), 3)
        self.call("/automatic", {"automatic": False})
        self.service.updates.asked -= updates.DAY
        self.assertFalse(self.finished()["automatic"])
        self.start()
        self.call()
        self.assertEqual(len(self.server.seen), 3)

    def test_the_page_hears_of_a_running_check_until_it_is_over(self):
        go = threading.Event()
        self.addCleanup(go.set)

        def later(handler):
            go.wait(10)
            answers([release("v2.8.0")])(handler)
        self.server.answer = later
        self.assertTrue(self.call("/automatic", {"automatic": True})[1]["checking"])
        self.assertTrue(self.call()[1]["checking"])
        go.set()
        self.assertEqual(self.finished()["result"]["version"], "2.8.0")
        self.assertEqual(len(self.server.seen), 1)

    # What is asked

    def test_the_question_says_nothing_about_who_asks(self):
        for version in ("2.7.0", "2.8.0-beta.1"):
            self.start(version)
            self.check()
        (path, headers), second = self.server.seen
        self.assertEqual((path, headers), second)
        self.assertEqual(headers, {"Accept": "application/vnd.github+json", "Accept-Encoding": "identity",
                                   "Connection": "close", "Host": f"127.0.0.1:{self.server.server_port}", "User-Agent": "LabViz"})
        self.assertEqual(updates.ADDRESS, "https://api.github.com/repos/DDDYT24/lab-data-visualization-tool/releases?per_page=20")

    def test_a_redirect_is_not_followed(self):
        self.server.answer = answers(b"", 302, Location=self.address + "/elsewhere")
        self.assertEqual(self.check()["problem"]["code"], "update-answer")
        self.assertEqual(len(self.server.seen), 1)

    # What is offered

    def test_versions_are_compared_as_numbers(self):
        self.assertEqual(self.offered(release("v2.9.0"), release("v2.10.0"), release("v2.9.9")), "2.10.0")
        self.assertEqual(self.offered(release("v2.9.9"), version="2.10.0"), "current")
        self.assertEqual(self.offered(release("v2.7.0")), "current")
        order = ["2.7.0-alpha.2", "2.7.0-beta.1", "2.7.0-beta.2", "2.7.0-beta.10", "2.7.0-rc.1", "2.7.0", "2.7.1-beta.1", "2.7.1", "2.10.0", "10.0.0"]
        self.assertEqual(sorted(reversed(order), key=parsed), order)

    def test_pre_releases_are_offered_to_those_who_run_one(self):
        listed = [release("v2.8.0-beta.2", preview=True), release("v2.7.1"), release("v2.8.0-beta.1", preview=True)]
        self.assertEqual(self.offered(*listed), "2.7.1")
        self.assertEqual(self.offered(*listed, version="2.8.0-beta.1"), "2.8.0-beta.2")
        self.assertEqual(self.offered(release("v2.8.0"), *listed, version="2.8.0-beta.2"), "2.8.0")
        # Either sign is enough: the mark on GitHub or the number.
        self.assertEqual(self.offered(release("v2.9.0", preview=True), release("v2.9.0-rc.1")), "current")

    def test_only_the_number_the_date_and_a_page_of_the_repository_come_through(self):
        self.server.answer = answers([release("v2.8.0", assets=[{"browser_download_url": "https://evil.example/x.exe"}])])
        result = self.check()
        self.assertEqual(result, {"outcome": "newer", "version": "2.8.0", "published": "2027-01-05",
                                  "url": "https://github.com/DDDYT24/lab-data-visualization-tool/releases/tag/v2.8.0"})

    def test_tags_that_are_no_version_and_drafts_are_passed_over(self):
        odd = ["v2.8", "2.8.0.1", "v02.8.0", "v2.8.0-beta", "v2.8.0/../../x", "v٢.8.0", "v2.8.0\n", "nightly", "v99999.0.0", ""]
        self.assertEqual(self.offered(*map(release, odd), release("v3.0.0", draft=True, published=None), release("v2.7.1")), "2.7.1")
        self.assertEqual([parsed(tag) for tag in odd], [None] * len(odd))

    # Answers nobody vouches for

    def test_a_broken_answer_is_said_and_offers_nothing(self):
        good = release("v2.8.0")
        for body in (b"", b"<html>Sign in to the network</html>", b"\xff\xfe", b"[" * 200000, b"null", {}, {"message": "rate limit"}, [],
                     [None], [[]], ["v2.8.0"], [{}], [release("nightly")], [{**good, "tag_name": 28}], [{**good, "prerelease": 0}],
                     [{**good, "draft": None}], [{**good, "published_at": None}], [{**good, "published_at": "<b>today</b>"}]):
            self.server.answer = answers(body)
            result = self.check()
            self.assertEqual((result["outcome"], result["problem"]["code"]), ("failed", "update-answer"), body[:3] if isinstance(body, bytes) else body)
            self.assertEqual(set(result["problem"]["message"]), {"en", "zh"})

    def test_a_refusal_of_github_is_said(self):
        for status in (403, 404, 429, 500):
            self.server.answer = answers({"message": "no"}, status)
            self.assertEqual(self.check()["problem"]["code"], "update-answer")

    def test_an_answer_over_the_bound_is_not_read_to_its_end(self):
        self.server.answer = answers(b" " * (updates.MAX_ANSWER + 1) + b"[]")
        self.assertEqual(self.check()["problem"]["code"], "update-answer")

    def test_silence_drips_and_a_dead_line_end(self):
        stop = threading.Event()
        self.addCleanup(stop.set)

        def drip(handler):
            handler.send_response(200)
            handler.send_header("Content-Length", "100000")
            handler.end_headers()
            with contextlib.suppress(OSError):  # LabViz hangs up.
                while not stop.wait(0.05):
                    handler.wfile.write(b" ")
        with patch.object(updates, "WAIT", 0.3), patch.object(updates, "DEADLINE", 0.6):
            for answer in (lambda _: stop.wait(5), drip, lambda handler: handler.wfile.write(b"nonsense\r\n\r\n")):
                self.server.answer = answer
                started = time.monotonic()
                self.assertEqual(self.check()["problem"]["code"], "update-unreachable")
                self.assertLess(time.monotonic() - started, 4)
        # And a click afterwards asks again.
        self.server.answer = answers([release("v2.8.0")])
        self.assertEqual(self.check()["version"], "2.8.0")
        self.address = "http://127.0.0.1:9/"
        self.assertEqual(self.check()["problem"]["code"], "update-unreachable")

    # The way to the page

    def test_other_pages_and_unknown_requests_are_refused(self):
        for headers in ({"Origin": "http://127.0.0.1:1"}, {"X-LabViz-Desktop": "wrong"}):
            for route, method in (("", "GET"), ("/check", "POST"), ("/automatic", "POST")):
                self.assertEqual(self.call(route, method=method, **headers)[0], 403)
        for route, value in (("/automatic", {}), ("/automatic", {"automatic": 1}), ("/automatic", {"automatic": True, "address": "x"}),
                             ("/automatic", [True]), ("/other", {"automatic": True})):
            status, body = self.call(route, value)
            self.assertEqual((status, body["code"]), (400, "update-request"), (route, value))
        self.assertEqual(self.call("/check")[0], 400)
        self.assertEqual(self.server.seen, [])

    def test_a_setting_that_cannot_be_saved_is_said_and_stays_as_it_was(self):
        with patch.object(updates, "atomic", side_effect=PermissionError(13, "denied", str(self.store))):
            status, body = self.call("/automatic", {"automatic": True})
        self.assertEqual((status, body["code"]), (409, "update-setting-not-saved"))
        self.assertNotIn("update-check.json", json.dumps(body))
        self.assertFalse(self.call()[1]["automatic"])
        self.assertEqual(self.server.seen, [])

    # The rest of the program

    def test_the_setting_is_a_file_of_the_session_folder_and_no_preference(self):
        self.call("/automatic", {"automatic": True})
        self.finished()
        self.assertEqual([p.name for p in self.profile.iterdir()], ["session"])
        self.assertEqual([p.name for p in self.store.parent.iterdir()], ["update-check.json"])

    def test_the_version_of_this_source_is_one_the_check_understands(self):
        self.assertIsNotNone(parsed(controller.program_version(ROOT.parent)))

    def test_the_contract_names_what_the_runtime_does(self):
        contract = json.loads((ROOT / "contracts/desktop-v1.json").read_text(encoding="utf-8"))["updateCheck"]
        self.assertEqual(contract["address"], updates.ADDRESS)
        self.assertEqual(contract["maximumAnswerBytes"], updates.MAX_ANSWER)
        self.assertEqual(contract["deadlineSeconds"], updates.DEADLINE)
        self.assertEqual(contract["refusals"], sorted(updates.TEXTS))


if __name__ == "__main__":
    unittest.main()
