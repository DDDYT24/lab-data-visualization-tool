"""Linked workbooks: saves are noticed, copies are whole, and the path stays in the profile."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
import workbook_links as links_module
from preferences import Preferences
from workbook_links import Dialog, WorkbookLinks

FOLDER = "Folder-Mark-7f3 结果"
PROJECT, OTHER = "project-one", "project-two"


def workbook(text):
    target = io.BytesIO()
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", text * 50)
    return target.getvalue()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save_as_excel(path, data):
    """A new file takes the name; the old one is moved away and deleted."""
    fresh, old = path.with_name("8A1B2C00"), path.with_name("8A1B2C01.tmp")
    fresh.write_bytes(data)
    os.rename(path, old)
    os.rename(fresh, path)
    old.unlink()


@contextlib.contextmanager
def held(path):
    """Another program that lets nobody else read, and writes meanwhile."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = ctypes.c_void_p
    handle = kernel.CreateFileW(str(path), 0xC0000000, 0, None, 3, 0, None)
    assert handle != ctypes.c_void_p(-1).value, ctypes.get_last_error()
    import msvcrt

    with os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY), "r+b") as stream:
        yield stream


class LinkTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.folder = root / FOLDER
        self.folder.mkdir()
        self.profile = root / "profile"
        (self.profile / "session").mkdir(parents=True)
        self.store = self.profile / "session/workbook-links.json"
        self.path = self.folder / "Growth.xlsx"
        self.path.write_bytes(workbook("first"))
        self.projects = {PROJECT, OTHER}
        self.answers = [str(self.path)]
        self.seen = []  # Everything the page received.
        self.start()
        self.addCleanup(self.stop)

    def ask(self, kind, **values):
        self.asked = {"type": kind, **values}
        if self.answers:
            self.dialog.answer({"requestId": values["requestId"], "path": self.answers.pop(0)})

    def bases(self, projects):
        return {project: {} if project in self.projects else None for project in projects}

    def start(self, *, dialog=True, **options):
        self.dialog = Dialog(self.ask) if dialog else None
        self.links = WorkbookLinks(self.store, self.bases, self.dialog, **{"interval": 0.1, **options})
        self.service = Preferences(self.profile / "preferences.json", "http://127.0.0.1:42001", "test")
        self.service.workbook_links = self.links

    def stop(self):
        self.links.close()
        self.service.close()

    def call(self, route, value=None, **headers):
        address = self.service.descriptor()["url"].replace("/preferences", "/workbook-links" + route)
        request = urllib.request.Request(
            address,
            data=None if value is None else json.dumps(value).encode(),
            headers={"Origin": self.service.origin, "X-LabViz-Desktop": self.service.token, **headers},
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                status, received, body = response.status, response.headers, response.read()
        except urllib.error.HTTPError as error:
            status, received, body = error.code, error.headers, error.read()
        self.seen.append(str(received).encode() + body)
        if received["Content-Type"] == "application/octet-stream":
            return status, body, received["X-LabViz-SHA256"]
        return status, json.loads(body), None

    def link(self, project=PROJECT, take=True):
        status, value, _ = self.call("/choose", {"projectId": project})
        self.assertEqual(status, 200, value)
        link = value["link"]
        if take:
            _, _, digest = self.call(f"/{link['id']}/content")
            link = self.call("/take", {"id": link["id"], "sha256": digest})[1]["link"]
            self.assertEqual(link["state"], "linked")
        return link

    def listed(self, project=PROJECT):
        status, value, _ = self.call("?projectId=" + project)
        self.assertEqual(status, 200, value)
        return value["links"]

    def until(self, state, project=PROJECT, digest=None, within=5):
        deadline = time.monotonic() + within
        while True:
            link = self.listed(project)[0]
            if link["state"] == state and (digest is None or link["copy"]["sha256"] == digest):
                return link
            if time.monotonic() > deadline:
                self.fail(f"Expected {state}, found {link}")
            time.sleep(0.05)

    def assert_stays(self, state, seconds=1.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.assertEqual(self.listed()[0]["state"], state)
            time.sleep(0.05)

    def watchers(self):
        return [t for t in threading.enumerate() if getattr(t, "_target", None) == self.links.follow]


class WatchingTests(LinkTests):
    def test_a_new_link_hands_over_its_file_and_is_in_step_once_the_project_took_it(self):
        before = self.path.read_bytes(), self.path.stat().st_mtime_ns
        link = self.link(take=False)
        self.assertEqual((link["name"], link["state"], link["taken"]), ("Growth.xlsx", "changed", None))
        self.assertRegex(link["id"], "^[a-f0-9]{32}$")
        status, data, digest = self.call(f"/{link['id']}/content")
        self.assertEqual((status, data, digest), (200, before[0], sha(before[0])))
        self.assertEqual(link["copy"]["sha256"], digest)
        link = self.call("/take", {"id": link["id"], "sha256": digest})[1]["link"]
        self.assertEqual((link["state"], link["taken"]), ("linked", digest))
        self.assertEqual((self.path.read_bytes(), self.path.stat().st_mtime_ns), before)

    def test_a_save_by_replacement_is_known_within_five_seconds_at_the_normal_pace(self):
        self.stop()
        self.start(interval=links_module.INTERVAL)
        self.link()
        data = workbook("second")
        save_as_excel(self.path, data)
        link = self.until("changed", digest=sha(data), within=5)
        self.assertEqual(self.call(f"/{link['id']}/content")[1], data)

    def test_a_save_in_place_is_noticed_for_workbooks_and_text(self):
        self.link()
        data = workbook("in place")
        self.path.write_bytes(data)
        self.until("changed", digest=sha(data))
        table = self.folder / "Counts.csv"
        table.write_bytes(b"a,b\n1,2\n")
        self.answers = [str(table)]
        self.link(OTHER)
        table.write_bytes(b"a,b\n1,3\n")
        self.until("changed", OTHER, sha(b"a,b\n1,3\n"))

    def test_after_several_quick_saves_the_last_one_is_reported(self):
        self.link()
        for number in range(12):
            data = workbook(f"save {number}")
            save_as_excel(self.path, data)
            time.sleep(0.04)
        link = self.until("changed", digest=sha(data))
        self.assertEqual(self.call(f"/{link['id']}/content")[1], data)

    def test_a_locked_file_is_named_and_read_once_it_is_free(self):
        good = self.link()["copy"]
        data = workbook("written while held")
        with held(self.path) as stream:
            stream.write(data)
            stream.truncate()
            stream.flush()
            link = self.until("unreadable")
            self.assertEqual(link["problem"]["code"], "workbook-locked")
            self.assertEqual(link["copy"], good)
            status, value, _ = self.call(f"/{link['id']}/content")
            self.assertEqual((status, value["code"]), (409, "workbook-locked"))
        self.assertIsNone(self.until("changed", digest=sha(data))["problem"])

    def test_a_half_written_workbook_is_never_handed_over(self):
        good = self.link()["copy"]
        data = workbook("a longer second version of the workbook")
        with self.path.open("wb") as stream:
            stream.write(data[: len(data) // 2])
            stream.flush()
            link = self.until("unreadable")
            self.assertEqual((link["problem"]["code"], link["copy"]), ("workbook-incomplete", good))
            self.assertEqual(self.call(f"/{link['id']}/content")[0], 409)
            stream.write(data[len(data) // 2 :])
        self.until("changed", digest=sha(data))

    def test_a_renamed_or_deleted_file_is_not_found_and_comes_back(self):
        good = self.link()["copy"]
        elsewhere = self.path.with_name("Growth (2).xlsx")
        self.path.rename(elsewhere)
        link = self.until("not-found")
        self.assertEqual((link["problem"]["code"], link["copy"]), ("workbook-not-found", good))
        elsewhere.rename(self.path)
        self.until("linked")
        data = self.path.read_bytes()
        self.path.unlink()
        self.until("not-found")
        self.path.write_bytes(data)
        self.until("linked")

    def test_a_new_time_of_saving_alone_is_no_change(self):
        self.link()
        os.utime(self.path, (time.time() + 60, time.time() + 60))
        self.assert_stays("linked")
        save_as_excel(self.path, self.path.read_bytes())
        self.assert_stays("linked")

    def test_a_file_over_the_bound_is_refused_and_not_read_every_second(self):
        good = self.link()["copy"]
        with self.path.open("r+b") as stream:
            stream.truncate(links_module.MAX_FILE + 1)
        link = self.until("unreadable")
        self.assertEqual((link["problem"]["code"], link["copy"]), ("workbook-too-large", good))
        opened, original = [], links_module.shared
        self.addCleanup(setattr, links_module, "shared", original)
        links_module.shared = lambda path: opened.append(1) or original(path)
        self.assert_stays("unreadable", 0.6)
        self.assertEqual(opened, [])
        data = workbook("small again")
        self.path.write_bytes(data)
        self.until("changed", digest=sha(data))

    def test_an_unchanged_file_is_not_opened(self):
        self.link()
        opened, original = [], links_module.shared
        self.addCleanup(setattr, links_module, "shared", original)
        links_module.shared = lambda path: opened.append(1) or original(path)
        self.assert_stays("linked", 0.6)
        self.assertEqual(opened, [])

    def test_a_second_save_within_the_same_whole_second_is_found_on_a_coarse_clock(self):
        self.link()
        first, second = workbook("aaaa"), workbook("bbbb")
        self.assertEqual(len(first), len(second))
        moment = (int(time.time()), int(time.time()))
        for data in (first, second):
            self.path.write_bytes(data)
            os.utime(self.path, moment)
            if data is first:
                self.until("changed", digest=sha(first))
        self.until("changed", digest=sha(second))

    def test_reading_does_not_stop_the_other_program_from_saving(self):
        with links_module.shared(self.path):
            save_as_excel(self.path, workbook("saved during the read"))

    def test_nobody_is_watched_for_a_closed_project(self):
        self.stop()
        self.start(follow_for=0.4)
        self.link()
        self.assertEqual(len(self.watchers()), 1)
        time.sleep(1)
        self.assertEqual(self.watchers(), [])
        self.assertEqual(self.listed()[0]["state"], "linked")  # Asked again, followed again.


class KeepingTests(LinkTests):
    def test_links_survive_a_restart_and_a_change_made_meanwhile_is_reported(self):
        link = self.link()
        self.stop()
        data = workbook("while LabViz was closed")
        save_as_excel(self.path, data)
        self.start()
        found = self.until("changed", digest=sha(data))
        self.assertEqual((found["id"], found["taken"]), (link["id"], link["taken"]))

    def test_two_links_do_not_disturb_each_other(self):
        first = self.link()
        second_path = self.folder / "Doses.xlsx"
        second_path.write_bytes(workbook("doses"))
        self.answers = [str(second_path)]
        second = self.link(OTHER)
        self.assertNotEqual(first["id"], second["id"])
        save_as_excel(second_path, workbook("new doses"))
        self.until("changed", OTHER)
        self.assertEqual([link["state"] for link in self.listed()], ["linked"])

    def test_the_same_file_again_is_the_same_link(self):
        link = self.link()
        self.answers = [str(self.path).upper()]
        again = self.link(take=False)
        self.assertEqual((again["id"], again["taken"]), (link["id"], link["taken"]))
        self.assertEqual(len(self.listed()), 1)

    def test_unlinking_removes_the_path_and_the_watcher(self):
        link = self.link()
        self.assertIn("Growth.xlsx", self.store.read_text(encoding="utf-8"))
        self.assertEqual(self.call("/unlink", {"id": link["id"]})[1], {"id": link["id"], "state": "unlinked"})
        self.assertNotIn("Growth.xlsx", self.store.read_text(encoding="utf-8"))
        self.assertEqual(self.listed(), [])
        for route, value in ((f"/{link['id']}/content", None), ("/unlink", {"id": link["id"]}),
                             ("/take", {"id": link["id"], "sha256": "0" * 64}), ("/locate", {"id": link["id"]})):
            status, answer, _ = self.call(route, value)
            self.assertEqual((status, answer["code"]), (404, "workbook-link-unknown"))
        time.sleep(0.3)
        self.assertEqual(self.watchers(), [])

    def test_a_moved_file_is_located_for_the_same_link(self):
        link = self.link()
        moved = self.folder / "moved" / "Renamed.xlsx"
        moved.parent.mkdir()
        self.path.rename(moved)
        self.until("not-found")
        self.answers = [str(moved)]
        found = self.call("/locate", {"id": link["id"]})[1]["link"]
        self.assertEqual((found["id"], found["name"], found["state"]), (link["id"], "Renamed.xlsx", "linked"))
        self.assertEqual(len(self.listed()), 1)

    def test_a_failed_locate_keeps_the_link(self):
        link = self.link()
        for answer, code in ((None, None), (str(self.folder / "missing.xlsx"), "workbook-not-found")):
            self.answers = [answer]
            status, value, _ = self.call("/locate", {"id": link["id"]})
            self.assertEqual((status, value.get("code")), (409 if code else 200, code))
        self.assertEqual(self.listed()[0]["state"], "linked")

    def test_the_link_of_a_deleted_project_goes_with_it(self):
        self.stop()
        self.start(follow_for=0.3)
        self.link()
        self.projects.remove(PROJECT)
        time.sleep(1)
        self.assertEqual(self.watchers(), [])
        self.assertNotIn("Growth.xlsx", self.store.read_text(encoding="utf-8"))

    def test_a_project_deleted_shortly_before_the_end_is_forgotten_at_the_next_start(self):
        self.link()
        self.stop()
        self.projects.remove(PROJECT)
        self.start()
        self.assertEqual(json.loads(self.store.read_bytes())["links"], [])

    def test_links_are_kept_while_the_projects_cannot_be_asked_for(self):
        self.link()
        self.stop()
        known, self.bases = self.bases, lambda projects: (_ for _ in ()).throw(OSError("offline"))
        self.start()
        self.bases = known
        self.assertEqual(len(self.listed()), 1)

    def test_a_closed_instance_no_longer_writes(self):
        link = self.link()
        old = self.links
        self.stop()
        before = self.store.read_bytes()
        with self.assertRaises(links_module.Refusal):
            old.unlink(link["id"])
        self.assertEqual(self.store.read_bytes(), before)
        self.start()

    def test_a_damaged_file_is_set_aside_and_said(self):
        self.stop()
        self.store.write_bytes(b"{broken")
        self.start()
        self.assertEqual(self.call("?projectId=" + PROJECT)[1]["problem"]["code"], "workbook-links-damaged")
        self.link()
        self.assertIsNone(self.call("?projectId=" + PROJECT)[1]["problem"])
        aside = list(self.store.parent.glob("workbook-links.json.invalid-*"))
        self.assertEqual([path.read_bytes() for path in aside], [b"{broken"])


class BoundaryTests(LinkTests):
    def test_no_answer_and_no_log_carries_the_path(self):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(errors):
            link = self.link()
            self.path.rename(self.folder / "away.xlsx")
            self.until("not-found")
            self.call(f"/{link['id']}/content")
            (self.folder / "away.xlsx").rename(self.path)
            with held(self.path) as stream:
                stream.write(workbook("held"))
                self.until("unreadable")
                self.call(f"/{link['id']}/content")
            self.answers = [str(self.folder / "none.xlsx"), str(self.folder), str(self.folder / "macro.exe")]
            while self.answers:
                self.assertEqual(self.call("/choose", {"projectId": PROJECT})[0], 409)
            self.call("/unlink", {"id": link["id"]})
        received = b"\n".join(self.seen) + errors.getvalue().encode()
        for form in (FOLDER, "Folder-Mark-7f3", json.dumps(FOLDER)[1:-1], self.directory.name.split("\\")[-1]):
            self.assertNotIn(form.encode(), received)
        self.assertNotIn(b":\\\\", received)

    def test_only_the_page_with_its_token_is_answered(self):
        link = self.link()
        for route, value in (("?projectId=" + PROJECT, None), (f"/{link['id']}/content", None),
                             ("/unlink", {"id": link["id"]}), ("/choose", {"projectId": PROJECT})):
            for headers in ({"Origin": "http://127.0.0.1:1"}, {"X-LabViz-Desktop": "wrong"}):
                self.assertEqual(self.call(route, value, **headers)[0], 403)
        self.assertEqual(self.listed()[0]["state"], "linked")

    def test_a_path_from_the_page_is_refused(self):
        for route, value in (("/choose", {"projectId": PROJECT, "path": str(self.path)}),
                             ("/choose", {"path": str(self.path)}), ("/locate", {"id": str(self.path)}),
                             ("/take", {"id": "x"}), ("/other", {}), ("/choose", ["projectId"])):
            self.assertIn(self.call(route, value)[0], (400, 404))
        self.assertEqual(self.call("/..%2f..%2fsecret/content")[0], 404)
        self.assertEqual(self.call("")[0], 400)
        self.assertEqual(self.call("/take", {"id": "a" * 5000, "sha256": ""})[0], 400)
        self.assertFalse(self.store.exists())

    def test_the_dialog_is_asked_once_at_a_time_and_takes_only_its_own_answer(self):
        self.answers = []
        results = []
        waiting = threading.Thread(target=lambda: results.append(self.call("/choose", {"projectId": PROJECT})))
        waiting.start()
        while self.dialog.identifier is None:
            time.sleep(0.01)
        self.assertEqual(self.call("/choose", {"projectId": OTHER})[1]["code"], "workbook-dialog-open")
        self.dialog.answer({"requestId": "0" * 32, "path": str(self.path)})
        time.sleep(0.1)
        self.assertEqual(results, [])
        self.dialog.answer({"requestId": self.dialog.identifier, "path": None})
        waiting.join(5)
        self.assertEqual(results[0][:2], (200, {"link": None}))
        self.assertFalse(self.store.exists())

    def test_a_dialog_left_open_does_not_outlive_the_services(self):
        self.answers = []
        waiting = threading.Thread(target=lambda: self.call("/choose", {"projectId": PROJECT}))
        waiting.start()
        while self.dialog.identifier is None:
            time.sleep(0.01)
        self.links.close()
        waiting.join(5)
        self.assertFalse(waiting.is_alive())

    def test_a_window_without_the_dialog_keeps_following_but_cannot_choose(self):
        self.link()
        self.stop()
        self.start(dialog=False)
        status, value, _ = self.call("?projectId=" + PROJECT)
        self.assertEqual((status, value["canChoose"], value["links"][0]["state"]), (200, False, "linked"))
        self.assertEqual(self.call("/choose", {"projectId": PROJECT})[1]["code"], "workbook-dialog-unavailable")

    def test_an_unknown_project_and_a_full_list_are_refused(self):
        self.assertEqual(self.call("/choose", {"projectId": "missing"})[1]["code"], "workbook-project-unknown")
        self.addCleanup(setattr, links_module, "MAX_LINKS", links_module.MAX_LINKS)
        links_module.MAX_LINKS = 0
        self.assertEqual(self.call("/choose", {"projectId": PROJECT})[1]["code"], "workbook-link-limit")

    def test_every_refusal_has_a_text_in_both_languages_and_every_code_is_used(self):
        source = (ROOT / "runtime/workbook_links.py").read_text(encoding="utf-8")
        for code, (english, chinese) in links_module.TEXTS.items():
            self.assertTrue(english.isascii() and english.endswith("."), code)
            self.assertTrue(chinese.endswith("。"), code)
            self.assertGreaterEqual(source.count(f'"{code}"'), 2, code)

    def test_a_problem_report_holds_codes_and_nothing_of_the_file_or_the_project(self):
        self.service.lifecycle = self.profile / "desktop-lifecycle.jsonl"
        events = [
            {"event": "failed", "utcSeconds": 1798000000.5, "message": str(self.path)},
            {"event": "checkpoint", "utcSeconds": 1798000001, "checkpointId": FOLDER},
            {"event": "sleep-blocked", "utcSeconds": 1798000002, "message": FOLDER},
            {"event": FOLDER, "utcSeconds": FOLDER}, {"event": "failed", "utcSeconds": FOLDER}, FOLDER,
        ]
        cut = json.dumps({"event": "failed", "message": FOLDER})[9:]
        self.service.lifecycle.write_text("\n".join([cut, *map(json.dumps, events)]) + "\n", encoding="utf-8")
        link = self.link()
        self.path.unlink()
        self.assertEqual(self.call(f"/{link['id']}/content")[0], 409)
        self.assertEqual(self.call("/choose", {"projectId": "Project-Mark-7f3"})[0], 409)
        self.call("/" + FOLDER.split()[0], {"path": str(self.path)})
        self.seen.clear()
        address = self.service.descriptor()["url"].replace("/preferences", "/problems")
        headers = {"Origin": self.service.origin, "X-LabViz-Desktop": self.service.token}
        with urllib.request.urlopen(urllib.request.Request(address, headers=headers), timeout=5) as response:
            text = response.read().decode()
        self.assertNotIn("Mark-7f3", text)
        self.assertNotIn("Growth", text)
        problems = json.loads(text)["problems"]
        self.assertEqual([entry["code"] for entry in problems if entry["place"] == ""], ["service-failed", "sleep-blocked"])
        found = {(entry["code"], entry["status"], entry["place"]) for entry in problems}
        self.assertIn(("workbook-not-found", 409, "GET /workbook-links"), found)
        self.assertIn(("workbook-project-unknown", 409, "POST /workbook-links"), found)
        self.assertTrue(all(list(entry) == ["time", "code", "status", "place", "count"] for entry in problems))
        with self.assertRaises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(urllib.request.Request(address, headers={**headers, "X-LabViz-Desktop": "wrong"}), timeout=5)
        with refused.exception as error:
            self.assertEqual(error.code, 403)

    def test_the_contract_names_what_the_runtime_does(self):
        contract = json.loads((ROOT / "contracts/desktop-v1.json").read_text(encoding="utf-8"))["workbookLinks"]
        self.assertEqual(contract["extensions"], list(links_module.EXTENSIONS))
        self.assertEqual(contract["refusals"], sorted(links_module.TEXTS))
        self.assertEqual(contract["maximumFileBytes"], links_module.MAX_FILE)
        self.assertEqual(contract["maximumLinks"], links_module.MAX_LINKS)


if __name__ == "__main__":
    unittest.main()
