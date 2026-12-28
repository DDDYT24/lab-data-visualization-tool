"""Daily copies in the desktop: listed, made elsewhere, gone back to, and offered for damaged work."""
import json
import queue
import shutil
import threading
import unittest
from unittest.mock import patch

import test_maintenance_http  # First: it makes the runtime importable.
import controller
import maintenance
from labviz_api import daily_copies
from workbook_links import Dialog


class DailyCopiesTests(unittest.TestCase):
    request = test_maintenance_http.MaintenanceHttpTests.request

    def setUp(self):
        test_maintenance_http.MaintenanceHttpTests.setUp(self)
        self.maintenance = self.service.maintenance
        self.database = self.profile.data / 'labviz.db'
        self.logs = self.profile.root / 'logs'
        self.logs.mkdir()
        self.asked = []

    def tearDown(self):
        test_maintenance_http.MaintenanceHttpTests.tearDown(self)

    def copy(self, folder=None):
        return daily_copies.make_copy(self.profile.data, folder or self.profile.root / 'daily', references=[],
                                      identity={'profileId': self.profile.identifier, 'dataEpoch': 1})

    def ended(self, normal):
        maintenance.atomic(self.logs / 'desktop-service-exit.json', maintenance.encoded({'normal': normal}))

    def damage(self):
        self.database.write_bytes(b'not a database' * 1000)

    def choose_in_window(self, path):
        def emit(kind, **fields):
            self.asked.append(kind)
            threading.Thread(target=dialog.answer, args=({'requestId': fields['requestId'], 'path': path},)).start()
        dialog = Dialog(emit)
        self.maintenance.dialog = dialog

    def test_the_page_sees_the_copies_and_goes_back_only_to_one_of_them(self):
        self.assertEqual(self.request('/maintenance/daily')[2],
                         {'folder': None, 'problem': None, 'copies': [], 'canChoose': False})
        self.copy()
        before = self.database.read_bytes()
        self.damage()
        shown = self.request('/maintenance/daily')[2]['copies']
        self.assertEqual([copy['id'] for copy in shown], ['own-1'])
        for wrong in (None, '', 'own', '../own-1', 'own-1/..', 7):
            self.assertEqual(self.request('/maintenance/submit', {'action': 'go-back', 'copy': wrong})[0], 409)
        self.assertEqual(self.request('/maintenance/submit', {'action': 'go-back', 'copy': 'own-1'})[0], 202)
        result = self.maintenance.execute()
        self.assertEqual(result['state'], 'completed', result)
        self.assertEqual(len(self.database.read_bytes()), len(before))
        self.assertTrue((self.owner / result['setAside'] / 'labviz.db').read_bytes().startswith(b'not a database'))
        # What was replaced is listed, so that it can be deleted.
        self.assertIn(result['setAside'], {copy['id'] for copy in self.maintenance.space()['copies']})

    def test_a_copy_that_is_gone_changes_nothing(self):
        before = self.database.read_bytes()
        self.maintenance.submit({'action': 'go-back', 'copy': 'own-9'})
        self.assertEqual(self.maintenance.execute()['state'], 'failed')
        self.assertEqual(self.database.read_bytes(), before)

    def test_the_folder_is_chosen_in_the_window_and_never_named_by_the_page(self):
        self.assertEqual(self.request('/maintenance/daily-folder', {'own': False})[0], 409)
        disk = self.root / '备份 disk'
        disk.mkdir()
        self.copy()
        for wrong in ({'own': False, 'folder': 'C:/Windows'}, {'folder': 'C:/Windows'}, {'own': 'no'}, {}):
            self.assertEqual(self.request('/maintenance/daily-folder', wrong)[0], 409)
        self.choose_in_window(None)
        self.assertIsNone(self.request('/maintenance/daily-folder', {'own': False})[2]['folder'])
        for inside in (self.owner, self.owner / 'session', self.profile.data):
            self.choose_in_window(str(inside))
            self.assertEqual(self.request('/maintenance/daily-folder', {'own': False})[0], 409)
        self.choose_in_window(str(disk))
        self.assertEqual(self.request('/maintenance/daily-folder', {'own': False})[2]['folder'], str(disk.resolve()))
        self.assertEqual(set(self.asked), {'choose-folder'})

        # The copies of before stay until they are deleted.
        self.copy(disk / 'LabViz copies' / self.profile.identifier)
        self.assertEqual([copy['id'] for copy in self.maintenance.daily()['copies']], ['chosen-1', 'own-1'])
        self.assertIn('daily', {copy['reason'] for copy in self.maintenance.space()['copies']})
        self.assertEqual(self.request('/maintenance/delete-copy', {'id': maintenance.OWN_DAILY})[0], 200)
        self.assertEqual([copy['id'] for copy in self.maintenance.daily()['copies']], ['chosen-1'])

        self.copy()
        self.assertIsNone(self.request('/maintenance/daily-folder', {'own': True})[2]['folder'])
        # The one in use cannot be deleted.
        self.assertEqual(self.request('/maintenance/delete-copy', {'id': maintenance.OWN_DAILY})[0], 409)

    def test_the_page_may_ask_from_several_threads(self):
        self.copy()
        answers = []
        ask = lambda: answers.append(self.request('/maintenance/daily')[0] + self.request('/maintenance/space')[0])
        threads = [threading.Thread(target=ask) for _ in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(answers, [400] * 12)

    def test_the_database_is_checked_only_when_there_is_a_reason(self):
        damaged = lambda: maintenance.is_damaged(self.owner, self.payload)
        self.copy()
        with patch.object(daily_copies, 'check_database', side_effect=AssertionError('checked')):
            self.ended(True)
            self.assertFalse(damaged())
        # That receipt was for the run before: a run that is killed leaves none.
        self.assertFalse((self.logs / 'desktop-service-exit.json').exists())
        self.assertFalse(damaged())
        self.damage()
        self.assertTrue(damaged())
        self.ended(False)
        self.assertTrue(damaged())
        self.ended(True)
        self.assertFalse(damaged())
        self.ended(True)
        daily_copies.tell_problem(self.profile, 'database-damaged')
        self.assertTrue(damaged())
        self.database.unlink()
        self.ended(True)
        self.assertTrue(damaged())
        shutil.rmtree(self.profile.root / 'daily')
        # Without a copy there is nothing to offer: the services tell what is wrong.
        self.assertFalse(damaged())
        self.assertFalse(maintenance.is_damaged(self.root / 'new', self.payload))

    def offered(self, *actions):
        """What the window is told while these answers come in."""
        requests, told = queue.Queue(), []
        for action in actions:
            requests.put(action)
        with patch.object(controller, 'emit', lambda kind, **fields: told.append((kind, fields))):
            return controller.choose_copy(self.maintenance, requests), told

    def test_nothing_changes_until_a_copy_is_chosen_in_the_window(self):
        self.copy()
        self.damage()
        chosen, told = self.offered('show', 'copy-chosen:own-7', 'retry', 'stop')
        self.assertFalse(chosen)
        self.assertEqual([kind for kind, _ in told], ['choose-copy'])
        self.assertTrue(self.database.read_bytes().startswith(b'not a database'))
        json.dumps(told)

        chosen, _ = self.offered('copy-chosen:own-1')
        self.assertTrue(chosen)
        self.assertFalse(maintenance.is_damaged(self.owner, self.payload))

    def test_a_copy_that_is_damaged_too_leaves_the_choice_of_the_others(self):
        self.copy()
        with daily_copies.sqlite3.connect(self.database) as connection:
            connection.execute("INSERT INTO projects VALUES ('later')")
        connection.close()
        self.copy()
        self.damage()
        (self.profile.root / 'daily/copies/00000002/labviz.db').write_bytes(b'damaged as well')
        chosen, told = self.offered('copy-chosen:own-2', 'copy-chosen:own-1')
        self.assertTrue(chosen)
        offers = [([copy['id'] for copy in fields['copies']], fields['failed']) for kind, fields in told if kind == 'choose-copy']
        self.assertEqual(offers, [(['own-2', 'own-1'], False), (['own-1'], True)])
        self.assertFalse(list(self.profile.root.glob('*-staging-*')))


if __name__ == '__main__':
    unittest.main()
