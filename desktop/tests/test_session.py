"""Failure-oriented tests for durable drafts; no scientific database is written."""
import importlib.util
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / 'runtime/session.py'
spec = importlib.util.spec_from_file_location('desktop_session', SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'session'
        self.bases = {'p1': {'research': 'r1', 'figure': 'f1', 'project': 'c1'}}
        self.session = module.Session(self.root, 'profile', lambda _: self.bases)

    def tearDown(self):
        self.temp.cleanup()

    def draft(self, identifier='a'):
        return {'format': 'labviz-desktop-checkpoint-v1', 'profileId': 'profile', 'route': '/workspace/p1?workspace=research&researchTask=figures', 'checkpointId': identifier,
                'entries': {'figure:p1': {'version': 1, 'projectId': 'p1', 'base': {'research': 'r1', 'figure': 'f1'}, 'value': {'title': '未保存标题', 'undoDrafts': [{'title': 'old'}], 'redoDrafts': []}}}}

    def save(self, value=None):
        value = value or self.draft()
        self.session.begin(value['checkpointId'])
        return self.session.commit(value)

    def test_restart_preserves_draft_undo_and_exact_source_bytes(self):
        data = 'sample,value\ns1,中文\n'.encode()
        staged = self.session.stage(data)
        value = self.draft()
        value['entries']['figure:p1']['value']['file'] = {'__labvizFile': staged['id'], 'name': '科研数据.csv', 'size': len(data), 'type': 'text/csv', 'lastModified': 123}
        self.save(value)
        restarted = module.Session(self.root, 'profile', lambda _: self.bases)
        self.assertEqual(restarted.initial, value)
        self.assertEqual(restarted.file(staged['id']), data)
        self.assertFalse((self.root / 'labviz.db').exists())

    def test_disk_full_never_acknowledges_or_replaces_last_good_checkpoint(self):
        self.save()
        before = self.session.path.read_bytes()
        self.session.begin('b')
        real_replace = module.os.replace
        def full(source, destination):
            if module.io_path(Path(destination)) == module.io_path(self.session.path):
                raise OSError(28, 'Disk full')
            real_replace(source, destination)
        with patch.object(module.os, 'replace', side_effect=full), self.assertRaises(OSError):
            self.session.commit(self.draft('b'))
        self.assertIsNone(self.session.acknowledged)
        self.assertEqual(self.session.path.read_bytes(), before)

    def test_permission_failure_keeps_current_checkpoint(self):
        self.save()
        before = self.session.path.read_bytes()
        self.session.begin('b')
        with patch.object(module, 'atomic', side_effect=PermissionError('Read only')), self.assertRaises(PermissionError):
            self.session.commit(self.draft('b'))
        self.assertEqual(self.session.path.read_bytes(), before)
        self.assertIsNone(self.session.acknowledged)

    def test_revision_conflict_and_deleted_project_are_not_silently_rebased(self):
        self.save()
        before = self.session.path.read_bytes()
        for actual in ({'research': 'new', 'figure': 'f1'}, None):
            self.bases['p1'] = actual
            self.session.begin('b')
            with self.assertRaisesRegex(ValueError, 'revision changed'):
                self.session.commit(self.draft('b'))
            self.assertEqual(self.session.path.read_bytes(), before)

    def test_a_draft_with_nothing_unsaved_never_blocks_a_checkpoint(self):
        value = self.draft()
        project = next(e['projectId'] for e in value['entries'].values())
        value['entries'] = {'chart:p1': {'version': 1, 'projectId': project, 'base': {'research': None}, 'value': {'unsaved': False}}}
        self.save(value)
        self.bases['p1'] = None
        self.save(value)
        for held in ({'unsaved': True}, {}):
            value['entries']['chart:p1']['value'] = held
            with self.assertRaisesRegex(ValueError, 'revision changed'):
                self.save(value)

    def test_corrupt_checkpoint_is_retained_and_never_restored(self):
        self.session.path.write_bytes(b'{broken original')
        restarted = module.Session(self.root, 'profile', lambda _: self.bases)
        self.assertIsNone(restarted.initial)
        self.assertIsNotNone(restarted.warning)
        self.assertEqual(self.session.path.read_bytes(), b'{broken original')
        restarted.begin('a')
        restarted.commit(self.draft())
        self.assertEqual(next(self.root.glob('checkpoint.invalid-*.json')).read_bytes(), b'{broken original')

    def test_cancelled_checkpoint_cannot_acknowledge_a_later_transition(self):
        self.session.begin('a')
        self.session.cancel()
        with self.assertRaises(ValueError):
            self.session.commit(self.draft())
        self.session.begin('b')
        with self.assertRaises(ValueError):
            self.session.commit(self.draft())
        self.assertIsNone(self.session.acknowledged)

    def test_corrupt_or_unavailable_staged_file_blocks_checkpoint(self):
        staged = self.session.stage(b'source')
        (self.session.files / staged['id']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.session.file(staged['id'])
        with self.assertRaises(ValueError):
            self.session.file('../outside')

    def test_profile_version_route_and_component_boundaries(self):
        for field, bad in [('profileId', 'other'), ('format', 'v99'), ('route', 'https://example.test/'), ('route', '//example.test/'), ('route', '/workspace/p1#credential')]:
            value = self.draft(); value[field] = bad
            self.session.begin('a')
            with self.assertRaises(ValueError):
                self.session.commit(value)
        value = self.draft(); value['entries']['figure:p1']['version'] = 99
        self.session.begin('a')
        with self.assertRaises(ValueError):
            self.session.commit(value)


    def test_every_draft_of_the_web_client_has_a_name_that_is_known_here(self):
        source = SOURCE.parents[2] / 'V2.0/web/src'
        calls = [(path.name, call) for path in source.rglob('*.ts*') if '.test.' not in path.name
                 for call in re.findall(r'(?<!function )useDesktopDraft(?:<[^(]*>)?\(\s*([^,]+),', path.read_text(encoding='utf-8'))]
        self.assertGreater(len(calls), 10)
        for name, key in calls:
            text = (source / 'features/home' / name).read_text(encoding='utf-8') if key.isidentifier() else ''
            written = re.search(rf'const {key} = (.+);', text).group(1) if text else key
            self.assertIn(re.match(r'["`]([a-z-]+)', written).group(1), module.NAMESPACES, name)

    def test_settings_route_can_checkpoint_and_restore(self):
        value = self.draft(); value['route'] = '/settings'
        self.save(value)
        self.assertEqual(module.Session(self.root, 'profile', lambda _: self.bases).initial['route'], '/settings')

    def keep(self, title, identifier='draft'):
        value = self.draft(identifier); value['entries']['figure:p1']['value']['title'] = title
        return self.session.keep(value)

    def test_a_running_draft_is_kept_without_a_request_to_pause(self):
        self.save()
        self.session.begin('pause')
        self.assertEqual(self.keep('typed'), {'saved': True})
        self.assertEqual((self.session.pending, self.session.acknowledged), ('pause', None))
        restarted = module.Session(self.root, 'profile', lambda _: self.bases)
        self.assertEqual(restarted.initial['entries']['figure:p1']['value']['title'], 'typed')

    def test_work_in_many_projects_is_kept(self):
        value = self.draft('draft')
        for number in range(60):
            self.bases[f'q{number}'] = {'research': 'r1', 'figure': 'f1', 'project': 'c1'}
            for name in ('research', 'chart', 'figure', 'navigation'):
                value['entries'][f'{name}:q{number}'] = {'version': 1, 'projectId': f'q{number}', 'base': {}, 'value': {}}
        self.assertEqual(self.session.keep(value), {'saved': True})
        restarted = module.Session(self.root, 'profile', lambda _: self.bases)
        self.assertEqual(len(restarted.initial['entries']), 241)

    def test_a_running_draft_is_kept_beside_a_project_saved_since(self):
        self.bases['p1']['research'] = 'r2'
        self.keep('typed')
        self.assertIsNone(self.session.warning)
        self.assertEqual(list(self.root.glob('checkpoint.conflict-*')), [])

    def test_a_running_draft_keeps_its_files_and_lets_go_of_those_it_dropped(self):
        value = self.draft('draft')
        value['entries']['figure:p1']['value']['file'] = first = self.source(b'first')
        self.session.keep(value)
        value = self.draft('draft')
        value['entries']['figure:p1']['value']['file'] = second = self.source(b'second')
        self.session.keep(value)
        self.assertEqual([p.name for p in self.session.files.iterdir()], [second['__labvizFile']])
        self.assertNotEqual(first, second)

    def test_a_draft_that_could_not_be_read_stays_beside_the_next(self):
        self.save(); self.session.path.write_bytes(b'damaged')
        self.session = module.Session(self.root, 'profile', lambda _: self.bases)
        self.assertIsNotNone(self.session.warning)
        self.keep('typed')
        self.assertEqual([p.read_bytes() for p in self.root.glob('checkpoint.invalid-*')], [b'damaged'])

    def test_what_a_kill_left_half_written_is_removed_and_nothing_else(self):
        staged = self.source(b'data')
        value = self.draft(); value['entries']['figure:p1']['value']['file'] = staged
        self.save(value)
        for folder, name in ((self.root, 'checkpoint.json'), (self.session.files, staged['__labvizFile'])):
            (folder / (name + '.new-' + 'a' * 32)).write_bytes(b'half')
            (folder / (name + '.new-mine')).write_bytes(b'other')
        restarted = module.Session(self.root, 'profile', lambda _: self.bases)
        self.assertEqual(restarted.initial, value)
        self.assertEqual(sorted(p.name[-9:] for p in self.root.rglob('*.new-*')), ['.new-mine'] * 2)

    def request(self, path, value=None):
        """Ask as the page does; the answer without the socket."""
        raw = b'' if value is None else json.dumps(value).encode()
        handler = SimpleNamespace(path=path, command='GET' if value is None else 'POST', answer=None,
                                  headers={'Content-Length': str(len(raw))}, rfile=io.BytesIO(raw))
        handler.respond = lambda status, body: setattr(handler, 'answer', (status, body))
        self.session.handle(handler)
        return handler.answer

    def test_a_page_opened_again_gets_the_draft_of_now(self):
        value = self.draft('draft')
        self.assertEqual(self.request('/session/draft', value), (200, {'saved': True}))
        self.assertEqual(self.request('/session/state'), (200, {'initial': value, 'warning': None}))

    def test_a_full_disk_is_told_by_its_code_and_without_a_path(self):
        self.save(); before = self.session.path.read_bytes()
        errors = [OSError(28, 'No space left', 'C:/secret'), OSError(22, 'There is not enough', 'C:/secret', 39)]
        for error in errors:
            self.session.error = None
            with patch.object(module.os, 'fsync', side_effect=error):
                status, body = self.request('/session/draft', self.draft('draft'))
                self.assertEqual((status, body['code']), (409, 'storage-full'))
                # What fails while the person works does not hold up a later pause.
                self.assertIsNone(self.session.error)
                self.session.begin('b')
                status, body = self.request('/session/checkpoint', self.draft('b'))
                self.assertEqual((status, body['code']), (409, 'storage-full'))
                self.assertNotIn('secret', json.dumps(body))
            activity = {'ready': True, 'busy': False, 'pendingRequests': 0}
            self.assertEqual(self.request('/session/activity', activity)[1]['code'], 'storage-full')
            self.assertEqual(self.session.path.read_bytes(), before)
            self.assertEqual(list(self.root.rglob('*.new-*')), [])
        with patch.object(module.os, 'fsync', side_effect=PermissionError(13, 'Access denied', 'C:/secret')):
            body = self.request('/session/draft', self.draft('draft'))[1]
            self.assertEqual(body, {'saved': False, 'message': 'Access denied'})
        self.assertEqual(self.request('/session/draft', self.draft('draft'))[0], 200)

    def source(self, data):
        stored = self.session.stage(data)
        return {'__labvizFile': stored['id'], 'name': 'source.csv', 'size': len(data), 'type': 'text/csv', 'lastModified': 0}

    def test_reclaims_full_unreferenced_staging_after_durable_checkpoint(self):
        with patch.object(module, 'MAX_STAGING', 32):
            for n in range(4): self.session.stage(bytes([n]) * 8)
            with self.assertRaisesRegex(ValueError, 'staging is full'): self.session.stage(b'new')
            self.save()
            self.assertEqual(list(self.session.files.iterdir()), [])
            self.session.stage(b'new')

    def test_current_previous_and_retained_conflict_sources_are_protected(self):
        a=self.source(b'current'); value=self.draft('a'); value['entries']['figure:p1']['value']['file']=a; self.save(value)
        b=self.source(b'next'); value=self.draft('b'); value['entries']['figure:p1']['value']['file']=b; self.save(value)
        self.assertEqual(self.session.file(a['__labvizFile']), b'current')
        c=self.source(b'conflict'); value=self.draft('conflict'); value['entries']['figure:p1']['value']['file']=c
        self.bases['p1']['research']='new'
        with self.assertRaises(ValueError): self.save(value)
        self.bases['p1']['research']='r1'; self.session.stage(b'orphan')
        self.save(self.draft('empty-1')); self.save(self.draft('empty-2'))
        self.assertFalse((self.session.files/a['__labvizFile']).exists())
        self.assertFalse((self.session.files/b['__labvizFile']).exists())
        self.assertEqual(self.session.file(c['__labvizFile']), b'conflict')

    def test_failed_checkpoint_never_reclaims_unacknowledged_sources(self):
        self.save(); stored=self.source(b'recover after failed save'); original=module.atomic
        def fail(path,data):
            if path==self.session.path: raise OSError('disk full')
            return original(path,data)
        with patch.object(module,'atomic',side_effect=fail),self.assertRaises(OSError): self.save(self.draft('failed'))
        self.assertEqual(self.session.file(stored['__labvizFile']),b'recover after failed save')

    def test_corrupt_retained_snapshot_stops_cleanup_without_revoking_save(self):
        self.save(); retained=self.root/'checkpoint.invalid-retained.json'; retained.write_bytes(b'{original broken')
        stored=self.source(b'keep for recovery'); result=self.save(self.draft('next'))
        self.assertTrue(result['saved']); self.assertEqual(retained.read_bytes(),b'{original broken')
        self.assertEqual(self.session.file(stored['__labvizFile']),b'keep for recovery')

    def test_cleanup_refuses_unfamiliar_files_and_never_touches_outside(self):
        outside=Path(self.temp.name)/'outside'; outside.write_bytes(b'outside')
        import os
        link=self.session.files/('0'*64); os.link(outside,link)
        self.save()
        self.assertTrue(link.exists()); self.assertEqual(outside.read_bytes(),b'outside')

    def test_full_old_staging_can_recover_during_new_capture_without_dropping_active_files(self):
        self.save()
        with patch.object(module,'MAX_STAGING',32), patch.object(module,'MAX_CAPTURE_RESERVE',16):
            for n in range(4):self.session.stage(bytes([n])*8)
            self.session.begin('capture')
            x=self.source(b'xxxxxxxx');y=self.source(b'yyyyyyyy')
            self.assertEqual(len(list(self.session.files.iterdir())),6)
            with self.assertRaises(ValueError):self.source(b'beyond reserve')
            value=self.draft('capture');value['entries']['figure:p1']['value']['files']=[x,y]
            self.assertTrue(self.session.commit(value)['saved'])
            self.assertEqual(self.session.file(x['__labvizFile']),b'xxxxxxxx')
            self.assertEqual(self.session.file(y['__labvizFile']),b'yyyyyyyy')

    def test_a_log_beyond_its_limit_becomes_the_previous_one_and_only_one_is_kept(self):
        path=self.session.files/'services.log'
        with patch.object(module,'LOG_LIMIT',8):
            for text in (b'first run',b'second run',b'third'):
                with module.log_file(path) as log:log.write(text)
            with module.log_file(path) as log:log.write(b'+4')
        self.assertEqual(path.read_bytes(),b'third+4')
        self.assertEqual(path.with_name('services.log.old').read_bytes(),b'second run')

    def test_staging_without_a_verified_snapshot_never_discards_failed_recovery_material(self):
        with patch.object(module,'MAX_STAGING',8):
            ref=self.source(b'original');self.session.begin('capture')
            with self.assertRaises(ValueError):self.source(b'new file')
            self.assertEqual(self.session.file(ref['__labvizFile']),b'original')

    def test_capture_reserve_never_reclaims_before_a_failed_atomic_write(self):
        self.save()
        with patch.object(module,'MAX_STAGING',16),patch.object(module,'MAX_CAPTURE_RESERVE',8):
            old=[self.source(bytes([n])*8) for n in range(2)]
            self.session.begin('reserved');new=self.source(b'newbytes')
            value=self.draft('reserved');value['entries']['figure:p1']['value']['file']=new
            original=module.atomic
            def fail(path,data):
                if path==self.session.path:raise OSError('Disk full')
                return original(path,data)
            with patch.object(module,'atomic',side_effect=fail),self.assertRaises(OSError):self.session.commit(value)
            for n,ref in enumerate(old):self.assertEqual(self.session.file(ref['__labvizFile']),bytes([n])*8)
            self.assertEqual(self.session.file(new['__labvizFile']),b'newbytes')


if __name__ == '__main__':
    unittest.main()
