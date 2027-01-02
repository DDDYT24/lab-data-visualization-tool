"""Bounded desktop data operations. The controller stops writers before execution."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import threading
import time
import uuid

from session import atomic, encoded, failure, unlinked, io_path

DESKTOP_ID = 'org.labviz.desktop.preview'
# Keep in step with DATA_EPOCH in V2.0/api/labviz_api/installed_profile.py.
DATA_EPOCH = 5
HEX = re.compile(r'^[a-f0-9]{32}$')
DAILY = re.compile(r'^(own|chosen)-[0-9]{1,12}$')
OWN_DAILY = 'appdata/LabVizV23/daily'
#: The page asks from several threads, and the environment belongs to all of them.
ENVIRONMENT = threading.RLock()
#: The name of a backup in a folder the user picked, and the titles of the window's dialog for it.
OUTSIDE = 'LabViz-backup-%Y-%m-%d-%H%M%S'
TITLES = {'backup': 'Save the backup in this folder / 把备份保存到这个文件夹',
          'restore': 'Folder of the backup / 备份所在的文件夹'}
#: A record names each file of a backup; 100,000 files take about 15 MB.
RECORD_BYTES = 100_000_000
COPIES = {'backups/*': 'backup', 'appdata/LabVizV23/data.retained-*': 'set-aside', 'desktop.retained-*': 'set-aside'}


class Refused(ValueError):
    """What the page says in the user's language, by its code."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def read(path):
    return json.loads(unlinked(path).read_text(encoding='utf-8'))


def start_seconds(root, seconds):
    """How long the services of a profile may take to answer.

    Data of an older version is rewritten before anything answers. 27 MB a second were measured;
    a tenth of that is allowed for, because a start that is ended begins the upgrade anew.
    """
    root = Path(root)
    if not (root / 'data-schema.json').is_file() or read(root / 'data-schema.json')['dataEpoch'] >= DATA_EPOCH:
        return seconds
    size = sum(path.stat().st_size for path in (root / 'data').glob('labviz.db*'))
    return seconds + size / 2_700_000


def identity(owner):
    owner = unlinked(Path(owner).absolute())
    if read(owner / 'desktop-profile.json') != {
        'format': 'labviz-desktop-profile-v1', 'appId': DESKTOP_ID, 'root': str(owner)
    }:
        raise ValueError('The desktop profile identity differs')
    return owner


def restored_copy(base, copy_id):
    if not isinstance(copy_id, str) or not HEX.fullmatch(copy_id):
        raise ValueError('Invalid restored copy identity')
    target = identity(base / 'restored-profiles' / copy_id)
    receipt = read(target / 'desktop-restored-copy.json')
    if receipt.get('format') != 'labviz-desktop-restored-copy-v1' or receipt.get('appId') != DESKTOP_ID or receipt.get('copyId') != copy_id or receipt.get('profileId') != read(target / 'appdata/LabVizV23/profile.json')['profileId']:
        raise ValueError('The restored copy has not completed verification')
    return target


@contextmanager
def backend(owner, payload):
    """Reuse installed lifecycle contracts inside this desktop's private AppData."""
    import sys
    source = str(payload / 'V2.0/api')
    if source not in sys.path:
        sys.path.insert(0, source)
    from labviz_api.desktop_data import InstalledProfile
    with ENVIRONMENT:
        previous = os.environ.get('LOCALAPPDATA')
        os.environ['LOCALAPPDATA'] = str(owner / 'appdata')
        try:
            yield InstalledProfile.open(owner / 'appdata/LabVizV23')
        finally:
            if previous is None:
                os.environ.pop('LOCALAPPDATA', None)
            else:
                os.environ['LOCALAPPDATA'] = previous


def files(root):
    """Reject linked descendants before reading or copying any of their content."""
    from labviz_api.desktop_data import safe_files
    return safe_files(unlinked(root))


def digest(path):
    with io_path(unlinked(path)).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checkpoint_schema(owner, *, strict=False):
    path = owner / 'session/checkpoint.json'
    if not unlinked(path).exists():
        return 1
    from session import Session
    profile = read(owner / 'appdata/LabVizV23/profile.json')['profileId']
    check = Session(owner / 'session', profile, lambda _: {}, lambda _: [])
    if strict and check.warning:
        raise ValueError('The desktop checkpoint is incompatible or damaged; original bytes retained')
    return 1 if not check.warning else None


def backup(owner, payload, reason='user', outside=None):
    """Back up into the profile, or into a new folder `outside` it."""
    owner = identity(owner)
    identifier = uuid.uuid4().hex
    destination = unlinked(Path(outside) if outside else owner / 'backups' / identifier)
    destination.mkdir(parents=True, exist_ok=False)
    try:
        return copied(owner, payload, identifier, destination, reason)
    except BaseException:
        # Nothing refers to it, and on a full disk its files take the room the next try needs.
        shutil.rmtree(io_path(destination), ignore_errors=True)
        raise


def copied(owner, payload, identifier, destination, reason):
    """Fill one new backup folder; its record is written last and makes it one."""
    with backend(owner, payload) as profile:
        from labviz_api.desktop_data import backed_up
        with backed_up(profile, destination / 'data'):
            for relative in ('preferences.json', 'session'):
                source = unlinked(owner / relative)
                if source.is_dir():
                    for item in files(source):
                        target = unlinked(destination / 'desktop' / item.relative_to(owner))
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(item, target)
                elif source.is_file():
                    target = destination / 'desktop' / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
            content = {f.relative_to(destination).as_posix(): digest(f) for f in files(destination)}
            record = {'format': 'labviz-desktop-backup-v1', 'appId': DESKTOP_ID,
                'backupId': identifier, 'profileId': profile.identifier, 'dataEpoch': profile.epoch(),
                'checkpointSchema': checkpoint_schema(owner), 'createdUtcSeconds': time.time(), 'reason': reason, 'files': content}
            atomic(destination / 'desktop-backup.json', encoded({'manifest': record, 'sha256': hashlib.sha256(encoded(record)).hexdigest()}))
        verify(destination, payload)
        return {'backupId': identifier, 'backupDirectory': str(destination)}


def verify(directory, payload):
    directory = unlinked(directory)
    told = unlinked(directory / 'desktop-backup.json')
    try:
        envelope = read(told) if told.stat().st_size <= RECORD_BYTES else {}
        record = envelope['manifest']
        known = envelope['sha256'] == hashlib.sha256(encoded(record)).hexdigest() and record['format'] == 'labviz-desktop-backup-v1' and record['appId'] == DESKTOP_ID
    except (ValueError, KeyError, TypeError):
        known = False
    if not known:
        raise Refused('backup-damaged', 'Desktop backup manifest differs')
    if type(record['dataEpoch']) is not int or not 1 <= record['dataEpoch'] <= DATA_EPOCH:
        raise Refused('backup-newer', 'A compatible application is required for this backup epoch')
    actual = {f.relative_to(directory).as_posix(): digest(f) for f in files(directory) if f.name != 'desktop-backup.json' or f.parent != directory}
    if record['files'] != actual:
        raise Refused('backup-damaged', 'Desktop backup files differ; all copies retained')
    from labviz_api.desktop_data import verify_installed
    data = verify_installed(directory / 'data')
    if data['installed']['sourceProfileId'] != record['profileId']:
        raise ValueError('Backup profile identities differ')
    return record


def backup_in(folder):
    """The backup that is the picked folder, or the one in it: the folder it was saved in is picked too."""
    found = [path for path in (folder, *folder.iterdir()) if unlinked(path / 'desktop-backup.json').is_file()]
    if folder in found:
        return folder
    if len(found) != 1:
        raise Refused('backups-in-folder' if found else 'backup-not-found', 'Choose the folder of one backup')
    return found[0]


def keep_known_shares(base, target):
    from workbook_links import WorkbookLinks
    name = 'session/workbook-links.json'
    opened = lambda profile: WorkbookLinks(profile / name, lambda projects: {project: {} for project in projects})
    others = [base, *(profile for profile in (base / 'restored-profiles').iterdir() if profile != target)]
    opened(target).drop_foreign_shares({record['path'] for profile in others for record in opened(profile).records.values()})


def restore(directory, base, payload):
    base = identity(base)
    record = verify(directory, payload)
    if record['checkpointSchema'] != 1:
        raise ValueError('Resolve the saved checkpoint warning before restoring this desktop backup')
    identifier = uuid.uuid4().hex
    target = unlinked(base / 'restored-profiles' / identifier)
    target.mkdir(parents=True, exist_ok=False)
    atomic(target / 'desktop-profile.json', encoded({'format': 'labviz-desktop-profile-v1', 'appId': DESKTOP_ID, 'root': str(target)}))
    previous = os.environ.get('LOCALAPPDATA')
    os.environ['LOCALAPPDATA'] = str(target / 'appdata')
    try:
        from labviz_api.desktop_data import InstalledProfile, restore_new
        profile = InstalledProfile.open(target / 'appdata/LabVizV23', create=True)
        with profile.lock():
            restore_new(directory / 'data', profile)
        source = directory / 'desktop'
        for item in files(source) if source.exists() else []:
            output = unlinked(target / item.relative_to(source))
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, output)
        keep_known_shares(base, target)
        preferences = target / 'preferences.json'
        if preferences.exists():
            from preferences import checked
            value = checked(read(preferences), record['profileId'])
            value['profileId'] = profile.identifier
            atomic(preferences, encoded(value))
        checkpoint = target / 'session/checkpoint.json'
        if checkpoint.exists():
            value = read(checkpoint)['payload']
            value['profileId'] = profile.identifier
            atomic(checkpoint, encoded({'format': 'labviz-desktop-checkpoint-envelope-v1', 'payload': value, 'sha256': hashlib.sha256(encoded(value)).hexdigest()}))
        checkpoint_schema(target, strict=True)
        atomic(target / 'desktop-restored-copy.json', encoded({'format': 'labviz-desktop-restored-copy-v1', 'appId': DESKTOP_ID, 'copyId': identifier, 'profileId': profile.identifier, 'sourceBackupId': record['backupId'], 'createdUtcSeconds': record['createdUtcSeconds']}))
        return {'copyId': identifier, 'restoredProfileRoot': str(target), 'restoredProfileId': profile.identifier}
    finally:
        if previous is None:
            os.environ.pop('LOCALAPPDATA', None)
        else:
            os.environ['LOCALAPPDATA'] = previous


def size(path):
    total = 0
    for folder, _, names in os.walk(io_path(unlinked(path))):
        for name in names:
            try:
                total += os.lstat(os.path.join(folder, name)).st_size
            except FileNotFoundError:
                pass  # The window's own cache changes while it is counted.
    return total


def saved_copies(owner, other_folder=False):
    """The copies of the work that can be deleted: backups, and what going back has set aside.

    The daily copies inside the profile too, once they are made in another folder.
    """
    copies = []
    for pattern, kind in COPIES.items():
        for path in sorted(owner.glob(pattern)):
            if not HEX.fullmatch(path.name.rpartition('-')[2]):
                continue
            made = path.stat().st_mtime
            if kind == 'backup':
                # One without its record was cut off while it was written or deleted.
                record = unlinked(path / 'desktop-backup.json')
                try:
                    told = read(record)['manifest'] if record.exists() else {'reason': 'unfinished'}
                except (ValueError, KeyError, TypeError):
                    told = {'reason': 'unfinished'}  # Damaged: no backup any more, and it can go.
                # Backups made before V2.9 do not say why.
                made, reason = told.get('createdUtcSeconds', made), told.get('reason', 'backup')
            else:
                reason = kind
            copies.append({'id': path.relative_to(owner).as_posix(), 'reason': reason,
                           'createdUtcSeconds': made, 'bytes': size(path)})
    if other_folder and (owner / OWN_DAILY).is_dir():
        copies.append({'id': OWN_DAILY, 'reason': 'daily', 'bytes': size(owner / OWN_DAILY),
                       'createdUtcSeconds': (owner / OWN_DAILY).stat().st_mtime})
    return sorted(copies, key=lambda copy: copy['createdUtcSeconds'], reverse=True)


def delete_copy(owner, identifier, other_folder=False):
    if identifier not in {copy['id'] for copy in saved_copies(owner, other_folder)}:
        raise ValueError('This copy is not there any more')
    path = unlinked(owner / identifier)
    files(path)
    # Its record first: what a kill leaves is then no backup, and can be deleted again.
    io_path(path / 'desktop-backup.json').unlink(missing_ok=True)
    shutil.rmtree(io_path(path))


def daily(owner, payload):
    """The daily copies of the saved work, where they are made, and what kept the last one away."""
    with backend(owner, payload) as profile:
        from labviz_api.desktop_data import chosen_folder, copies_of, problem_of
        chosen = chosen_folder(profile)
        return {
            # The folder the user chose; the two levels below it are ours.
            'folder': str(chosen.parents[1]) if chosen else None,
            'problem': problem_of(profile),
            'copies': [{'id': copy['id'], 'createdUtcSeconds': copy['createdUtcSeconds'],
                        'checkedUtcSeconds': copy['checkedUtcSeconds'], 'complete': not copy['missing']} for copy in copies_of(profile)],
        }


def go_back(owner, payload, identifier, incomplete=False):
    """Put a daily copy in the place of the saved work, with the writer stopped."""
    with backend(owner, payload) as profile:
        from labviz_api.desktop_data import go_back_to_copy, tell_problem
        retained = go_back_to_copy(profile, identifier, incomplete=incomplete)
        tell_problem(profile, None)
        return {'copy': identifier, 'setAside': 'appdata/LabVizV23/' + retained.name}


def is_damaged(owner, payload):
    """Whether the saved work is damaged and a daily copy could take its place.

    Asked before the services open it, and only when there is a reason: the last end was not a
    normal one, the daily copy found damage, or the database is gone.
    """
    root = owner / 'appdata/LabVizV23'
    if not (root / 'profile.json').is_file():
        return False
    with backend(owner, payload) as profile:
        from labviz_api.desktop_data import DatabaseDamagedError, check_opens, copies_of, problem_of, recover_profile
        receipt = unlinked(root / 'logs/desktop-service-exit.json')
        try:
            normal = read(receipt).get('normal') is True
        except (OSError, ValueError, AttributeError):
            normal = False
        # Written at a normal end only for that run: a kill leaves none.
        receipt.unlink(missing_ok=True)
        recover_profile(profile)
        database = profile.data / 'labviz.db'
        if (normal and problem_of(profile) != 'database-damaged' and database.is_file()) or not copies_of(profile):
            return False
        try:
            check_opens(database)
        except DatabaseDamagedError:
            return True
        except (OSError, sqlite3.Error):
            return False  # Not readable now: the services find out, and tell it.
        return False


def clear_cache(owner, payload):
    """Remove only the regenerable calculation cache, with the writer stopped."""
    owner = identity(owner)
    with backend(owner, payload) as profile, profile.lock():
        if profile.epoch() > DATA_EPOCH:
            raise ValueError('A compatible runtime is required before clearing this cache')
        target = unlinked(profile.root / 'cache/matplotlib')
        if not target.exists():
            return {'removedFiles': 0, 'removedBytes': 0, 'cache': 'matplotlib'}
        if not target.is_dir():
            raise ValueError('The calculation cache is not a directory')
        # Check the entire tree before the first deletion, including empty junctions.
        members = files(target)
        directories = sorted((unlinked(p) for p in target.rglob('*') if p.is_dir()),
                             key=lambda p: len(p.parts), reverse=True)
        size = sum(p.stat().st_size for p in members)
        for path in members:
            io_path(unlinked(path)).unlink()
        for path in directories:
            io_path(unlinked(path)).rmdir()
        io_path(target).rmdir()
        return {'removedFiles': len(members), 'removedBytes': size, 'cache': 'matplotlib'}


class Maintenance:
    def __init__(self, owner, base, payload):
        self.owner, self.base, self.payload = identity(owner), identity(base), payload
        self.lock = threading.Lock()
        self.pending = None
        self.exit_pending = False
        self.suspension_pending = False
        self.warned = None  # The daily copy of which the user knows that files are lost.
        self.dialog = None  # Asks the native window for a folder, when that window can.
        self.status_path = owner / 'maintenance.json'
        self.result = read(self.status_path) if self.status_path.exists() else None
        if self.result and self.result.get('state') == 'waiting':
            # The program ended in the middle of it, and nobody works on it any more.
            if self.result.get('action') in {'backup', 'prepare-update'}:
                self.discard_unfinished()
            self.result |= {'state': 'failed', 'code': 'interrupted',
                            'message': 'LabViz ended before this data operation was finished. Start it again.'}
            self.record()

    def discard_unfinished(self):
        parent = unlinked(self.owner / 'backups')
        begun = [path for path in parent.iterdir() if HEX.fullmatch(path.name)] if parent.exists() else []
        if self.result.get('outside'):
            begun.append(Path(self.result['outside']))
        for path in begun:
            if path.is_dir() and not unlinked(path / 'desktop-backup.json').exists():
                shutil.rmtree(io_path(path), ignore_errors=True)

    def record(self):
        """Keep the state for the next start; a full disk does not stop the program over it."""
        try:
            atomic(self.status_path, encoded(self.result))
        except OSError:
            pass

    def profile_status(self):
        copies = []
        unavailable = 0
        parent = unlinked(self.base / 'restored-profiles')
        if parent.exists():
            for path in sorted(parent.iterdir()):
                if not HEX.fullmatch(path.name):
                    continue
                try:
                    target = restored_copy(self.base, path.name)
                    receipt = read(target / 'desktop-restored-copy.json')
                    copies.append({'copyId': path.name, 'profileId': receipt['profileId'],
                                   # Of the backup it was made from; copies of 2.8 do not say it.
                                   'createdUtcSeconds': receipt.get('createdUtcSeconds')})
                except (ValueError, KeyError, TypeError, OSError):
                    unavailable += 1
        selection = unlinked(self.base / 'profile-selection.json')
        selected = None
        if selection.exists():
            value = read(selection)
            if (set(value) != {'format', 'appId', 'copyId'}
                    or value['format'] != 'labviz-desktop-selection-v1' or value['appId'] != DESKTOP_ID):
                raise ValueError('The selected desktop profile identity differs')
            restored_copy(self.base, value['copyId'])
            selected = value['copyId']
        active = next((row['copyId'] for row in copies
                       if self.owner == self.base / 'restored-profiles' / row['copyId']), None)
        return {'activeCopyId': active, 'nextCopyId': selected, 'copies': copies,
                'unavailableCopies': unavailable}

    def select_copy(self, copy_id):
        with self.lock:
            if self.pending or self.exit_pending or self.suspension_pending:
                raise ValueError('Wait for the current data operation or exit to finish before selecting a profile')
            self.open_next(copy_id)
            return {'selected': True, 'nextCopyId': copy_id}

    def open_next(self, copy_id):
        """The profile the next start of the program opens; None for the original one."""
        selection = unlinked(self.base / 'profile-selection.json')
        if copy_id is None:
            if selection.exists():
                selection.unlink()
        else:
            restored_copy(self.base, copy_id)
            atomic(selection, encoded({'format': 'labviz-desktop-selection-v1',
                'appId': DESKTOP_ID, 'copyId': copy_id}))

    def other_folder(self):
        with backend(self.owner, self.payload) as profile:
            from labviz_api.desktop_data import chosen_folder
            return chosen_folder(profile) is not None

    def space(self):
        return {'totalBytes': size(self.owner), 'copies': saved_copies(self.owner, self.other_folder())}

    def daily(self):
        return {**daily(self.owner, self.payload), 'canChoose': self.dialog is not None}

    def choose_daily_folder(self, own):
        """The page asks for the dialog or for the folder of the profile, never for a path."""
        path = None
        if not own:
            if self.dialog is None:
                raise ValueError('This window cannot choose a folder')
            path = self.dialog.ask_folder('Folder for the daily backups / 每日备份的文件夹')
            if path is None:
                return self.daily()
            if unlinked(Path(path)).resolve().is_relative_to(self.base.resolve()):
                raise ValueError('Choose a folder outside the data of LabViz')
        with self.lock, backend(self.owner, self.payload) as profile:
            from labviz_api.desktop_data import choose_folder
            choose_folder(profile, None if own else Path(path))
        return self.daily()

    def delete_copy(self, identifier):
        with self.lock:
            if self.pending or self.exit_pending or self.suspension_pending:
                raise ValueError('Wait for the current data operation or exit to finish before deleting a copy')
            delete_copy(self.owner, identifier, self.other_folder())
            return self.space()

    def submit_outside(self, action):
        """Back up into a folder, or restore from one. The page asks for the dialog, never for a path."""
        if action not in TITLES:
            raise ValueError('Unknown desktop maintenance operation')
        if self.dialog is None:
            raise ValueError('This window cannot choose a folder')
        path = self.dialog.ask_folder(TITLES[action])
        if path is None:
            return self.result
        try:
            folder = unlinked(Path(path)).resolve(strict=True)
            if action == 'restore':
                place = backup_in(folder)
            else:
                if folder.is_relative_to(self.base.resolve()):
                    raise ValueError('Choose a folder outside the data of LabViz')
                place = folder / time.strftime(OUTSIDE)
                # Whether anything may be written there is known before the services stop.
                place.mkdir()
                place.rmdir()
        except Refused:
            raise
        except (OSError, ValueError) as error:
            raise Refused('folder-unusable', 'This folder cannot be used') from error
        return self.submit({'action': action}, str(place))

    def submit(self, value, outside=None):
        if not isinstance(value, dict) or not set(value) <= {'action', 'backupId', 'copy', 'requestId'} or value.get('action') not in {'backup', 'verify', 'restore', 'prepare-update', 'clear-cache', 'go-back'}:
            raise ValueError('Unknown desktop maintenance operation')
        if value['action'] in {'verify', 'restore'} and outside is None and not HEX.fullmatch(value.get('backupId', '')):
            raise ValueError('Choose an owned backup')
        if value['action'] == 'go-back' and not DAILY.fullmatch(str(value.get('copy'))):
            raise ValueError('Choose a daily copy')
        with self.lock:
            if self.exit_pending:
                raise ValueError('Exit is pending. Cancel exit before starting data maintenance.')
            if self.suspension_pending:
                raise ValueError('Suspension is pending. Reopen the workspace before starting data maintenance.')
            if self.pending:
                raise ValueError('A desktop data operation is already in progress')
            request_id = value.get('requestId', uuid.uuid4().hex)
            if not HEX.fullmatch(request_id):
                raise ValueError('Invalid data operation identity')
            pending = {**value, 'requestId': request_id, 'startedUtcSeconds': time.time()}
            if outside is not None:
                pending['outside'] = outside
            waiting = {**pending, 'state': 'waiting'}
            atomic(self.status_path, encoded(waiting))
            self.pending, self.result = pending, waiting
            return self.result

    def check_exit(self, probe):
        """Fence submissions atomically with the controller's final idle check."""
        with self.lock:
            result = probe(self.pending is not None)
            self.exit_pending = result == 'exit-ready'
            return result

    def reopen_exit(self):
        with self.lock:
            self.exit_pending = False

    def commit_suspension(self, probe, maintenance_mode):
        with self.lock:
            if self.pending is not None and not maintenance_mode:
                return False
            if not probe():
                return False
            self.suspension_pending = True
            return True

    def reopen_suspension(self):
        with self.lock:
            self.suspension_pending = False

    def fail(self, message, code=None):
        """`message` is a text or the error itself; a full disk goes with its code."""
        told = failure(message) if isinstance(message, Exception) else {'message': message, 'code': code}
        with self.lock:
            if self.pending:
                self.result = {**self.pending, 'state': 'failed', 'message': told['message'][:1000]}
                if told.get('code'):
                    self.result['code'] = told['code']
                self.record()
                self.pending = None

    def execute(self):
        job = self.pending
        try:
            if job['action'] in {'backup', 'prepare-update'}:
                result = backup(self.owner, self.payload, outside=job.get('outside'))
            elif job['action'] == 'clear-cache':
                result = clear_cache(self.owner, self.payload)
            elif job['action'] == 'go-back':
                result = go_back(self.owner, self.payload, job['copy'], self.warned == job['copy'])
            else:
                directory = unlinked(Path(job['outside']) if 'outside' in job else self.owner / 'backups' / job['backupId'])
                if job['action'] == 'verify':
                    with backend(self.owner, self.payload):
                        verify(directory, self.payload)
                    result = {'verified': True, 'backupId': job['backupId']}
                else:
                    with backend(self.owner, self.payload):
                        result = restore(directory, self.base, self.payload)
                    # Who restores a backup wants to work with it; the page says how to stay here.
                    self.open_next(result['copyId'])
            with self.lock:
                self.result = {**job, **result, 'state': 'completed'}
                self.record()
                self.pending = None
            return self.result
        except Exception as error:
            if failure(error).get('code') == 'copy-incomplete':
                self.warned = job['copy']
            self.fail(error)
            return self.result

    def handle(self, handler):
        try:
            if handler.command == 'GET' and handler.path == '/maintenance/space':
                handler.respond(200, self.space())
            elif handler.command == 'GET' and handler.path == '/maintenance/daily':
                handler.respond(200, self.daily())
            elif handler.command == 'GET' and handler.path == '/maintenance/status':
                entries = []
                parent = unlinked(self.owner / 'backups')
                if parent.exists():
                    for path in sorted(parent.iterdir(), reverse=True):
                        if HEX.fullmatch(path.name) and unlinked(path / 'desktop-backup.json').exists():
                            record = read(path / 'desktop-backup.json')['manifest']
                            entries.append({key: record[key] for key in ('backupId', 'createdUtcSeconds')})
                handler.respond(200, {'operation': self.result, 'backups': entries[:100], 'canChoose': self.dialog is not None,
                                     'profiles': self.profile_status()})
            elif handler.command == 'POST':
                count = int(handler.headers.get('Content-Length', '0'))
                if not 0 < count <= 4096:
                    raise ValueError('Invalid maintenance request size')
                value = json.loads(handler.rfile.read(count))
                if handler.path == '/maintenance/select-copy':
                    if set(value) != {'copyId'} or (value['copyId'] is not None and (not isinstance(value['copyId'], str) or not HEX.fullmatch(value['copyId']))):
                        raise ValueError('Choose a restored profile')
                    handler.respond(200, self.select_copy(value['copyId']))
                elif handler.path == '/maintenance/delete-copy':
                    if set(value) != {'id'} or not isinstance(value['id'], str):
                        raise ValueError('Choose a copy')
                    handler.respond(200, self.delete_copy(value['id']))
                elif handler.path == '/maintenance/daily-folder':
                    if set(value) != {'own'} or type(value['own']) is not bool:
                        raise ValueError('Choose a folder')
                    handler.respond(200, self.choose_daily_folder(value['own']))
                elif handler.path == '/maintenance/submit-outside':
                    if set(value) != {'action'}:
                        raise ValueError('Unknown data operation')
                    handler.respond(202, self.submit_outside(value['action']))
                elif handler.path == '/maintenance/submit':
                    handler.respond(202, self.submit(value))
                else:
                    raise ValueError('Unknown data operation')
            else:
                raise ValueError('Unknown data operation')
        except (ValueError, KeyError, TypeError, OSError) as error:
            handler.respond(409, failure(error))
