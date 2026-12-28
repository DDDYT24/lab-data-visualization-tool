"""The desktop runtime reaches the service's data through one module, which Setup can run alone."""
import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
API = ROOT / 'V2.0/api/labviz_api'
DOOR = 'labviz_api.desktop_data'


def imports(path):
    """The modules a file imports anywhere in it, those of its own package as labviz_api.*"""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            found |= {name.name for name in node.names}
        elif isinstance(node, ast.ImportFrom):
            module = ('labviz_api.' if node.level else '') + (node.module or '')
            found |= {module} if node.module and module != 'labviz_api' else {module.rstrip('.') + '.' + name.name for name in node.names}
    return found


def setup_modules():
    sys.path.insert(0, str(ROOT / 'desktop/packaging'))
    spec = importlib.util.spec_from_file_location('one_door_build', ROOT / 'desktop/packaging/build_candidate.py')
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    return build.SETUP_MODULES


class OneDoorTests(unittest.TestCase):
    def test_the_runtime_imports_nothing_else_of_the_service(self):
        used = {(path.name, module) for path in (ROOT / 'desktop/runtime').glob('*.py')
                for module in imports(path) if module.split('.')[0] == 'labviz_api'}
        self.assertEqual({module for _, module in used}, {DOOR})
        self.assertEqual({name for name, _ in used}, {'installation.py', 'maintenance.py', 'service_runner.py'})

    def test_setup_carries_the_door_and_all_it_needs_and_no_more(self):
        waiting, reached = ['__init__', DOOR.split('.')[1]], set()
        while waiting:
            name = waiting.pop()
            if name in reached:
                continue
            reached.add(name)
            for module in imports(API / (name + '.py')):
                top, _, rest = module.partition('.')
                if top == 'labviz_api':
                    waiting.append(rest)
                else:
                    self.assertIn(top, sys.stdlib_module_names, name)
        self.assertEqual({name + '.py' for name in reached}, set(setup_modules()))

    def test_the_files_setup_carries_run_without_the_packages_of_the_service(self):
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder) / 'labviz_api'
            package.mkdir()
            for name in setup_modules():
                (package / name).write_bytes((API / name).read_bytes())
            code = ('import json,sys;sys.path.insert(0,sys.argv[1]);import labviz_api.desktop_data as d;'
                    'print(json.dumps([d.__file__,all(hasattr(d,n) for n in d.__all__)]))')
            answer = subprocess.run([sys.executable, '-I', '-S', '-c', code, folder], capture_output=True, text=True,
                                    env={**os.environ, 'PYTHONUTF8': '1'})
            self.assertEqual(answer.returncode, 0, answer.stderr)
            where, complete = json.loads(answer.stdout)
            self.assertTrue(complete and Path(where).samefile(package / 'desktop_data.py'))


if __name__ == '__main__':
    unittest.main()
