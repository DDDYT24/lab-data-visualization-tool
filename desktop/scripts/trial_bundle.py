"""Make a bundle for headless trials: a copy of a built one with the sources of this checkout.

    LABVIZ_PACKAGE_BUILD=1 npx next build          (in V2.0/web, after a change of the client)
    python desktop/scripts/trial_bundle.py <built bundle> <trial bundle>

The trial bundle is made when it is missing and brought up to date otherwise. It is for
`headless_session.mjs`, `kill_acceptance.py` and `long_session.py` only: it has no provenance and
is never a candidate for a release, which `stage_d6.py` makes.
"""
import argparse
import hashlib
import importlib.util
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('built', type=Path)
    parser.add_argument('trial', type=Path)
    args = parser.parse_args()
    built, trial = args.built.resolve(), args.trial.resolve()
    if trial == built or trial in built.parents:
        raise SystemExit('Choose a folder of its own for the trial bundle.')
    if not trial.exists():
        shutil.copytree(built, trial)
        (trial / 'TRIAL').touch()
    if not (trial / 'TRIAL').exists():
        raise SystemExit('This folder was not made by this script.')
    spec = importlib.util.spec_from_file_location('stage', ROOT / 'V2.0/packaging/windows-v23/stage_candidate.py')
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)

    payload = trial / 'app/V2.0'

    def replace(source, target):
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__'))

    dist = ROOT / 'V2.0/web/.next-v23-package'
    if dist.exists():
        for name in ('web', 'node_modules'):
            if (payload / name).exists():
                shutil.rmtree(payload / name)
        shutil.copytree(dist / 'standalone', payload, dirs_exist_ok=True)
        replace(dist / 'static', payload / 'web/.next-v23-package/static')
        replace(ROOT / 'V2.0/web/public', payload / 'web/public')
        stage.portable_web_config(payload / 'web')
    for name in ('labviz_api', 'migrations', 'samples/v22'):
        replace(ROOT / 'V2.0/api' / name, payload / 'api' / name)
    for name in ('contracts', 'assets'):
        replace(ROOT / 'V2.0' / name, payload / name)

    build = trial / 'app/candidate-build.json'
    epoch = re.search(r'^DATA_EPOCH = (\d+)$', (payload / 'api/labviz_api/installed_profile.py').read_text(encoding='utf-8'), re.MULTILINE)
    build.write_text(json.dumps({**json.loads(build.read_text()), 'dataEpoch': int(epoch.group(1))}, indent=2))
    manifest = trial / 'desktop-runtime.json'
    binding = json.loads(manifest.read_text())
    for source in (ROOT / 'desktop/runtime').glob('*.py'):
        shutil.copyfile(source, trial / 'runtime' / source.name)
        words = source.stem.split('_')
        key = words[0] + ''.join(word.title() for word in words[1:]) + 'Sha256'
        binding[key] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(binding, indent=2))
    print(trial)


if __name__ == '__main__':
    main()
