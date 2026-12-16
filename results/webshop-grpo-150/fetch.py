"""Fetch and validate one WebShop GRPO checkpoint archive. Python 3.11+."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSETS = 'https://github.com/zhaopf23/alfworld-training/releases/download/webshop-grpo-step150-autodl-20261216/'


def verify(path, sha):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == sha


def fetch(step, dest):
    index = json.loads((HERE / 'checkpoints.json').read_text())
    entry = next(x for x in index if x['first'] <= step <= x['last'])
    if entry.get('lfs'):
        file = ROOT / entry['lfs']
        if not file.exists() or not verify(file, entry['sha256']):
            subprocess.run(['git', 'lfs', 'pull', '--include=' + entry['lfs']], cwd=ROOT, check=True)
    else:
        dest.mkdir(parents=True, exist_ok=True)
        file = dest / entry['name']
        if not file.exists():
            pending = file.with_suffix('.partial')
            with pending.open('wb') as writer:
                for name, sha in entry['assets']:
                    part = dest / (name + '.download')
                    if not part.exists() or not verify(part, sha):
                        print('Fetching', name, flush=True)
                        urllib.request.urlretrieve(ASSETS + name, part)
                    if not verify(part, sha):
                        raise ValueError(f'Invalid download: {part}')
                    writer.write(part.read_bytes())
            if not verify(pending, entry['sha256']):
                raise ValueError('Archive hash mismatch')
            pending.rename(file)
            for name, _ in entry['assets']:
                (dest / (name + '.download')).unlink()
    if not verify(file, entry['sha256']):
        raise ValueError(f'Check file or Git LFS installation: {file}')
    return file


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', type=int)
    parser.add_argument('--dest', type=Path, default=ROOT / 'work' / 'downloads')
    args = parser.parse_args()
    if not 27 <= args.step <= 150:
        parser.error('Step must be 27–150')
    print('SHA256 OK', fetch(args.step, args.dest))
