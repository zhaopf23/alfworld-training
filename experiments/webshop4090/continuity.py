"""Checkpoint publication and deterministic task sampling for the 150-step run."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import time

from report import check, episodes, lines

TARGET = 150
KEY = (5, 10, 25, 50, 75, 100, 125, 150)


def atomic(path, obj):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as stream:
        json.dump(obj, stream, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def shards(base):
    return [base/'data.pt', base/'sampler.json'] + [
        base/'actor'/f'{kind}_world_size_2_rank_{i}.pt'
        for kind in ('model', 'optim', 'extra_state') for i in (0, 1)]


def hashes(base):
    files = shards(base)
    check(all(p.is_file() and p.stat().st_size > 0 for p in files), 'incomplete checkpoint')
    return {str(p.relative_to(base)): digest(p) for p in files}


def save_rng(train, val):
    import numpy as np
    def pack(rng):
        name, keys, pos, cached, gaussian = rng.get_state()
        return [name, keys.tolist(), pos, cached, gaussian]
    return dict(train=pack(train.rng), val=pack(val.rng), python=random.getstate(),
                numpy=pack(np.random), rounds=[train.round, val.round])


def restore_rng(train, val, state):
    import numpy as np
    for rng, name in [(train.rng, 'train'), (val.rng, 'val'), (np.random, 'numpy')]:
        kind, keys, pos, cached, gaussian = state[name]
        rng.set_state((kind, np.asarray(keys, dtype='uint32'), pos, cached, gaussian))
    version, values, gaussian = state['python']
    random.setstate((version, tuple(values), gaussian))
    train.round, val.round = state['rounds']


def restore(trainer):
    step = int(os.environ['WS_START'])
    check(step == trainer.global_steps, 'unexpected resume step')
    if step:
        folder = Path(trainer.config.trainer.resume_from_path)
        state = json.loads((folder/'sampler.json').read_text())
        check(state['rounds'] == [step, step//5+1], 'wrong sampler position')
        restore_rng(trainer.envs.envs, trainer.val_envs.envs, state)


def publish(trainer, metrics):
    run = Path(os.environ['WS_RUN'])
    root = run.parent
    step = trainer.global_steps
    train, val = trainer.envs.envs, trainer.val_envs.envs
    check(train.round == step and val.round == step//5+1, 'unexpected sampling schedule')
    check(math.isclose(metrics['actor/lr'], 1e-6) and metrics['actor/grad_norm'] >= 0, 'optimizer')
    check(metrics['timing_s/gen'] > 0 and metrics['timing_s/update_actor'] > 0, 'timing')
    if step % 5 == 0:
        check(metrics['timing_s/testing'] > 0 and metrics['timing_s/save_checkpoint'] > 0,
              'missing validation or save time')
    record = dict(step=step, attempt=run.name, **metrics,
                  **episodes(lines(run/f'train-{step}.jsonl'), True))
    if step == 1:
        record['baseline'] = episodes(lines(run/'val-1.jsonl'), False)
    if step % 5 == 0:
        record['validation'] = episodes(lines(run/f'val-{val.round}.jsonl'), False)
    atomic(run/f'metrics-{step}.json', record)
    if step % 5:
        return False
    block = [json.loads((run/f'metrics-{n}.json').read_text()) for n in range(step-4, step+1)]
    check(any(m['actor/grad_norm'] > 0 for m in block), 'no positive gradient for five steps')
    base = run/'checkpoints'/f'global_step_{step}'
    check((base.parent/'latest_checkpointed_iteration.txt').read_text().strip() == str(step),
          'checkpoint index mismatch')
    atomic(base/'sampler.json', save_rng(train, val))
    entry = dict(step=step, attempt=run.name, files=hashes(base), metrics=block,
                 key=step in KEY, committed=time.time())
    atomic(root/f'commit-{step:03}.json', entry)
    print('VERIFIED', step, record['validation'], flush=True)
    if not any(m['wins'] for m in block):
        print('WARNING no full purchase in last 640 trajectories', flush=True)
    if step < TARGET and shutil.disk_usage(root).free < 32*1024**3:
        raise RuntimeError('less than 32 GiB available for next save')
    return (run/'yield').exists()


def history(root, verify=True):
    records = []
    for path in sorted(root.glob('commit-*.json')):
        item = json.loads(path.read_text())
        step = len(records)+5
        check(item['step'] == step <= TARGET and path.name == f'commit-{step:03}.json', 'gap')
        check([m['step'] for m in item['metrics']] == list(range(step-4, step+1)), 'metrics gap')
        records.extend(item['metrics'])
    if not records:
        return [], None
    base = root/item['attempt']/'checkpoints'/f'global_step_{step}'
    check(base.resolve().is_relative_to(root.resolve()), 'invalid checkpoint location')
    if verify:
        check(hashes(base) == item['files'], 'checkpoint digest mismatch')
    return records, base


def summarize(root, records):
    import csv
    if not records:
        return
    samples = [r['timing_s/step']-r.get('timing_s/testing', 0)-r.get('timing_s/save_checkpoint', 0)
               for r in records[1:]]
    evaluations = [r for r in records if 'validation' in r]
    timing = statistics.mean(samples)
    test = statistics.mean(r['timing_s/testing'] for r in evaluations)
    save = statistics.mean(r['timing_s/save_checkpoint'] for r in evaluations)
    peaks = {}
    for path in root.glob('attempt-*/gpu.csv'):
        with path.open() as stream:
            for row in csv.reader(stream):
                if len(row) == 6 and row[3].strip().isdigit():
                    key = row[2].strip()
                    peaks[key] = max(peaks.get(key, 0), int(row[3]))
    summary = dict(verified=len(records), trajectories=len(records)*128, peak_mib=peaks,
                   baseline=records[0]['baseline'], seconds_per_train=timing,
                   projected_hours_150=(150*timing+31*test+30*save)/3600,
                   validation={r['step']: r['validation'] for r in evaluations},
                   milestones=[s for s in KEY if s <= len(records)])
    atomic(root/'summary.json', summary)
    tmp = root/'training.tmp'
    with tmp.open('w', newline='') as stream:
        fields = sorted(set().union(*(r.keys() for r in records)) - {'validation', 'baseline'})
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(root/'training.csv')
