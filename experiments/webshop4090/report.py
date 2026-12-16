"""Validate the pilot and estimate a single 150-iteration run from observed durations."""
import csv
import json
import math
from pathlib import Path
import statistics
import sys


def check(condition, label):
    if not condition:
        raise ValueError(label)


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def episodes(rows, train):
    ids = [r['goal'] for r in rows]
    check(len(rows) == 128, 'incomplete rollout')
    if train:
        check(len(set(ids)) == 16 and min(ids) >= 500, 'train split / group count')
        check(all(len(set(ids[i:i+8])) == 1 for i in range(0, 128, 8)), 'group order')
    else:
        check(len(set(ids)) == 128 and min(ids) >= 0 and max(ids) < 500, 'validation split')
    for row in rows:
        check(0 <= row['score'] <= 1 and 1 <= len(row['actions']) <= 15, 'invalid episode')
        check(row['done'] or (len(row['actions']) == 15 and row['score'] == 0), 'partial rollout')
    return dict(score_100=100*statistics.mean(r['score'] for r in rows),
                wins=sum(r['score'] == 1 for r in rows),
                mean_turns=statistics.mean(len(r['actions']) for r in rows),
                purchases=sum(r['done'] for r in rows))


def report(root):
    metrics = lines(root/'metrics.jsonl')
    check([m['step'] for m in metrics] == list(range(1, 6)), 'expected steps 1–5')
    check(len(list(root.glob('train-*.jsonl'))) == 5, 'training resets')
    check(len(list(root.glob('val-*.jsonl'))) == 2, 'validation resets')
    validation = [episodes(lines(root/f'val-{i}.jsonl'), False) for i in (1, 2)]
    times = []
    for m in metrics:
        check(all(math.isfinite(x) for x in m.values()), 'nonfinite metric')
        check(math.isclose(m['actor/lr'], 1e-6) and m['actor/grad_norm'] >= 0, 'optimizer')
        m.update(episodes(lines(root/f"train-{m['step']}.jsonl"), True))
        seconds = m['timing_s/step'] - m.get('timing_s/testing', 0) - m.get('timing_s/save_checkpoint', 0)
        check(seconds > 0 and m['timing_s/gen'] > 0 and m['timing_s/update_actor'] > 0, 'timing')
        times.append(seconds)
    check(any(m['actor/grad_norm'] > 0 for m in metrics), 'no positive gradient')
    log = (root/'train.log').read_text(errors='replace')
    check('FULL_ACTOR' in log and 'grad_norm is not finite' not in log, 'actor check')
    base = root/'checkpoints/global_step_5'
    check((base/'data.pt').stat().st_size > 0, 'missing data state')
    check((base.parent/'latest_checkpointed_iteration.txt').read_text().strip() == '5', 'checkpoint index')
    for kind in ['model', 'optim', 'extra_state']:
        for rank in [0, 1]:
            p = base/'actor'/f'{kind}_world_size_2_rank_{rank}.pt'
            check(p.stat().st_size > 0, p)
    peaks = {}
    with (root/'gpu.csv').open() as f:
        for row in list(csv.reader(f))[1:]:
            key = row[2].strip()
            peaks[key] = max(peaks.get(key, 0), int(row[3]))
    check(len(peaks) == 2, 'expected two monitored devices, use a dedicated node or GPU isolation')
    test = metrics[-1]['timing_s/testing']
    save = metrics[-1]['timing_s/save_checkpoint']
    projected = (150*statistics.mean(times[1:]) + 31*test + save)/3600
    return dict(train=metrics, validation_steps_0_5=validation, peak_mib=peaks,
                train_seconds=times, projected_150_hours_one_final_save=projected)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    output = json.dumps(report(root), ensure_ascii=False, indent=2, allow_nan=False)
    (root/'summary.json').write_text(output+'\n')
    print(output)
