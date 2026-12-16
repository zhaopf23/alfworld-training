"""Supervise one independent GRPO or GiGPO run, with a fixed 150-iteration limit."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from continuity import TARGET, atomic, digest, history, summarize
from pilot import HERE, SHOP, REV, command, edit, preflight, require, stage, verify_source


def options(src, model, run, method, base=None, reduced=False):
    flags = command(src, model, run, method)
    flags.update({'trainer.total_epochs': str(TARGET), 'trainer.total_training_steps': str(TARGET)})
    if base:
        flags.update({'trainer.resume_mode': 'resume_path', 'trainer.resume_from_path': str(base),
                      'trainer.val_before_train': 'False'})
    if reduced:
        for name in ('ref', 'rollout'):
            flags[f'actor_rollout_ref.{name}.log_prob_micro_batch_size_per_gpu'] = '1'
        flags['actor_rollout_ref.rollout.max_num_seqs'] = '8'
    return flags


def prepare(src, run):
    dst = stage(src, run)
    for name in ('report.py', 'continuity.py'):
        shutil.copyfile(HERE/name, dst/name)
    trainer = dst/'verl/trainer/ppo/ray_trainer.py'
    edit(trainer, '        self._load_checkpoint()', '''        self._load_checkpoint()
        import continuity
        continuity.restore(self)''')
    edit(trainer, '                if is_last_step:\n                    pprint(',
         '''                if continuity.publish(self, pilot_values):
                    progress_bar.close()
                    return
                if is_last_step:
                    pprint(''')
    edit(dst/'verl/workers/actor/dp_actor.py', '        if not torch.isfinite(grad_norm):',
         '''        if not torch.isfinite(grad_norm):
            raise FloatingPointError("nonfinite gradient")''')
    return dst


def signature(src, model, method):
    files = [model/'config.json', model/'tokenizer.json', *model.glob('*.safetensors')]
    shop = src/SHOP/'webshop'
    files.extend(shop/'data'/name for name in
                 ('items_shuffle_1000.json', 'items_ins_v2_1000.json', 'items_human_ins.json'))
    files.extend(p for p in (shop/'search_engine/indexes').glob('*') if p.is_file() and p.name != 'write.lock')
    files.extend(HERE/name for name in ['pins.json','sessions.py','continuity.py','pilot.py','long.py','report.py'])
    return dict(revision=REV, method=method, target=TARGET,
                inputs={str(p): digest(p) for p in files})


def launch(src, model, root, method, base, start, reduced):
    run = root/f'attempt-{time.time_ns()}'
    run.mkdir()
    flags = options(src, model, run, method, base, reduced)
    atomic(run/'plan.json', flags)
    devices = preflight(src, model, run)
    dst = prepare(src, run)
    env = dict(os.environ, WS_RUN=str(run), WS_START=str(start), PYTHONPATH=str(dst),
               VLLM_ATTENTION_BACKEND='XFORMERS', HF_HUB_OFFLINE='1', WANDB_MODE='disabled',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONUNBUFFERED='1', RAY_ADDRESS='local')
    args = [sys.executable, '-m', 'verl.trainer.main_ppo'] + [f'{k}={v}' for k,v in flags.items()]
    print(f'Launching {method} from {start} in {run}', flush=True)
    with (run/'gpu.csv').open('w') as gpu, (run/'train.log').open('w') as log:
        monitor = subprocess.Popen(['nvidia-smi', '-i', devices,
            '--query-gpu=timestamp,index,uuid,memory.used,memory.total,utilization.gpu',
            '--format=csv,nounits', '-l', '1'], stdout=gpu)
        job = None
        last = start
        deadline = None
        try:
            job = subprocess.Popen(args, cwd=dst, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
            while job.poll() is None:
                if monitor.poll() is not None:
                    raise RuntimeError('GPU monitoring stopped')
                now = time.time()
                files = [*run.glob('*.jsonl'), *run.glob('metrics-*.json')]
                age = now-max((p.stat().st_mtime for p in files), default=(run/'plan.json').stat().st_mtime)
                if (root/'handoff').exists():
                    (run/'yield').touch()
                    if deadline is None:
                        deadline = now + 2700
                    if now >= deadline:
                        # Leave the uncommitted suffix in this attempt, never overwrite it.
                        return 75, run
                if age > 5400:
                    raise TimeoutError('No training activity for 90 minutes')
                if (root/f'commit-{last+5:03}.json').exists():
                    records, _ = history(root, verify=False)
                    summarize(root, records)
                    last = len(records)
                    print('Verified through', last, flush=True)
                atomic(root/'status.json', dict(state='running', attempt=run.name, verified=last,
                                               heartbeat=now, inactive_seconds=age))
                time.sleep(15)
        finally:
            if job and job.poll() is None:
                os.killpg(job.pid, signal.SIGTERM)
                try:
                    job.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(job.pid, signal.SIGKILL)
                    job.wait()
            monitor.terminate()
            monitor.wait()
    return job.returncode, run


def supervise(src, model, root, method):
    info = signature(src, model, method)
    identity = root/'identity.json'
    if identity.exists():
        require(json.loads(identity.read_text()) == info, 'model, method, data or code changed')
    else:
        require(not any(root.glob('commit-*')), 'unidentified run')
        atomic(identity, info)
    records, base = history(root)
    summarize(root, records)
    initial = len(records)
    reduced = (root/'reduced').exists()
    for retry in range(3):
        if len(records) == TARGET:
            break
        code, run = launch(src, model, root, method, base, len(records), reduced)
        records, base = history(root)
        summarize(root, records)
        if len(records) == TARGET:
            require(code == 0, 'final worker reported an error, inspect logs')
            break
        if (root/'handoff').exists() and len(records) > initial and code in (0, 75):
            atomic(root/'status.json', dict(state='handoff', verified=len(records)))
            return 75
        with (run/'train.log').open('rb') as f:
            f.seek(max(0, (run/'train.log').stat().st_size - 131072))
            tail = f.read().decode(errors='replace').lower()
        require(code != 75, 'no new verified checkpoint before wall time')
        if any(k in tail for k in ('nonfinite', 'grad_norm is not finite', 'out of range float', 'no positive gradient',
                                   'less than 32 gib', 'no space left', 'incomplete checkpoint')):
            raise RuntimeError(f'Numerical or storage failure in {run}')
        if 'out of memory' in tail:
            require(not reduced, 'OOM persists with reduced concurrency')
            reduced = True
            (root/'reduced').touch()
        require(code != 0 and retry < 2, f'Unexpected exit {code} in {run}')
        print(f'WARNING exit {code}, retry {retry+1} from verified step {len(records)}', flush=True)
        time.sleep(30)
    require(len(records) == TARGET, 'incomplete history')
    summary = json.loads((root/'summary.json').read_text())
    require(len(summary['peak_mib']) >= 2, 'missing dual-GPU samples')
    atomic(root/'status.json', dict(state='complete', verified=TARGET))
    return 0


def main():
    parser = argparse.ArgumentParser()
    for name in ('source','model','output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--method', choices=['grpo','gigpo'], default='grpo')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    src, model, root = (p.resolve() for p in (args.source, args.model, args.output))
    verify_source(src)
    if args.dry_run:
        print(json.dumps(options(src, model, root, args.method), indent=2))
        return 0
    root.mkdir(exist_ok=True, parents=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (root/'handoff').unlink(missing_ok=True)
        try:
            return supervise(src, model, root, args.method)
        except Exception as exc:
            atomic(root/'status.json', dict(state='failed', error=str(exc), timestamp=time.time()))
            traceback.print_exc()
            return 1


if __name__ == '__main__':
    sys.exit(main())
