"""Stage an isolated copy of paper-era verl-agent and run exactly five iterations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SHOP = Path('agent_system/environments/env_package/webshop')
SCRIPT = Path('examples/grpo_trainer/run_webshop.sh')
REV = 'f974dc5977908d6007ad178c9f3c48f0c7b39331'
PINS = json.loads((HERE / 'pins.json').read_text())


def require(ok, msg):
    if not ok:
        raise RuntimeError(str(msg))


def command(src, model, out, method="grpo"):
    require(method in ("grpo", "gigpo"), method)
    # Read the original flags as data, never invoke or eval the upstream shell.
    body = (src / Path("examples") / (method+"_trainer") / SCRIPT.name).read_text().split('python3 -m verl.trainer.main_ppo')[1]
    flags = dict(arg.split('=', 1) for arg in shlex.split(body.replace(chr(92)+'\n', ' ')) if arg != '$@')
    variables = {'$train_data_size': '16', '$val_data_size': '128',
                 '$group_size': '8', '$mode': 'mean_norm', '$ENGINE': 'vllm'}
    flags = {k: variables.get(v, v) for k, v in flags.items()}
    changes = {
        'data.train_files': str(out/'text/train.parquet'),
        'data.val_files': str(out/'text/test.parquet'),
        'actor_rollout_ref.model.path': str(model),
        'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu': '1',
        'actor_rollout_ref.actor.fsdp_config.optimizer_offload': 'True',
        'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu': '2',
        'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu': '2',
        'actor_rollout_ref.rollout.gpu_memory_utilization': '0.40',
        'actor_rollout_ref.rollout.enforce_eager': 'True',
        'actor_rollout_ref.rollout.max_num_seqs': '16',
        'env.webshop.use_small': 'True', 'env.webshop.human_goals': 'False',
        'trainer.logger': '[console]', 'trainer.save_freq': '5',
        'trainer.total_epochs': '5', 'trainer.total_training_steps': '5',
        'trainer.default_local_dir': str(out/'checkpoints'),
        'trainer.resume_mode': 'disable',
        'hydra.run.dir': str(out/'hydra'),
    }
    flags.update(changes)
    require(not any('$' in v for v in flags.values()), 'unresolved shell variable')
    return flags


def edit(path, before, after):
    source = path.read_text()
    require(source.count(before) == 1, path)
    source = source.replace(before, after)
    compile(source, str(path), 'exec')
    path.write_text(source)


def verify_source(src):
    for file, sha in PINS.items():
        require(hashlib.sha256((src/file).read_bytes()).hexdigest() == sha, file)


def stage(src, out):
    dst = out/'source'
    for directory in ['verl', 'agent_system', 'examples', 'gigpo']:
        shutil.copytree(src/directory, dst/directory,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'indexes*',
                                                     'resources*', '*.jsonl', 'wandb', 'outputs',
                                                     *(['data'] if directory == 'agent_system' else [])))
    shop = SHOP/'webshop'
    for part in ['data', 'search_engine/indexes']:
        (dst/shop/part).symlink_to(src/shop/part, target_is_directory=True)
    shutil.copyfile(HERE/'sessions.py', dst/SHOP/'envs.py')
    # This release exposes max_num_seqs in YAML but omits it from LLM().
    edit(dst/'verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py',
         'enable_sleep_mode=True,', 'enable_sleep_mode=True, max_num_seqs=config.max_num_seqs,')
    edit(dst/'verl/workers/fsdp_workers.py', '            print_model_size(actor_module)',
         '''            print_model_size(actor_module)
            if role == "actor":
                total = sum(p.numel() for p in actor_module.parameters())
                trainable = sum(p.numel() for p in actor_module.parameters() if p.requires_grad)
                if trainable != total or not 1_400_000_000 < total < 1_700_000_000:
                    raise RuntimeError((trainable, total))
                print("FULL_ACTOR", trainable, total, flush=True)''')
    edit(dst/'verl/trainer/ppo/ray_trainer.py',
         '                logger.log(data=metrics, step=self.global_steps)',
         '''                logger.log(data=metrics, step=self.global_steps)
                import json as pilot_json
                with open(os.path.join(os.environ["WS_RUN"], "metrics.jsonl"), "a") as stream:
                    pilot_values = {k: float(v) for k,v in metrics.items()
                                    if k.startswith(("timing_s/", "val/", "actor/", "perf/"))}
                    print(pilot_json.dumps(dict(step=self.global_steps, **pilot_values),
                                           allow_nan=False), file=stream)''')
    return dst


def preflight(src, model, out):
    import torch
    import vllm
    import flash_attn
    require(torch.cuda.device_count() == 2, 'Expected two visible GPUs')
    require(torch.__version__.split('+')[0] == '2.6.0' and vllm.__version__ == '0.8.2',
            (torch.__version__, vllm.__version__))
    for i in range(2):
        gpu = torch.cuda.get_device_properties(i)
        print(gpu, flush=True)
        require('4090' in gpu.name and gpu.total_memory > 22*1024**3, gpu.name)
    require(shutil.disk_usage(out).free >= 32*1024**3, 'Need 32 GiB free for checkpoint and logs')
    cfg = json.loads((model/'config.json').read_text())
    require(cfg.get('model_type') == 'qwen2' and cfg.get('hidden_size') == 1536
            and cfg.get('num_hidden_layers') == 28 and not (model/'adapter_config.json').exists(),
            'Use original Qwen2.5-1.5B-Instruct')
    require((model/'tokenizer.json').is_file(), 'Missing tokenizer')
    require(any(p.stat().st_size > 10**8 for p in model.glob('*.safetensors')), 'Missing weights')
    check_shop(src)
    write_text_data(out)
    identifiers = []
    for i in range(2):
        uuid = str(torch.cuda.get_device_properties(i).uuid)
        identifiers.append(uuid if uuid.startswith('GPU-') else 'GPU-' + uuid)
    devices = ','.join(identifiers)
    subprocess.run(['nvidia-smi', '-i', devices, '--query-gpu=name', '--format=csv'], check=True)
    return devices


def check_shop(src):
    shop = src/SHOP/'webshop'
    for name in ('items_shuffle_1000.json', 'items_ins_v2_1000.json', 'items_human_ins.json'):
        require((shop/'data'/name).stat().st_size > 100, name)
    require(any((shop/'search_engine/indexes').glob('segments_*')), 'Missing Lucene indexes')


def write_text_data(out):
    import pyarrow as pa
    import pyarrow.parquet as pq
    # Same text columns consumed by the rollout loop, without downloading Geometry3K.
    (out/'text').mkdir()
    for split, n in [('train', 16), ('test', 128)]:
        rows = [dict(data_source='text', prompt=[dict(role='user', content='')],
                     ability='agent', extra_info=dict(split=split, index=i)) for i in range(n)]
        pq.write_table(pa.Table.from_pylist(rows), out/'text'/f'{split}.parquet')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    a = parser.parse_args()
    src, model, out = (p.resolve() for p in (a.source, a.model, a.output))
    verify_source(src)
    flags = command(src, model, out)
    if a.dry_run:
        print(json.dumps(flags, indent=2))
        return
    out.mkdir(parents=True, exist_ok=False)
    (out/'plan.json').write_text(json.dumps(dict(revision=REV, flags=flags), indent=2))
    devices = preflight(src, model, out)
    dst = stage(src, out)
    env = dict(os.environ, WS_RUN=str(out), PYTHONPATH=str(dst), VLLM_ATTENTION_BACKEND='XFORMERS',
               HF_HUB_OFFLINE='1', WANDB_MODE='disabled', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1', RAY_ADDRESS='local')
    args = [sys.executable, '-m', 'verl.trainer.main_ppo'] + [f'{k}={v}' for k,v in flags.items()]
    with (out/'gpu.csv').open('w') as f:
        monitor = subprocess.Popen(['nvidia-smi', '-i', devices, '--query-gpu=timestamp,index,uuid,memory.used,memory.total,utilization.gpu',
                                    '--format=csv,nounits', '-l', '1'], stdout=f)
        try:
            with (out/'train.log').open('w') as log:
                subprocess.run(args, cwd=dst, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        finally:
            monitor.terminate()
            monitor.wait()
    subprocess.run([sys.executable, str(HERE/'report.py'), str(out)], check=True)


if __name__ == '__main__':
    main()
