# WebShop 和 7B 双卡冒烟交接

先验收两步训练、LoRA 保存和开发集评测。按表中的索引组成 Slurm 阵列，每个作业独占同节点的两张 GPU，阵列串行调度。每种组合的一对算法共享种子 17 和同一份训练清单。WebShop 两档模型也复用同一清单。

| 阵列索引 | 环境 | 模型 | 算法 |
|---|---|---|---|
| 0、1 | WebShop | Qwen2.5-1.5B-Instruct | GRPO、GiGPO |
| 2、3 | WebShop | Qwen2.5-7B-Instruct | GRPO、GiGPO |
| 4、5 | ALFWorld | Qwen2.5-7B-Instruct | GRPO、GiGPO |

默认一次更新抽 4 个任务，每个任务 2 条轨迹。生成并发上限为 2，PPO mini-batch 为 4，每卡 PPO micro-batch 为 1。每种算法跑 2 次更新，每步存一份 rank 16、alpha 16 的适配器。训练后用最终适配器贪心解码固定开发集的前 2 项。两步和两项评测用于验证流程，正式实验另定样本量。

## 切换到冒烟分支

冒烟可以直接在 `codex/webshop-7b-smoke` 分支上进行。从尚未包含这些改动的仓库开始时，在共享存储中的现有训练仓库执行以下命令。

```bash
git fetch origin
git switch codex/webshop-7b-smoke
git pull --ff-only origin codex/webshop-7b-smoke
```

## 准备云端环境与数据

训练使用已有的 ALFWorld GPU 虚拟环境，默认是 `.venv`。若原环境放在其他位置，设置 `GPU_VENV` 为它的绝对路径。沿用 `environment.txt` 中实机记录的 Torch 2.8、CUDA 12.8、vLLM 0.11.0、PEFT 及匹配的 FlashAttention。复用原有 ALFWorld TextWorld PDDL 补丁和数据归档。`ALFWORLD_DATA` 默认指向 `work/alfworld`，目录内有 `json_2.1.1` 等数据。

### 准备 Qwen 基座模型

每档模型只需准备一份基座，供使用该模型的作业共用。训练作业离线加载模型。7B 使用 `Qwen/Qwen2.5-7B-Instruct` 的完整模型目录，官方文件约 15.2 GB，包含配置、分词器和分片 safetensors。[Qwen 官方模型文件](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/main)

先在共享的仓库根目录激活 GPU 环境。若已有 Hugging Face 缓存，把 `HF_HOME` 设为原缓存的共享绝对路径，并在同一 shell 提交作业。未指定时，下面的命令会用与作业相同的默认缓存目录。

```bash
source "${GPU_VENV:-.venv}/bin/activate"
export HF_HOME="${HF_HOME:-$PWD/cache/hf}"
```

已有完整模型目录时，复用仓库的 `assets/Qwen2.5-7B-Instruct` 和 `assets/Qwen2.5-1.5B-Instruct`，或按需导出 `MODEL_PATH_7B` 和 `MODEL_PATH_1_5B` 指向各自的共享绝对路径，例如 `export MODEL_PATH_7B=/shared/models/Qwen2.5-7B-Instruct`。也可以直接复用 `HF_HOME` 下的完整缓存快照。

缺少哪档模型，就在能访问 Hugging Face 的准备节点执行对应的一条下载命令。默认的 `assets/` 模型目录已在 Git 忽略列表中。

```bash
hf download Qwen/Qwen2.5-7B-Instruct --local-dir assets/Qwen2.5-7B-Instruct
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir assets/Qwen2.5-1.5B-Instruct
```

提交前用下面的命令检查两个基座。检查通过会打印解析后的目录。它会核对模型配置、分词器配置和权重文件是否齐全。提交作业时沿用同一组路径设置。

```bash
python tools/experiment.py --model-size 7b ${MODEL_PATH_7B:+--model-path "$MODEL_PATH_7B"}
python tools/experiment.py --model-size 1.5b ${MODEL_PATH_1_5B:+--model-path "$MODEL_PATH_1_5B"}
```

### 安装 WebShop 模拟器

在准备节点运行安装脚本。

```bash
bash tools/setup_webshop.sh small
```

脚本按固定修订获取上游模拟器，在独立的 Python 3.10、JDK 11 Conda 环境中安装依赖和构建索引。训练进程通过本机子进程调用模拟器。默认用 1,000 商品包的合成目标，按商品拆成互斥训练和开发集。完整商品包采用 WebShop 的人类目标划分，可用 `bash tools/setup_webshop.sh full` 准备后再设置 `WEBSHOP_PROFILE=full`。若 Google Drive 无法下载，把该版本的原始 JSON 放在共享目录并设置 `WEBSHOP_DATA_DIR` 后重试。

默认 Conda 环境名为 `webshop-cpu`。设置 `WEBSHOP_CONDA_ENV` 可复用其他准备好的名称。用 `WEBSHOP_PYTHON` 明确指定解释器时，请在它所属的 Python 3.10 环境中提供 JDK 11。设有 `ALF_WORK` 或 `WEBSHOP_ROOT` 时，准备和提交应使用同一共享绝对路径。

## 空跑配置和提交两步作业

先检查六个索引对应的参数。dry-run 只输出参数与文件路径，不占 GPU。

```bash
for index in 0 1 2 3 4 5; do bash train.sbatch --dry-run "$index"; done
mkdir -p logs
UPDATES=2 sbatch --parsable train.sbatch
```

作业默认使用仓库已有的 gpu_4090 分区名。使用其他分区时按云平台实际名称传 sbatch --partition。阵列设置为 0–5%1，单节点两张卡，24 个 CPU 核。7B 采用 FSDP 与 vLLM TP=2，bf16、梯度检查点、去 padding、参数及优化器 CPU offload、每卡 micro-batch 1，生成显存比例默认为 0.45。Slurm 入口和直接调用的双卡训练入口都会检查当前进程能否看到两张 CUDA 卡，设备数不符时会在训练前退出。

训练清单和开发集清单在共享目录生成，由同组作业复用。需要在排队前验收数据依赖时，可在准备节点先生成两种环境的清单。下例用阵列默认的 4 个任务每步，ALFWorld 的旧 16 任务清单仍使用原路径。

```bash
for env in webshop alfworld; do
  python tools/long_schedule.py --env "$env" 17 --updates 2 --games-per-update 4
  python tools/long_eval.py prepare dev --env "$env"
done
```

## 取回证据与判断是否跑通

用 sbatch 返回的阵列 ID 替换 JOB_ID。每个作业保存在 work/smoke/JOB_ID/环境-模型-算法，若配置了 ALF_WORK 则用其下的 smoke 目录。Slurm 日志位于 logs/。

```bash
squeue -j JOB_ID
sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode
python tools/smoke_report.py matrix "${ALF_WORK:-work}/smoke/JOB_ID"
```

每个 report.json 记录以下数据。

- 两次更新各自的训练耗时和分阶段计时，计时来自训练器。
- 每张实际分配 GPU 的峰值显存，单位 MiB，训练阶段每秒采样一次。
- 两份 LoRA 的保存状态、有限值检查、rank、alpha 和文件哈希。
- 开发集评测的返回码、已评测任务数和成功数。WebShop 同时记录平均任务分。
- 训练与评测返回码、日志出现的 OOM 信息，以及训练清单哈希。

给用户反馈时逐项报告时间、显存、保存和评测。正式披露之前，把没有 report.json 的索引和 Slurm 退出状态一并交代。使用 matrix 中的 matched_schedules 验证每对算法读取的清单相同。训练成功、适配器可读取和开发集入口可用后，由用户决定是否启动正式实验。冒烟保存的是可加载的 LoRA 权重。需要精确续训时，用含模型、优化器和随机状态的正式检查点。

如果需要定位失败，按 report.json 的 last_stage 检查对应日志。preflight 对比 CUDA 设备数、驱动、FlashAttention 和 vLLM。prepare_manifests 查 simulator 的 stderr、Java、数据与索引。train 查 NCCL、显存与保存。development_eval 查适配器路径和 eval.log。若在同一阵列用相同名称重跑，使用新的作业 ID 保存新证据。
