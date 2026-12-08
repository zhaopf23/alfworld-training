# 双卡短程训练

两步冒烟已在 ParaCloud 的双 RTX 4090 上完成。现在默认每组做 **20 次更新**，先校准到第 5 步，再从完整检查点继续并评测固定开发集的前 20 项。预算紧时可选 6 步或 10 步。各档都覆盖 WebShop 1.5B、WebShop 7B 和 ALFWorld 7B 的 GRPO/GiGPO。[双卡冒烟实测](../results/dual-gpu-smoke-2026-12-08/README.md)

## 步数和资源预算

以下用双 4090 冒烟的逐步耗时外推。并发用时按较长作业优先、各双卡作业位均衡分配估算。25% 用于粗排算力，提交后按校准数据更新重启、保存和评测预算。排队时间由云端资源决定。

| 可用 GPU | 同时运行的双卡作业 | 每组更新 | 校准到第几步 | 开发集题数上限 | 估算训练墙钟 | 含 25% 预留 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 6 | 2 | 8 | 15.3 小时 | 19.2 小时 |
| 4 | 2 | 10 | 2 | 20 | 12.8 小时 | 16.0 小时 |
| 2 | 1 | 20 | 5 | 20 | 51.1 小时 | 63.9 小时 |
| 4 | 2 | 20 | 5 | 20 | 25.6 小时 | 32.0 小时 |
| 6 | 3 | 20 | 5 | 20 | 19.9 小时 | 24.9 小时 |

20 步时，WebShop 1.5B 两组分别约 2.3 和 2.5 小时，WebShop 7B 约 5.7 和 5.8 小时。ALFWorld 7B 约 14.9 和 19.9 小时，为耗时最长的组合。它的 GRPO 和 GiGPO 每步分别约 44.7、59.7 分钟，其中多步生成与环境交互约 32.2、45.1 分钟。6 步档适合在一天预算里验证完整流程和学习信号。[分阶段计时](../results/dual-gpu-smoke-2026-12-08/README.md)

多张卡用于并行独立的双卡作业。每个作业仍申请同一节点两张卡。`--array=0-5%2` 允许同时跑两组，`%3` 允许同时跑三组。优先给 ALFWorld 7B 排资源可以缩短最后一组结束的等待。需要加速单组时，先在目标卡型上测每步的生成和更新开销，再决定是否调整每组卡数和批量。[Slurm 阵列并发](https://slurm.schedmd.com/job_array.html#Overview)

```bash
python3 tools/long_run.py estimate --updates 6
python3 tools/long_run.py estimate --updates 10 --parallel-jobs 2
python3 tools/long_run.py estimate --updates 20 --parallel-jobs 3
```

## 固定训练设置

| 阵列索引 | 环境与模型 | 算法 | 默认单个 Slurm 作业最多更新 |
|---|---|---|---:|
| 0、1 | WebShop 1.5B | GRPO、GiGPO | 12 |
| 2、3 | WebShop 7B | GRPO、GiGPO | 6 |
| 4、5 | ALFWorld 7B | GRPO、GiGPO | 2 |

采用冒烟验证过的 Qwen2.5-Instruct、LoRA r=16 与 alpha=16、BF16 FSDP、vLLM TP=2、梯度检查点、去 padding、参数和优化器 CPU offload。每卡 PPO micro-batch 为 1，生成显存比例 0.45。一次更新抽 4 个任务，每个任务生成 2 条轨迹，生成并发上限 2，PPO mini-batch 为 4。WebShop 沿用 1,000 商品配置，每条轨迹最多 15 步，提示词上限 4096 tokens。ALFWorld 每条轨迹最多 50 步，提示词上限 2048 tokens。每次生成最多 512 tokens。

默认种子为 17。同一环境的作业使用同一份训练清单。开发集按预设上限取固定清单前若干项，批量为 1。每次对照采用相同的步数、批量、种子、训练清单和开发集题数。

## 云端提交

在共享存储的仓库同步实验分支，复用云端已经跑通的 GPU 和 WebShop 环境。[模型与环境准备](dual-gpu-smoke.md)

```bash
git fetch origin
git switch codex/webshop-7b-smoke
git pull --ff-only origin codex/webshop-7b-smoke
mkdir -p logs
sinfo -o '%P %l'
```

默认采用 20 步。下面以双卡一天预算为例。切换为四卡一天档时，设置 `UPDATES=10 CALIBRATION_UPDATES=2 LONG_EVAL_CASES=20`，并把后续数组并发改成 `%2`。为每档选择自己的 `LONG_RUN`，并在校准、继续训练和评测中沿用所有设置。

```bash
export LONG_RUN=seed17-short6
export UPDATES=6 CALIBRATION_UPDATES=2 LONG_EVAL_CASES=8
for index in 0 1 2 3 4 5; do bash train_long.sbatch --dry-run "$index"; done
LONG_PHASE=calibrate sbatch --parsable --array=0-5%1 train_long.sbatch
```

1. **校准。** 从 `work/long/$LONG_RUN/<环境-模型-算法>/jobs/*/report.json` 核对实际更新、两卡峰值、完整检查点、`episode_reward`、`advantages` 和最长轨迹。可连续提交校准阶段直到指定步数。WebShop 的训练环境只在满分购买时发奖励。若训练奖励持续为零，先查无效动作和购买结果，再用已知可成功的购物任务核实评分。双 4090 的 WebShop 7B 冒烟采样显存余量为 538 MiB，沿用原批量和长度。
2. **继续到目标步数。** `LONG_PHASE=train` 从同一标签下的最近完整检查点恢复模型、优化器、学习率调度、已保存的 RNG 与数据加载器状态。下一步读取相同清单中的下一组任务。每隔 5 步和每个作业结束步保存，保留最近两份完整检查点及历史 LoRA。

   ```bash
   LONG_PHASE=train sbatch --parsable --array=0-5%1 train_long.sbatch
   ```

   默认作业时限 3 小时。等上一段结束后，用同一标签与设置继续提交，直到各组达到目标。分区允许时可以同时增加 `--time` 和 `UPDATES_PER_JOB`，减少环境和模型重启。ALFWorld 7B 可按每步约 1 小时核算段长，并为完整检查点与初始化留时间。[Slurm 作业时限](https://slurm.schedmd.com/sbatch.html#OPT_time)
3. **评测最终权重。** 每组走到目标步数后重载最终 LoRA，在固定开发集上评测。

   ```bash
   LONG_PHASE=eval sbatch --parsable --array=0-5%1 train_long.sbatch
   ```

核对各段无 OOM 和异常数值，最终权重保存与重载成功，并用 `case.json` 和 `dev/settings.json` 核对配对的训练清单、基座与开发集。各组的通关数和 WebShop 平均任务分按实际样本数汇报。训练失败后按同一标签恢复最近完整检查点，作业日志和失败残留各自保留。原 150 步方案可使用 `UPDATES=150 CALIBRATION_UPDATES=10 LONG_EVAL_CASES=20` 指定。
