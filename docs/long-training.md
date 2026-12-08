# 150 步训练与学习曲线

首批训练 ALFWorld 1.5B、WebShop 1.5B 和 WebShop 7B。每档各跑 GRPO 和 GiGPO，共六组。每组目标为 **150 次更新**，先校准到第 5 步，再从完整检查点继续。用固定开发集跟踪基座及第 10、25、50、75、100、125、150 步的表现。[双卡冒烟实测](../results/dual-gpu-smoke-2026-12-08/README.md)

## 实验范围和固定设置

| 首批顺序 | 环境与模型 | GRPO 索引 | GiGPO 索引 | 默认单个 Slurm 作业最多更新 |
|---:|---|---:|---:|---:|
| 1 | ALFWorld 1.5B | 6 | 7 | 2 |
| 2 | WebShop 1.5B | 0 | 1 | 12 |
| 3 | WebShop 7B | 2 | 3 | 6 |

`train_long.sbatch` 的默认数组为 `0-3,6-7%1`。按表指定两个索引可控制提交顺序。ALFWorld 7B 的索引 4、5 留待下一批。每组使用单节点两张卡和 12 个 CPU 核。有四张卡可用时，数组并发 `%2` 允许同时跑两组双卡作业。[Slurm 阵列并发](https://slurm.schedmd.com/job_array.html#Overview)

采用 Qwen2.5-Instruct、LoRA r=16 与 alpha=16、BF16 FSDP、vLLM TP=2、梯度检查点、去 padding、参数与优化器 CPU offload。每卡 PPO micro-batch 为 1，生成显存比例 0.45。每步抽 4 个任务，每个任务生成 2 条轨迹，生成并发上限 2，PPO mini-batch 为 4。WebShop 沿用 1,000 商品配置，每条轨迹最多 15 步，提示词上限 4096 tokens。ALFWorld 每条轨迹最多 50 步，提示词上限 2048 tokens。每次生成最多 512 tokens。

默认种子为 17。同一环境共用 150 步的训练清单。同组基座和 LoRA 在固定开发集的前 20 项上用批量 1 评测。同一个 `LONG_RUN` 标签沿用相同配置，训练和续跑读取同一份清单。

## 云端执行

在共享存储的仓库同步实验分支，复用云端已经验证过的 GPU 环境、ALFWorld 数据和 WebShop Python 3.10 环境。[模型与环境准备](dual-gpu-smoke.md)

```bash
git fetch origin
git switch codex/webshop-7b-smoke
git pull --ff-only origin codex/webshop-7b-smoke
mkdir -p logs
sinfo -o '%P %l'

export LONG_RUN=seed17-first150
export UPDATES=150 CALIBRATION_UPDATES=5 LONG_EVAL_CASES=20
for index in 6 7 0 1 2 3; do bash train_long.sbatch --dry-run "$index"; done
LONG_PHASE=eval bash train_long.sbatch --dry-run 6
```

1. **校准并记录基座。** 下例从 ALFWorld 1.5B 开始，这套双卡配置的耗时由首段实测。等当前作业完成后，用同一标签补交校准到第 5 步。在运行训练前或两个训练段之间都可以评测基座。

   ```bash
   LONG_PHASE=calibrate sbatch --parsable --array=6-7%1 train_long.sbatch
   ```

   核对 `work/long/$LONG_RUN/<环境-模型-算法>/jobs/*/report.json` 的每步耗时、两卡峰值、完整检查点、`episode_reward`、`advantages` 和最长轨迹。WebShop 仅在满分购买时发环境训练奖励。持续零奖励时，结合动作和购买记录排查，并回放已知可成功的任务确认评分。WebShop 7B 冒烟时每张卡最小采样显存余量为 538 MiB，首批沿用冒烟批量和长度。

2. **继续到第 150 步。** `LONG_PHASE=train` 从最近的完整检查点恢复模型、优化器、学习率调度、已保存的 RNG 和数据加载器状态。每隔 5 步和每个作业结束步保存，保留最近两份完整检查点及历次 LoRA。按同一标签和参数重复提交直至目标步数。作业默认时限 3 小时，分区允许时可以同时增加 `--time` 和 `UPDATES_PER_JOB`。同一组的两算法采用相同的阶段设置。[Slurm 作业时限](https://slurm.schedmd.com/sbatch.html#OPT_time)

   ```bash
   LONG_PHASE=train sbatch --parsable --array=6-7%1 train_long.sbatch
   ```

3. **更新学习曲线。** 到第 10 步起，在训练段之间或完成后提交评测。同一标签的评测与训练依次运行。每个评测作业默认处理最多两个已就绪的检查点，优先补齐早期记录。重复提交会接着处理仍缺评测的检查点。每个点的逐题记录会保存，评测中断后可以续跑。

   ```bash
   LONG_PHASE=eval sbatch --parsable --array=6-7%1 train_long.sbatch
   ```

   评测日志会列出 `trained_through`、`evaluated_steps`、`ready_to_evaluate` 和 `waiting_for_training`。第 150 步权重的评测在 `dev/`，其余评测点在 `dev-progress/global_step_N/`。按第 2、3 行索引替换命令，依次提交 WebShop 1.5B、WebShop 7B。需要并行时使用相应的数组并发和 GPU 配额。

每组的 `learning-curve.csv` 记录步数、评测题数、成功数、成功率和 WebShop 平均任务分，同时记录基座、训练清单、开发集和适配器的文件哈希。逐步奖励与耗时留在各个训练作业目录。归档六组时，确认每组达到 150 步且八个评测点齐全，再按曲线和逐题结果比较两个算法。

```bash
python3 tools/learning_curve.py collect "${ALF_WORK:-work}/long/$LONG_RUN" > first-batch-learning-curves.csv
```

## 训练时间预算

双 RTX 4090 冒烟逐步时长外推到 150 步，WebShop 1.5B 两算法分别约 17.5、18.5 小时，WebShop 7B 约 42.6、43.6 小时。四个 WebShop 作业的净训练合计约 **122.2 小时**。ALFWorld 1.5B 首段校准后，再加上该组合的逐步时长、分段启动和各检查点评测用时。[双卡逐步计时](../results/dual-gpu-smoke-2026-12-08/README.md)

```bash
python3 tools/long_run.py estimate --first-batch
```
