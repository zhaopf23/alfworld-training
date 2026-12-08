# 150 步双卡长训

两步双卡冒烟已在 ParaCloud 的双 RTX 4090 上完成，六组均保存并重载了最终 LoRA。现在每组的工程验收目标是完成 150 次更新，保留可恢复的检查点，并从第 150 步权重完成固定开发集评测。[双卡冒烟实测](../results/dual-gpu-smoke-2026-12-08/README.md)

## 训练设置

| 阵列索引 | 环境与模型 | 算法 | 默认每个 Slurm 作业最多更新 |
|---|---|---|---:|
| 0、1 | WebShop 1.5B | GRPO、GiGPO | 12 |
| 2、3 | WebShop 7B | GRPO、GiGPO | 6 |
| 4、5 | ALFWorld 7B | GRPO、GiGPO | 2 |

采用冒烟验证过的 Qwen2.5-Instruct 模型、LoRA r=16 与 alpha=16、BF16 FSDP、vLLM TP=2、梯度检查点、去 padding、参数和优化器 CPU offload。每卡 PPO micro-batch 为 1，生成显存比例默认 0.45。一次更新抽 4 个任务，每个任务生成 2 条轨迹，生成并发上限 2，PPO mini-batch 为 4。WebShop 沿用 1,000 商品配置，每条轨迹最多 15 步，提示词上限 4096 tokens。ALFWorld 每条轨迹最多 50 步，提示词上限 2048 tokens。每次生成最多 512 tokens。

默认种子为 17。同一环境的作业使用同一份 150 步训练清单。开发集默认取同一份清单中的前 20 项，批量为 1。最终只对齐了清单、配置与进度的 GRPO 和 GiGPO 作业做比较。

## 云端执行顺序

在共享存储上的仓库检出 `codex/webshop-7b-smoke` 的最新提交，复用冒烟验证过的 GPU 虚拟环境、本地 Qwen 权重、WebShop Python 3.10 与 Java 环境，以及 ALFWorld 数据。ParaCloud 冒烟时修过 Java 库路径并安装过 CPU 版 FAISS，优先沿用那份可工作的 WebShop 环境。[模型与环境准备](dual-gpu-smoke.md)

```bash
git fetch origin
git switch codex/webshop-7b-smoke
git pull --ff-only origin codex/webshop-7b-smoke
mkdir -p logs
for index in 0 1 2 3 4 5; do bash train_long.sbatch --dry-run "$index"; done
sinfo -o '%P %l'
```

1. **校准到第 10 步。** 保留同一 `LONG_RUN` 标签。下面用 WebShop 7B 两个数组索引举例，每次作业最多走 6 步。完成后再提交同一校准命令，两种算法分别从检查点接着跑到第 10 步。其它组合按表替换索引。`train_long.sbatch` 默认每个作业申请单节点双卡、12 个 CPU 核、3 小时，阵列并发为 1。

   ```bash
   export LONG_RUN=seed17-long-v1
   LONG_PHASE=calibrate sbatch --parsable --array=2-3%1 train_long.sbatch
   ```

   核对 `work/long/$LONG_RUN/<环境-模型-算法>/jobs/*/report.json`。逐步看 `episode_reward`、`advantages` 和最长轨迹，核对 `gpu_peaks`、`min_sampled_free_mib`、OOM 记录、完整检查点和 LoRA 数值。WebShop 的环境训练奖励只在购买得分满分时发放。若校准阶段持续零奖励，先检查购买动作和逐步日志，回放已知可成功的购物任务以确认评分。训练奖励有变化后再安排后续 GPU 时间。双 4090 的 WebShop 7B 冒烟最小采样显存余量为 538 MiB，首轮沿用已验证的批量和长度。

2. **推进到第 150 步。** 校准的前 10 步是正式清单的前缀。`LONG_PHASE=train` 从同一标签下的完整检查点继续，恢复模型、优化器、学习率调度、已保存的 RNG 与数据加载器状态，下一步使用训练清单中的下一组任务。每隔 5 步和每个作业结束步保存，保留最近两份完整检查点及历史 LoRA。共享盘需能同时容纳这两份完整检查点、新一份写入中的检查点和日志。用首份完整检查点的实测大小核算配额。

   ```bash
   LONG_PHASE=train sbatch --parsable --array=2-3%1 train_long.sbatch
   ```

   等上一段结束后，用同一标签、同一批量、长度与清单重复提交直到第 150 步。若分区支持更长作业，可同时增加 `--time` 和 `UPDATES_PER_JOB`。例如申请 12 小时后，可先按 WebShop 1.5B 每段 48 步、WebShop 7B 每段 24 步、ALFWorld 7B 每段 8 步规划，再按第 10 步的实测调整。成对算法使用相同的段长。按分区时限提交，避免多个相同标签和索引的作业重叠。[Slurm 作业时限](https://slurm.schedmd.com/sbatch.html#OPT_time)

3. **验收最终权重。** 第 150 步完成后提交评测阶段。评测单独排队，可用 `--time` 按实际评测耗时预留。

   ```bash
   LONG_PHASE=eval sbatch --parsable --array=2-3%1 train_long.sbatch
   ```

   检查两种算法的 `dev/summary.json`、`dev/settings.json` 和逐题记录。验收条件包括更新走到 150、训练日志无 OOM 与异常数值、完整检查点可恢复、最终 LoRA 能重载、两组使用同一份开发集和评测设置。配对时用 `case.json` 的清单哈希和 `dev/settings.json` 的基座与开发清单哈希核对。开发集通关数和 WebShop 的平均任务分用于比较实验表现。

如果某段超时或失败，先查看该作业的 Slurm 退出信息和日志，再按同一标签恢复最近完成的检查点。启动器将上次中断可能留下的未提交文件移入本次作业目录，并保留逐次日志。每个作业单独写入训练耗时和两张卡的显存峰值。校准文件默认在 `work/long` 下，设置 `ALF_WORK` 时路径随之变化。

## 计划用时

用双 RTX 4090 冒烟的两次实测更新取均值，再乘以 150。最后一列预留 25% 供粗排算力，实际安排应结合分段重启、完整检查点写入、20 项评测和集群排队。第 10 步后用长训自身的逐步计时重算。

| 环境与模型 | 算法 | 冒烟均值（分钟/步） | 150 步训练估算（小时） | 含 25% 预留（小时） |
|---|---|---:|---:|---:|
| ALFWorld 7B | GRPO | 44.71 | 111.8 | 139.7 |
| ALFWorld 7B | GiGPO | 59.68 | 149.2 | 186.5 |
| WebShop 1.5B | GRPO | 7.02 | 17.5 | 21.9 |
| WebShop 1.5B | GiGPO | 7.40 | 18.5 | 23.1 |
| WebShop 7B | GRPO | 17.03 | 42.6 | 53.2 |
| WebShop 7B | GiGPO | 17.45 | 43.6 | 54.5 |
| **六组串行** | | | **383.2** | **479.0** |

单独优先验收 WebShop 7B 双算法约需 86.2 小时训练，按 25% 预留约 107.7 小时。预计前 10 步两组合计约 5.7 小时训练。每小时占用两张 GPU。

```bash
python3 tools/long_run.py estimate
```
