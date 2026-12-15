# WebShop 单卡与双卡实验执行手册

接手人先确认目标。第一轮用 **Qwen2.5-1.5B-Instruct + LoRA**，各跑一次 GRPO 和 GiGPO 的候选动作变体。每次更新固定 16 个不同购物目标，每个目标独立采样 8 次。先用固定开发集测基座，再校准 5 步。**一次只训练一种方法。先把 GRPO 分段推进到 150 步或按证据停止，归档后再单独开始 GiGPO。**先回答模型有没有学会购物，再比较算法。

**原方案编写时的状态**　方案与程序已做 CPU 检查，尚无本方案的真实 WebShop 训练曲线、CUDA 峰值或 5090 耗时。禁止把下文目标当成实验结果。[设计依据、原版区别和失败诊断](DESIGN.md) · [旧实验记录](../results/dual-gpu-smoke-2026-12-08/README.md)

## 0. 给接手 Codex 的第一条任务

> 在已分配的机器上读取本目录 AGENTS.md、README.md 和 DESIGN.md。报告当前提交、模型路径、数据档、可见 GPU、剩余显存、主存、磁盘、作业时限和已授权预算。先检查已有运行能否续训。按第 1–4 节只跑 GRPO 到 5 步，保存证据。双卡也只跑同一个方法。根据第 5 节判断是否有预算和依据继续。每次停止按第 7 节交接。不要运行根目录旧数组，不要启动 7B，不要申请未授权的资源。

所有命令从仓库根目录执行。下文用 Bash。已有本地改动时保留原目录，用新的工作树。没有旧仓库可直接克隆。旧实验权重不参与新训练。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch main \
  https://github.com/zhaopf23/alfworld-training.git shop-experiment
cd shop-experiment
git status -sb
git rev-parse HEAD
mkdir -p logs
export ALF_WORK="${ALF_WORK:-$PWD/work}"
export HF_HOME="${HF_HOME:-$PWD/cache/hf}"
mkdir -p "$ALF_WORK"
df -h "$ALF_WORK"
free -h
```

已有仓库可用以下命令单独检出。新工作树里需重新指定共享模型、虚拟环境和 WebShop 数据的绝对路径。

```bash
git fetch origin main
GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach ../shop-experiment FETCH_HEAD
cd ../shop-experiment
mkdir -p logs
```

## 1. 先在 CPU 节点准备，避免占卡等下载

**优先复用旧环境。** GPU 解释器用原 .venv 或把 GPU_VENV 指向现成目录。模拟器单独使用 Python 3.10、JDK 11，默认 Conda 名称 webshop-cpu。两个环境不要混装。确认 ALF_WORK、WEBSHOP_ROOT、HF_HOME 指向共享磁盘，所有节点路径一致。基础模型应当是原始指令模型，不叠加 ALFWorld 的适配器。

```bash
export GPU_VENV="${GPU_VENV:-$PWD/.venv}"
export ALF_WORK="${ALF_WORK:-$PWD/work}"
export WEBSHOP_ROOT="${WEBSHOP_ROOT:-$ALF_WORK/webshop}"
export HF_HOME="${HF_HOME:-$PWD/cache/hf}"
export MODEL_PATH_1_5B="${MODEL_PATH_1_5B:-$PWD/assets/Qwen2.5-1.5B-Instruct}"
mkdir -p "$ALF_WORK" logs
```

如果是新租的空机，可在 Linux 上建立独立 GPU 环境。下面是按仓库版本选择的起点。已有可用环境跳过安装。5090 先检查驱动、Torch 对 sm_120 的支持及实际 BF16 运算。

```bash
python3.11 -m venv "$GPU_VENV"
source "$GPU_VENV/bin/activate"
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==4.57.3 peft==0.17.1 accelerate safetensors
python -m pip check
hf download Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --local-dir "$MODEL_PATH_1_5B"
```

如果是首次搭建模拟器，在具备 Conda、Git 和网络的准备节点运行下列命令。已有通过验证的索引和模拟器时跳过。旧服务器曾需补 CPU FAISS，故新建环境时提前安装。自定义 WEBSHOP_PYTHON 时，相应改用它安装 CPU 依赖，并保证 Java 动态库可见。

```bash
conda create -y -n webshop-cpu -c conda-forge python=3.10 openjdk=11 pip
conda run -n webshop-cpu python -m pip install numpy==1.26.4 faiss-cpu==1.8.0.post1
bash tools/setup_webshop.sh small
```

若下载受限，设置 WEBSHOP_DATA_DIR 指向已缓存的 items_shuffle_1000.json、items_ins_v2_1000.json、items_human_ins.json 所在目录。上游源码与索引指纹由 [setup_webshop.sh](../tools/setup_webshop.sh) 和 [prepare_webshop.py](../tools/prepare_webshop.py) 管理。不要在旧索引上混入另一套数据。

**进入 GPU 前的四项检查**。这些命令不需要占用 GPU。Gloo 可用时另跑 python webshop/check_parallel.py。若禁用本机端口，记录限制，后续在允许通信的双卡节点上验证。

```bash
source "$GPU_VENV/bin/activate"
python -c 'import torch,transformers,peft; print(torch.__version__,torch.version.cuda,transformers.__version__,peft.__version__)'
python tools/experiment.py --model-size 1.5b --model-path "$MODEL_PATH_1_5B"
python webshop/check_cpu.py -v
python webshop/inspect_run.py --sim small
```

最后一条要看到 catalog、schedule、开发题数、训练目标覆盖数和 PASS。它在相同训练目标的八个独立会话上执行相同搜索、商品点击、购买，核对八个分数。首个商品可以得 0 分。若始终零分，另取训练目标人工核实一次正确规格购买的非零分，先排除评分和索引故障。不能拿开发题调搜索规则。CPU 检查通过后保存 git rev-parse HEAD、pip freeze、数据指纹和本次参数到日志目录。

## 2. 选择硬件和实验名称

| 已分配设备 | 首次建议 | 每卡负责 | 每卡生成 / 反传并发 | 先验收什么 |
|---|---|---|---|---|
| 1 × 4090 24 GB | GPUS=1 | 16 组，128 条 | 2 / 1 | 最大长度探测、Step 5 的最小空闲显存 |
| 1 × 5090 32 GB | GPUS=1 | 16 组，128 条 | 2 / 1 | CUDA 架构、相同协议每小时有效组数 |
| 2 × 同型 4090 或 5090 | GPUS=2 | 各 8 组，64 条 | 2 / 1 | 两张卡分别过线，参数同步，主存可承受两个模拟器 |
| 4090 + 5090 | 优先只用 5090 单卡 | 16 组，128 条 | 2 / 1 | 只用于初筛，严格算法比较换同型号复验 |

同一实验保持卡数、数据档和上下文长度不变。双卡数据并行每卡有完整模型，显存不能相加。两卡必须服务同一方法，禁止同时启动另一组。通过 run.sh 启动时，同一 ALF_WORK 目录有跨方法互斥锁。先用 5 步记录比较每小时有效组和每有效组成本。

```bash
export GPUS=1                              # 双卡同一作业改为 2
export RUN=shop-small-s17-1gpu-v1          # 双卡或换配置时改新名
export PROFILE=small
export METHOD=grpo
export OUT="$ALF_WORK/webshop-runs/$RUN"
mkdir -p "logs/$RUN"
git rev-parse HEAD > "logs/$RUN/commit.txt"
python -m pip freeze > "logs/$RUN/packages.txt"
```

AutoDL 独占机器可在本 shell 设置 CUDA_VISIBLE_DEVICES=0，双卡设为 0,1。Slurm 用调度器分配的可见设备，别手动覆盖。以下命令在已分配的 GPU 节点运行。

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
python - <<'PY'
import os, torch
assert torch.cuda.device_count() == int(os.environ["GPUS"])
for i in range(torch.cuda.device_count()):
    with torch.cuda.device(i):
        print(i, torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.cuda.mem_get_info())
        assert torch.cuda.is_bf16_supported()
        a = torch.ones((256,256),device="cuda",dtype=torch.bfloat16)
        assert (a @ a)[0,0].item() == 256
PY
```

## 3. 先探测，再校准

**直接运行或 AutoDL**。在同一个 Bash 会话中执行。先确认有足够授权时间完成一个阶段。每次命令均自动重复最大形状探测。日志文件使用时间戳。观察另一终端的 nvidia-smi，可通过 nvidia-smi -l 1 持续采样。

```bash
set -eo pipefail
shop_stage() {
  local method="$1" target="$2"
  shift 2
  bash webshop/run.sh --name "$RUN" --profile "$PROFILE" --method "$method" \
    --seed 17 --target "$target" "$@" 2>&1 | tee "logs/$RUN/$method-$target-$(date +%s).log"
}
shop_stage "$METHOD" 5 --probe-only
```

检查输出的 probe.json，每卡单独核对。探测跑最大长度的前向、反向、梯度同步和学习率为 0 的 AdamW，随后丢弃探测优化器。退出码非零或显存不达标，先看第 6 节。通过后执行以下两条，按第 4 节验收当前方法。

```bash
shop_stage "$METHOD" 5
python webshop/inspect_run.py --name "$RUN" --method "$METHOD" --step 5
```

**Slurm 路径**。和上面直接运行二选一。先用 sinfo 查看可用分区，按已分配条件选定，示例不指定分区。以下命令每次只提交一个作业，等上一步结束并验收后再执行下一条。若初次 3 小时不够，根据每步耗时和排队策略调整时限。双卡同时设置 GPUS=2 和 --gpus=2。

```bash
sbatch --parsable --gpus="$GPUS" webshop/slurm.sbatch --name "$RUN" --method "$METHOD" --profile "$PROFILE" --probe-only
sbatch --parsable --gpus="$GPUS" webshop/slurm.sbatch --name "$RUN" --method "$METHOD" --profile "$PROFILE" --target 5
```

作业返回编号只代表已提交。用 squeue 和 sacct 查结束状态，检查 logs/shop-lora-作业号.log，再执行相同的 inspect_run.py 检查。新路径不使用根目录 train_long.sbatch、LONG_PHASE 或旧的索引 0–3。

## 4. Step 5 验收表

以下是本实验的开销控制标准。未写入程序的规则由接手人判定。红线触发时先保留证据和最后有效检查点。

| 检查 | 继续条件 | 失败时处理 |
|---|---|---|
| 轨迹数量 | 每步正好 16 组 × 8，五步合计 640 条，每组 goal_id 一致 | 查 manifest 与 rollout，不能把中途退出当成成功更新 |
| 有效组 | 每步至少 2 组有实际分差，五步平均至少 4 组，目标 8 组以上 | 程序对前两项硬停。先查检索和购买率，再看动作重复 |
| 学习信号 | 有限非零梯度，平均 KL 不大于 0.25，LoRA 发生变化 | 查模型、标签、奖励、优化器。KL 很高则用新实验号降学习率 |
| 显存 | 每卡启动空闲至少 90%，运行空闲至少 4 GiB 且至少 16%，PyTorch 保留峰值不超过总量 74% | 任一卡不达标都停止。查看外部占用，按第 6 节回退 |
| 页面与选项 | 推荐截页率低于 10%，菜单截断率低于 5%，每步截页超过 25% 硬停 | 抽查被裁掉的页面和目标选项，避免继续缩短上下文 |
| 行为 | 推荐购买率至少 30%。开发集不是全程重复搜索或一直超时 | 抽取至少 10 条失败动作序列，按 DESIGN.md 排查 |
| 配对 | 第二个方法启动后再查，两组基座、任务、开发集、配置哈希一致，基座逐题动作和分数一致 | 先找出环境或数值差异，暂停算法排名 |
| 持久化 | 0 和 5 的开发记录、5 行训练指标、Step 5 适配器和 resume.pt 都存在 | 缺一项就补齐或从最近完整点重跑，不能只加载 LoRA 假装续训 |

Step 5 的开发分没有上升仍可能通过校准。它主要证明能采集到有差异的奖励、确实更新了参数、能够评测和恢复。评估收益看后续多个点。

## 5. 分段续训与决策

下例先从 5 到 10，刻意跨进程恢复。看日志和输出确认只新增第 6–10 步。Slurm 同样替换 --target。不要一次排完 150 步。

```bash
TARGET=10
shop_stage "$METHOD" "$TARGET"
python webshop/inspect_run.py --name "$RUN" --method "$METHOD" --step "$TARGET"
```

| 目标步 | 每方法累计训练轨迹 | 决策 |
|---:|---:|---|
| 0 | 0 | 记录固定开发集基座成绩和逐题动作 |
| 5 | 640 | 验收信号、显存、完整检查点和预计费用 |
| 10 | 1,280 | 验证续训和第一段趋势，对分数下降的题做逐题回放 |
| 25 | 3,200 | 结合 10、25 两点看分数与成功数，若两者均不增，先做失败归因 |
| 50 | 6,400 | 若 10、25、50 三个点的均分和成功数都未超过基座，程序停止，不空跑到 150 |
| 75 / 100 / 125 | 9,600 / 12,800 / 16,000 | 每段核对退化、预算和基座配对，保留全部里程碑 LoRA |
| 150 | 19,200 | 报告最终点、最佳开发点、成功数、均分变化和区间。若要下算法结论，再用 29、43 复验 |

通过一段后把 TARGET 改为下一行并执行同一组三条命令。可在 5 的倍数停靠，只有表中步骤会写开发记录。新种子要同时修改命令中的 --seed 和 RUN。不要把不同种子追加到同一目录。大规模验证使用全新 RUN 和 PROFILE=full，先运行 bash tools/setup_webshop.sh full 和 python webshop/inspect_run.py --sim full。小版和全量版分开报告。

### 切换方法

第一种方法结束并归档之后，核实作业已退出、资源已释放，并确认预算包含第二种方法。保持 RUN 和种子不变。执行以下命令后按同一验收标准逐段推进。只在两种方法都完成的里程碑比较。

```bash
export METHOD=gigpo
shop_stage "$METHOD" 5 --probe-only
shop_stage "$METHOD" 5
python webshop/inspect_run.py --name "$RUN" --method "$METHOD" --step 5
python webshop/inspect_run.py --name "$RUN" --method both --step 5
```

最后一条只读取两份已有结果，不会启动训练。Slurm 也必须等前一个方法完成并验收后再换 METHOD。不要用数组让两种方法抢卡。

## 6. 中断、显存和费用

- 新任务默认使用 BF16、无 KV 缓存、单步末位 logits、反传 micro-batch 1、梯度检查点。每进程 PyTorch 分配上限为物理显存的 78%。该上限可能提前抛出分配错误，不能约束 NCCL、外部进程或 CUDA 运行时。无配置能承诺绝不 OOM。
- 若单卡或任意一个 rank 报 PyTorch CUDA OOM 或运行显存越过保护线，启动器会等该作业退出，再按下表逐档减半，直到探测与训练通过。每次只重试当前方法。每卡反向批量已为 1，任务数、每题轨迹数、训练组数和回合上限始终不变。启动时有其他进程占用、主存不足、NCCL 异常、零信号或安装问题都需单独排查，不能当成显存不足盲目重试。
- 在 $ALF_WORK/webshop-runs 下，RUN.tier.json 记录当前实际目录和档位，RUN.attempts.jsonl 记录每次退出。inspect_run.py 自动定位选中档位。后续命令继续传原始 RUN。每次换档保留旧结果，使用新目录从相同基座重新校准到第 5 步，手动验收后继续指定的目标。若另一种方法后来降档，需在相同新档上重做对照才能排名。已经完成的不同档位曲线不能直接拼接。
- 若在 512 下仍 OOM，或已无法完整保留任务与菜单，暂停并查占用、驱动、模型路径或换更大的卡。截页率超标时先优化页面表示。继续减到无法读取页面会损坏实验。每次自动回退后用日志里的实际 step 判定是否已达到请求目标。

| 自动尝试次序 | 每卡前向并发 | 每卡反传 | 输入上限 | 输出目录 |
|---:|---:|---:|---:|---|
| 1 | 2 | 1 | 2048 | RUN |
| 2 | 1 | 1 | 2048 | RUN-b1-t2048 |
| 3 | 1 | 1 | 1024 | RUN-b1-t1024 |
| 4 | 1 | 1 | 512 | RUN-b1-t512 |

- 校准每步存，之后每 5 步存，保留最近两个完整状态和每个保存点的适配器。中断后沿用 RUN、代码、设备数和参数，重新运行同一目标。未落盘的步骤会重采。训练采样随机种子按种子、步数和 rank 重建，不能保证跨驱动逐位一致。拒绝自动跨单卡和双卡恢复。
- 每个方法剩余训练小时约等于最近 5 次更新耗时中位数 × 剩余步数 ÷ 3600，另加实测每次开发评测和启动开销。成本按机器时价乘墙钟小时计算，按卡报价时再乘卡数。比较卡型用每 GPU 小时的有效组数。价格未知时报告 GPU 小时。不要直接沿用旧 8 轨迹作业的估算。

## 7. 给下一班的交接记录

方法目录在 $ALF_WORK/webshop-runs/ 下面，以 RUN.tier.json 中的 directory 为准。config.json、manifest.json 用于核对设置和目标。probe.json 为最近启动探测。rollout-XXX.json 含当步逐题动作和设备数据，rejected-XXX.json 为未通过的批次。train-metrics.jsonl 每五步汇总。dev-XXX.json 为更新后贪心逐题结果。learning-curve.csv 为曲线。checkpoints/step-XXX/ 中的 resume.pt 用于恢复。记录中不要包含令牌、服务器密码和私有路径。

```text
提交 / RUN / 数据档 / 种子 / 方法 / 设备与卡数
已完成且可恢复的步数 / 最近一次评测步数 / 作业退出状态
本段训练轨迹数 / 有效组数与比例 / 购买率 / 轨迹去重数
每卡峰值与最小空闲 MiB / 每步中位耗时 / 剩余小时与费用估计
基座及各评测点的成功数、题数、成功率、均分、配对均分差和区间
最常见的三种失败 / 各举一条 goal_id 与动作序列
继续、暂停或回退的证据 / 下一个目标步 / 可复制命令与日志路径
```

当前目录已验证的范围为 CPU 单测、小型随机 Qwen2 的训练和恢复、CPU 上本地 0.5B 的前反向接口。端口受限时用文件交换模拟了两进程同步。真实 Gloo、NCCL、目标 GPU、实际 WebShop 和 1.5B 联合运行仍待上述步骤验收。
