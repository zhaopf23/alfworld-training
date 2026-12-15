# ALFWorld 训练方案 · 先学会 Clean，再测 Pick Two

先回答一个问题：只练习找物品、清洗、放置这条动作链，能否让同一个模型在新开局上稳定多过几关？等 Clean 有稳定提升，再用冻结的权重检查模型能否把找物品、拿取、放置迁移到需要处理两个物品的任务。Pick Two 还要求区分两个实例、记住第一个物品已放好并继续寻找第二个。两个任务的提升幅度可能相差很大。

这是下一轮的执行方案。表中为事先约定的预算与判据，实际成绩由评测脚本写出。

## 为什么换训练和评测任务

按[上次训练清单](../results/alfworld-1.5b-single-2026-12-10/training-schedule.json)统计，前 50 次更新的 200 个开局中，Clean 占 40 次，涉及 39 个不同游戏。按[原配置](../results/alfworld-1.5b-single-2026-12-10/README.md)每关采两条轨迹，合计约 80 条 Clean 轨迹。[原开发清单](../manifests/valid_seen.json)前 20 关只有灯下观察和简单放置。此前的 0/20、1/20 无法回答 Clean 或 Pick Two 学得怎样。

每次更新抽取 **16 个不同的 Clean 开局，每关采样 8 条轨迹**，合计 128 条。上一版专项方案为 2 × 4。新方案每步覆盖的开局数增加到 8 倍，每关的采样数增加到 2 倍。先随机打乱全部合格训练关，走完一遍再重复。若一轮跨越两遍，保证轮内没有重复关卡。合格训练关少于 16 时停止并报错。

| 累计更新数 | 累计开局次数（跨步可重复） | 每种算法累计 Clean 轨迹 |
| ---: | ---: | ---: |
| 1 | 16 | 128 |
| 5 | 80 | 640 |
| 10 | 160 | 1,280 |
| 25 | 400 | 3,200 |
| 50 | 800 | 6,400 |
| 150（上限） | 2,400 | 19,200 |

更多开局能扩大覆盖面。同一开局多试几次，有助于观察不同路线的成败差异。若某关单次成功概率为 10%，假设各次独立，4 次采样中同时出现成功和失败的概率约为 34%，8 次约为 57%。这是示例，实际效果用训练轨迹核对。若模型从未通关，增加采样也可能仍然没有成功样本。相较历史混合实验，训练任务分布、采样量和更新批量都变了，仅凭成绩变化无法确定上次表现差的唯一原因。

## 固定实验条件

| 项目 | 约定 |
| --- | --- |
| 初始模型 | Qwen2.5-1.5B-Instruct，修订 `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`。每种算法单独初始化 LoRA，rank 16、alpha 16、学习率 1e-6。旧 Step 50 混合训练已接触 Pick Two，留作历史参考。 |
| 训练数据 | 仅 `json_2.1.1/train/pick_clean_then_place_in_recep-*`。使用训练环境筛出的可解关卡，种子 17。GRPO 与 GiGPO 共用一份清单，分开保存权重。 |
| 采样与更新 | 每次 16 个开局 × 8 条轨迹，最多 50 个动作，每次生成最多 512 tokens。PPO mini-batch 从 4 调到 64，与采样量同比放大，保持两者比例。每卡 micro-batch 仍为 1，生成批量仍为 2。每 5 步及分段结束保存，保留最近两份完整检查点和已归档 LoRA。 |
| 奖励 | 沿用文本环境的通关奖励 10 分与原格式惩罚。拿到目标、完成清洗、放入正确位置用于定位失败。只有环境的 `won` 计为通关。 |
| 评测 | 过滤 `valid_seen` 全清单，Clean 27 关、Pick Two 24 关，分别核验关卡和开局哈希。固定贪心解码、batch 1、每关最多 50 个动作、每次最多 256 tokens，逐关保存。未见场景集继续封存。 |

## 何时算学够了

1. 先测未训练基座，记 Clean 成功数为 B。第 1 步核对采样量和显存，第 5 步检查训练健康度，第 10 步看学习方向。从第 25 步开始每隔 25 步做一次正式判断，最多训练到 150 步。
2. 以 **连续两个相邻的 25 步评测点均通过至少 max(9, B+5) 关** 为达标条件。取首次达标的后一个检查点，最早为第 50 步。例如基座过 3 关，第 25、50 步分别过 9、10 关，即锁定第 50 步。若基座过 6 关，门槛就是 11 关。净增 5/27 相当于约 18.5 个百分点。此阈值是控制训练预算的工程标准，样本量有限，正式结论可用种子 29 独立复测。
3. 选定的模型冻结后，才评测基座与该模型的 Pick Two。对每种方法单独应用相同规则。报告各自通过数、净增关数、新通过和丢失的关卡。Pick Two 结果只用于衡量迁移，禁止据此重选 Clean 权重。若要比较算法，另报相同步数的 Clean 成绩和实际使用的更新数。
4. 到 150 步仍未达标，记录“Clean 尚未达到预设提升”，先定位瓶颈。若前 5 步的 640 条轨迹全部失败，提前暂停长训，回放三条训练关的规划器成功路径，核对命令和终局奖励。环境正常仍持续全败时，另立实验使用 **仅来自 Clean 训练关** 的专家示范做监督预热，从预热后的基座重新评估起点，并单独报告。当前入口执行纯强化学习方案。

## 在训练机执行

在仓库根目录运行。使用已配好的 ALFWorld **训练**环境，需有匹配的 PyTorch、FlashAttention、Ray、PEFT、PyArrow、TextWorld 1.7.0 和[规划器补丁](../patches/textworld.diff)。双卡还需 vLLM。准备完整的 ALFWorld 游戏目录，包括训练关的 `traj_data.json` 和 `game.tw-pddl`，以及开发关文件。此前的 AutoDL 评测包只准备了开发关，训练时请指定完整数据。基座目录需符合[训练时的文件校验值](../autodl/base-model.sha256)。资源以实际路径为准。

```bash
git fetch origin main:refs/remotes/origin/main
git switch main
git pull --ff-only origin main
source .venv/bin/activate
export ALF_WORK="$PWD/work"
export ALFWORLD_DATA="$ALF_WORK/alfworld"
export MODEL_PATH="$PWD/assets/Qwen2.5-1.5B-Instruct"
export GPUS=1
python tools/test_clean_transfer.py
python tools/clean_transfer.py preview grpo
python tools/clean_transfer.py prepare
python tools/clean_transfer.py clean grpo
```

单卡默认用 HF 生成，沿用单卡重试的可扩展 CUDA 分配与编译熵计算设置。若使用同一节点两张卡，在准备之前设 `GPUS=2`，使用 vLLM、TP=2。先看第 1 步的显存、主机内存和耗时。第 5 步后用第 2 至 5 步的平均每步耗时乘以剩余步数，另留评测和存档时间。更换卡数时用新的 `ALF_WORK`，保持 `ALFWORLD_DATA` 指向原数据。每个种子目录同一时间只运行一条命令。

### 先核对第 1 步，再跑到第 5 步和第 10 步

```bash
python tools/clean_transfer.py train grpo --to 1
```

在本段 `audit.json` 中核对 `groups=16`、`distinct_games=16`、`rollouts_per_game_per_update=8` 和 `episodes=128`。程序会逐步检查每个开局的实际轨迹数。检查通过且资源足够时再继续。

```bash
python tools/clean_transfer.py train grpo --to 5
```

按上面的分段方式，第 2 至 5 步应新增 64 组、512 条轨迹。合并前两段检查 640 条轨迹，若全败则先暂停排查。通过检查后继续。

```bash
python tools/clean_transfer.py train grpo --to 10
python tools/clean_transfer.py clean grpo
```

每段结束先查看终端和 `jobs/<本段>/audit.json`。每份报告仅统计本段，`distinct_games` 是段内去重后的关卡数。查看 `wins`、`groups_with_both_outcomes`（同一开局有胜有负的组数）以及 `outside_menu/actions`（命令不在执行前可用列表中的比例）。若出现大量列表外动作，检查原始回复与解析出的命令。若命令基本可执行但经常超时，沿着找物品、拿取、在水槽清洗、最终放置逐步定位。训练日志的格式通过率不能代替命令匹配率。

### 分段训练与选点

```bash
python tools/clean_transfer.py train grpo --to 25
python tools/clean_transfer.py clean grpo
python tools/clean_transfer.py train grpo --to 50
python tools/clean_transfer.py clean grpo
```

`--to` 表示累计更新数。作业时间有限时，可按更小的段运行，例如从 10 到 15，再到 25。因中断需要续跑时，沿用同一目录和命令，入口根据完整检查点恢复。若目标步已保存，直接执行 `clean`。每次 `clean` 会补齐已到达的评测点，打印基座、各步成绩、门槛和 `Selected`。若第 50 步仍为 `None`，依次尝试 75、100、125、150，每到一点评一次，达到条件就结束训练。

### 冻结后测 Pick Two

```bash
python tools/clean_transfer.py transfer grpo
```

入口会先核对 Clean 的逐关文件、权重哈希和连续达标条件，然后锁定检查点，最后在 24 个 Pick Two 开发关上对比基座和冻结权重。要做配对的 GiGPO 复验，沿用准备好的目录，把所有命令里的 `grpo` 换成 `gigpo`。需要第二个独立种子时，在每条命令的子命令前加 `--seed 29`，从 `prepare` 开始。

## 结果位置

所有路径以 `$ALF_WORK/clean-transfer/16x8/seed-17/` 为根。新配置单独准备训练数据，从基座开始，不会续用 2 × 4 的检查点。建议留存每一段的 `audit.json` 和评测结果，按算法逐行汇报 Clean 基座、各评测点通关数、选定步数、Pick Two 基座及冻结模型通关数、新增和丢失关卡。

| 相对路径 | 内容 |
| --- | --- |
| `schedules/`、`protocol.json` | 训练关卡、初始状态指纹和训练清单校验值 |
| `grpo/jobs/`、`gigpo/jobs/` | 分段日志、逐步指标、动作轨迹、采样统计 |
| `clean/{base,grpo,gigpo}/step-N/` | Clean 各检查点的 `summary.json`、`settings.json` 和逐关动作 |
| `{grpo,gigpo}/selection.json` | 选定检查点、Clean 成绩及 LoRA 哈希 |
| `pick-two/{base,grpo,gigpo}/step-N/`、`{grpo,gigpo}/transfer.json` | 迁移评测逐关结果和配对变化 |
