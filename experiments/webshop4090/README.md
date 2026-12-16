# WebShop 1.5B 全参数强化学习 · 双 RTX 4090

默认运行 **GRPO 150 轮**。第 5 轮自动校准，通过后立即继续第 6 轮。每 5 轮评测并留存完整检查点。可选择随后从相同基座独立训练 GiGPO 150 轮。两种方法都不加载旧 LoRA。尚无这套配置的 GPU 实测结果。

## 对照依据

按 [GiGPO 论文附录 D.1](https://arxiv.org/html/2505.10978v1) 和作者指定大更新之前的 [GRPO 启动脚本](https://github.com/langfengQ/verl-agent/blob/f974dc5977908d6007ad178c9f3c48f0c7b39331/examples/grpo_trainer/run_webshop.sh) 实施。论文报告 1.5B GRPO 平均分 75.8、成功率 56.8%，为三个种子的结果。五轮只判断工程可行性和早期信号。

| 保持项 | 取值 |
|---|---|
| 模型 | 原始 Qwen2.5-1.5B-Instruct，FSDP 全参数 AdamW，梯度检查点，TP=2 |
| 采样 | 环境种子 0，每轮无放回抽 16 个目标，每目标 8 个独立会话。前五轮 640 条，每组实验 150×128=19,200 条训练轨迹，不含评测 |
| 模型交互 | 原版文本提示、推理和动作自由生成、原版动作解析。输入上限 4096、输出上限 512、每局最多 15 次动作 |
| 优化 | 默认 GRPO。可选 GiGPO，mean_norm、步级权重 1。学习率 1e-6，PPO mini-batch 64，PPO epoch 1，low_var_kl 系数 0.01。每轮可包含多次优化器更新 |
| 回报 | 满分购买 10，其他 0，无效动作按官方训练器扣 0.1。部分匹配分仅用于统计 |
| 验证 | 训练温度 1，验证温度 0.4。基座和每 5 轮各抽 128 个验证任务。沿用旧版验证 RNG 顺序，两次题目可能不同 |
| 数据 | 按旧版默认 use_small=True、human_goals=False。取 1,000 件商品和合成指令，目标索引 0–499 用于验证，其余用于训练 |

[旧版配置](https://github.com/langfengQ/verl-agent/blob/f974dc5977908d6007ad178c9f3c48f0c7b39331/verl/trainer/config/ppo_trainer.yaml) 和 [环境管理器](https://github.com/langfengQ/verl-agent/blob/f974dc5977908d6007ad178c9f3c48f0c7b39331/agent_system/environments/env_manager.py) 决定实际数据。旧版传 num_products=None，搜索器读 search_engine/indexes。该版 web_agent_site/utils.py 的默认文件指向 1,000 商品，转换器用这些文件生成 resources。请用同版本重建索引。不能从论文的基准介绍推断实际训练加载 110 万件商品，也无法独立确认作者私有作业是否加过其他覆盖参数。

## 双卡适配

| 项目 | 官方默认 | 双卡长训 |
|---|---|---|
| 设备 | 双 H100 | 同机双 4090，24 CPU，Slurm 申请 120 GiB 主存，12 小时时限 |
| 每卡 Actor 微批量 | 8 | 1，通过原训练器累积梯度 |
| 旧策略、参考策略 log-prob 微批量 | 各 16 | 各 2 |
| CPU 卸载 | 参考模型 | 参考模型和优化器状态。Actor 参数保留 GPU |
| vLLM | 显存比例 0.6，允许 CUDA Graph | 0.40，eager，最多 16 条活跃序列，仍提交全部 128 条 |
| 环境并发 | 训练和验证合计 256 个子进程 | 在 Ray 任务进程内顺序处理环境，共享商品和 Lucene 索引，每个会话独立浏览器和购物状态 |
| 保存 | 禁用，W&B 加控制台 | 每 5 轮保存分片、数据加载器和环境抽样状态，日志只写本地 |

微批量变化可能影响按 token 平均的损失权重和浮点舍入。共享模拟器固定 Python 初始化随机种子 0，商品价格和随机调用顺序可能与多进程不同。CPU 串行处理可能增加耗时。五轮结果不能证明论文分数已经复现。

## 准备

从本仓库根目录操作。用共享盘上的独立环境，预先准备本地原始模型目录，路径避免空格、逗号和等号。无需拉取历史 LFS 权重。长训保留每组 30 个完整检查点。按 FP32 权重和 AdamW 两份状态粗估每份约 18.5 GB，每组建议先预留 650 GB 共享盘，两组约 1.3 TB，另计重试、数据和依赖。实际占用请按首份检查点复核。32 GiB 是单次存档的剩余空间保护线。

```bash
export WS_SOURCE="$PWD/work/verl-agent-f974dc5"
export MODEL_PATH_1_5B=/shared/models/Qwen2.5-1.5B-Instruct
bash experiments/webshop4090/fetch.sh "$WS_SOURCE"
```

fetch.sh 校验官方压缩包 SHA-256，拒绝覆盖已有目录。已准备完的离线节点可直接使用同一份源目录。按[旧版安装说明](https://github.com/langfengQ/verl-agent/blob/f974dc5977908d6007ad178c9f3c48f0c7b39331/README.md) 安装。下列命令仅在新环境运行一次，WebShop 和训练器必须在同一 Python 中可导入。旧版 setup.sh 包含 conda 和 gdown 调用，需可联网且可安装 JDK 11、FAISS CPU 和 spaCy 模型。

```bash
conda create -n ws-grpo-paper python=3.9.18 -y
conda activate ws-grpo-paper
export WS_SHOP="$WS_SOURCE/agent_system/environments/env_package/webshop/webshop"
(cd "$WS_SHOP" && bash setup.sh -d small)
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install packaging ninja
python -m pip install flash-attn --no-build-isolation
python -m pip install -e "$WS_SOURCE" vllm==0.8.2 "transformers>=4.50,<4.52" "numpy<2" "datasets<4" "ray[default]<2.45" "torchdata==0.11.0" "hydra-core==1.3.2" "pyarrow<20"
```

这些依赖范围是旧版兼容建议，尚未在目标 Linux 节点验证。若 gdown 失败，将同版 items_shuffle_1000.json、items_ins_v2_1000.json、items_human_ins.json 放入 WS_SHOP/data。仅在新的搜索目录运行下列索引构建命令，已成功构建则跳过。

```bash
(cd "$WS_SHOP/search_engine" && mkdir -p resources resources_100 resources_1k resources_100k && python convert_product_file_format.py && bash run_indexing.sh)
```

## 先检查再提交

```bash
python experiments/webshop4090/check.py "$WS_SOURCE"
python experiments/webshop4090/check_long.py "$WS_SOURCE"
python experiments/webshop4090/check_shop.py "$WS_SOURCE"
bash experiments/webshop4090/run.sbatch --dry-run
export WS_OUTPUT="$PWD/work/webshop4090/full-grpo"
sbatch experiments/webshop4090/run.sbatch
```

check.py 在临时目录用假环境测试配置、分组、奖励、Parquet、报告和不完整轨迹拦截。check_shop.py 需要真实数据和 Java，会让八个会话搜索同一商品、进入详情并下单。dry-run 打印所有覆盖参数，不初始化 CUDA。只有最后一条提交作业。没有 Slurm 时，在已分配两张卡的同一节点改用 `bash experiments/webshop4090/run.sbatch`，两种入口选其一。

pilot.py 校验选定的上游源码哈希，在独立目录复制训练源码，以只读用途链接数据及索引。直接生成官方训练器消费的文本占位列，免下载无关图片数据。只修改运行副本，接入 sessions.py、向 vLLM 构造器传递并发限制、检查所有 Actor 参数可训练和保存逐轮指标。旧的五步诊断入口迁移至 pilot.sbatch。启动前验证卡型、依赖版本、基座结构及磁盘。长训目录可重复使用，同一目录通过文件锁限制为单个写入者。新实验使用新目录。

## 训练计划与自动衔接

上面的命令只提交 GRPO。以下是另外两种选择，按需替换最后的提交命令，不要重复提交。同一节点内两张卡共同训练一个模型。

```bash
# GRPO 完成并验收后再排 GiGPO，输出到同级的 full-grpo-gigpo
WS_NEXT_GIGPO=1 sbatch experiments/webshop4090/run.sbatch

# 只运行 GiGPO，独立目录，从原始基座开始
WS_METHOD=gigpo WS_OUTPUT="$PWD/work/webshop4090/full-gigpo" sbatch experiments/webshop4090/run.sbatch
```

- 第 0 轮评测基座。第 5 轮核对分组、梯度、学习率、生成、更新、验证、存档及分片完整性。零通关但仍有梯度时记录警告，正常继续。第 5、10、25、50、75、100、125、150 轮在索引中标记为重点。
- 训练由作业内的 long.py 监督，SSH 断开不会中断 Slurm。默认每作业 12 小时。Slurm 在剩余约 1 小时时给批处理脚本发 USR1。正常在下一个五轮节点退出，通过 afterok 依赖提交后继。若等待 45 分钟仍未到节点，会结束本次训练进程，保留未提交记录，回到本次作业最后通过检查的节点。整次作业没有新检查点时停止，防止空转。最终退出后由 Slurm 回收卡，不关闭共享主机。
- 跨作业自动提交需要集群允许计算节点执行 sbatch、支持预告信号和共享盘文件锁。排队时间不受脚本控制。作业被强制取消或平台禁止续交时，重新提交相同方法和 WS_OUTPUT 即可恢复。直接 bash 执行没有 Slurm 调度保护，须自行保持远程进程存活。
- 只从本实验生成且可信的 checkpoint 恢复。每个 attempt 独立存储。恢复前核对代码、模型、数据和索引指纹，以及最新已提交分片的 SHA-256。损坏或缺失时停止，不降级为从头训练。断点包含模型、优化器、学习率调度器、训练进程 RNG、数据加载器、训练与评测的目标抽样状态。恢复时跳过基座评测。浮点计算和 vLLM 采样不能保证逐 token 重放。
- 发生显存不足时仅将旧策略与参考模型微批量从 2 降为 1，并把生成并发从 16 降为 8，仍维持 16×8。再次显存不足停止。一般进程异常每作业最多重试两次。梯度非有限、连续五步梯度全零、存档空间不足、监控异常或超过 90 分钟指标与轨迹均无更新时停止并记录错误。Slurm 邮件通知依赖站点配置，未接入外部消息服务。

## 监控与验收

```bash
cat "$WS_OUTPUT/status.json"
cat "$WS_OUTPUT/summary.json"
tail -f "$(ls -td "$WS_OUTPUT"/attempt-* | head -1)/train.log"
```

- status.json 记录心跳与最近通过校验的轮次。summary.json 含验证成绩、GPU 峰值和预计耗时。training.csv 按已提交轮次汇总。预计耗时采用第 2 轮以后的平均净训练时间，另计 31 次验证和 30 次存档，未计启动、哈希、故障重试及排队。
- 每个 attempt 目录中的 plan.json、metrics.jsonl、gpu.csv、train-*.jsonl 和 val-*.jsonl 保存实际配置、逐轮指标、每秒显存采样和逐局动作。监控峰值可能遗漏瞬时尖峰。val-1 为基座，val-2 对应第 5 轮，以此类推。
- commit-005.json 至 commit-150.json 记录所属 attempt、指标和文件校验值。权重位于对应 attempt 的 checkpoints/global_step_轮次/actor 下。分片需要匹配版本的 FSDP 加载。保留共享盘归档，不自动把训练数据发布到 GitHub。
- check_long.py 在 CPU 上模拟 150 轮，验证两种 Hydra 配置、断点任务重放、交接、校验失败拦截和报告，不验证真实分布式模型加载。若只做一次独立五轮诊断，另用 pilot.sbatch 和未使用的 WS_OUTPUT。该旧入口缺少环境状态，不可直接接入长训。
