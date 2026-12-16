# WebShop 1.5B 全参数 GRPO · 双 RTX 4090 五轮校准

这组实验回答三个问题。两张 24 GiB 显卡能否完成自由生成和反向传播？每轮 128 条中有多少完整成功？按实测时间，单个种子跑 150 轮需占机多久？本入口仅执行 5 轮，不启动 GiGPO 或 150 轮作业，不加载原候选动作 LoRA。尚无此配置的 GPU 实测结果。

## 对照依据

按 [GiGPO 论文附录 D.1](https://arxiv.org/html/2505.10978v1) 和作者指定大更新之前的 [GRPO 启动脚本](https://github.com/langfengQ/verl-agent/blob/f974dc5977908d6007ad178c9f3c48f0c7b39331/examples/grpo_trainer/run_webshop.sh) 实施。论文报告 1.5B GRPO 平均分 75.8、成功率 56.8%，为三个种子的结果。五轮只判断工程可行性和早期信号。

| 保持项 | 取值 |
|---|---|
| 模型 | 原始 Qwen2.5-1.5B-Instruct，FSDP 全参数 AdamW，梯度检查点，TP=2 |
| 采样 | 环境种子 0，每轮无放回抽 16 个目标，每目标 8 个独立会话。共 5×128=640 条训练轨迹，不含评测 |
| 模型交互 | 原版文本提示、推理和动作自由生成、原版动作解析。输入上限 4096、输出上限 512、每局最多 15 次动作 |
| 优化 | GRPO，学习率 1e-6，PPO mini-batch 64，PPO epoch 1，low_var_kl 系数 0.01。每轮可包含多次优化器更新 |
| 回报 | 满分购买 10，其他 0，无效动作按官方训练器扣 0.1。部分匹配分仅用于统计 |
| 验证 | 训练温度 1，验证温度 0.4。第 0 和 5 轮各抽 128 个验证任务。沿用旧版验证 RNG 顺序，两次题目可能不同 |
| 数据 | 按旧版默认 use_small=True、human_goals=False。取 1,000 件商品和合成指令，目标索引 0–499 用于验证，其余用于训练 |

[旧版配置](https://github.com/langfengQ/verl-agent/blob/f974dc5977908d6007ad178c9f3c48f0c7b39331/verl/trainer/config/ppo_trainer.yaml) 和 [环境管理器](https://github.com/langfengQ/verl-agent/blob/f974dc5977908d6007ad178c9f3c48f0c7b39331/agent_system/environments/env_manager.py) 决定实际数据。旧版传 num_products=None，搜索器读 search_engine/indexes。该版 web_agent_site/utils.py 的默认文件指向 1,000 商品，转换器用这些文件生成 resources。请用同版本重建索引。不能从论文的基准介绍推断实际训练加载 110 万件商品，也无法独立确认作者私有作业是否加过其他覆盖参数。

## 双卡适配

| 项目 | 官方默认 | 五轮试跑 |
|---|---|---|
| 设备 | 双 H100 | 同机双 4090，24 CPU，Slurm 申请 120 GiB 主存，12 小时时限 |
| 每卡 Actor 微批量 | 8 | 1，通过原训练器累积梯度 |
| 旧策略、参考策略 log-prob 微批量 | 各 16 | 各 2 |
| CPU 卸载 | 参考模型 | 参考模型和优化器状态。Actor 参数保留 GPU |
| vLLM | 显存比例 0.6，允许 CUDA Graph | 0.40，eager，最多 16 条活跃序列，仍提交全部 128 条 |
| 环境并发 | 训练和验证合计 256 个子进程 | 在 Ray 任务进程内顺序处理环境，共享商品和 Lucene 索引，每个会话独立浏览器和购物状态 |
| 保存 | 禁用，W&B 加控制台 | 第 5 轮保存分片及数据加载器，日志只写本地 |

微批量变化可能影响按 token 平均的损失权重和浮点舍入。共享模拟器固定 Python 初始化随机种子 0，商品价格和随机调用顺序可能与多进程不同。CPU 串行处理可能增加耗时。五轮结果不能证明论文分数已经复现。

## 准备

从本仓库根目录操作。用共享盘上的独立环境，预先准备本地原始模型目录，路径避免空格、逗号和等号。无需拉取历史 LFS 权重。输出目录至少留出 32 GiB，另备模型、依赖和索引所需空间。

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
python experiments/webshop4090/check_shop.py "$WS_SOURCE"
bash experiments/webshop4090/run.sbatch --dry-run
sbatch experiments/webshop4090/run.sbatch
```

check.py 在临时目录用假环境测试配置、分组、奖励、Parquet、报告和不完整轨迹拦截。check_shop.py 需要真实数据和 Java，会让八个会话搜索同一商品、进入详情并下单。dry-run 打印所有覆盖参数，不初始化 CUDA。只有最后一条提交作业。没有 Slurm 时，在已分配两张卡的同一节点改用 `bash experiments/webshop4090/run.sbatch`，两种入口选其一。

pilot.py 校验选定的上游源码哈希，在独立目录复制训练源码，以只读用途链接数据及索引。直接生成官方训练器消费的文本占位列，免下载无关图片数据。只修改运行副本，接入 sessions.py、向 vLLM 构造器传递并发限制、检查所有 Actor 参数可训练和保存逐轮指标。旧入口不变。启动前验证卡型、依赖版本、基座结构及磁盘。一个目录只允许启动一次，失败重试使用新作业号。

## 五轮后看什么

默认结果在 `work/webshop4090/<作业号>/`。用 `tail -f work/webshop4090/<作业号>/train.log` 观察模型加载、生成和训练。Slurm 外层日志为 ws-grpo5-<作业号>.log。

- plan.json 保存实际参数，metrics.jsonl 保存学习率、梯度、KL、生成、反传、评测和保存耗时。gpu.csv 每秒采集两卡显存和利用率，可能遗漏瞬时峰值。
- train-1 至 train-5 和 val-1、val-2 的 JSONL 保存逐局目标编号、执行动作、任务分及结束状态。验证记录分别对应第 0 和 5 轮。
- checkpoints/global_step_5 保存两卡模型、优化器、额外状态及 data.pt。报告仅核实分片存在且非空，未验证恢复和模拟器 RNG 连续性。正式长训前要另做加载验证。
- 训练正常退出后自动生成 summary.json。可用 `python experiments/webshop4090/report.py work/webshop4090/<作业号>` 复查。报告用第 2–5 轮扣除评测和保存的实测均值乘 150，加上 31 次评测及一次最终保存。未计排队、启动、前期预热和额外存档，长训轨迹长度可能改变。
- 只在五轮完整、每组八条、梯度有限且至少一次非零、双卡有记录、检查点齐全后估算成本。零通关时先检查无效动作、搜索结果、选规格和奖励分布，不用五轮推断最终准确率。

若在 vLLM 建缓存时显存不足，先查是否有其他作业占卡和最小上下文缓存需求。若在 log-prob 阶段溢出，可将两项微批量从 2 降到 1。若在反传或 AdamW 更新时溢出，先确认优化器状态实际驻留和 FSDP 分片，卸载不能消除优化器计算时的显存峰值。此入口不自动改为 LoRA、缩短生成、减少组数或启动后续训练。
