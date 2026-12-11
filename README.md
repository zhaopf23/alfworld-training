# ALFWorld · GRPO / GiGPO 双卡校准

2026-12-06，种子 17。两种算法分别在一张 RTX 4090 上从 Qwen2.5-1.5B-Instruct 初始化 rank 16、alpha 16 的 LoRA，学习率 1e-6。每次更新用相同的 16 个开局，每关采样 8 条轨迹，上限 50 个动作、每动作 512 tokens。两组各完成 2 次更新。未开展 150 次长训。

两组训练采样分别均为 12/128、10/128 次通关。采样发生在相应更新之前，不能作为最终模型成绩。打包时 140 关开发集评测尚未结束。未见集保持封存。

## 加载最终权重

安装 Git LFS 后执行 `git lfs pull`，再运行 `python verify.py`。step1 为中间权重，step2 为最终权重。两个算法的适配器分别加载，不叠加。缺少优化器和随机数状态，不能精确恢复训练现场。

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct",
    revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    torch_dtype="auto")
model = PeftModel.from_pretrained(base, "weights/grpo/step2").eval()
```

[查看 2026 年 12 月双卡验证结果](results/dual-gpu-smoke-2026-12-08/README.md)

[查看 ALFWorld 1.5B 单卡训练快照与 LoRA 权重](results/alfworld-1.5b-single-2026-12-10/README.md)

## 复现训练与评测

首批 150 步训练及各检查点的固定开发集评测见 [训练与学习曲线交接](docs/long-training.md)。

使用 Linux、Python 3.12、PyTorch 2.8、CUDA 12.8。environment.txt 是实机版本清单，含定制 FlashAttention，不能保证直接 pip 安装。需要可用的 .venv 和 TextWorld PDDL 规划器。仅在独立环境内对未修改的 TextWorld 1.7.0 包目录先用 patch --dry-run -p1 检查 patches/textworld.diff，再应用补丁，以复用规划器并支持关卡重载。

把交接包的 Qwen 配置和分词器等放在 assets/Qwen2.5-1.5B-Instruct，游戏资源放在 work/alfworld，旧单卡数据放在 work/data/alfworld-pilot-16/text。使用相同版本以匹配关卡哈希。

新版 train.sbatch 用于 WebShop 和 ALFWorld 的双卡两步冒烟。提交前按 [双卡冒烟交接](docs/dual-gpu-smoke.md) 准备两套环境、模型和数据，检查阵列参数。原 ALFWorld 单卡入口为 tools/long_baseline.sh，继续接收 {grpo|gigpo} SEED 和原训练清单。显式传入环境可用同一入口切换 alfworld 或 webshop。

在已分配 GPU 的计算节点上评测随仓库发布的权重。评测采用贪心解码，每关最多 50 个动作，每步最多 256 tokens。

```bash
source .venv/bin/activate
python tools/long_eval.py run valid_seen --batch 2 --output work/eval/base
for m in grpo gigpo; do
  python tools/long_eval.py run valid_seen --batch 2 --adapter weights/$m/step2 --output work/eval/$m
done
```

新训练权重位于 work/runs/{算法}-seed17-steps2/adapters/global_step_2。评测新权重时替换 --adapter 并使用新的 --output。

## 来源与发布

research/verl-agent-study 是交接项目的 ALFWorld 源码子集，基线提交 20bd331bdbc9026a5668e11362178e10ab7400c8，含交接版本改动和服务器适配。保留上游 LICENSE、Notice.txt 和各子项目许可。Qwen 许可见 licenses。启动脚本和适配器基座路径已做可移植化修改。公开前请确认交接代码、适配器及清单的再分发权限。

> [下载 ALFWorld 1.5B 第 50 步最终 LoRA 权重（GRPO、GiGPO）](weights/alfworld-1.5b-single-2026-12-10/README.md)
