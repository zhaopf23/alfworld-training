# ALFWorld 1.5B 单卡训练快照

两种算法各使用一张 RTX 4090 并行训练。训练目标是各 150 次更新。下表使用北京时间 2026 年 12 月 10 日 10:52 的服务器快照。

| 方法 | 已保存的权重 | 日志记录到第几步 | 已完成的单卡更新 | 单卡平均耗时 |
| --- | ---: | ---: | ---: | ---: |
| GRPO | [Step 25](../../weights/alfworld-1.5b-single-2026-12-10/grpo/step25) | 29 | 25 | 32.0 min |
| GiGPO | [Step 25](../../weights/alfworld-1.5b-single-2026-12-10/gigpo/step25) | 29 | 25 | 32.1 min |

## 训练条件与记录

- 两组使用 Qwen2.5-1.5B-Instruct、种子 17、同一份开局清单和 LoRA rank 16、alpha 16。每次更新采样 4 个开局，每个开局生成 2 条轨迹。每条轨迹最多 50 个动作，每次生成最多 512 tokens。
- 两组从各自的双卡第 4 步 LoRA 切到单卡，优化器重新初始化。单卡首次尝试在第 5 步反向传播时显存溢出。重试启用可扩展 CUDA 显存分配和编译版熵计算。任务数、批量、长度与同组开局清单保持一致。
- 两组已完成第 25 步并启动下一段。第 26–29 步的训练指标已写盘。此快照尚无开发集评测成绩。
- `snapshot.json` 记录捕获时间、权重 SHA-256、服务器代码提交及各次训练尝试。GPU 硬件编号及服务器路径已脱敏。
- 三个运行目录分别保存双卡阶段、单卡首次尝试和单卡重试的配置、逐步指标、作业报告。仍在运行的段只包含当时已落盘的指标。完整运行日志和可恢复优化器的检查点保留在服务器。
- `training-schedule.json` 是这两组共用的开局清单。`slurm.json` 记录已有训练尝试的状态和耗时。

## 加载 LoRA

克隆本分支并运行 `git lfs pull`。每种算法的权重目录含 `adapter_config.json` 和 `adapter_model.safetensors`，需要配合 Qwen2.5-1.5B-Instruct 基座加载。两种适配器分别使用。基座固定版本为 `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`。

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct",
    revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    torch_dtype="auto",
)
model = PeftModel.from_pretrained(
    base, "weights/alfworld-1.5b-single-2026-12-10/grpo/step25"
).eval()
```
