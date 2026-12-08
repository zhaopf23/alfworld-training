# 双卡实验任务

六组双 RTX 4090 的两步冒烟已通过，结果见 [双卡冒烟实测](results/dual-gpu-smoke-2026-12-08/README.md)。下一阶段按 [150 步双卡长训](docs/long-training.md) 在云端执行。每个组合先校准到第 10 步，从完整检查点继续到第 150 步，再跑固定开发集。

- WebShop 1.5B、WebShop 7B、ALFWorld 7B 各运行 GRPO 和 GiGPO，配对使用种子 17、同一份训练清单和同一开发集。
- 复用验证过的 ALFWorld GPU 环境、独立 WebShop Python 3.10 环境和本地模型。[两步冒烟交接](docs/dual-gpu-smoke.md)
- 长训和最终评测使用 `train_long.sbatch`。先汇报校准每步耗时、两卡峰值、训练奖励和完整检查点状态。WebShop 7B 维持已通过的批量和长度，核对评分信号与显存余量后再进入后续阶段。
- 150 步验收汇报完整检查点恢复、最终 LoRA 保存和重载、固定开发集结果及逐步耗时，按校准时长更新余下训练预算。
