# 双卡实验任务

六组双 RTX 4090 的两步冒烟已通过，结果见 [双卡冒烟实测](results/dual-gpu-smoke-2026-12-08/README.md)。下一阶段按 [短程训练设置和时间预算](docs/long-training.md) 执行。默认每组 20 步，先到第 5 步校准。两卡一天档每组 6 步，四卡一天档可用 10 步并开两组双卡作业。

- WebShop 1.5B、WebShop 7B、ALFWorld 7B 各运行 GRPO 和 GiGPO，配对使用种子 17、相同步数、同一份训练清单和同一开发集。
- 复用验证过的 ALFWorld GPU 环境、独立 WebShop Python 3.10 环境和本地模型。[两步冒烟交接](docs/dual-gpu-smoke.md)
- 使用 `train_long.sbatch`。先汇报校准每步耗时、两卡峰值、训练奖励和完整检查点状态。WebShop 7B 维持已验证的批量和长度，核对奖励信号与显存余量后再继续。
- 汇报各组合达到的步数、完整检查点恢复、最终 LoRA 保存和重载、固定开发集结果及逐步耗时。
