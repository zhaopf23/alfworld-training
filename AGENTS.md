# 双卡实验任务

首批训练 ALFWorld 1.5B、WebShop 1.5B、WebShop 7B，每档各跑 GRPO 和 GiGPO，每组 150 步。按 [训练与学习曲线交接](docs/long-training.md) 先提交 ALFWorld 1.5B 的索引 6、7，再安排 WebShop 的索引 0–3。

- 两算法使用种子 17、同一份训练清单和同一开发集。复用已验证的云端虚拟环境、WebShop Python 3.10 环境和本地基座模型。[两步冒烟交接](docs/dual-gpu-smoke.md)
- 校准到第 5 步并核对实际更新耗时、两卡峰值、完整检查点和奖励。ALFWorld 1.5B 的双卡用时由首段确定。WebShop 7B 沿用已验证批量和长度。
- 使用 `train_long.sbatch` 从完整检查点续跑到 150 步。通过 `LONG_PHASE=eval` 记录基座和第 10、25、50、75、100、125、150 步的固定开发集成绩。
- 归档逐步训练日志、评测逐题结果和各组 `learning-curve.csv`。汇报各步成功数、成功率及 WebShop 平均任务得分，配对核对训练清单、基座和开发集。
