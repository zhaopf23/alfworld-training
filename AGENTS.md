# 云端冒烟任务

接手 WebShop 和 Qwen2.5-7B 双卡验证时，先读 [双卡冒烟交接](docs/dual-gpu-smoke.md)。入口为仓库根目录的 train.sbatch。它按同一训练清单和种子串行调度六个两步作业。

- 本轮只做 UPDATES=2。150 步长训由用户另行决定。
- 用 README 中已有的 ALFWorld GPU 环境。WebShop 模拟器用 tools/setup_webshop.sh 准备独立的 Python 3.10 Conda 环境。
- 先做仓库内的 dry-run，再在已授权的双卡 Slurm 节点上提交。收集 report.json、实际 SLURM 退出状态和错误日志，运行 tools/smoke_report.py matrix 检查两种算法的训练清单是否一致。
