# 云端两步冒烟任务

下一次在已授权的双卡 Slurm 集群执行验证。先读 [双卡冒烟交接](docs/dual-gpu-smoke.md)，准备模型、数据和环境，再检查仓库根目录的 train.sbatch。

- **范围**覆盖 WebShop 1.5B、WebShop 7B、ALFWorld 7B。每组各跑一次 GRPO 和 GiGPO，使用同一随机种子、训练清单和固定开发集评测范围。
- **环境**沿用 ALFWorld 的 GPU 训练环境和原有单卡入口。WebShop 模拟器使用独立的 Python 3.10 Conda 环境，准备入口为 tools/setup_webshop.sh。
- **资源和参数**每个作业用单节点双卡，阵列以 %1 串行调度。7B 从本地或缓存加载，使用 TP=2、LoRA r=16 和 alpha=16、梯度检查点、去 padding、参数与优化器 offload、每卡 PPO micro-batch 1。生成显存比例默认 0.45。训练批大小、组大小、生成批大小和 PPO mini-batch 均应能被 2 整除。
- **验收**先 dry-run，再用 UPDATES=2 提交。核对依赖错误和 OOM，逐组汇报两步耗时、每张卡的峰值显存、LoRA 保存情况及开发集评测是否跑通。用 tools/smoke_report.py matrix 核对同组清单。150 步长训由用户在看到实测结果后决定。
