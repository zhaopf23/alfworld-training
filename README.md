# ALFWorld 与 WebShop 强化学习实验

在同一条 main 分支维护 GRPO 和 GiGPO。按任务选择入口，历史双卡作业与专项训练使用不同的启动脚本。

| 任务 | 进度 | 入口 |
| --- | --- | --- |
| ALFWorld Clean → Pick Two | 下一轮实验，每次更新 16 个不同 Clean 开局，每个开局 8 条轨迹 | [实验方案](docs/clean-transfer.md) · [训练与评测](tools/clean_transfer.py) |
| ALFWorld 1.5B 混合任务 | GRPO 和 GiGPO 各保留 Step 25、50 | [训练记录](results/alfworld-1.5b-single-2026-12-10/) · [4 份权重](weights/alfworld-1.5b-single-2026-12-10/) |
| WebShop 1.5B 全参数 GRPO / GiGPO | 双 4090，16×8，第 5 轮校准后连续训练至 150，待 GPU 实测 | [方案与提交命令](experiments/webshop4090/) |
| WebShop 1.5B GRPO | Step 20 后分两路续训，分别保存至 Step 24 和 27 | [训练手册](webshop/) · [续训计划](webshop/WebShop-GRPO-Step20.md) · [19 份权重](weights/webshop-1.5b-grpo-2026-12-15/) |
| WebShop 1.5B GRPO 续训 | 从 Step 27 续训至 150 | [训练曲线、逐步指标与检查点](results/webshop-grpo-150/) · [关键权重](weights/webshop-grpo-150/) |
| 双卡与 7B | 已做短程验证，7B 正式训练待开展 | [环境准备](docs/dual-gpu-smoke.md) · [实测结果](results/dual-gpu-smoke-2026-12-08/) · [长训计划](docs/long-training.md) |

## 开始实验

- Clean 从 Qwen2.5-1.5B-Instruct 基座独立初始化。先运行 `python tools/test_clean_transfer.py` 检查采样与评测规则。按 27 个 Clean 开发关的结果选定权重，冻结后再评测 24 个 Pick Two 开发关。
- WebShop 使用 [run.sh](webshop/run.sh) 或 [slurm.sbatch](webshop/slurm.sbatch)。[原始交接包](archive/webshop/WebShop-Training-Plan.zip) 已整合，包内旧分支和补丁仅供追溯，无需再次应用。
- 根目录 train.sbatch 仅复现早期两步校准，初始四份适配器已移除。train_long.sbatch 供历史长训流程使用。历史报告中的提交号对应重构前的运行环境。

## 下载并校验 LoRA

完整检查点占用数 GB。只需权重时，克隆前设置 `GIT_LFS_SKIP_SMUDGE=1`，克隆后取消该变量。安装 Git LFS，并在仓库根目录运行以下命令。校验工具需要 Python 3.11 或以上版本。

```bash
git lfs pull --include="weights/**"
python verify.py
```

每次只加载一个适配器。WebShop 两条续训路线共用 Step 20，之后相同步数的权重各自独立。精确续训需要另存的完整检查点。

## 运行环境与源码

[训练框架](research/verl-agent-study/) · [依赖版本快照](environment.txt) · [模型下载](tools/download_model.py) · [关卡清单](manifests/) · [TextWorld 补丁](patches/textworld.diff) · [模型许可证](licenses/)

原始环境使用 Linux、Python 3.12、PyTorch 2.8、CUDA 12.8 和定制 FlashAttention。依赖快照供核对版本。仅在独立环境内对 TextWorld 1.7.0 包目录先做补丁试运行。项目基于 verl-agent-study 的 20bd331bdbc9026a5668e11362178e10ab7400c8，保留上游 LICENSE、Notice.txt 和子项目许可。
