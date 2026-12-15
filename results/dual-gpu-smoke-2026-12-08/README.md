# WebShop 与 ALFWorld 双卡验证结果

2026 年 12 月 7 日至 8 日，ParaCloud 的六组作业均正常退出。每组完成两次 LoRA 更新，两次保存均通过数值检查，最终权重可以重新加载并完成两项开发任务。

## 实测结果

每行的显存为训练阶段每秒采样得到的两张卡各自峰值。Slurm 总用时包含初始化、训练、保存和评测。

| 实验 | 第 1 步 | 第 2 步 | Slurm 总用时 | 两卡峰值（MiB） | 开发集成功数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [ALFWorld 7B GRPO](alfworld-7b-grpo/report.json) | 46m 33s | 42m 52s | 01:41:24 | 23,456 / 23,786 | 1/2 |
| [ALFWorld 7B GiGPO](alfworld-7b-gigpo/report.json) | 60m 39s | 58m 44s | 02:12:12 | 23,456 / 23,786 | 1/2 |
| [WebShop 1.5B GRPO](webshop-1.5b-grpo/report.json) | 6m 31s | 7m 32s | 00:20:46 | 22,966 / 19,918 | 0/2 |
| [WebShop 1.5B GiGPO](webshop-1.5b-gigpo/report.json) | 6m 28s | 8m 20s | 00:21:38 | 23,622 / 19,918 | 0/2 |
| [WebShop 7B GRPO](webshop-7b-grpo/report.json) | 17m 03s | 17m 00s | 00:44:48 | 24,026 / 24,026 | 0/2 |
| [WebShop 7B GiGPO](webshop-7b-gigpo/report.json) | 17m 12s | 17m 42s | 00:45:00 | 24,026 / 24,026 | 0/2 |

## 如何解读

- ALFWorld 7B 的 GRPO 和 GiGPO 通过了同一关。WebShop 的四组在同两个购物任务上均为 0/2，平均任务得分为 0。
- 两次更新、单个种子和每组两项开发任务用于验证流程，现有样本不足以比较算法或模型大小对通关率的影响。
- 六组训练日志均未发现显存溢出。WebShop 7B 两卡各自采样峰值为 24,026 MiB，距离每卡 24,564 MiB 只剩 538 MiB。

## 实验条件

- 代码基于分支提交 `a4812f3`，每个作业使用同一节点上的两张 RTX 4090。ParaCloud 的双卡作业申请 12 个 CPU 核。作业依次运行。
- 两种算法使用种子 17。同一环境和模型的两种算法使用相同开局清单和开发任务，WebShop 的两个模型规模也共用清单。每次更新采样 4 个任务，每个任务生成 2 条轨迹。
- 训练使用 Qwen2.5-Instruct、vLLM 张量并行 2、LoRA rank 16 和 alpha 16。WebShop 使用 1,000 个商品的小版模拟环境。部署时修正了 Java 库路径并补装了 CPU 版 FAISS。

## 文件

- 各组目录的 `report.json` 包含训练和评测返回码、分阶段耗时、峰值显存及权重 SHA-256。GPU UUID 已换成匿名编号。
- `train-metrics.jsonl` 保存训练器原始的逐步计时，`development-cases.json` 保存每项开发任务的成功标记和步数，WebShop 还包含任务得分。
- `slurm.json` 包含全部作业的状态、时间和退出码。时间采用北京时间。
- 服务器保存 LoRA 权重、模型生成文本和完整日志。
