# ALFWorld 1.5B 单卡训练权重

| 方法 | 第 50 步最终 LoRA | 第 25 步快照 |
| --- | --- | --- |
| GRPO | [权重与配置](grpo/step50/) | [权重与配置](grpo/step25/) |
| GiGPO | [权重与配置](gigpo/step50/) | [权重与配置](gigpo/step25/) |

两组均按计划在第 50 步停训。适配器使用 LoRA rank 16、alpha 16，基础模型为 [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)。

权重通过 Git LFS 保存。克隆仓库并切换到 main 后，运行 `git lfs pull` 下载权重。每个目录包含 `adapter_config.json` 和 `adapter_model.safetensors`，可配合基础模型加载。第 50 步权重的校验值见 [SHA256SUMS-step50](SHA256SUMS-step50)。
