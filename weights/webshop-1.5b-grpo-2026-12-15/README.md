# WebShop 1.5B GRPO 权重

最近保存的是 [学习率 2.5e-6 的第 27 步](lr2.5e-6/step27/)。这是 2026 年 12 月 15 日的阶段性快照。步数表示已经完成的参数更新次数。

| 训练记录 | 训练步数 | 学习率 | KL 惩罚系数 | 末次保存 |
| --- | --- | --- | --- | --- |
| 初始训练 | 1、2、3、4、5、10、15、20 | 1e-5 | 0.01 | [第 20 步](initial/step20/) |
| 从第 20 步恢复，第一次 | 21–24 | 5e-6 | 0.01 | [第 24 步](lr5e-6/step24/) |
| 从第 20 步恢复，第二次 | 21–27 | 2.5e-6 | 0.01 | [第 27 步](lr2.5e-6/step27/) |

两次恢复共用第 20 步，之后各自独立训练。同一步数在不同目录下对应不同权重。每次只加载一份适配器。

## 加载第 27 步

基座为 Qwen/Qwen2.5-1.5B-Instruct。适配器使用 PEFT LoRA，秩为 16，alpha 为 16，作用于注意力的 Q、K、V 和输出投影。训练使用 WebShop small 候选动作任务，种子为 17。

先安装 Git LFS。在仓库根目录运行以下命令获取这组权重。

```bash
git switch codex/webshop-training-plan
git lfs pull --include="weights/webshop-1.5b-grpo-2026-12-15/**"
```

在已安装 PyTorch、Transformers 和 PEFT 的环境中，从仓库根目录运行以下代码。

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
model = PeftModel.from_pretrained(base, "weights/webshop-1.5b-grpo-2026-12-15/lr2.5e-6/step27")
model.eval()
```

各目录包含原始 `adapter_model.safetensors` 和 `adapter_config.json`。配置中的本机基座路径已改为公开模型名。进入本目录后可用 `sha256sum -c SHA256SUMS` 核验全部 19 组文件。此快照用于加载模型。精确续训所需的优化器状态、任务清单和训练环境另行保存在训练服务器上。
