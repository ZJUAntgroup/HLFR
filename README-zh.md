<div align="center">

# HLFR

### 面向混合专家模型训练的分层负载反馈路由

[English](README.md) · **简体中文** · [训练接入](docs/integration.md) · [实验结果](results/README.md) · [Apache 2.0](LICENSE)

</div>

**当一张 GPU 上同时有热门专家和冷门专家时，应该把更多 token 分给哪张卡？**

![专家反馈方向相同，两张 GPU 的总负载却不同](docs/assets/feedback.svg)

图中每个专家平均处理 100 次分配。两张卡上各有一个专家超载、一个专家空闲，专家级基线 ALF-LB（启动参数为 `e10`） 给出的更新方向完全相同。但两张卡的总负载分别是 220 和 180。

HLFR 先按 GPU 汇总专家计数，再给同一张卡上的专家增加相同的偏置修正。这样可以降低过载卡的选择分数，同时保持卡内专家之间的分数差。

## 开始使用

解压源码或打开本地仓库，在包含 `pyproject.toml` 的根目录执行以下命令。

| 目的 | 入口 | 运行条件 |
|---|---|---|
| 理解算法 | [手算示例](docs/method.md) | 无需安装 |
| 验证实现 | [CPU 示例](examples/compare.py)与[单元测试](tests/) | Python 和 PyTorch |
| 训练模型 | [Megatron-LM 指南](integrations/megatron/README.md) | 双卡检查或 16 卡训练 |
| 核对数据 | [实验结果](results/README.md) | 附汇总 CSV |

## CPU 快速开始

需要 Python 3.10+ 和 PyTorch 2.1+。两个示例都可以在 CPU 上执行，无需下载数据集。

```bash
python -m pip install -e .
python examples/compare.py
python examples/train.py
python -m unittest discover -s tests -v
```

- [路由对比](examples/compare.py) 让 E10 和 HLFR 使用相同的合成分数。第 51 步切换热点，观察两种策略的 GPU 峰均比如何变化。越接近 1，分配越均匀。
- [小型 MoE 训练](examples/train.py) 演示如何累计四个微批的分配次数，在一次参数更新后修正路由偏置。


## 使用 Megatron-LM 训练

[原生 Megatron 接入](integrations/megatron/README.md) 使用 NVIDIA 的 `pretrain_gpt.py`。
每个训练步结束时复用原有的全局专家计数归约。E10 与 HLFR 共享原生 Top-K 路由流程，只有设备更新率不同。

在已安装 Megatron 训练依赖的双卡环境中，运行以下命令。

```bash
bash integrations/megatron/setup.sh
bash integrations/megatron/train.sh e10 smoke
bash integrations/megatron/train.sh hlfr smoke
```

另提供[双进程 CPU 验证及 16 卡 Qwen 风格训练脚本](integrations/megatron/README.md)，使用本地分词器和自备数据集。


## 接入训练

已有全局专家计数时，用下面的更新替换原有专家偏置更新。函数已包含专家项，重复调用原更新会让专家项生效两次。

```python
import torch
from hlfr import bias_delta

counts = torch.tensor([190, 30, 150, 30])
bias = torch.zeros(4, dtype=torch.float32)
bias.add_(bias_delta(counts, ep_size=2))
```

默认专家和 GPU 更新率均为 0.001。设置 `rho=0` 即可运行 E10。
每个训练步结束后更新一次，下一步选择专家时使用。混合权重仍由选中专家的原始亲和分数计算。
默认专家按 GPU 连续排列，每张卡的专家数相同。详见[训练接入说明](docs/integration.md)。

## 实验结论

在 Hopper 上的 9 种配置、两个随机种子中，HLFR 相对 E10 的早期步时缩短了 **0.16%–1.46%**。
在另一组 12,000 步实验中，增大专家更新率的方案虽然 GPU 峰值更高，训练却更快。
[查看逐项结果和比较条件](results/README.md)。

本仓库提供 Megatron 原生接入、独立的 PyTorch 参考实现和汇总数据。示例用于验证算法行为，集群性能复现还需要相应的分布式训练框架、硬件和语料。
