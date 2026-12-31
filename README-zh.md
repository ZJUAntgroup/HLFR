<div align="center">

# HLFR

### 面向 MoE 预训练的分层负载反馈路由

复用 Megatron-LM 已有的专家计数，调节 GPU 之间的负载。

[![License](https://img.shields.io/badge/License-Apache_2.0-365486?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](hlfr/routing.py)
[![Megatron Core](https://img.shields.io/badge/Megatron_Core-0.15.3-548000?style=flat-square)](integrations/megatron/README.md)

[![English](https://img.shields.io/badge/English-18283d?style=for-the-badge)](README.md)
[![简体中文](https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-18283d?style=for-the-badge)](README-zh.md)

[概览](#intro) · [快速开始](#start) · [实现原理](#design) · [分布式训练](#training) · [实验结果](#measurements) · [验证与排错](#checks)

<a href="docs/assets/routing.png">
  <img src="docs/assets/routing.png" width="100%" alt="两张卡分别收到 220 和 180 次分派。专家更新相同，HLFR 的整卡修正方向相反。">
</a>

<sub>论文图 3 · 从同一组计数出发，HLFR 将第二个入选专家从 GPU A 上的 e₁ 换成了 GPU B 上的 e₂。</sub>

</div>

<a id="intro"></a>

## 概览

**下一个词元更适合交给哪张卡？** 两张卡上都各有一个繁忙专家和一个空闲专家。无辅助损失负载均衡（ALF-LB）对两张卡做出相同的调整，降低第一个专家的偏置，抬高第二个专家的偏置。仅凭这两个方向，路由器无法判断 GPU A 超出目标 10%，而 GPU B 低于目标 10%。

HLFR 先按卡汇总计数，再计算同卡专家共享的修正量。图中的修正使词元更容易流向 GPU B。由于同卡专家的分数平移相同幅度，设备项保留了它们之间的相对排序。

| 特性 | 训练时的行为 |
|---|---|
| 两级反馈 | 保留专家偏置更新，用整卡修正调节卡间负载。 |
| 每个优化器步更新一次 | 复用已归约的专家计数，无需额外集合通信。 |
| 固定专家位置 | 通过路由改变词元流向，无需迁移专家。 |
| Megatron-LM 原生接入 | 保留 Top-K 算子、输出加权、词元分发和检查点格式。 |

<a id="start"></a>

## 快速开始

在包含 `pyproject.toml` 的源码根目录运行。请预先安装 Python 3.10+ 和 PyTorch 2.1+。CPU 示例使用合成数据。

```bash
python -m pip install -e .
python examples/compare.py
python examples/train.py
```

[compare.py](examples/compare.py) 为两种路由提供相同的输入分数。**第 51 步**，热点切换到另一张卡，可对照两条峰均比曲线回落到 1 附近的速度。[train.py](examples/train.py) 演示如何在训练中累积四个微批的计数。

<a id="design"></a>

## 实现原理

单张卡上的微批延迟可能让下游流水线阶段空等。下图两种调度中，各阶段的总工作量相同。下方的 P3 需要等待 P2 交付第四个微批。

<p align="center">
  <a href="docs/assets/pipeline.png"><img src="docs/assets/pipeline.png" width="86%" alt="论文图 1 · 1.5 个时间单位的流水线气泡使模拟步时从 14 延长至 15.5。"></a>
  <br><sub>论文图 1 · 1.5 个时间单位的流水线气泡使模拟步时从 14 延长至 15.5。</sub>
</p>

### 从专家计数到偏置更新

用 [PyTorch 参考实现](hlfr/routing.py) 验证图 3 的两卡示例。每行计数对应一层在一个完整训练步内的分派总量。

```python
import torch
from hlfr import bias_delta

counts = torch.tensor([190, 30, 150, 30])
delta = bias_delta(counts, ep_size=2)
torch.testing.assert_close(delta, torch.tensor([-0.002, 0., 0., 0.002]))
```

选择专家时加上累计偏置，混合输出时使用选中专家的原始亲和分数。参考实现要求各 EP rank 上的专家数量相等，且专家编号按 rank 连续排列。

[公式与手算示例](docs/method.md) · [计数归约和检查点](docs/integration.md) · [Megatron 补丁](integrations/megatron/hlfr.patch)

<a id="training"></a>

## 分布式训练

先安装 [Megatron 训练依赖](integrations/megatron/README.md)。准备脚本会下载 NVIDIA Megatron Core 0.15.3 并核对提交版本。以下两条训练命令各自在两张支持 BF16 的 GPU 上运行 10 步。

```bash
bash integrations/megatron/setup.sh
python3 integrations/megatron/test_launch.py
bash integrations/megatron/train.sh e10 smoke
bash integrations/megatron/train.sh hlfr smoke
```

| Megatron-LM | ALF-LB (`e10`) | HLFR (`hlfr`) |
|---|---:|---:|
| `--moe-router-bias-update-rate` | 0.001 | 0.001 |
| `--moe-router-gpu-bias-update-rate` | 0 | 0.001 |

**双机 16 卡。** [Qwen 风格训练示例](integrations/megatron/README.md#4-train-the-qwen-style-text-model) 使用 64 专家、Top-8、PP4/VPP2/EP4 和 8,192 词元序列。两台机器需能读取同一份分词器和索引数据集。配对实验请保持机器、数据顺序和随机种子一致。

<a id="measurements"></a>

## 实验结果

在 96 专家模型上，HLFR 将第 14–6,704 步的平均步时缩短了 **1.64%**。在第 14–1,500 步，HLFR 弥合了 ALF-LB 与强制专家均衡路由之间实测步时差距的 **46.4%**。

<p align="center">
  <a href="docs/assets/training.png"><img src="docs/assets/training.png" width="100%" alt="论文图 4 · 左图每 250 步统计平均步时，右图展示训练损失的 50 步移动平均。"></a>
  <br><sub>论文图 4 · 左图每 250 步统计平均步时，右图展示训练损失的 50 步移动平均。</sub>
</p>

E20 将专家更新率翻倍，Dual 在每个微批加入本地专家反馈。这两组计时包含额外的微批测量开销。

### 零样本准确率

| 模型 | ALF-LB 准确率 | HLFR 准确率 | 差值 |
|---|---:|---:|---:|
| 64 experts | 33.52% | **34.29%** | +0.77 pp |
| 96 experts | 42.49% | **43.34%** | +0.85 pp |
| 256 experts | 41.14% | **42.12%** | +0.98 pp |

准确率为六项零样本任务按候选答案长度归一化后的平均值。CPU 示例和双卡短跑用于验证实现，表中数据与步时来自独立的分布式实验。

[评测方法](results/README.md) · [18 组配对实验数据](results/layouts.csv)

### 训练步内的时间分布

<p align="center">
  <a href="docs/assets/timeline.png"><img src="docs/assets/timeline.png" width="100%" alt="论文图 6 · 左图为四个流水线阶段在第 11 步末尾的活动，右图为第 10–12 步在 16 个进程上的平均节时。"></a>
  <br><sub>论文图 6 · 左图为四个流水线阶段在第 11 步末尾的活动，右图为第 10–12 步在 16 个进程上的平均节时。</sub>
</p>

在这段轨迹中，每个进程平均每步节省 **115.2 毫秒**，其中约 **92 毫秒** 来自通信内核。点对点通信耗时包含等待对端的时间。

<a id="checks"></a>

## 验证与排错

```bash
python -m unittest discover -s tests -v
```

- **分布式验证**可运行[双进程 CPU 测试](integrations/megatron/README.md#2-check-the-update-on-cpu)，用 Gloo 检查原生偏置更新和归约次数。
- **负载异常**时，检查专家排列和归约范围。跨副本合并相同 EP rank 的计数可能掩盖局部热点。
- **版本不匹配**时，将 `MEGATRON_DIR` 指向指定版本的干净仓库，再运行准备脚本。

## 许可证

[Apache License 2.0](LICENSE) · [NVIDIA Megatron-LM license](integrations/megatron/NVIDIA-LICENSE)
