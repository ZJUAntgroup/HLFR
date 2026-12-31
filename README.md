<div align="center">

# HLFR

### Hierarchical Load Feedback Routing for MoE Pretraining

Balance work across GPUs using the expert counts Megatron-LM already collects.

[![License](https://img.shields.io/badge/License-Apache_2.0-365486?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](hlfr/routing.py)
[![Megatron Core](https://img.shields.io/badge/Megatron_Core-0.15.3-548000?style=flat-square)](integrations/megatron/README.md)

[![English](https://img.shields.io/badge/English-18283d?style=for-the-badge)](README.md)
[![简体中文](https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-18283d?style=for-the-badge)](README-zh.md)

[Overview](#intro) · [Quick Start](#start) · [Architecture](#design) · [Megatron-LM](#training) · [Benchmarks](#measurements) · [Validation](#checks)

<a href="docs/assets/feedback.svg">
  <img src="docs/assets/feedback.svg" width="100%" alt="Identical expert updates on GPUs with 220 and 180 assignments. HLFR adds opposite device corrections.">
</a>

<sub>Target load · 100 assignments per expert · 200 per GPU · E10 denotes ALF-LB with an expert update rate of 0.001.</sub>

</div>

<a id="intro"></a>

## Overview

**Which GPU should take the next token?** Both GPUs have one busy expert and one quiet expert. Auxiliary-loss-free load balancing (ALF-LB) lowers the first expert’s bias and raises the second’s on both GPUs. Those signs alone cannot tell the router that GPU 0 is 10% over target while GPU 1 is 10% under.

HLFR sums the counts on each GPU before computing a shared correction. In this example, the correction favors GPU 1. Because every expert on a GPU receives the same shift, the device term preserves their relative ranking.

| Feature | What changes in training |
|---|---|
| Two levels of feedback | The expert update remains active. The GPU term adjusts demand across devices. |
| One update per optimizer step | The update reuses reduced counts and adds no collective. |
| Fixed expert placement | The router changes token assignments without migrating experts. |
| Native Megatron-LM integration | The patch keeps the Top-K kernel, output weighting, dispatcher and checkpoint format. |

<a id="start"></a>

## Quick Start

From the extracted source directory containing `pyproject.toml`, use Python 3.10+ with PyTorch 2.1+ installed. The CPU examples generate their own inputs.

```bash
python -m pip install -e .
python examples/compare.py
python examples/train.py
```

In [compare.py](examples/compare.py), both routers see identical logits. At **step 51** the hotspot moves to another GPU. Compare how quickly each peak-to-mean ratio approaches 1. [train.py](examples/train.py) shows how to accumulate counts across four microbatches during training.

<a id="design"></a>

## Architecture

```mermaid
flowchart TD
    C["Reduced expert counts · 190, 30, 150, 30"] --> E["Expert signs · − + − +"]
    C --> G["GPU totals · 220, 180"]
    G --> Q["Clip, center and expand per expert · − − + +"]
    E --> B["Add both increments to the stored bias"]
    Q --> B
    B --> T["Next step · Top-K selection"]
```

Run the example from the figure with the [PyTorch reference](hlfr/routing.py). Each row of counts covers one completed step for one layer.

```python
import torch
from hlfr import bias_delta

counts = torch.tensor([190, 30, 150, 30])
delta = bias_delta(counts, ep_size=2)
torch.testing.assert_close(delta, torch.tensor([-0.002, 0., 0., 0.002]))
```

Use the accumulated bias for expert selection. Compute mixture weights from the selected experts’ original affinities. The reference expects equally sized, contiguous blocks of experts per EP rank.

[Equations and worked example](docs/method.md) · [Count reduction and checkpointing](docs/integration.md) · [Megatron patch](integrations/megatron/hlfr.patch)

<a id="training"></a>

## Megatron-LM

Install the [Megatron training dependencies](integrations/megatron/README.md) first. Setup checks out NVIDIA Megatron Core 0.15.3 and verifies the pinned commit. Each smoke command launches a separate ten-step job on two BF16-capable GPUs.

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

**Two nodes, 16 GPUs.** The [Qwen-style recipe](integrations/megatron/README.md#4-train-the-qwen-style-text-model) uses 64 experts, Top-8, PP4/VPP2/EP4 and 8,192-token sequences. Supply a local tokenizer and an indexed dataset on both nodes. Use the same hosts, data order and seed for each pair.

<a id="measurements"></a>

## Benchmarks

On the 96-expert model, HLFR reduced mean step time by **1.64%** over steps 14–6,704. Over steps 14–1,500, it closed **46.4%** of the measured gap to forced equal expert routing.

| Model | ALF-LB accuracy | HLFR accuracy | Difference |
|---|---:|---:|---:|
| 64 experts | 33.52% | **34.29%** | +0.77 pp |
| 96 experts | 42.49% | **43.34%** | +0.85 pp |
| 256 experts | 41.14% | **42.12%** | +0.98 pp |

Accuracy is the mean across six zero-shot tasks with length-normalized scoring. The CPU demo and smoke jobs check behavior. The timing results come from separate distributed runs.

[Measurement protocol](results/README.md) · [18 paired layout comparisons](results/layouts.csv)

<a id="checks"></a>

## Validation

```bash
python -m unittest discover -s tests -v
```

- **Distributed check.** The [two-rank CPU test](integrations/megatron/README.md#2-check-the-update-on-cpu) checks the native bias update and reduction count with Gloo.
- **Unexpected loads.** Check expert ordering and the reduction group. Pooling corresponding ranks across replicas can hide a local hotspot.
- **Version mismatch.** Point `MEGATRON_DIR` at a clean checkout of the pinned release before running setup.

## License

[Apache License 2.0](LICENSE) · [NVIDIA Megatron-LM license](integrations/megatron/NVIDIA-LICENSE)
