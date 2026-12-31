<div align="center">

# HLFR

### What Expert Signs Miss: Hierarchical Load Feedback Routing for MoE Pretraining

[![License](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10+-3476ab)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-da512c)](pyproject.toml)

**English** · [简体中文](README-zh.md) · [Quick start](#quick-start-on-cpu) · [Training integration](docs/integration.md) · [Results](results/README.md)

</div>

A router sees individual experts. A GPU executes the work of all the experts it hosts.
**What happens when one expert is busy and its neighbor is idle?**

![Two GPUs with identical expert update signs but opposite device overload](docs/assets/feedback.svg)

Both GPUs have one expert above target and one below. The expert-only rule (ALF-LB, called `e10` in the launchers) gives
the same pair of updates to each GPU. But GPU 0 receives 40 more assignments than GPU 1.
HLFR adds a shared correction to every expert on the same device. It preserves the
score differences between neighbors while letting tokens move across devices.

## Getting started

Run the commands below from the directory containing `pyproject.toml` after extracting the source archive or opening a local checkout.

| Goal | Entry point | Requirements |
|---|---|---|
| Understand the update | [Worked example](docs/method.md) | No installation |
| Verify the implementation | [CPU examples](examples/compare.py) and [tests](tests/) | Python and PyTorch |
| Train a model | [Megatron-LM guide](integrations/megatron/README.md) | 2 GPUs for smoke tests or 16 for the training recipe |
| Check the measurements | [Experimental results](results/README.md) | Aggregate CSV included |

## Quick start on CPU

With Python 3.10+ and PyTorch 2.1+ you can run both examples on a CPU.

```bash
python -m pip install -e .
python examples/compare.py
python examples/train.py
python -m unittest discover -s tests -v
```

- [Compare routers](examples/compare.py) feeds identical synthetic logits to E10 and HLFR. At step 51 the hotspot moves. A peak-to-mean ratio of 1 means equal assignment counts.
- [Train a small MoE](examples/train.py) shows how to accumulate four microbatches, backpropagate through routing weights, and update the bias once per optimizer step.


## Train with Megatron-LM

The [native Megatron integration](integrations/megatron/README.md) runs NVIDIA's
`pretrain_gpt.py` and reuses the global expert count reduction. Both policies share
the same Top-K routing path. Only the device update rate changes.

On a host with two GPUs and Megatron training dependencies installed:

```bash
bash integrations/megatron/setup.sh
bash integrations/megatron/train.sh e10 smoke
bash integrations/megatron/train.sh hlfr smoke
```

For the 16-GPU Qwen-style recipe and two-rank CPU check, see the [training guide](integrations/megatron/README.md).


## Add HLFR to an existing router

If your trainer already reduces expert assignment counts, replace its bias increment
with the following call. Keep your existing Top-K kernel and dispatcher.

```python
import torch
from hlfr import bias_delta

counts = torch.tensor([190, 30, 150, 30])  # completed step, two experts per GPU
bias = torch.zeros(4, dtype=torch.float32)
bias.add_(bias_delta(counts, ep_size=2))
print(bias)  # approximately [-0.002, 0, 0, 0.002]
```

The default expert and device rates are both 0.001. Set `rho=0` for E10.
Use the updated bias in the **next** step for expert selection only.
[Integration guide](docs/integration.md) covers placement, collective scope, checkpointing and grouped routing.

## When does it help?

Across nine Qwen-style layouts and two seeds on Hopper, early steps were
**0.16–1.46% shorter** than E10. The advantage depends on the workload.
In separate 12,000-step comparisons, a larger expert-only update trained faster
despite higher GPU peaks. [See the measurements and limitations](results/README.md).

The release includes native Megatron changes, a standalone PyTorch reference and aggregate measurements.
The examples illustrate the algorithm. Reproducing cluster timing requires a distributed trainer,
matching hardware and training data.

## License

[Apache License 2.0](LICENSE)
