# HLFR for NVIDIA Megatron-LM

[Home](../../README.md) · [Native changes](hlfr.patch) · [Launcher](train.sh) · [Two-rank check](check.py)

Train with upstream `pretrain_gpt.py`. The integration targets
[NVIDIA Megatron-LM core_v0.15.3](https://github.com/NVIDIA/Megatron-LM/tree/309ffca6a40553362d44fd17efc56b772fa1aa44).
The setup script checks the commit before applying the changes. Run commands from the HLFR root.

## 1. Prepare the source

Use a Linux training environment with the dependencies for this Megatron release,
including CUDA PyTorch, NCCL, Transformer Engine and the dataset build tools.
The 16-GPU recipe also requires Transformers and grouped GEMM support.
Installing the standalone HLFR package alone does not install this stack.

```bash
bash integrations/megatron/setup.sh
python3 integrations/megatron/test_launch.py
```

Setup downloads the public release into `./Megatron-LM` and applies the changes once.
For an offline job, copy the pinned Git checkout to the workers and set
`MEGATRON_DIR` to its path before setup and training. Prepare each independent
checkout once. For a shared checkout, finish setup before launching any worker.

## 2. Check the update on CPU

In an environment with Megatron Core dependencies and PyTorch Gloo, run:

```bash
python -m torch.distributed.run --standalone --nproc-per-node 2 integrations/megatron/check.py
```

Two ranks contribute different counts. The test invokes Megatron's actual
`_update_router_expert_bias` on two layers twice per policy. It uses the world group
in place of Megatron's group lookup and verifies one real reduction per invocation,
the written bias, and unchanged layer-local counters. This is an update test, not
an end-to-end training benchmark.

## 3. Run a short GPU job

Each command launches one independent 10-step job on two local BF16-capable GPUs
using synthetic tokens. Set `DRY_RUN=1` to print the command without starting workers.

```bash
bash integrations/megatron/train.sh e10 smoke
bash integrations/megatron/train.sh hlfr smoke
```

## 4. Train the Qwen-style text model

Use two hosts with eight GPUs each. Supply an indexed Megatron dataset (the
common prefix of the .bin and .idx files) and the local Hugging Face tokenizer
used to build it. Each node must see the same files. The training script does
not download data or pretrained weights.

Run this block on both hosts, entering the same address and policy on both.
Use node rank 0 on the first host and 1 on the second.

```bash
read -rp "Address of node 0: " MASTER_ADDR
read -rp "Node rank (0 or 1): " NODE_RANK
read -rp "Dataset prefix without .bin or .idx: " DATA_PREFIX
read -rp "Local tokenizer directory: " TOKENIZER_DIR
read -rp "Policy (e10 or hlfr): " POLICY
export MASTER_ADDR NODE_RANK DATA_PREFIX TOKENIZER_DIR
export MASTER_PORT=29500 SEED=1234 STEPS=1200 GBS=16
bash integrations/megatron/train.sh "$POLICY" qwen16
```

Use a fresh shared `SAVE_DIR` for optional final checkpoints. The launcher appends
the recipe, policy and seed. It does not request a restart or load a checkpoint.
For a paired comparison, repeat the block on the same hosts with the other policy.
The reference layout sweep uses `GBS=32 STEPS=600`. Keep identical data, seed and
hardware within each pair. The launcher emits native training logs and disables
evaluation. Published clean-window measurements also exclude instrumented steps.

| Setting | Qwen-style recipe |
|---|---|
| Layers | 4 dense, then 32 MoE |
| Hidden width / attention heads / query groups | 1024 / 8 / 4 |
| Routed experts / shared experts | 64 / 1 gated |
| Routing | Sigmoid, retain 4 of 8 groups, Top-8 |
| Parallelism | TP1, PP4, VPP2, EP4, CP1 |
| Sequence / microbatch | 8192 / 1 |

## How the native update works

Megatron stacks the expert counts from local layers and reduces them in place
once during gradient finalization. Its existing expert sign update runs first.
HLFR reshapes those same counts by destination EP rank, sums each device's
assignments, clips relative error at 10%, centers the correction across devices,
and adds the shared increment to the native expert bias. The next step uses the
updated buffer. Top-K, combine weights, dispatch, and the checkpoint format are
unchanged. No per-microbatch feedback collective is added.

| Argument | E10 | HLFR |
|---|---:|---:|
| `--moe-router-bias-update-rate` | 0.001 | 0.001 |
| `--moe-router-gpu-bias-update-rate` | 0 | 0.001 |

The device rate defaults to zero. Both Qwen runs enable the same optional shared
expert gate. The gate is a model setting, independent of HLFR. Use equal-sized,
contiguous expert placement. If the count reduction spans multiple EP replicas,
corresponding EP ranks are pooled. Local hotspots may be masked by this average.

This repository distributes integration changes only. NVIDIA's source and the
upstream context in the patch remain subject to the [upstream notice](NVIDIA-LICENSE).
