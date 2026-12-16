# Integrating HLFR

[Home](../README.md) · [Reference implementation](../hlfr/routing.py) · [Training example](../examples/train.py)

For NVIDIA Megatron-LM, use the [native integration](../integrations/megatron/README.md) instead of adding a second bias update.

## One state vector per layer

Store the **effective** bias as an FP32 buffer initialized to zero. It has one element per
routed expert. Exclude shared experts. Keep the buffer in FP32 if the trainer casts
parameters to BF16. Save and restore it with model state.

For a completed step, let $C_e$ count assignments to expert $e$ and let
$L_g=\sum_{e:g(e)=g} C_e$ be the total for destination $g$.
For nonempty layers, compute

$$
v_g=\mathrm{clip}\left(\frac{1-L_g/\bar L}{\delta},-1,1\right),
\qquad
\Delta b_e=\eta\,\mathrm{sign}(\bar C-C_e)+\rho(v_{g(e)}-\bar v).
$$

The default clipping scale is 0.10. A 10% overload saturates the raw device correction.
Centering follows clipping. Equal device loads give zero device increment, preserving
any existing bias. An empty layer gets no update.

## Training boundary

1. Use the same selection bias for every microbatch of a step. In a sigmoid router,
   add the bias **after** the sigmoid for selection. Gather the original affinities for
   the selected experts and normalize within the selected set.
2. Count assignments once, excluding padding and activation recomputation. A token
   using two experts on one GPU contributes two assignments there. Native routing
   groups and physical devices need not coincide.
3. At the step boundary, reuse the trainer's existing globally reduced expert counts.
   Apply the complete increment once, then clear the counters. Skip updates during evaluation.
   In Megatron-style training the natural insertion point is the expert-bias update
   during gradient finalization, after count reduction and before the counters are cleared.

```python
from hlfr import bias_delta

# Both tensors have shape [local_moe_layers, global_routed_experts].
# Replace the existing sign update. Do not run it twice.
expert_bias.add_(bias_delta(reduced_counts, ep_size=4, eta=0.001, rho=0.001))
```

The function performs no communication. Passing counts local to each source rank would
make replicas diverge. A reduction over several EP replicas pools corresponding device
indices and can hide a hotspot in one replica. For diagnostics, measure each physical
group separately before averaging across groups.

## Placement

The last dimension is in device-major order. For a different static placement, use
a permutation containing each expert exactly once. For example, if GPU 0 owns experts
0 and 2 and GPU 1 owns 1 and 3, reorder counts and scatter the result back.

```python
import torch
from hlfr import bias_delta

counts = torch.tensor([190, 150, 30, 30])
order = torch.tensor([0, 2, 1, 3], device=counts.device)
delta = torch.empty_like(counts, dtype=torch.float32)
delta[order] = bias_delta(counts[order], ep_size=2)
```

The reference assumes equal expert counts and a fixed placement. Reassigning experts
mid-run would require tracking device and expert bias separately.

## Routing helper

`route(logits, bias, top_k=8, groups=8, keep_groups=4)` scores each group by its
two highest adjusted scores, keeps four groups and selects eight experts from their union.
Use the defaults for ungrouped Top-K. The helper returns IDs and normalized weights.
Preserve any model-specific output scaling in your trainer. Production routers can keep
their fused selection path and use only `bias_delta`.
