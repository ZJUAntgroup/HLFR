# From expert counts to a routing update

[Overview](../README.md) · [Reference code](../hlfr/routing.py) · [Megatron patch](../integrations/megatron/hlfr.patch)

Each GPU holds two experts. The target is 100 assignments per expert and 200 per GPU.
Both devices have one expert above target and one below. Taking signs first would lose
the difference between the totals.

| GPU | Counts | Expert increment | GPU increment | Combined increment |
|---|---|---|---|---|
| A | 190, 30 | −0.001, +0.001 | −0.001 | −0.002, 0 |
| B | 150, 30 | −0.001, +0.001 | +0.001 | 0, +0.002 |

## Update rule

Let $C_e$ count assignments in the completed step and $L_g$ sum the counts on GPU $g$.
Bars denote means across experts or devices. For equally sized expert groups,

$$
v_g = \operatorname{clip}((1-L_g/\bar L)/\delta,-1,1)
$$

$$
\Delta b_e = \eta\operatorname{sign}(\bar C-C_e)+\rho(v_{g(e)}-\bar v).
$$

The default is $\eta=\rho=0.001$ and $\delta=0.10$. The device term shifts all experts
on one GPU together, preserving the score differences between them. Set $\rho=0$ for
the expert-only baseline. The [integration notes](integration.md) describe the count reduction.

## Applying the bias

1. Rank experts using the affinity plus the stored bias.
2. Weight selected outputs using their original affinities.
3. Accumulate assignment counts over the step and update once after reduction.
4. Save the accumulated bias with the checkpoint. During evaluation, use the stored bias and freeze updates.
