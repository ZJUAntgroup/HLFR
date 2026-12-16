"""Run Megatron's actual stacked bias update on two CPU ranks with Gloo."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn

root = Path(__file__).resolve().parents[2]
repo = Path(os.getenv("MEGATRON_DIR", root / "Megatron-LM")).resolve()
sys.path[:0] = [str(repo), str(root)]
from hlfr import bias_delta
from megatron.core import parallel_state
from megatron.core.distributed.finalize_model_grads import _update_router_expert_bias
from megatron.core.transformer.transformer_config import TransformerConfig


class Layer(nn.Module):
    def __init__(self, counts):
        super().__init__()
        self.register_buffer("local_tokens_per_expert", counts.clone())
        self.register_buffer("expert_bias", torch.zeros_like(counts))


def main():
    dist.init_process_group("gloo")
    try:
        assert dist.get_world_size() == 2
        config = TransformerConfig(
            num_layers=2, hidden_size=64, num_attention_heads=4,
            num_moe_experts=4, expert_model_parallel_size=2,
            moe_router_load_balancing_type="none", moe_router_enable_expert_bias=True,
            moe_router_score_function="sigmoid", moe_router_bias_update_rate=0.001,
        )
        counts = torch.tensor([
            [[90., 10., 70., 30.], [30., 50., 40., 80.]],
            [[100., 20., 80., 0.], [120., 40., 50., 90.]],
        ])
        local = counts[dist.get_rank()]
        layers = nn.ModuleList(Layer(row) for row in local)
        assert config.moe_router_gpu_bias_update_rate == 0
        # Substitute only the group lookup. The real collective and Megatron
        # reduction, expert update, layer stacking and writeback run unchanged.
        with patch.object(parallel_state, "get_tensor_and_data_parallel_group",
                          return_value=dist.group.WORLD):
            for rho in (0., 0.001):
                config.moe_router_gpu_bias_update_rate = rho
                expected = torch.zeros_like(local)
                for _ in range(2):
                    with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
                        _update_router_expert_bias([layers], config)
                        assert reduce.call_count == 1
                    expected += bias_delta(counts.sum(0), ep_size=2, rho=rho)
                    torch.testing.assert_close(torch.stack([m.expert_bias for m in layers]), expected)
                    torch.testing.assert_close(torch.stack([m.local_tokens_per_expert for m in layers]), local)
                for layer in layers:
                    layer.expert_bias.zero_()
                if dist.get_rank() == 0:
                    print(f"PASS rho={rho}: one native reduction, two layers, two updates")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
