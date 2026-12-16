"""Small differentiable MoE for testing feedback boundaries, not a throughput benchmark."""

import torch
from torch import nn
from torch.nn import functional as F

from hlfr import bias_delta, route


class ToyMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(16, 8)
        self.experts = nn.Parameter(torch.randn(8, 16, 16) * 0.1)
        self.register_buffer("bias", torch.zeros(8, dtype=torch.float32))

    def forward(self, x):
        ids, weights = route(self.router(x), self.bias, top_k=2)
        y = torch.einsum("bi,bkij,bk->bj", x, self.experts[ids], weights)
        return y, ids


def step(model, optimizer, batches, rho=0.001):
    optimizer.zero_grad()
    counts = torch.zeros_like(model.bias)
    total = 0.
    for x in batches:
        y, ids = model(x)
        loss = F.mse_loss(y, x) / len(batches)
        loss.backward()
        total += loss.detach()
        counts += torch.bincount(ids.flatten(), minlength=counts.numel())
    optimizer.step()
    # In a distributed trainer reuse the global expert counts here.
    model.bias.add_(bias_delta(counts, ep_size=2, rho=rho))
    return total


if __name__ == "__main__":
    torch.manual_seed(1234)
    model = ToyMoE()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    for i in range(1, 51):
        loss = step(model, optimizer, [torch.randn(64, 16) for _ in range(4)])
        if i == 1 or i % 10 == 0:
            print(f"step {i:2d}   reconstruction MSE {loss.item():.4f}")
