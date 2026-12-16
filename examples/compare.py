"""Compare E10 and HLFR on the same synthetic scores. No GPU or data required."""

import torch

from hlfr import bias_delta, route


def run():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(1234)
    policies = {"E10": 0.0, "HLFR": 0.001}
    biases = {key: torch.zeros(64) for key in policies}
    print("step   E10 peak/mean   HLFR peak/mean")
    for step in range(1, 101):
        # Swap the popular destination halfway through. Keep the logits paired.
        logits = torch.randn(1024, 64, generator=rng)
        start = 0 if step <= 50 else 16
        logits[:, start:start + 16] += 0.4
        ratios = []
        for key, rho in policies.items():
            ids, _ = route(logits, biases[key], 8, groups=8, keep_groups=4)
            counts = torch.bincount(ids.flatten(), minlength=64)
            loads = counts.view(4, 16).sum(-1).float()
            ratios.append(loads.max() / loads.mean())
            biases[key].add_(bias_delta(counts, ep_size=4, rho=rho))
        if step in (1, 10, 25, 50, 51, 60, 75, 100):
            print(f"{step:4}   {ratios[0]:13.3f}   {ratios[1]:14.3f}")


if __name__ == "__main__":
    run()
