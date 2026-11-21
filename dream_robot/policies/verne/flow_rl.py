# RL on Verne's own weights (2026-11-21), step 1: a sampler with noise at every refinement step, so the chance of the
# chunk it produced is computable (ReinFlow-style; fixed σ, no noise network).
from torch import Tensor

import torch

from .model import Verne

'''
Verne's sampler is 4 Euler steps from noise x₀ to a chunk x₄:

    x_{k+1} = x_k + v(x_k, τ_k)·Δτ_k

deterministic, so a chunk has no probability to push up or down. Add Gaussian noise to every step:

    x_{k+1} = x_k + v(x_k, τ_k)·Δτ_k + σ·ε_k,     ε_k ~ N(0, I)

Each step is now a Gaussian with mean μ_k = x_k + v(x_k, τ_k)·Δτ_k, and the whole chain's log-probability
(given the starting noise x₀, which doesn't depend on the weights) is the sum

    log π(x₁..x₄) = Σ_k  −‖x_{k+1} − μ_k‖² / (2σ²)  + const

The const (−D·log(σ√2π) per step) cancels in PPO's ratio π_new / π_old because σ is fixed. So: keep the
chain x₀..x₄ from the rollout, recompute μ_k with the current weights, and the ratio is
exp(log π_new − log π_old). The executed chunk is x₄ (its last noise σ·ε₃ is the exploration on the actions).
'''


def grid(steps: int, shift: float, device) -> Tensor:
    u = torch.linspace(1.0, 0.0, steps + 1, device=device)
    return 1 - shift * u / (1 + (shift - 1) * u)  # τ, 0 -> 1, as model.sample


@torch.no_grad()
def sample_noisy(net: Verne, frame: Tensor, state: Tensor, ins: Tensor, sigma: float, steps: int = 4,
                 shift: float = 1.5, x0: Tensor | None = None) -> tuple[Tensor, Tensor]:
    # -> the chunk x₄ [B, CHUNK, ACTION] and the chain x₀..x₄ [B, steps + 1, CHUNK, ACTION]; x0: the starting
    # noise (a seeded eval passes its own), else drawn here
    from .model import ACTION, CHUNK

    kvs = net.see(frame, state, ins)
    x = torch.randn(len(frame), CHUNK, ACTION, device=frame.device) if x0 is None else x0
    tau = grid(steps, shift, frame.device)
    chain = [x]
    for i in range(steps):
        x = x + net.velocity(kvs, x, tau[i].expand(len(frame)), ins, state) * (tau[i + 1] - tau[i])
        x = x + sigma * torch.randn_like(x)
        chain.append(x)
    return x, torch.stack(chain, 1)


def log_prob(net: Verne, frame: Tensor, state: Tensor, ins: Tensor, chain: Tensor, sigma: float,
             shift: float = 1.5) -> Tensor:
    # the chain's log-probability under the current weights (grad flows), up to the constant -> [B]
    steps = chain.shape[1] - 1
    kvs = net.see(frame, state, ins)
    tau = grid(steps, shift, frame.device)
    lp = 0
    for i in range(steps):
        x = chain[:, i]
        mu = x + net.velocity(kvs, x, tau[i].expand(len(frame)), ins, state) * (tau[i + 1] - tau[i])
        lp = lp - ((chain[:, i + 1] - mu) ** 2).flatten(1).sum(1) / (2 * sigma ** 2)
    return lp
