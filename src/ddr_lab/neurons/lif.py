"""
Leaky Integrate-and-Fire (LIF) neuron primitives and surrogate gradient operators.
"""

import torch


class SurrogateSpike(torch.autograd.Function):
    """Piecewise-linear / fast-sigmoid surrogate spike function for BPTT baselines."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return (x >= 0).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        grad = grad_output / (1.0 + torch.abs(x)).pow(2)
        return grad


def proximity_gate(
    v: torch.Tensor,
    threshold: torch.Tensor | float,
    v_th_scale: float = 1.0,
    gain: float = 0.3,
) -> torch.Tensor:
    """
    Compute the threshold proximity gate (surrogate pseudo-derivative / NMDA gate).

    Models voltage-dependent excitability near the firing threshold.
    """
    return gain * torch.clamp(1.0 - torch.abs(v - threshold) / v_th_scale, min=0.0)


def smooth_nmda_gate(
    v: torch.Tensor,
    threshold: torch.Tensor | float = 1.0,
    gain: float = 0.35,
    steepness: float = 1.2,
) -> torch.Tensor:
    """
    Smooth rational NMDA dendritic excitability gate (DDR v4):
    psi_v4(v, thr) = gain / (1 + steepness * |v - thr|)^2 > 0 everywhere.
    Prevents dead-layer lockout in deep recurrent SNNs (L >= 4).
    """
    return gain / (1.0 + steepness * torch.abs(v - threshold)).pow(2)


def lif_step(
    v_prev: torch.Tensor,
    z_prev: torch.Tensor,
    current: torch.Tensor,
    alpha: float,
    threshold: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Advance a single discrete-time LIF membrane state with hard-reset-by-zeroing.
    """
    v_new = alpha * v_prev * (1.0 - z_prev) + current
    z_new = (v_new >= threshold).float()
    return v_new, z_new


def ift_spike_sensitivity(
    v_new: torch.Tensor,
    v_reset_prev: torch.Tensor,
    z_new: torch.Tensor,
    threshold: torch.Tensor | float = 1.0,
    gain: float = 0.35,
    eps_ift: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute the event-triggered Implicit Function Theorem (IFT) spike-time sensitivity
    and linear sub-grid crossing fraction for discrete-time LIF neurons (EST-DDR):

      v_dot_minus = max(v_new - min(v_reset_prev, thr), 0)
      delta_tau   = z_new * clamp((v_new - thr) / (v_dot_minus + 1e-8), 0, 1)
      phi_ift     = z_new * gain / sqrt(v_dot_minus^2 + eps_ift^2)

    Properties:
    1. Strictly event-driven: `phi_ift == 0` and `delta_tau == 0` whenever `z_new == 0`.
    2. Asymptotically exact IFT: `phi_ift -> gain / v_dot_minus = gain * |dt_spike / dv|`
       as `eps_ift -> 0+` for `v_dot_minus > 0`.
    3. Grazing-threshold safe & monotone: `0 < phi_ift <= gain / eps_ift` for all `z_new == 1`.
    """
    thr_t = threshold if isinstance(threshold, torch.Tensor) else torch.as_tensor(threshold, dtype=v_new.dtype, device=v_new.device)
    v_base = torch.minimum(v_reset_prev, thr_t)
    v_dot_minus = torch.clamp(v_new - v_base, min=0.0)
    overshoot = torch.clamp(v_new - thr_t, min=0.0)
    delta_tau = z_new * torch.clamp(overshoot / (v_dot_minus + 1e-8), min=0.0, max=1.0)
    phi_ift = z_new * (gain / torch.sqrt(v_dot_minus.pow(2) + float(eps_ift) ** 2))
    return phi_ift, delta_tau, v_dot_minus

