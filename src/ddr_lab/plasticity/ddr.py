"""
Dynamic Dendritic Routing (DDR) local online plasticity for arbitrary depth L.
"""

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from ..neurons.lif import (
    SurrogateSpike,
    ift_spike_sensitivity,
    lif_step,
    proximity_gate,
    smooth_nmda_gate,
)


def row_normalize(matrix: torch.Tensor, radius: float = 0.1) -> torch.Tensor:
    """Project each feedback row vector onto the sphere of radius `c`."""
    norms = matrix.norm(dim=1, keepdim=True).clamp(min=1e-6)
    return matrix / norms * radius


def quantize_symmetric(tensor: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Symmetric per-tensor uniform fixed-point quantization to `bits`-bit signed integers."""
    if bits < 2:
        raise ValueError(f"bits must be >= 2, got {bits}")
    qmax = float((1 << (bits - 1)) - 1)
    max_abs = float(tensor.detach().abs().max().item())
    if max_abs < 1e-12:
        return tensor.clone()
    scale = max_abs / qmax
    return torch.clamp(torch.round(tensor / scale), -qmax, qmax) * scale


class DDRv3RecurrentSNN(nn.Module):
    """
    Baseline L-layer Recurrent Spiking Neural Network ablation without anti-lockout stabilization (DDRv3RecurrentSNN).

    Uses 1D eligibility traces (O(N) memory per synapse direction), non-circular
    loss-gradient B updates, momentum buffering, row normalization, and homeostatic
    threshold adaptation.
    """

    def __init__(
        self,
        n_in: int,
        hidden_dims: Sequence[int],
        n_out: int,
        alpha: float = 0.92,
        v_th: float = 1.0,
        target_rate: float = 0.1,
        threshold_lr: float = 0.01,
        feedback_radius: float = 0.1,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one layer.")
        if seed is not None:
            torch.manual_seed(seed)

        self.n_in = n_in
        self.hidden_dims = tuple(hidden_dims)
        self.n_out = n_out
        self.alpha = alpha
        self.v_th = v_th
        self.target_rate = target_rate
        self.threshold_lr = threshold_lr
        self.feedback_radius = feedback_radius

        layer_inputs = [n_in, *self.hidden_dims[:-1]]
        self.w_ff = nn.ParameterList(
            [
                nn.Parameter(torch.randn(h_out, h_in) / np.sqrt(h_in))
                for h_in, h_out in zip(layer_inputs, self.hidden_dims)
            ]
        )
        self.w_rec = nn.ParameterList(
            [
                nn.Parameter(torch.randn(h, h) * (0.5 / np.sqrt(h)))
                for h in self.hidden_dims
            ]
        )
        self.w_out = nn.Parameter(
            torch.randn(n_out, self.hidden_dims[-1]) / np.sqrt(self.hidden_dims[-1])
        )

        for idx, h in enumerate(self.hidden_dims):
            self.register_buffer(f"B_{idx}", torch.randn(h, n_out) * feedback_radius)
            self.register_buffer(f"vB_{idx}", torch.zeros(h, n_out))
            self.register_buffer(f"thr_{idx}", torch.ones(h) * v_th)

    @property
    def depth(self) -> int:
        return len(self.hidden_dims)

    def _get_buffer_list(self, prefix: str) -> list[torch.Tensor]:
        return [getattr(self, f"{prefix}_{i}") for i in range(self.depth)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard unrolled forward pass returning per-timestep logits [B, T, n_out]."""
        bsz, steps, _ = x.shape
        device = x.device
        v = [torch.zeros(bsz, h, device=device) for h in self.hidden_dims]
        z = [torch.zeros(bsz, h, device=device) for h in self.hidden_dims]
        thrs = self._get_buffer_list("thr")
        outputs = []

        for t in range(steps):
            prev_signal = x[:, t, :]
            for idx in range(self.depth):
                current = prev_signal @ self.w_ff[idx].t() + z[idx] @ self.w_rec[idx].t()
                v[idx], z[idx] = lif_step(v[idx], z[idx], current, self.alpha, thrs[idx])
                prev_signal = z[idx]
            outputs.append(prev_signal @ self.w_out.t())

        return torch.stack(outputs, dim=1)

    @torch.no_grad()
    def local_train_step(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        decision_start: int = 14,
        eta_B: float = 1e-2,
        beta: float = 0.85,
        beta_ap: float = 0.95,
        adapt_B: bool = True,
    ) -> tuple[float, float]:
        """
        Perform one strictly local online baseline DDR ablation (or DFA when adapt_B=False) update step.
        """
        bsz, steps, _ = x.shape
        device = x.device
        L = self.depth

        v = [torch.zeros(bsz, h, device=device) for h in self.hidden_dims]
        z = [torch.zeros(bsz, h, device=device) for h in self.hidden_dims]
        ap = [torch.zeros(bsz, h, device=device) for h in self.hidden_dims]

        in_dims = [self.n_in, *self.hidden_dims[:-1]]
        e_ff = [torch.zeros(bsz, d, device=device) for d in in_dims]
        e_rec = [torch.zeros(bsz, h, device=device) for h in self.hidden_dims]

        g_ff = [torch.zeros_like(w) for w in self.w_ff]
        g_rec = [torch.zeros_like(w) for w in self.w_rec]
        g_out = torch.zeros_like(self.w_out)
        spike_counts = [torch.zeros(h, device=device) for h in self.hidden_dims]

        one_hot = torch.zeros(bsz, self.n_out, device=device)
        one_hot.scatter_(1, targets.unsqueeze(1), 1.0)

        thrs = self._get_buffer_list("thr")
        Bs = self._get_buffer_list("B")
        vBs = self._get_buffer_list("vB")
        outputs = []
        decision_len = max(1, steps - decision_start)

        for t in range(steps):
            ff_input = x[:, t, :]
            z_next_list = []
            psi_list = []

            for idx in range(L):
                z_prev = z[idx]
                e_ff[idx] = self.alpha * e_ff[idx] + ff_input
                e_rec[idx] = self.alpha * e_rec[idx] + z_prev

                current = ff_input @ self.w_ff[idx].t() + z_prev @ self.w_rec[idx].t()
                v_new, z_new = lif_step(v[idx], z_prev, current, self.alpha, thrs[idx])
                psi = proximity_gate(v_new, thrs[idx], v_th_scale=self.v_th)

                v[idx] = v_new
                z[idx] = z_new
                z_next_list.append(z_new)
                psi_list.append(psi)
                spike_counts[idx] += z_new.mean(dim=0)
                ff_input = z_new

            logits_t = z_next_list[-1] @ self.w_out.t()
            outputs.append(logits_t)

            if t >= decision_start:
                probs = torch.softmax(logits_t, dim=1)
                e_raw = probs - one_hot
                e_out = e_raw / float(decision_len)

                g_out += (e_out.t() @ z_next_list[-1]) / bsz

                for idx in range(L):
                    feedback_err = e_out @ Bs[idx].t()
                    ap[idx] = beta_ap * ap[idx] + feedback_err

                    if adapt_B:
                        gate = torch.tanh(ap[idx]) * psi_list[idx]
                        delta_raw = (gate.t() @ e_raw) / bsz
                        vBs[idx].mul_(beta).add_((1.0 - beta) * delta_raw)
                        Bs[idx].copy_(
                            row_normalize(Bs[idx] + eta_B * vBs[idx], self.feedback_radius)
                        )

                    local_signal = feedback_err * psi_list[idx]
                    g_ff[idx] += torch.einsum("bh,bn->hn", local_signal, e_ff[idx]) / bsz
                    g_rec[idx] += torch.einsum("bh,bn->hn", local_signal, e_rec[idx]) / bsz

        for idx in range(L):
            thrs[idx].add_(self.threshold_lr * (spike_counts[idx] / steps - self.target_rate))
            thrs[idx].clamp_(0.5, 3.0)

        optimizer.zero_grad()
        for idx in range(L):
            self.w_ff[idx].grad = g_ff[idx]
            self.w_rec[idx].grad = g_rec[idx]
        self.w_out.grad = g_out
        optimizer.step()

        decision_logits = torch.stack(outputs, dim=1)[:, decision_start:, :].mean(dim=1)
        loss = nn.functional.cross_entropy(decision_logits, targets).item()
        acc = (decision_logits.argmax(dim=1) == targets).float().mean().item()
        return loss, acc


class DDRv4RecurrentSNN(DDRv3RecurrentSNN):
    """
    Stabilized L-layer Recurrent SNN with anti-lockout routing for deep and temporal benchmarks:
    1. Smooth rational NMDA proximity gate `smooth_nmda_gate` (> 0 everywhere).
    2. Depth-scaled feedback plasticity rate eta_B^(l) = eta_B * ((l + 1) / L)^0.5.
    3. Recurrent Frobenius norm bounding (`max_rec_norm`).
    4. Optional leaky readout, postsynaptic gate trace, Oja decorrelation, and synaptic anchor B0.
    """

    def __init__(
        self,
        n_in: int,
        hidden_dims: Sequence[int],
        n_out: int,
        alpha: float = 0.92,
        v_th: float = 1.0,
        target_rate: float = 0.1,
        threshold_lr: float = 0.01,
        feedback_radius: float = 0.35,
        max_rec_norm: float = 2.5,
        use_leaky_readout: bool = False,
        rec_init_scale: float = 0.5,
        seed: int | None = None,
        homeo_lr: float = 0.0,
        homeo_max: float = 0.5,
        rate_beta: float = 0.90,
        use_subgrid_timing: bool = False,
        subgrid_weight: float = 0.50,
    ) -> None:
        super().__init__(
            n_in=n_in,
            hidden_dims=hidden_dims,
            n_out=n_out,
            alpha=alpha,
            v_th=v_th,
            target_rate=target_rate,
            threshold_lr=threshold_lr,
            feedback_radius=feedback_radius,
            seed=seed,
        )
        self.max_rec_norm = max_rec_norm
        self.use_leaky_readout = use_leaky_readout
        self.homeo_lr = float(homeo_lr)
        self.homeo_max = float(homeo_max)
        self.rate_beta = float(rate_beta)
        self.use_subgrid_timing = bool(use_subgrid_timing)
        self.subgrid_weight = float(subgrid_weight)
        self.last_plasticity_stats: dict[str, object] = {}

        if rec_init_scale != 0.5:
            scale_ratio = rec_init_scale / 0.5
            for idx in range(self.depth):
                self.w_rec[idx].data.mul_(scale_ratio)

        for idx, h in enumerate(self.hidden_dims):
            b_buf = getattr(self, f"B_{idx}")
            b_normed = row_normalize(b_buf, self.feedback_radius)
            b_buf.copy_(b_normed)
            self.register_buffer(f"B0_{idx}", b_normed.clone())
            self.register_buffer(f"i_homeo_{idx}", torch.zeros(h))
            self.register_buffer(f"rate_trace_{idx}", torch.full((h,), float(target_rate)))

    def forward(
        self,
        x: torch.Tensor,
        differentiable: bool = False,
        return_spike_rates: bool = False,
        use_subgrid_timing: bool | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Unrolled forward pass returning per-timestep logits [B, T, n_out], optionally with mean spike rates."""
        bsz, steps, _ = x.shape
        device = x.device
        v = [torch.zeros(bsz, h, device=device) for h in self.hidden_dims]
        z = [torch.zeros(bsz, h, device=device) for h in self.hidden_dims]
        v_out = torch.zeros(bsz, self.n_out, device=device)
        thrs = self._get_buffer_list("thr")
        i_homeo = self._get_buffer_list("i_homeo") if self.homeo_lr > 0.0 else None
        subgrid_flag = self.use_subgrid_timing if use_subgrid_timing is None else bool(use_subgrid_timing)
        outputs = []
        spike_counts = (
            [torch.zeros(h, device=device) for h in self.hidden_dims]
            if return_spike_rates
            else None
        )

        for t in range(steps):
            prev_signal = x[:, t, :]
            for idx in range(self.depth):
                current = prev_signal @ self.w_ff[idx].t() + z[idx] @ self.w_rec[idx].t()
                if i_homeo is not None:
                    current = current + i_homeo[idx]
                if differentiable:
                    v[idx] = self.alpha * v[idx] * (1.0 - z[idx]) + current
                    z[idx] = SurrogateSpike.apply(v[idx] - thrs[idx])
                    prev_signal = z[idx]
                else:
                    v_reset_prev = self.alpha * v[idx] * (1.0 - z[idx]) if subgrid_flag else None
                    v[idx], z[idx] = lif_step(v[idx], z[idx], current, self.alpha, thrs[idx])
                    if subgrid_flag and v_reset_prev is not None:
                        _, delta_tau, _ = ift_spike_sensitivity(v[idx], v_reset_prev, z[idx], thrs[idx])
                        prev_signal = z[idx] * (1.0 + self.subgrid_weight * delta_tau)
                    else:
                        prev_signal = z[idx]
                if spike_counts is not None:
                    spike_counts[idx] += z[idx].detach().mean(dim=0)

            logits_t = prev_signal @ self.w_out.t()
            if self.use_leaky_readout:
                v_out = self.alpha * v_out + logits_t
                outputs.append(v_out)
            else:
                outputs.append(logits_t)

        logits_seq = torch.stack(outputs, dim=1)
        if return_spike_rates and spike_counts is not None:
            return logits_seq, [sc / steps for sc in spike_counts]
        return logits_seq

    @torch.no_grad()
    def apply_threshold_homeostasis(self, spike_rates: Sequence[torch.Tensor]) -> None:
        """Apply homeostatic firing-threshold adaptation using mean per-neuron spike rates."""
        if self.threshold_lr <= 0.0:
            return
        thrs = self._get_buffer_list("thr")
        for idx in range(self.depth):
            thrs[idx].add_(self.threshold_lr * (spike_rates[idx] - self.target_rate))
            thrs[idx].clamp_(0.5, 3.0)

    @torch.no_grad()
    def evaluate(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        decision_start: int = 14,
    ) -> float:
        """Evaluate classification accuracy over `[decision_start, T)` window."""
        decision_logits = self.forward(x, differentiable=False)[:, decision_start:, :].mean(dim=1)
        return float((decision_logits.argmax(dim=1) == targets).float().mean().item())

    def enforce_recurrent_bound(self) -> None:
        """Clamp Frobenius norm of every recurrent weight matrix to `max_rec_norm`."""
        if self.max_rec_norm <= 0.0:
            return
        with torch.no_grad():
            for idx in range(self.depth):
                rec_norm = self.w_rec[idx].norm()
                if rec_norm > self.max_rec_norm:
                    self.w_rec[idx].mul_(self.max_rec_norm / rec_norm)

    @torch.no_grad()
    def quantize_weights_and_feedback_(self, weight_bits: int = 8, feedback_bits: int = 8) -> None:
        """Apply in-place symmetric fixed-point quantization to all weights and feedback matrices."""
        for idx in range(self.depth):
            self.w_ff[idx].data.copy_(quantize_symmetric(self.w_ff[idx].data, bits=weight_bits))
            self.w_rec[idx].data.copy_(quantize_symmetric(self.w_rec[idx].data, bits=weight_bits))
            b_buf = getattr(self, f"B_{idx}")
            b_buf.copy_(quantize_symmetric(b_buf, bits=feedback_bits))
        self.w_out.data.copy_(quantize_symmetric(self.w_out.data, bits=weight_bits))

    @torch.no_grad()
    def get_alignment_cosines(self) -> list[float]:
        """Return Frobenius cosine similarity between `B_l` and downstream `W_eff^T` per layer."""
        L = self.depth
        cosines = [0.0] * L
        w_eff = self.w_out.detach()
        for idx in range(L - 1, -1, -1):
            b_mat = getattr(self, f"B_{idx}").detach()
            target_t = w_eff.t()
            denom = b_mat.norm() * target_t.norm()
            cosines[idx] = float((b_mat * target_t).sum() / denom) if denom > 1e-12 else 0.0
            if idx > 0:
                w_eff = w_eff @ self.w_ff[idx].detach()
        return cosines

    @torch.no_grad()
    def _apply_feedback_update(
        self,
        idx: int,
        delta: torch.Tensor,
        Bs: list[torch.Tensor],
        B0s: list[torch.Tensor],
        vBs: list[torch.Tensor],
        eta_B: float,
        beta: float,
        oja_decorrelate: bool,
        anchor_decay: float,
        depth_scale_lr: bool,
        delta_scale: float = 1.0,
        oja_scale_mode: str = "legacy",
    ) -> None:
        """Update `B_idx` via Oja orthogonalization, EMA momentum, and elastic anchor decay."""
        if oja_decorrelate:
            gram_proj = Bs[idx] @ (delta.t() @ Bs[idx])
            if oja_scale_mode == "legacy":
                delta = delta - gram_proj
            elif oja_scale_mode == "tr_norm":
                tr_g = max(float(Bs[idx].shape[0]) * (self.feedback_radius ** 2), 1e-12)
                delta = delta - gram_proj / tr_g
            elif oja_scale_mode == "gram_iso":
                k_dim = max(int(Bs[idx].shape[1]), 1)
                gamma_l = max(float(Bs[idx].shape[0]) * (self.feedback_radius ** 2) / k_dim, 1e-12)
                delta = delta - gram_proj / gamma_l
            else:
                raise ValueError(f"Unsupported oja_scale_mode: {oja_scale_mode!r}")
        if delta_scale != 1.0:
            delta = delta_scale * delta
        vBs[idx].mul_(beta).add_((1.0 - beta) * delta)
        eta_l = eta_B * (((idx + 1) / float(self.depth)) ** 0.5) if depth_scale_lr else eta_B
        b_updated = Bs[idx] + eta_l * vBs[idx]
        if anchor_decay > 0.0:
            b_updated = (1.0 - anchor_decay) * b_updated + anchor_decay * B0s[idx]
        Bs[idx].copy_(row_normalize(b_updated, self.feedback_radius))

    @torch.no_grad()
    def local_train_step(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        decision_start: int = 14,
        eta_B: float = 0.12,
        beta: float = 0.85,
        beta_ap: float = 0.92,
        adapt_B: bool = True,
        gate_mode: str = "v4",
        oja_decorrelate: bool = False,
        anchor_decay: float = 0.0,
        epsi_decay: float = 0.0,
        use_readout_trace: bool | None = None,
        depth_scale_lr: bool = True,
        gate_steepness: float = 1.2,
        feedback_mode: str = "auto",
        cov_weight: float = 0.0,
        cov_beta: float = 0.80,
        err_b_weight: float = 1.0,
        cov_centering_mode: str = "batch",
        tonic_beta: float = 0.96,
        feedback_update_cadence: str = "per_step",
        cov_norm_mode: str = "mean_row",
        oja_scale_mode: str = "legacy",
        cov_step_flush: bool = False,
        eps_ift: float = 0.15,
        ift_gain: float = 0.35,
        use_subgrid_timing: bool | None = None,
        subgrid_weight: float | None = None,
        homeo_lr: float | None = None,
        use_event_etrace: bool = False,
        etrace_decay: float = 0.88,
    ) -> tuple[float, float]:
        """Perform one strictly local online DDR (covariant or error-only), DFA, or WT-DFA update."""
        if cov_centering_mode not in {"batch", "tonic", "uncentered"}:
            raise ValueError(f"Unsupported cov_centering_mode: {cov_centering_mode!r}")
        if feedback_update_cadence not in {"per_step", "batch_end"}:
            raise ValueError(f"Unsupported feedback_update_cadence: {feedback_update_cadence!r}")
        if cov_norm_mode not in {"mean_row", "per_row"}:
            raise ValueError(f"Unsupported cov_norm_mode: {cov_norm_mode!r}")
        if oja_scale_mode not in {"legacy", "tr_norm", "gram_iso"}:
            raise ValueError(f"Unsupported oja_scale_mode: {oja_scale_mode!r}")
        if gate_mode not in {"v3", "prox", "v4", "ift"}:
            raise ValueError(f"Unsupported gate_mode: {gate_mode!r}")
        bsz, steps, _ = x.shape
        device = x.device
        L = self.depth
        eff_homeo_lr = self.homeo_lr if homeo_lr is None else float(homeo_lr)
        eff_subgrid = self.use_subgrid_timing if use_subgrid_timing is None else bool(use_subgrid_timing)
        eff_subgrid_w = self.subgrid_weight if subgrid_weight is None else float(subgrid_weight)

        if feedback_mode == "auto":
            resolved_mode = "ddr" if adapt_B else "dfa"
        else:
            resolved_mode = feedback_mode
        if resolved_mode not in {"ddr", "dfa", "symmetric"}:
            raise ValueError(f"Unsupported feedback_mode: {feedback_mode!r}")

        use_cov = cov_weight > 0.0 and resolved_mode == "ddr" and adapt_B and eta_B > 0.0

        v = [torch.zeros(bsz, h, device=device) for h in self.hidden_dims]
        z = [torch.zeros(bsz, h, device=device) for h in self.hidden_dims]
        ap = [torch.zeros(bsz, h, device=device) for h in self.hidden_dims]
        e_psi = [torch.zeros(bsz, h, device=device) for h in self.hidden_dims]

        in_dims = [self.n_in, *self.hidden_dims[:-1]]
        e_ff = [torch.zeros(bsz, d, device=device) for d in in_dims]
        e_rec = [torch.zeros(bsz, h, device=device) for h in self.hidden_dims]
        E_ff = [torch.zeros(bsz, h, d, device=device) for h, d in zip(self.hidden_dims, in_dims)] if use_event_etrace else None
        E_rec = [torch.zeros(bsz, h, h, device=device) for h in self.hidden_dims] if use_event_etrace else None
        e_out_tr = torch.zeros(bsz, self.hidden_dims[-1], device=device)
        v_out = torch.zeros(bsz, self.n_out, device=device)

        g_ff = [torch.zeros_like(w) for w in self.w_ff]
        g_rec = [torch.zeros_like(w) for w in self.w_rec]
        g_out = torch.zeros_like(self.w_out)
        spike_counts = [torch.zeros(h, device=device) for h in self.hidden_dims]

        one_hot = torch.zeros(bsz, self.n_out, device=device)
        one_hot.scatter_(1, targets.unsqueeze(1), 1.0)

        thrs = self._get_buffer_list("thr")
        Bs = self._get_buffer_list("B")
        if resolved_mode == "symmetric":
            sym_Bs: list[torch.Tensor | None] = [None] * L
            w_eff = self.w_out.detach()
            for idx in range(L - 1, -1, -1):
                sym_Bs[idx] = w_eff.t().clone()
                if idx > 0:
                    w_eff = w_eff @ self.w_ff[idx].detach()
            active_Bs = [b for b in sym_Bs if b is not None]
        else:
            active_Bs = Bs
        B0s = self._get_buffer_list("B0")
        vBs = self._get_buffer_list("vB")
        i_homeo = self._get_buffer_list("i_homeo") if eff_homeo_lr > 0.0 else None
        rate_traces = self._get_buffer_list("rate_trace") if eff_homeo_lr > 0.0 else None
        active_gate_counts = [0.0] * L
        use_batch_err_acc = (
            feedback_update_cadence == "batch_end"
            and resolved_mode == "ddr"
            and adapt_B
            and err_b_weight != 0.0
        )
        err_acc = [torch.zeros_like(b) for b in Bs] if use_batch_err_acc else None
        if use_cov:
            z_fast = [torch.zeros(bsz, h, device=device) for h in self.hidden_dims]
            y_fast = torch.zeros(bsz, self.n_out, device=device)
            y_tonic = (
                torch.zeros(bsz, self.n_out, device=device)
                if cov_centering_mode == "tonic"
                else None
            )
            cov_acc = [torch.zeros_like(b) for b in Bs]
        outputs = []
        decision_len = max(1, steps - decision_start)
        readout_trace_flag = (
            bool(self.use_leaky_readout and oja_decorrelate)
            if use_readout_trace is None
            else bool(use_readout_trace)
        )

        for t in range(steps):
            ff_input = x[:, t, :]
            z_next_list = []

            for idx in range(L):
                z_prev = z[idx]
                e_ff[idx] = self.alpha * e_ff[idx] + ff_input
                e_rec[idx] = self.alpha * e_rec[idx] + z_prev

                current = ff_input @ self.w_ff[idx].t() + z_prev @ self.w_rec[idx].t()
                if i_homeo is not None:
                    current = current + i_homeo[idx]
                need_v_reset = (gate_mode == "ift") or eff_subgrid
                v_reset_prev = self.alpha * v[idx] * (1.0 - z_prev) if need_v_reset else None
                v_new, z_new = lif_step(v[idx], z_prev, current, self.alpha, thrs[idx])

                if i_homeo is not None and rate_traces is not None:
                    r_batch = z_new.mean(dim=0)
                    rate_traces[idx].mul_(self.rate_beta).add_((1.0 - self.rate_beta) * r_batch)
                    i_homeo[idx].add_((eff_homeo_lr / float(steps)) * (self.target_rate - rate_traces[idx]))
                    i_homeo[idx].clamp_(0.0, self.homeo_max)

                delta_tau: torch.Tensor | None = None
                if gate_mode == "v4":
                    psi = smooth_nmda_gate(v_new, thrs[idx], gain=0.35, steepness=gate_steepness)
                elif gate_mode == "ift":
                    assert v_reset_prev is not None
                    psi, delta_tau, _ = ift_spike_sensitivity(
                        v_new, v_reset_prev, z_new, thrs[idx], gain=ift_gain, eps_ift=eps_ift
                    )
                else:
                    psi = proximity_gate(v_new, thrs[idx], v_th_scale=self.v_th)

                if epsi_decay > 0.0:
                    e_psi[idx] = epsi_decay * e_psi[idx] + (1.0 - epsi_decay) * psi
                else:
                    e_psi[idx] = psi

                if use_event_etrace and E_ff is not None and E_rec is not None:
                    E_ff[idx].mul_(etrace_decay).add_(torch.einsum("bh,bd->bhd", e_psi[idx], e_ff[idx]))
                    E_rec[idx].mul_(etrace_decay).add_(torch.einsum("bh,bd->bhd", e_psi[idx], e_rec[idx]))

                active_gate_counts[idx] += float((e_psi[idx] > 0).float().sum().item())

                if eff_subgrid:
                    if delta_tau is None:
                        assert v_reset_prev is not None
                        _, delta_tau, _ = ift_spike_sensitivity(
                            v_new, v_reset_prev, z_new, thrs[idx], gain=ift_gain, eps_ift=eps_ift
                        )
                    z_sig = z_new * (1.0 + eff_subgrid_w * delta_tau)
                else:
                    z_sig = z_new

                v[idx] = v_new
                z[idx] = z_new
                z_next_list.append(z_sig)
                spike_counts[idx] += z_new.mean(dim=0)
                ff_input = z_sig

            e_out_tr = self.alpha * e_out_tr + z_next_list[-1]
            raw_logits = z_next_list[-1] @ self.w_out.t()
            if self.use_leaky_readout:
                v_out = self.alpha * v_out + raw_logits
                logits_t = v_out
            else:
                logits_t = raw_logits
            outputs.append(logits_t)

            if use_cov:
                dy_hp = raw_logits - y_fast
                if cov_centering_mode == "batch":
                    dy_c = dy_hp - dy_hp.mean(dim=0, keepdim=True)
                elif cov_centering_mode == "tonic" and y_tonic is not None:
                    dy_c = dy_hp - y_tonic
                    y_tonic = tonic_beta * y_tonic + (1.0 - tonic_beta) * dy_hp
                else:
                    dy_c = dy_hp
                y_fast = cov_beta * y_fast + (1.0 - cov_beta) * raw_logits
                for idx in range(L):
                    dz = (z_next_list[idx] - z_fast[idx]) * e_psi[idx]
                    z_fast[idx] = cov_beta * z_fast[idx] + (1.0 - cov_beta) * z_next_list[idx]
                    cov_acc[idx] += (dz.t() @ dy_c) / (bsz * float(steps))

            if t >= decision_start:
                probs = torch.softmax(logits_t, dim=1)
                e_raw = probs - one_hot
                e_out = e_raw / float(decision_len)

                pre_out = e_out_tr if readout_trace_flag else z_next_list[-1]
                g_out += (e_out.t() @ pre_out) / bsz

                err_signal = e_out if self.use_leaky_readout else e_raw
                for idx in range(L):
                    feedback_err = e_out @ active_Bs[idx].t()
                    ap[idx] = beta_ap * ap[idx] + feedback_err

                    if resolved_mode == "ddr" and adapt_B and err_b_weight != 0.0:
                        gate = torch.tanh(ap[idx]) * e_psi[idx]
                        delta_raw = (gate.t() @ err_signal) / bsz
                        if err_acc is not None:
                            err_acc[idx] += delta_raw / float(decision_len)
                        else:
                            self._apply_feedback_update(
                                idx,
                                delta_raw,
                                Bs,
                                B0s,
                                vBs,
                                eta_B,
                                beta,
                                oja_decorrelate,
                                anchor_decay,
                                depth_scale_lr,
                                delta_scale=err_b_weight,
                                oja_scale_mode=oja_scale_mode,
                            )
                    elif resolved_mode == "ddr" and adapt_B and cov_step_flush and err_acc is None:
                        self._apply_feedback_update(
                            idx,
                            torch.zeros_like(Bs[idx]),
                            Bs,
                            B0s,
                            vBs,
                            eta_B,
                            beta,
                            False,
                            anchor_decay,
                            depth_scale_lr,
                            delta_scale=1.0,
                            oja_scale_mode=oja_scale_mode,
                        )

                    if use_event_etrace and E_ff is not None and E_rec is not None:
                        g_ff[idx].add_(torch.einsum("bh,bhd->hd", feedback_err, E_ff[idx]) / bsz)
                        g_rec[idx].add_(torch.einsum("bh,bhd->hd", feedback_err, E_rec[idx]) / bsz)
                    else:
                        local_signal = feedback_err * e_psi[idx]
                        g_ff[idx] += (local_signal.t() @ e_ff[idx]) / bsz
                        g_rec[idx] += (local_signal.t() @ e_rec[idx]) / bsz

        if use_cov or err_acc is not None:
            for idx in range(L):
                total_delta: torch.Tensor | None = None
                if err_acc is not None:
                    total_delta = err_b_weight * err_acc[idx]
                if use_cov:
                    row_norms = cov_acc[idx].norm(dim=1, keepdim=True)
                    scale_denom = row_norms.clamp_min(1e-8) if cov_norm_mode == "per_row" else row_norms.mean().clamp_min(1e-8)
                    cov_scaled = cov_weight * (cov_acc[idx] * (self.feedback_radius / scale_denom))
                    total_delta = cov_scaled if total_delta is None else (total_delta + cov_scaled)
                if total_delta is not None:
                    self._apply_feedback_update(
                        idx,
                        total_delta,
                        Bs,
                        B0s,
                        vBs,
                        eta_B,
                        beta,
                        oja_decorrelate,
                        anchor_decay,
                        depth_scale_lr,
                        delta_scale=1.0,
                        oja_scale_mode=oja_scale_mode,
                    )

        if self.threshold_lr > 0.0:
            self.apply_threshold_homeostasis([sc / steps for sc in spike_counts])

        layer_active_fracs: list[float] = []
        active_sops_total = 0.0
        dense_sops_total = 0.0
        total_neuron_steps = 0.0
        active_neuron_steps = 0.0
        has_err_b = resolved_mode == "ddr" and adapt_B and err_b_weight != 0.0
        for idx, h in enumerate(self.hidden_dims):
            denom_steps = float(max(bsz * steps * h, 1))
            frac = active_gate_counts[idx] / denom_steps
            layer_active_fracs.append(frac)
            total_neuron_steps += denom_steps
            active_neuron_steps += active_gate_counts[idx]
            cov_macs = float(steps * h * self.n_out) if use_cov else 0.0
            dec_macs = float(decision_len * h * (in_dims[idx] + h + (self.n_out if has_err_b else 0)))
            d_sops = cov_macs + dec_macs
            dense_sops_total += d_sops
            active_sops_total += d_sops * frac
        mean_active_frac = active_neuron_steps / max(total_neuron_steps, 1.0)
        sop_ratio = active_sops_total / max(dense_sops_total, 1.0)
        self.last_plasticity_stats = {
            "active_fraction_per_layer": layer_active_fracs,
            "mean_active_fraction": float(mean_active_frac),
            "plasticity_sop_sparsity": float(1.0 - sop_ratio),
            "active_plasticity_sops_per_sample": float(active_sops_total),
            "dense_plasticity_sops_per_sample": float(dense_sops_total),
            "i_homeo_mean_per_layer": [
                float(getattr(self, f"i_homeo_{idx}").mean().item()) for idx in range(L)
            ],
        }

        optimizer.zero_grad()
        for idx in range(L):
            self.w_ff[idx].grad = g_ff[idx]
            self.w_rec[idx].grad = g_rec[idx]
        self.w_out.grad = g_out
        optimizer.step()
        self.enforce_recurrent_bound()

        decision_logits = torch.stack(outputs, dim=1)[:, decision_start:, :].mean(dim=1)
        loss = nn.functional.cross_entropy(decision_logits, targets).item()
        acc = (decision_logits.argmax(dim=1) == targets).float().mean().item()
        return loss, acc


class ESTDDRRecurrentSNN(DDRv4RecurrentSNN):
    """
    Exact Spike-Time Dendritic Routing (EST-DDR) L-layer Recurrent SNN (Paper 2):
    1. Event-triggered Tikhonov-regularized IFT spike-time sensitivity `phi_ift` (0 when z_j(t)=0).
    2. Sub-grid linear threshold-crossing arrival fraction `delta_tau` in [0, 1].
    3. Dual-time-scale intrinsic homeostatic bias current `i_homeo` for finite-time silent-neuron revival.
    4. Event-driven Spike-Time Innovation Covariance with PSD trace-normalized Oja (`tr_norm`).
    """

    def __init__(
        self,
        n_in: int,
        hidden_dims: Sequence[int],
        n_out: int,
        alpha: float = 0.92,
        v_th: float = 1.0,
        target_rate: float = 0.1,
        threshold_lr: float = 0.005,
        feedback_radius: float = 0.35,
        max_rec_norm: float = 2.5,
        use_leaky_readout: bool = False,
        rec_init_scale: float = 0.5,
        seed: int | None = None,
        homeo_lr: float = 0.04,
        homeo_max: float = 0.50,
        rate_beta: float = 0.90,
        use_subgrid_timing: bool = True,
        subgrid_weight: float = 0.50,
    ) -> None:
        super().__init__(
            n_in=n_in,
            hidden_dims=hidden_dims,
            n_out=n_out,
            alpha=alpha,
            v_th=v_th,
            target_rate=target_rate,
            threshold_lr=threshold_lr,
            feedback_radius=feedback_radius,
            max_rec_norm=max_rec_norm,
            use_leaky_readout=use_leaky_readout,
            rec_init_scale=rec_init_scale,
            seed=seed,
            homeo_lr=homeo_lr,
            homeo_max=homeo_max,
            rate_beta=rate_beta,
            use_subgrid_timing=use_subgrid_timing,
            subgrid_weight=subgrid_weight,
        )

    @torch.no_grad()
    def local_train_step(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        decision_start: int = 14,
        eta_B: float = 0.15,
        beta: float = 0.85,
        beta_ap: float = 0.92,
        adapt_B: bool = True,
        gate_mode: str = "ift",
        oja_decorrelate: bool = True,
        anchor_decay: float = 3e-4,
        epsi_decay: float = 0.0,
        use_readout_trace: bool | None = None,
        depth_scale_lr: bool = True,
        gate_steepness: float = 1.2,
        feedback_mode: str = "auto",
        cov_weight: float = 1.0,
        cov_beta: float = 0.80,
        err_b_weight: float = 1.0,
        cov_centering_mode: str = "batch",
        tonic_beta: float = 0.96,
        feedback_update_cadence: str = "per_step",
        cov_norm_mode: str = "mean_row",
        oja_scale_mode: str = "tr_norm",
        cov_step_flush: bool = False,
        eps_ift: float = 0.15,
        ift_gain: float = 0.35,
        use_subgrid_timing: bool | None = None,
        subgrid_weight: float | None = None,
        homeo_lr: float | None = None,
        use_event_etrace: bool = False,
        etrace_decay: float = 0.88,
    ) -> tuple[float, float]:
        return super().local_train_step(
            x=x,
            targets=targets,
            optimizer=optimizer,
            decision_start=decision_start,
            eta_B=eta_B,
            beta=beta,
            beta_ap=beta_ap,
            adapt_B=adapt_B,
            gate_mode=gate_mode,
            oja_decorrelate=oja_decorrelate,
            anchor_decay=anchor_decay,
            epsi_decay=epsi_decay,
            use_readout_trace=use_readout_trace,
            depth_scale_lr=depth_scale_lr,
            gate_steepness=gate_steepness,
            feedback_mode=feedback_mode,
            cov_weight=cov_weight,
            cov_beta=cov_beta,
            err_b_weight=err_b_weight,
            cov_centering_mode=cov_centering_mode,
            tonic_beta=tonic_beta,
            feedback_update_cadence=feedback_update_cadence,
            cov_norm_mode=cov_norm_mode,
            oja_scale_mode=oja_scale_mode,
            cov_step_flush=cov_step_flush,
            eps_ift=eps_ift,
            ift_gain=ift_gain,
            use_subgrid_timing=use_subgrid_timing,
            subgrid_weight=subgrid_weight,
            homeo_lr=homeo_lr,
            use_event_etrace=use_event_etrace,
            etrace_decay=etrace_decay,
        )


DDRRecurrentSNN = DDRv4RecurrentSNN
