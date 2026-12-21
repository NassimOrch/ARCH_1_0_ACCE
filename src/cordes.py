from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
import math

class HLCTC_S(nn.Module):
    """Cognitive supervisor: select and weight active semantic levels."""
    def __init__(self, d_model: int, n_levels: int = 5, top_levels: int = 4):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.Tanh(),
                                   nn.Linear(d_model // 2, n_levels))
        self.top_levels = min(top_levels, n_levels)

    def forward(self, levels: torch.Tensor, phase: int = 2):
        pooled = levels.mean(dim=2)
        logits = self.score(pooled)
        if phase == 1:
            # Phase 1 follows Arch 2.0: stabilize char/st before higher levels.
            mask = torch.tensor([1, 1, 0, 0, 0], device=levels.device,
                                dtype=torch.bool).view(1, 1, -1)
            logits = logits.masked_fill(~mask, -1e4)
        else:
            top = logits.topk(self.top_levels, dim=-1).indices
            mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, top, True)
            logits = logits.masked_fill(~mask, -1e4)
        weights = F.softmax(logits, dim=-1)
        return weights, mask


class DperD(nn.Module):
    """Progressive dimensional decomposition into independently gated blocks."""
    def __init__(self, d_model: int, n_blocks: int = 4, active_blocks: int = 2):
        super().__init__()
        assert d_model % n_blocks == 0
        self.n_blocks, self.active_blocks = n_blocks, active_blocks
        self.gate = nn.Linear(d_model, n_blocks)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor):
        b, t, d = x.shape
        blocks = x.view(b, t, self.n_blocks, d // self.n_blocks)
        logits = self.gate(x)
        idx = logits.topk(self.active_blocks, dim=-1).indices
        mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, idx, True)
        logits = logits.masked_fill(~mask, -1e4)
        weights = F.softmax(logits, dim=-1)
        out = (blocks * weights.unsqueeze(-1)).reshape(b, t, d)
        sparse_loss = (1.0 - weights.max(dim=-1).values).mean()
        return self.norm(out), sparse_loss, weights


class AttentionReverse(nn.Module):
    """CordeDLia force-field attention, using only causal local cord interactions.

    Implements the Arch 2.0 force idea:
      F(i,j) = tau_j * SimColour(i,j) / (d_C(i,j)^2 + eps)
    There are no learned Q/K/V projections and no token-wise softmax.
    """
    def __init__(self, d_model: int, window: int = 12):
        super().__init__()
        p = max(8, d_model // 8)
        self.position = nn.Linear(d_model, p)
        self.orientation = nn.Linear(d_model, p)
        self.tension = nn.Linear(d_model, 1)
        self.colour = nn.Linear(d_model, 3)
        self.heat = nn.Linear(d_model, 1)
        self.window = window
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(0.3))
        self.delta = nn.Parameter(torch.tensor(0.4))
        self.lam = nn.Parameter(torch.tensor(0.2))
        self.norm = nn.LayerNorm(d_model)

    def _windows(self, x: torch.Tensor):
        # Context windows contain strictly previous positions (no self/future).
        b, t, d = x.shape
        padded = F.pad(x.transpose(1, 2), (self.window, 0))
        win = padded.unfold(2, self.window, 1)[:, :, :t, :]
        win = win.permute(0, 2, 3, 1).contiguous()
        ar = torch.arange(t, device=x.device).view(t, 1)
        kk = torch.arange(self.window, device=x.device).view(1, self.window)
        valid = (ar - self.window + kk) >= 0
        return win, valid.view(1, t, self.window, 1)

    def forward(self, x: torch.Tensor):
        p = self.position(x)
        o = F.normalize(self.orientation(x), dim=-1)
        tau = F.softplus(self.tension(x)) + 1e-3
        chi = torch.sigmoid(self.colour(x))
        heat = torch.sigmoid(self.heat(x))
        pw, valid = self._windows(p)
        ow, _ = self._windows(o)
        tw, _ = self._windows(tau)
        cw, _ = self._windows(chi)
        hw, _ = self._windows(heat)
        xw, _ = self._windows(x)

        pd = torch.linalg.vector_norm(p.unsqueeze(2) - pw, dim=-1, keepdim=True)
        od = 1.0 - (o.unsqueeze(2) * ow).sum(dim=-1, keepdim=True).clamp(-1, 1)
        td = (tau.unsqueeze(2) - tw).abs()
        cd = (chi.unsqueeze(2) - cw).abs().mean(dim=-1, keepdim=True)
        hd = (heat.unsqueeze(2) - hw).abs()
        dist = (self.alpha.abs() * pd + self.beta.abs() * td +
                self.delta.abs() * cd + self.lam.abs() * hd + 0.1 * od)
        colour_sim = torch.exp(-cd)
        force = (tw + 1e-3) * colour_sim / (dist.square() + 1e-2)
        force = force * valid.to(force.dtype)
        weights = force / force.sum(dim=2, keepdim=True).clamp_min(1e-8)
        context = (weights * xw).sum(dim=2)
        # At the first position there is no previous cord: use the local state.
        has_context = valid.any(dim=2).view(1, -1, 1)
        context = torch.where(has_context, context, x)
        return self.norm(context), weights, {
            "position": p, "orientation": o, "tension": tau,
            "colour": chi, "heat": heat
        }


class ContextualCordes(nn.Module):
    """CCM: attraction, tension, resonance, local competition and CRC."""
    def __init__(self, d_model: int, n_cords: int = 5):
        super().__init__()
        self.attract = nn.Linear(d_model, d_model)
        self.react = nn.Linear(d_model, d_model)
        self.tension = nn.Linear(d_model, 1)
        self.n_cords = n_cords
        self.gamma_param = nn.Parameter(torch.tensor(0.5))
        self.rho_a = nn.Parameter(torch.tensor(0.15))
        self.rho_r = nn.Parameter(torch.tensor(0.20))
        self.lambda_r = nn.Parameter(torch.tensor(0.08))
        self.lambda_e = nn.Parameter(torch.tensor(0.005))
        self.tau0 = nn.Parameter(torch.tensor(0.75))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, levels: torch.Tensor, signal: torch.Tensor):
        # levels [B,T,L,D], signal [B,T,D]
        a = torch.tanh(self.attract(levels))
        phi = torch.tanh(self.react(signal).unsqueeze(2) + 0.5 * levels)
        gamma = 0.95 + 0.049 * torch.sigmoid(self.gamma_param)
        t = torch.arange(levels.shape[1], device=levels.device, dtype=levels.dtype)
        powers = torch.pow(gamma, t).view(1, -1, 1, 1).clamp_min(1e-6)
        # Exact closed-form solution of r_t = gamma*r_(t-1) + phi_t, r_-1=0.
        r = torch.cumsum(phi / powers, dim=1) * powers
        tau = F.softplus(self.tension(levels)) + 1e-4

        s = signal.unsqueeze(2)
        dist = (a - s).square().mean(dim=-1, keepdim=True)
        inner = (r * s).sum(dim=-1, keepdim=True) / math.sqrt(levels.shape[-1])
        energy = (a.square().mean(dim=-1, keepdim=True) +
                  r.square().mean(dim=-1, keepdim=True) + tau)
        coherence = -dist + self.lambda_r * inner - self.lambda_e * energy
        weights = F.softmax(coherence, dim=2)
        gamma_local = self.rho_a * a + self.rho_r * r
        prealigned = (weights * (levels + gamma_local)).sum(dim=2)
        crc = (weights * r).sum(dim=2)
        entropy = -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log()).sum(dim=2)
        confidence = 1.0 - entropy / math.log(self.n_cords)
        stability = (tau - self.tau0).square().mean()
        if levels.shape[1] > 1:
            recurrence_residual = (
                r[:, 1:] - gamma * r[:, :-1] - phi[:, 1:]
            ).square().mean()
        else:
            recurrence_residual = torch.zeros((), device=levels.device)
        return self.norm(prealigned + 0.15 * crc), crc, confidence, {
            "stability": stability,
            "resonance": recurrence_residual,
            "energy": energy.mean(),
            "cord_weights": weights,
            "tension": tau,
            "attraction": a,
            "resonance_state": r,
        }


class MPS_ADN(nn.Module):
    """Compact multi-projection semantic codes and hot reconstruction."""
    def __init__(self, d_model: int, n_views: int = 4, code_dim: int = 8,
                 codebook_size: int = 32):
        super().__init__()
        self.n_views, self.code_dim = n_views, code_dim
        self.project = nn.Linear(d_model, n_views * code_dim)
        self.codebook = nn.Parameter(torch.randn(n_views, codebook_size, code_dim) * 0.03)
        self.decode = nn.Sequential(nn.Linear(n_views * code_dim, d_model),
                                    nn.Tanh(), nn.Linear(d_model, d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor):
        z = self.project(x).view(*x.shape[:2], self.n_views, self.code_dim)
        bank = F.normalize(self.codebook, dim=-1)
        q = F.normalize(z, dim=-1)
        scores = torch.einsum("btvd,vkd->btvk", q, bank)
        idx = scores.argmax(dim=-1)
        quant = bank.unsqueeze(0).unsqueeze(0).expand(
            x.shape[0], x.shape[1], -1, -1, -1
        ).gather(3, idx.unsqueeze(-1).unsqueeze(-1).expand(-1,-1,-1,1,self.code_dim)).squeeze(3)
        loss = F.mse_loss(z, quant.detach()) + 0.25 * F.mse_loss(z.detach(), quant)
        reconstructed = self.decode(quant.flatten(-2))
        return self.norm(x + 0.10 * reconstructed), loss


class SuperAttention(nn.Module):
    """Arch 1.0 hierarchical multi-level causal Q/K/V attention.

    Each representation level (char, st, emb, HME) has independent Q/K/V
    projections. A causal mask prevents access to future positions. HLCTC
    supplied level weights combine the four attended streams.
    """
    def __init__(self, d_model: int, n_levels: int = 4, n_heads: int = 4,
                 max_context: int = 128):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.max_context = max_context
        self.q_proj = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_levels)])
        self.k_proj = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_levels)])
        self.v_proj = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_levels)])
        self.out_proj = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_levels)])
        self.norm = nn.LayerNorm(d_model)

    def forward_with_level_outputs(self, levels: torch.Tensor, level_weights: torch.Tensor):
        """Return normalized mixture, per-level raw projected outputs, and pre-norm mixture.

        The raw per-level outputs are exposed for ACCE teacher-residual distillation.
        This method preserves the original SuperAttention arithmetic exactly.
        """
        b, t, _, d = levels.shape
        t0 = min(t, self.max_context)
        x = levels[:, -t0:, :self.n_levels]
        w = level_weights[:, -t0:, :self.n_levels]
        raw_outputs = []
        mask = torch.triu(torch.ones(t0, t0, device=x.device, dtype=torch.bool), diagonal=1)
        for level in range(self.n_levels):
            h = x[:, :, level]
            q = self.q_proj[level](h).view(b, t0, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj[level](h).view(b, t0, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj[level](h).view(b, t0, self.n_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(mask.view(1, 1, t0, t0), torch.finfo(scores.dtype).min)
            attn = F.softmax(scores, dim=-1)
            y = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t0, d)
            raw_outputs.append(self.out_proj[level](y))
        raw_stack = torch.stack(raw_outputs, dim=2)
        out = (raw_stack * w.unsqueeze(-1)).sum(dim=2)
        if t > t0:
            prefix = levels[:, :t-t0, :self.n_levels].mean(dim=2)
            out = torch.cat([prefix, out], dim=1)
            # Per-level residual distillation is used at T <= max_context. For larger
            # calls, preserve shape by padding raw level outputs with the causal prefix.
            prefix_levels = levels[:, :t-t0, :self.n_levels]
            raw_outputs = [torch.cat([prefix_levels[:, :, i], raw_outputs[i]], dim=1) for i in range(self.n_levels)]
        return self.norm(out), raw_outputs, out

    def forward(self, levels: torch.Tensor, level_weights: torch.Tensor):
        return self.forward_with_level_outputs(levels, level_weights)[0]
