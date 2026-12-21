from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

class DynamicTokenBuilder(nn.Module):
    """Builds the five-level DToken tuple from raw Unicode character IDs.

    Levels: char, st (causal 3-char micro-segment), emb (causal current-word
    prefix), hme (causal local context), meta (orthographic/meta features).
    All aggregation is causal: no future character enters an earlier state.
    """
    def __init__(self, vocab_size: int, d_model: int, pad_id: int, space_id: int,
                 meta_table: torch.Tensor, context_window: int):
        super().__init__()
        self.char = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.st_conv = nn.Conv1d(d_model, d_model, kernel_size=3)
        self.emb_proj = nn.Linear(d_model, d_model)
        self.hme_proj = nn.Linear(d_model, d_model)
        self.meta_proj = nn.Sequential(nn.Linear(meta_table.shape[-1], d_model), nn.Tanh())
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(5)])
        self.pad_id, self.space_id = pad_id, space_id
        self.context_window = int(context_window)
        self.register_buffer("meta_table", meta_table.float(), persistent=True)

    def _word_prefix_mean(self, ids: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        b, t, d = emb.shape
        cs = emb.cumsum(dim=1)
        pos = torch.arange(t, device=ids.device).view(1, t).expand(b, -1)
        is_space = ids.eq(self.space_id)
        last_space = torch.where(is_space, pos, torch.full_like(pos, -1)).cummax(dim=1).values
        gather_idx = last_space.clamp(min=0)
        before = cs.gather(1, gather_idx.unsqueeze(-1).expand(-1, -1, d))
        before = torch.where(last_space.unsqueeze(-1) >= 0, before, torch.zeros_like(before))
        current = cs - before
        count = pos - last_space
        count = count.clamp(min=1).unsqueeze(-1).to(emb.dtype)
        mean = current / count
        mean = torch.where(is_space.unsqueeze(-1), torch.zeros_like(mean), mean)
        return mean

    def _causal_context_mean(self, emb: torch.Tensor) -> torch.Tensor:
        b, t, d = emb.shape
        cs = emb.cumsum(dim=1)
        idx = torch.arange(t, device=emb.device)
        start = (idx - self.context_window).clamp(min=0)
        prev = torch.zeros_like(cs)
        has_prev = idx >= self.context_window
        if has_prev.any():
            prev[:, has_prev] = cs[:, start[has_prev]]
        count = torch.clamp(idx + 1, max=self.context_window).view(1, t, 1).to(emb.dtype)
        return (cs - prev) / count

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # ids [B,T] -> [B,T,5,D]
        e = self.char(ids)
        st = self.st_conv(F.pad(e.transpose(1, 2), (2, 0))).transpose(1, 2)
        word = self.emb_proj(self._word_prefix_mean(ids, e))
        hme = self.hme_proj(self._causal_context_mean(e))
        meta = self.meta_proj(self.meta_table[ids])
        levels = [e, st, word, hme, meta]
        return torch.stack([n(v) for n, v in zip(self.norms, levels)], dim=2)


class DynamicTokenSpace(nn.Module):
    """Static TokSpace codebooks plus context-selected sparse dynamic dTokSpace."""
    def __init__(self, n_levels: int, d_model: int, slots: int = 32, top_k: int = 3):
        super().__init__()
        self.n_levels, self.slots, self.top_k = n_levels, slots, top_k
        self.codebook = nn.Parameter(torch.randn(n_levels, slots, d_model) * 0.02)
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.mix = nn.Parameter(torch.full((n_levels,), -2.0))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, levels: torch.Tensor, phase: int = 2):
        # levels [B,T,L,D]
        q = F.normalize(self.query(levels), dim=-1)
        bank = F.normalize(self.codebook, dim=-1)
        scores = torch.einsum("btld,lkd->btlk", q, bank)
        values, indices = scores.topk(self.top_k, dim=-1)
        weights = F.softmax(values * 8.0, dim=-1)
        selected = bank.unsqueeze(0).unsqueeze(0).expand(
            levels.shape[0], levels.shape[1], -1, -1, -1
        ).gather(3, indices.unsqueeze(-1).expand(-1, -1, -1, -1, levels.shape[-1]))
        proto = (selected * weights.unsqueeze(-1)).sum(dim=3)
        gate = torch.sigmoid(self.mix).view(1, 1, -1, 1)
        aligned = self.norm(levels + gate * proto)
        commitment = (proto - q.detach()).square().mean(dim=-1)
        codebook_loss = (q - proto.detach()).square().mean(dim=-1)
        level_loss = commitment + 0.25 * codebook_loss
        if phase == 1:
            active = torch.tensor([1, 1, 0, 0, 0], device=levels.device,
                                  dtype=level_loss.dtype).view(1, 1, -1)
            loss = (level_loss * active).sum() / active.sum().clamp_min(1.0) / levels.shape[0] / levels.shape[1]
        else:
            loss = level_loss.mean()
        return aligned, loss, indices
