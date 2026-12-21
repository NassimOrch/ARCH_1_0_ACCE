"""ACCE attention variants for ARCH-1.0: ACCE-C and ACCE-D.

All operations are causal. ACCE-C uses one dense MHA on a selected base view
and low-rank causal correction fields for every auxiliary DToken view.
ACCE-D distributes a fixed global head *and channel* budget across views.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence, List
import torch
from torch import nn, Tensor
import torch.nn.functional as F


def _causal_mask(t: int, device: torch.device) -> Tensor:
    return torch.triu(torch.ones(t, t, dtype=torch.bool, device=device), diagonal=1)


@dataclass
class ACCEOutput:
    output: Tensor
    base_attention: Tensor
    corrections: Tensor
    gates: Tensor
    level_corrections: Tensor
    uncertainties: Tensor


class _CausalLinearCorrection(nn.Module):
    def __init__(self, d_model: int, rank: int = 8, value_rank: Optional[int] = None,
                 max_relative_norm: float = 0.25, decay: float = 1.0, eps: float = 1e-6):
        super().__init__()
        value_rank = value_rank or rank
        if rank < 1 or value_rank < 1:
            raise ValueError("rank and value_rank must be positive")
        if not 0 < decay <= 1:
            raise ValueError("decay must be in (0,1]")
        self.rank, self.value_rank = rank, value_rank
        self.max_relative_norm, self.decay, self.eps = max_relative_norm, decay, eps
        self.base_align = nn.Linear(d_model, d_model, bias=False)
        self.innovation_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, rank, bias=False)
        self.k_proj = nn.Linear(d_model, rank, bias=False)
        self.v_proj = nn.Linear(d_model, value_rank, bias=False)
        self.to_hidden = nn.Linear(value_rank, d_model, bias=False)
        h = max(8, d_model // 4)
        self.uncertainty = nn.Sequential(nn.Linear(2*d_model+value_rank, h), nn.GELU(), nn.Linear(h,1), nn.Softplus())
        self.gate = nn.Sequential(nn.Linear(2*d_model+value_rank+1, h), nn.GELU(), nn.Linear(h,1))
        # Small initial residual: preserve the transferred base model at step zero.
        nn.init.normal_(self.to_hidden.weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.gate[-1].bias, -2.0)

    @staticmethod
    def phi(x: Tensor) -> Tensor:
        return F.elu(x) + 1.0

    def forward(self, base: Tensor, aux: Tensor):
        innovation = self.innovation_norm(aux - self.base_align(base))
        q = self.phi(self.q_proj(base))
        k = self.phi(self.k_proj(innovation))
        v = self.v_proj(innovation)
        kv = torch.einsum("btr,btv->btrv", k, v)
        if self.decay == 1.0:
            S, z = kv.cumsum(dim=1), k.cumsum(dim=1)
        else:
            ss, zz = [], []
            s = kv.new_zeros(kv.shape[0], self.rank, self.value_rank)
            zs = k.new_zeros(k.shape[0], self.rank)
            for i in range(k.shape[1]):
                s = self.decay*s + kv[:, i]
                zs = self.decay*zs + k[:, i]
                ss.append(s); zz.append(zs)
            S, z = torch.stack(ss,1), torch.stack(zz,1)
        numerator = torch.einsum("btr,btrv->btv", q, S)
        denominator = torch.einsum("btr,btr->bt", q, z).unsqueeze(-1).clamp_min(self.eps)
        context = numerator / denominator
        uncertainty = self.uncertainty(torch.cat([base, innovation, context], -1))
        gate = torch.sigmoid(self.gate(torch.cat([base, innovation, context, uncertainty], -1)))
        delta = gate * self.to_hidden(context)
        base_norm = base.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        delta_norm = delta.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        delta = delta * torch.clamp(self.max_relative_norm*base_norm/delta_norm, max=1.0)
        return delta, gate, uncertainty, innovation


class ACCECorrectionAttention(nn.Module):
    """ACCE-C: one dense causal attention on base_index, linear corrections elsewhere."""
    def __init__(self, d_model: int, n_heads: int, n_levels: int = 5, rank: int = 8,
                 value_rank: Optional[int] = None, base_index: int = 2,
                 dropout: float = 0.0, max_relative_norm: float = 0.25,
                 aggregate_relative_norm: float = 0.5, decay: float = 1.0):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if n_levels < 2 or not 0 <= base_index < n_levels:
            raise ValueError("Invalid n_levels/base_index")
        self.d_model, self.n_heads, self.n_levels = d_model, n_heads, n_levels
        self.base_index = base_index
        self.aggregate_relative_norm = aggregate_relative_norm
        self.base_attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.correctors = nn.ModuleList([
            _CausalLinearCorrection(d_model, rank, value_rank, max_relative_norm, decay)
            for _ in range(n_levels-1)
        ])
        self.output_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, levels: Tensor, level_weights: Optional[Tensor] = None,
                active_levels: Optional[Tensor] = None, base_index: Optional[int] = None) -> ACCEOutput:
        if levels.ndim != 4:
            raise ValueError("levels must be [B,T,L,D]")
        b,t,l,d = levels.shape
        if (l,d)!=(self.n_levels,self.d_model):
            raise ValueError(f"expected [B,T,{self.n_levels},{self.d_model}], got {tuple(levels.shape)}")
        base_index = self.base_index if base_index is None else base_index
        if not 0 <= base_index < l:
            raise ValueError("base_index out of range")
        if level_weights is None:
            weights = levels.new_full((b,t,l), 1.0/l)
        else:
            if level_weights.shape != (b,t,l):
                raise ValueError("level_weights must be [B,T,L]")
            weights = level_weights.to(dtype=levels.dtype).clamp_min(0)
        if active_levels is None:
            active = torch.ones((b,t,l),dtype=torch.bool,device=levels.device)
        else:
            if active_levels.shape != (b,t,l):
                raise ValueError("active_levels must be [B,T,L]")
            active = active_levels.bool()
        # The selected base is mandatory; normalize the HLCTC weights over active views.
        active = active.clone(); active[:,:,base_index] = True
        weights = weights * active.to(weights.dtype)
        weights = weights / weights.sum(dim=-1,keepdim=True).clamp_min(1e-8)
        base = levels[:,:,base_index,:]
        mask = _causal_mask(t,levels.device)
        base_attn,_ = self.base_attention(base,base,base,attn_mask=mask,need_weights=False)
        aux_indices = [i for i in range(l) if i != base_index]
        deltas=[]; gates=[]; uncertainties=[]
        total = torch.zeros_like(base_attn)
        for j,idx in enumerate(aux_indices):
            delta,gate,uncert,_ = self.correctors[j](base,levels[:,:,idx,:])
            w = weights[:,:,idx:idx+1] * active[:,:,idx:idx+1].to(weights.dtype)
            delta = delta * w
            total = total + delta
            deltas.append(delta); gates.append(gate*w); uncertainties.append(uncert)
        base_norm=base_attn.norm(dim=-1,keepdim=True).clamp_min(1e-6)
        total_norm=total.norm(dim=-1,keepdim=True).clamp_min(1e-6)
        total=total*torch.clamp(self.aggregate_relative_norm*base_norm/total_norm,max=1.0)
        output=self.output_norm(base_attn+self.dropout(total))
        return ACCEOutput(output,base_attn,total,torch.stack(gates,2),torch.stack(deltas,2),torch.stack(uncertainties,2))


class _DistributedBranch(nn.Module):
    def __init__(self,d_model:int,n_heads:int,head_dim:int):
        super().__init__(); width=n_heads*head_dim
        self.n_heads=n_heads;self.head_dim=head_dim
        self.q=nn.Linear(d_model,width,bias=False);self.k=nn.Linear(d_model,width,bias=False);self.v=nn.Linear(d_model,width,bias=False)

    def forward(self,x:Tensor):
        b,t,_=x.shape
        q=self.q(x).view(b,t,self.n_heads,self.head_dim).transpose(1,2)
        k=self.k(x).view(b,t,self.n_heads,self.head_dim).transpose(1,2)
        v=self.v(x).view(b,t,self.n_heads,self.head_dim).transpose(1,2)
        scores=torch.matmul(q,k.transpose(-2,-1))/(self.head_dim**0.5)
        scores=scores.masked_fill(_causal_mask(t,x.device).view(1,1,t,t),torch.finfo(scores.dtype).min)
        return torch.matmul(torch.softmax(scores,dim=-1),v).transpose(1,2).contiguous().view(b,t,-1)


class ACCEDistributedHeads(nn.Module):
    """ACCE-D: split the total heads AND total Q/K/V width over DToken levels."""
    def __init__(self,d_model:int,head_allocation:Sequence[int],dropout:float=0.0):
        super().__init__()
        if not head_allocation or any(int(x)<0 for x in head_allocation) or sum(head_allocation)<1:
            raise ValueError("head_allocation must contain non-negative counts with positive sum")
        h=sum(head_allocation)
        if d_model%h: raise ValueError("d_model must be divisible by total heads")
        self.d_model=d_model;self.head_allocation=tuple(int(x) for x in head_allocation);self.total_heads=h;self.head_dim=d_model//h
        self.branches=nn.ModuleList([_DistributedBranch(d_model,n,self.head_dim) if n else nn.Identity() for n in self.head_allocation])
        self.out=nn.Linear(d_model,d_model,bias=False);self.norm=nn.LayerNorm(d_model)

    def forward(self,levels:Tensor,level_weights:Optional[Tensor]=None,active_levels:Optional[Tensor]=None):
        if levels.ndim!=4 or levels.shape[2]!=len(self.head_allocation) or levels.shape[3]!=self.d_model:
            raise ValueError("levels must be [B,T,L,D] matching allocation")
        b,t,l,d=levels.shape
        if level_weights is None: w=levels.new_ones((b,t,l))
        else:
            if level_weights.shape!=(b,t,l): raise ValueError("level_weights must be [B,T,L]")
            w=level_weights.to(levels.dtype).clamp_min(0)
        if active_levels is not None:
            if active_levels.shape!=(b,t,l): raise ValueError("active_levels must be [B,T,L]")
            w=w*active_levels.to(w.dtype)
        w=w/w.sum(-1,keepdim=True).clamp_min(1e-8)
        outputs=[]
        for i,(branch,n) in enumerate(zip(self.branches,self.head_allocation)):
            if n:
                outputs.append(branch(levels[:,:,i,:])*w[:,:,i:i+1])
        merged=torch.cat(outputs,dim=-1)
        return self.norm(self.out(merged))


def teacher_residual_targets(level_outputs: Sequence[Tensor], level_weights: Tensor,
                             base_index: int, total_levels: Optional[int] = None):
    """Build per-auxiliary residual targets whose sum equals teacher_mix - base.

    `level_outputs` contains the legacy SuperAttention raw branch outputs for
    its first N dense-attention levels (ARCH-1.0: N=4). `level_weights` may
    contain additional DToken weights (ARCH-1.0: META is a fifth view without
    a legacy SuperAttention branch). The residual mass caused by omitted
    higher-level weights is distributed across teacher-backed auxiliary views.
    Auxiliary views without a teacher branch receive a zero direct target.

    Returns `(targets, aggregate_target, auxiliary_indices)`.
    """
    n_teacher=len(level_outputs)
    if n_teacher<2 or not 0<=base_index<n_teacher:
        raise ValueError("invalid teacher levels/base index")
    if level_weights.ndim!=3:
        raise ValueError("level_weights must have shape [B,T,L]")
    total_levels=level_weights.shape[-1] if total_levels is None else total_levels
    if level_weights.shape[-1]!=total_levels or total_levels<n_teacher:
        raise ValueError("level_weights level dimension mismatch")
    base=level_outputs[base_index]
    if any(x.shape!=base.shape for x in level_outputs):
        raise ValueError("all teacher level outputs must have matching shapes")
    w=level_weights[:,:,:n_teacher]
    teacher_mix=(torch.stack(level_outputs,dim=2)*w.unsqueeze(-1)).sum(dim=2)
    extra=(w.sum(dim=-1,keepdim=True)-1.0)*base
    aux_indices=[i for i in range(total_levels) if i!=base_index]
    raw=[]
    for idx in aux_indices:
        raw.append(level_weights[:,:,idx] if idx<n_teacher else torch.zeros_like(level_weights[:,:,0]))
    raw=torch.stack(raw,dim=-1)
    teacher_mask=raw.new_tensor([1.0 if idx<n_teacher else 0.0 for idx in aux_indices]).view(1,1,-1)
    denom=raw.sum(dim=-1,keepdim=True)
    fallback=teacher_mask/teacher_mask.sum().clamp_min(1.0)
    shares=torch.where(denom>1e-8,raw/denom.clamp_min(1e-8),fallback)
    targets=[]
    for j,idx in enumerate(aux_indices):
        if idx<n_teacher:
            target=level_weights[:,:,idx:idx+1]*(level_outputs[idx]-base)+shares[:,:,j:j+1]*extra
        else:
            target=torch.zeros_like(base)
        targets.append(target.detach())
    aggregate=(teacher_mix-base).detach()
    return targets,aggregate,aux_indices


def acce_gate_calibration_loss(predicted_gates: Tensor, teacher_residuals: Sequence[Tensor],
                               teacher_base_attention: Tensor, eps: float = 1e-6) -> Tensor:
    """Calibrate effective HLCTC-weighted gates to teacher residual magnitude.

    predicted_gates: [B,T,L_aux,1], after HLCTC level weights/masks.
    teacher_residuals: one [B,T,D] target per auxiliary view.
    teacher_base_attention: [B,T,D] raw attention output of the teacher base view.

    The target is the clipped relative norm of each weighted teacher residual;
    it is a correction-strength target, not a probability of correctness.
    """
    if predicted_gates.ndim != 4 or predicted_gates.shape[-1] != 1:
        raise ValueError("predicted_gates must be [B,T,L_aux,1]")
    if predicted_gates.shape[2] != len(teacher_residuals) or not teacher_residuals:
        raise ValueError("gate and teacher residual counts must match and be non-empty")
    if teacher_base_attention.ndim != 3 or teacher_base_attention.shape != teacher_residuals[0].shape:
        raise ValueError("teacher_base_attention must match the residual [B,T,D] shape")
    base_norm = teacher_base_attention.detach().norm(dim=-1, keepdim=True).clamp_min(eps)
    targets=[]
    for residual in teacher_residuals:
        if residual.shape != teacher_base_attention.shape:
            raise ValueError("all teacher residuals must match teacher_base_attention")
        targets.append((residual.detach().norm(dim=-1, keepdim=True) / base_norm).clamp(0.0, 1.0))
    target = torch.stack(targets, dim=2)
    return F.smooth_l1_loss(predicted_gates, target)
