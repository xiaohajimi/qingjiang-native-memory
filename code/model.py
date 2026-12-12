# -*- coding: utf-8 -*-
"""1B MoE 验证工程 · 模型定义

设计取舍（见 ../计划书.md 附录）：
· 细粒度 MoE：N_EXPERTS 个路由专家 + 1 个共享专家，top-k 路由
· PLE：每层一张小嵌入表（只看 token id，无上下文），加到该层输入上
· GQA + QK-norm + RoPE
· logit softcap
· aux-loss-free 负载均衡：给每个专家一个 bias，按负载动 bias（不加辅助损失）

参数（d=1024, L=12, 专家10+1, ffn=2048, ple=128, V=32000）≈ 963M / 激活 310M
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 64000
    d_model: int = 1024
    n_layers: int = 12
    n_heads: int = 8
    n_kv_heads: int = 2
    n_experts: int = 8
    n_shared: int = 3
    top_k: int = 2
    ffn_hidden: int = 2048
    shared_ffn: int = 1024
    ple_dim: int = 64
    expert_ple_dim: int = 32
    max_seq: int = 1024
    rope_theta: float = 10000.0
    logit_softcap: float = 30.0
    bias_lr: float = 0.01          # aux-loss-free: bias 的更新步长
    bias_gamma: float = 1e-3


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope_cache(seq, head_dim, theta, device, dtype):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq, device=device).float()
    freqs = torch.outer(t, inv)
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def apply_rope(x, cos, sin):
    # x: [B, H, T, D]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    out = torch.stack((o1, o2), dim=-1)
    return out.flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.h, self.kvh = cfg.n_heads, cfg.n_kv_heads
        self.dh = cfg.d_model // cfg.n_heads
        self.wq = nn.Linear(cfg.d_model, self.h * self.dh, bias=False)
        self.wk = nn.Linear(cfg.d_model, self.kvh * self.dh, bias=False)
        self.wv = nn.Linear(cfg.d_model, self.kvh * self.dh, bias=False)
        self.wo = nn.Linear(self.h * self.dh, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.dh)
        self.k_norm = RMSNorm(self.dh)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.h, self.dh)
        k = self.wk(x).view(B, T, self.kvh, self.dh)
        v = self.wv(x).view(B, T, self.kvh, self.dh)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = q.transpose(1, 2)          # [B,H,T,D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        # 统一 dtype（RMSNorm 可能把 q/k 提升到 fp32）
        q = q.to(v.dtype)
        k = k.to(v.dtype)
        # GQA：KV 头复制到与 Q 头数一致
        rep = self.h // self.kvh
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, self.h * self.dh)
        return self.wo(y)


class Expert(nn.Module):
    """SwiGLU 专家"""

    def __init__(self, d, hidden):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoE(nn.Module):
    """细粒度 MoE：n_experts 路由 + 1 个共享专家；aux-loss-free 均衡（bias 偏置）"""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList([Expert(cfg.d_model, cfg.ffn_hidden) for _ in range(cfg.n_experts)])
        self.shared = nn.ModuleList([Expert(cfg.d_model, cfg.shared_ffn) for _ in range(cfg.n_shared)])
        # 每个共享专家一份自己的小记忆表（固定激活，长期积累）
        self.s_ple = nn.ModuleList([nn.Embedding(cfg.vocab_size, cfg.expert_ple_dim) for _ in range(cfg.n_shared)])
        self.s_proj = nn.ModuleList([nn.Linear(cfg.expert_ple_dim, cfg.d_model, bias=False) for _ in range(cfg.n_shared)])
        # 每专家一张小 PLE 表（跨层共享），查表不加 FLOPs
        self.e_ple = nn.ModuleList([nn.Embedding(cfg.vocab_size, cfg.expert_ple_dim) for _ in range(cfg.n_experts)])
        self.e_proj = nn.ModuleList([nn.Linear(cfg.expert_ple_dim, cfg.d_model, bias=False) for _ in range(cfg.n_experts)])
        # aux-loss-free：非参数 bias，按每步负载更新
        self.register_buffer("expert_bias", torch.zeros(cfg.n_experts))
        self.register_buffer("load_ema", torch.zeros(cfg.n_experts))

    def forward(self, x, ids=None, update_bias=False):
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        flat_ids = ids.reshape(-1) if ids is not None else None

        logits = self.router(flat)                        # [N, E]
        probs = F.softmax(logits, dim=-1)
        sel = logits + self.expert_bias
        topv, topi = sel.topk(self.cfg.top_k, dim=-1)     # [N, k]
        w = torch.gather(probs, 1, topi)
        w = w / (w.sum(-1, keepdim=True) + 1e-9)

        acc = torch.zeros_like(flat)
        for e in range(self.cfg.n_experts):
            mask = (topi == e)
            tok_idx, k_idx = mask.nonzero(as_tuple=True)
            if tok_idx.numel() == 0:
                continue
            inp = flat.index_select(0, tok_idx)
            if flat_ids is not None and self.cfg.expert_ple_dim > 0:
                inp = inp + self.e_proj[e](self.e_ple[e](flat_ids.index_select(0, tok_idx)))
            h = self.experts[e](inp)
            wgt = w.index_select(0, tok_idx).gather(1, k_idx.unsqueeze(1))
            acc = acc.index_add(0, tok_idx, h * wgt)

        for s in range(self.cfg.n_shared):
            sinp = flat
            if flat_ids is not None and self.cfg.expert_ple_dim > 0:
                sinp = sinp + self.s_proj[s](self.s_ple[s](flat_ids))
            acc = acc + self.shared[s](sinp)

        if self.training:
            with torch.no_grad():
                cnt = torch.zeros(self.cfg.n_experts, device=flat.device)
                cnt.index_add_(0, topi.reshape(-1), torch.ones_like(topi.reshape(-1), dtype=cnt.dtype))
                # 只记录负载，不改 bias（改 bias 必须放到 optimizer.step 之后，
                # 否则梯度检查点重算时路由会变，形状对不上）
                self.load_ema.mul_(0.99).add_(0.01 * (cnt / max(1, topi.numel())))
        return acc.view(B, T, D)

    @torch.no_grad()
    def step_bias(self):
        target = 1.0 / self.cfg.n_experts
        self.expert_bias.add_(self.cfg.bias_lr * (target - self.load_ema))
        self.expert_bias.clamp_(-0.5, 0.5)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.drop = torch.nn.Dropout(getattr(cfg, "dropout", 0.0))
        self.n2 = RMSNorm(cfg.d_model)
        self.moe = MoE(cfg)

    def forward(self, x, cos, sin, ids=None):
        x = x + self.drop(self.attn(self.n1(x), cos, sin))
        x = x + self.drop(self.moe(self.n2(x), ids))
        return x


class MiniMoE(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # PLE：每层一张 (vocab, ple_dim) 表，查出来投影到 d_model
        self.ple = nn.ModuleList([nn.Embedding(cfg.vocab_size, cfg.ple_dim) for _ in range(cfg.n_layers)])
        self.ple_proj = nn.ModuleList([nn.Linear(cfg.ple_dim, cfg.d_model, bias=False) for _ in range(cfg.n_layers)])
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.emb.weight          # 权重共享
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    @torch.no_grad()
    def step_bias(self):
        for blk in self.blocks:
            blk.moe.step_bias()

    def forward(self, ids, return_hidden=False):
        B, T = ids.shape
        cos, sin = rope_cache(T, self.cfg.d_model // self.cfg.n_heads, self.cfg.rope_theta,
                              ids.device, torch.float32)
        x = self.emb(ids)
        for i, blk in enumerate(self.blocks):
            if self.cfg.ple_dim > 0:
                x = x + self.ple_proj[i](self.ple[i](ids))   # PLE 只依赖 token id
            x = blk(x, cos, sin, ids)
        x = self.norm_f(x)
        if return_hidden:
            return x
        logits = self.head(x)
        if self.cfg.logit_softcap > 0:
            c = self.cfg.logit_softcap
            logits = c * torch.tanh(logits / c)
        return logits


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    return total
