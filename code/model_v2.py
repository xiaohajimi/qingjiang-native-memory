# -*- coding: utf-8 -*-
"""青鳉 v2：带原生记忆槽的小模型（验证架构用）

相对 v1 的改动：
  ① 每层有 M 个记忆槽（可学习 K/V）
  ② 每 W 个 token，用池化的 K/V 经小 MLP + 门控更新一个槽
  ③ 注意力 = 局部窗口 + 全部槽
  ④ 训练时按 W 分块、截断 BPTT（显存可控）

用法（冒烟）：
  python model_v2.py                 # 构建 + 前向 + 打印参数量
  python model_v2.py --train 50      # 小规模训练 50 步
"""
import argparse
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope(x, pos, theta=10000.0):
    """x: [B,H,T,D]"""
    D = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, D, 2, device=x.device).float() / D))
    t = (torch.arange(x.shape[2], device=x.device) + pos).float()
    f = torch.outer(t, inv)
    cos, sin = f.cos()[None, None], f.sin()[None, None]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    return torch.stack((o1, o2), -1).flatten(-2)


class MemAttention(nn.Module):
    """局部注意力 + 记忆槽"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.h = cfg.n_heads
        self.kvh = cfg.n_kv_heads
        self.dh = cfg.d_model // cfg.n_heads
        self.wq = nn.Linear(cfg.d_model, self.h * self.dh, bias=False)
        self.wk = nn.Linear(cfg.d_model, self.kvh * self.dh, bias=False)
        self.wv = nn.Linear(cfg.d_model, self.kvh * self.dh, bias=False)
        self.wo = nn.Linear(self.h * self.dh, cfg.d_model, bias=False)
        self.qn = RMSNorm(self.dh)
        self.kn = RMSNorm(self.dh)
        # 记忆槽：M × kvh × dh
        self.mem_k = nn.Parameter(torch.randn(cfg.mem_slots, self.kvh, self.dh) * 0.02)
        self.mem_v = nn.Parameter(torch.randn(cfg.mem_slots, self.kvh, self.dh) * 0.02)
        self.mem_gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, pos=0):
        B, T, _ = x.shape
        q = self.qn(self.wq(x).view(B, T, self.h, self.dh)).transpose(1, 2)
        k = self.kn(self.wk(x).view(B, T, self.kvh, self.dh)).transpose(1, 2)
        v = self.wv(x).view(B, T, self.kvh, self.dh).transpose(1, 2)
        q, k = rope(q, pos), rope(k, pos)
        rep = self.h // self.kvh
        kk = k.repeat_interleave(rep, 1)
        vv = v.repeat_interleave(rep, 1)
        # 记忆槽拼在后面
        mk = self.mem_k.repeat_interleave(rep, 1).permute(1, 0, 2)     # [kvh*rep, M, dh]
        mv = self.mem_v.repeat_interleave(rep, 1).permute(1, 0, 2)
        mk = mk.unsqueeze(0).expand(B, -1, -1, -1)
        mv = mv.unsqueeze(0).expand(B, -1, -1, -1)
        scale = torch.sigmoid(self.mem_gate)
        k_all = torch.cat([mk, kk], dim=2)
        v_all = torch.cat([mv, vv], dim=2)
        M = mk.shape[2]
        # 因果掩码：局部部分因果，槽部分全可见
        mask = torch.ones(T, M + T, device=x.device, dtype=torch.bool)
        causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        mask[:, M:] = causal
        y = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)
        y = y.transpose(1, 2).reshape(B, T, self.h * self.dh)
        return self.wo(y)

    def compress(self, x):
        """把一段 x 池化成 1 个槽的更新量"""
        pool = x.mean(dim=1)                     # [B, d_model]
        return pool


class Block2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model)
        self.attn = MemAttention(cfg)
        self.n2 = RMSNorm(cfg.d_model)
        self.w1 = nn.Linear(cfg.d_model, cfg.ffn, bias=False)
        self.w3 = nn.Linear(cfg.d_model, cfg.ffn, bias=False)
        self.w2 = nn.Linear(cfg.ffn, cfg.d_model, bias=False)
        # 槽更新器：d_model → kvh*dh（生成新的 k,v 增量）
        self.upd = nn.Linear(cfg.d_model, 2 * cfg.n_kv_heads * (cfg.d_model // cfg.n_heads), bias=False)
        self.upd_gate = nn.Linear(cfg.d_model, 1, bias=False)

    def forward(self, x, pos=0):
        x = x + self.attn(self.n1(x), pos)
        h = self.n2(x)
        x = x + self.w2(F.silu(self.w1(h)) * self.w3(h))
        return x

    @torch.no_grad()
    def write_slot(self, x, slot_idx):
        """把当前块写入第 slot_idx 个槽（门控）"""
        upd = self.upd(self.n2(x).mean(dim=1))    # [B, 2*kvh*dh]
        g = torch.sigmoid(self.upd_gate(self.n2(x).mean(dim=1)))
        k_new, v_new = upd.chunk(2, dim=-1)
        kvh, dh = self.attn.kvh, self.attn.dh
        k_new = k_new.view(-1, kvh, dh).mean(0)
        v_new = v_new.view(-1, kvh, dh).mean(0)
        self.attn.mem_k.data[slot_idx] = (1 - g.mean()) * self.attn.mem_k.data[slot_idx] + g.mean() * k_new
        self.attn.mem_v.data[slot_idx] = (1 - g.mean()) * self.attn.mem_v.data[slot_idx] + g.mean() * v_new


class Cfg2:
    def __init__(self, **kw):
        self.vocab_size = 64000
        self.d_model = 1024
        self.n_layers = 12
        self.n_heads = 8
        self.n_kv_heads = 2
        self.ffn = 2048
        self.mem_slots = 64
        self.mem_window = 512
        for k, v in kw.items():
            setattr(self, k, v)


class MiniMoE2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block2(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, ids):
        B, T = ids.shape
        x = self.emb(ids)
        W = self.cfg.mem_window
        for i, blk in enumerate(self.blocks):
            # 分块前向，块间写槽（截断 BPTT：写槽用 no_grad）
            outs = []
            for s in range(0, T, W):
                seg = x[:, s:s + W]
                outs.append(blk(seg, pos=s))
                if s + W < T:
                    blk.write_slot(seg, slot_idx=(s // W) % self.cfg.mem_slots)
            x = torch.cat(outs, dim=1)
        x = self.norm_f(x)
        return self.head(x)


def count(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--train", type=int, default=0)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = Cfg2(d_model=128, n_layers=3, n_heads=4, n_kv_heads=1, ffn=256,
               vocab_size=3000, mem_slots=16, mem_window=64) if a.tiny else Cfg2()
    m = MiniMoE2(cfg)
    print("  v2 参数：%.3f B ｜ 槽 %d × 窗口 %d ｜ 有效上下文 ≈ %d" %
          (count(m) / 1e9, cfg.mem_slots, cfg.mem_window,
           cfg.mem_window + cfg.mem_slots * cfg.mem_window), flush=True)
    ids = torch.randint(0, cfg.vocab_size, (1, cfg.mem_window * 3))
    out = m(ids)
    print("  前向 OK ｜ logits %s" % (tuple(out.shape),), flush=True)
