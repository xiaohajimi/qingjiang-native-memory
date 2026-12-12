# -*- coding: utf-8 -*-
"""原生记忆本：独立 KV 池 + 热加载配置（不占主上下文）

与"外挂检索"的区别：
  · 记忆是模型每一层额外的一批 K/V（mem_k / mem_v，可学习）
  · 它们不占主上下文的 token 预算，独立核算（L0 显存 / L1 内存 / L2 磁盘）
  · 训练时用 sim 配置（小）；推理时用 L0 配置（大），改 JSON 即热生效

用法：
  from mem_native import MemConfig, NativeMemory
  mc = MemConfig.load()            # 读 config/memory_cfg.json
  mem = NativeMemory(mc, n_layers=12, kv_heads=4, head_dim=24)
  k, v = mem.slots()               # 每层的记忆槽（参与注意力）
  mem.write(layer, pooled_kv)      # 写槽（训练时按 mem_write_every 触发）
"""
import io
import json
import os
import time

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CFG_PATH = os.path.join(ROOT, "config", "memory_cfg.json")


class MemConfig:
    def __init__(self, d):
        self.raw = d
        self.mtime = 0

    @classmethod
    def load(cls, path=CFG_PATH):
        d = json.loads(io.open(path, encoding="utf-8").read())
        c = cls(d)
        c.mtime = os.path.getmtime(path)
        c.path = path
        return c

    # 训练用（小配置）
    @property
    def sim(self):
        return self.raw.get("training_sim", {})

    # 推理用
    @property
    def l0(self):
        return self.raw.get("L0_vram", {})

    @property
    def l1(self):
        return self.raw.get("L1_ram", {})

    @property
    def l2(self):
        return self.raw.get("L2_disk", {})

    @property
    def ret(self):
        return self.raw.get("retrieval", {})

    def maybe_reload(self):
        """热加载：文件变了就重读"""
        try:
            m = os.path.getmtime(self.path)
            if m != self.mtime:
                self.raw = json.loads(io.open(self.path, encoding="utf-8").read())
                self.mtime = m
                return True
        except Exception:
            pass
        return False


class NativeMemory(nn.Module):
    """每层一批记忆槽（K/V 参数），独立于主上下文"""

    def __init__(self, cfg: MemConfig, n_layers, kv_heads, head_dim, slots=None):
        super().__init__()
        self.cfg = cfg
        n = slots or int(cfg.sim.get("mem_slots", 32))
        self.n_layers = n_layers
        self.slots_n = n
        # 可学习：每层 n 个槽
        self.mem_k = nn.Parameter(torch.randn(n_layers, n, kv_heads, head_dim) * 0.02)
        self.mem_v = nn.Parameter(torch.randn(n_layers, n, kv_heads, head_dim) * 0.02)
        # 写入门控：池化向量 → 槽位置权重
        self.write_gate = nn.Linear(kv_heads * head_dim, n, bias=False)
        self.usage = torch.zeros(n)          # 槽使用热度（只做统计，不参与梯度）

    def slots(self, layer):
        return self.mem_k[layer], self.mem_v[layer]

    @torch.no_grad()
    def write(self, layer, pooled_kv):
        """pooled_kv: [kv_heads*head_dim] 一段的池化 K/V → 写进最相关的槽"""
        g = torch.softmax(self.write_gate(pooled_kv), dim=-1)
        idx = int(torch.argmax(g))
        self.mem_k[layer, idx].mul_(0.9).add_(0.1 * pooled_kv.view_as(self.mem_k[layer, idx]))
        self.mem_v[layer, idx].mul_(0.9).add_(0.1 * pooled_kv.view_as(self.mem_v[layer, idx]))
        self.usage[idx] += 1
        return idx

    def stats(self):
        return {"槽数": self.slots_n, "已写": int((self.usage > 0).sum()),
                "总写入": int(self.usage.sum())}


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    mc = MemConfig.load()
    print("  配置版本", mc.raw.get("version"), "｜训练模拟：", mc.sim, flush=True)
    print("  L0：", mc.l0, flush=True)
    mem = NativeMemory(mc, 12, 4, 24)
    print("  记忆槽参数：%.2f M（%.2f MB）" %
          (sum(p.numel() for p in mem.parameters()) / 1e6,
           sum(p.numel() for p in mem.parameters()) * 2 / 1e6), flush=True)
    x = torch.randn(4 * 24)
    print("  写入测试 layer0 →", mem.write(0, x), mem.stats(), flush=True)
