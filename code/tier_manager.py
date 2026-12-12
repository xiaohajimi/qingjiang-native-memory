# -*- coding: utf-8 -*-
"""记忆本分层管理器（L0 显存 / L1 内存 / L2 磁盘）

硬规则（2026-12-12 大肥鱼定）：
  ① L0 显存只放两样：模型本体 + 邻近/相关上下文的 KV
     不放索引、不放原始文本、不放别的缓存
  ② L1 内存放热块（token id + 块索引），占用 ≤ 90%（留 10% 给系统）
  ③ L2 磁盘放全部块文本，mmap 读取
  ④ 淘汰：时间衰减 + LRU，先降 L1 → L2，再从 L0 撤 KV

关键数字（实测）：
  KV ≈ 12 KB/token（12 层 × 2 KV 头 × 128 维 × 2 字节 × k/v）
  80K 上下文 ≈ 960 MB
  块向量：1024 维 fp16 = 2 KB/子块（512 token）
  文本：2 字节/token
"""
import os
import shutil
import sys
import time

KV_BYTES_PER_TOKEN = 12 * 1024        # 实测
VEC_BYTES_PER_SUB = 2 * 1024          # fp16 1024 维
TEXT_BYTES_PER_TOKEN = 2              # uint16
BLOCK_TOKENS = 512


def gpu_info():
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return free, total
    except Exception:
        pass
    return None, None


def ram_info():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.available, vm.total
    except Exception:
        import ctypes

        class M(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = M()
        m.dwLength = ctypes.sizeof(M)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys, m.ullTotalPhys


class TierManager:
    """L0 显存 / L1 内存 / L2 磁盘 的额度与淘汰"""

    def __init__(self, weights_gb=2.3, ram_reserve_ratio=0.10, disk_dir=""):
        self.weights_gb = weights_gb
        self.ram_reserve = ram_reserve_ratio
        self.disk_dir = disk_dir
        self.l0_tokens = 0            # 当前 L0 里的 KV token 数
        self.l1 = []                  # 内存热块：[{block_id, tokens, ts_last}]
        self.stats = {}

    # ---------------- 额度
    def l0_capacity_tokens(self):
        """L0 只放 本体 + 上下文 KV，剩余都给 KV"""
        free, total = gpu_info()
        if total is None:
            return 0
        budget = free - int(self.weights_gb * 1e9) - 400 * 1024 * 1024   # 权重 + 400MB 运行余量
        return max(0, int(budget / KV_BYTES_PER_TOKEN))

    def l1_capacity_bytes(self):
        """内存最多用到 (1 - reserve)"""
        avail, total = ram_info()
        return int(total * (1 - self.ram_reserve)) - int(self.weights_gb * 1e9 / 2)

    def l1_capacity_blocks(self):
        per_block = BLOCK_TOKENS * TEXT_BYTES_PER_TOKEN + VEC_BYTES_PER_SUB
        return max(0, int(self.l1_capacity_bytes() / per_block))

    def l2_free_gb(self):
        if not self.disk_dir or not os.path.exists(self.disk_dir):
            return 0
        return shutil.disk_usage(self.disk_dir).free / 1e9

    # ---------------- L0
    def admit_context(self, tokens):
        """请求把 N 个 token 的上下文放进 L0；放不下返回实际能放的数量"""
        cap = self.l0_capacity_tokens()
        fit = min(tokens, max(0, cap - self.l0_tokens))
        self.l0_tokens += fit
        return fit

    def shrink_context(self, target_tokens):
        """把 L0 缩到目标大小（先撤最老的）"""
        if target_tokens >= self.l0_tokens:
            return 0
        drop = self.l0_tokens - target_tokens
        self.l0_tokens = target_tokens
        return drop

    # ---------------- L1
    def put_hot(self, block_id, tokens, ts=None):
        cap = self.l1_capacity_blocks()
        if len(self.l1) >= cap:
            self.evict_l1(1)
        self.l1.append({"block_id": block_id, "tokens": tokens,
                        "ts_last": ts or time.time()})

    def evict_l1(self, n=1):
        """淘汰最久未用的 n 块"""
        self.l1.sort(key=lambda b: b["ts_last"])
        dropped = self.l1[:n]
        self.l1 = self.l1[n:]
        return [b["block_id"] for b in dropped]

    def touch(self, block_id):
        for b in self.l1:
            if b["block_id"] == block_id:
                b["ts_last"] = time.time()
                return True
        return False

    # ---------------- 报告
    def plan(self):
        cap0 = self.l0_capacity_tokens()
        cap1 = self.l1_capacity_blocks()
        return {
            "L0_显存可容纳KV_token": cap0,
            "L0_显存KV_MB": round(cap0 * KV_BYTES_PER_TOKEN / 1e6, 1),
            "L1_内存可容纳块": cap1,
            "L1_内存占用上限_GB": round(self.l1_capacity_bytes() / 1e9, 2),
            "L2_磁盘剩余_GB": round(self.l2_free_gb(), 1),
            "内存预留比例": self.ram_reserve,
        }


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tm = TierManager(weights_gb=2.3, ram_reserve_ratio=0.10,
                     disk_dir=r"D:\大肥鱼专用\项目\小模型实验_1B\data")
    for k, v in tm.plan().items():
        print("  %-22s %s" % (k, v), flush=True)
    # 演示：80K 上下文
    fit = tm.admit_context(80 * 1024)
    print("  请求 80K 上下文 → 实际放入 %d token（%.0f MB）" %
          (fit, fit * KV_BYTES_PER_TOKEN / 1e6), flush=True)
