# -*- coding: utf-8 -*-
"""原生记忆本模块（三层：L0 显存 / L1 内存 / L2 虚拟磁盘）

设计（按大肥鱼定义）：
  L0 显存：只放"当前上下文里的块"（KV 由推理引擎持有，本模块只记账）
  L1 内存：热块文本 + 索引向量的 LRU 缓存（预算可配，默认 128MB，上限 16GB）
  L2 虚拟磁盘：全量块文本 + 全量索引（mmap，按需读）

对外接口：
  book = MemBook("data/memory.qjmem", l1_budget_mb=128)
  hits = book.retrieve("问题", budget_kb=48, topk=8, max_rounds=3)
  book.stats()   # 命中/晋升/淘汰/L0 占用
"""
import io
import json
import os
import struct
import sys
import time
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAGIC = b"QJMEM1\x00\x00"


class MemBook:
    def __init__(self, path, l1_budget_mb=128, l0_budget_kb=48, verbose=False):
        self.path = path
        self.l1_budget = int(l1_budget_mb * 1024 * 1024)
        self.l0_budget = int(l0_budget_kb * 1024)
        self.verbose = verbose
        self.f = open(path, "rb")
        head = self.f.read(64)
        assert head[:8] == MAGIC, "不是 .mem 文件"
        ver, n, bs, dim, meta_len, total_text = struct.unpack("<IIIIIQ", head[8:36])
        self.n, self.block_size, self.dim = n, bs, dim
        self.meta = json.loads(self.f.read(meta_len).decode("utf-8"))
        self.offsets = np.frombuffer(self.f.read(8 * (n + 1)), dtype=np.int64)
        self.vindex = np.frombuffer(self.f.read(dim * n * 2), dtype=np.float16).reshape(n, dim)
        self.text_off = self.f.tell()
        # L1：LRU 缓存
        self.l1 = OrderedDict()          # id -> text
        self.l1_bytes = 0
        # L0：当前进上下文的块（记账）
        self.l0 = []                      # [(id, bytes)]
        self.l0_bytes = 0
        # 统计
        self.st = {"queries": 0, "l2_reads": 0, "l1_hits": 0, "l1_evict": 0,
                   "blocks_used": 0, "chars_used": 0}

    # ---------------- L2：磁盘
    def _l2_text(self, i):
        self.st["l2_reads"] += 1
        a, b = self.offsets[i], self.offsets[i + 1]
        self.f.seek(self.text_off + a)
        return self.f.read(b - a).decode("utf-8", "ignore")

    # ---------------- L1：内存热块
    def _l1_get(self, i):
        t = self.l1.get(i)
        if t is not None:
            self.l1.move_to_end(i)
            self.st["l1_hits"] += 1
        return t

    def _l1_put(self, i, t):
        if i in self.l1:
            return
        n = len(t.encode("utf-8"))
        while self.l1_bytes + n > self.l1_budget and self.l1:
            _, old = self.l1.popitem(last=False)
            self.l1_bytes -= len(old.encode("utf-8"))
            self.st["l1_evict"] += 1
        if n <= self.l1_budget:
            self.l1[i] = t
            self.l1_bytes += n

    # ---------------- 检索
    @staticmethod
    def _hash_vec(text, dim):
        v = np.zeros(dim, dtype=np.float32)
        s = "".join(text.split())
        if len(s) < 2:
            return v
        arr = np.frombuffer(s.encode("utf-16-le"), dtype=np.uint16)
        g = arr[:-1].astype(np.uint64) * 1315423911 + arr[1:]
        idx = (g * 2654435761) % dim
        np.add.at(v, idx.astype(np.int64), 1.0)
        nn = np.linalg.norm(v)
        return v / nn if nn > 0 else v

    def retrieve(self, query, budget_kb=None, topk=8, max_rounds=3):
        budget = int((budget_kb or self.l0_budget / 1024) * 1024)
        self.st["queries"] += 1
        qv = self._hash_vec(query, self.dim)
        sims = self.vindex.astype(np.float32) @ qv
        order = np.argsort(-sims)[:topk]
        # 按"轮"聚合：这里块=轮（block_size 512）
        rounds, out, used = 0, [], 0
        for i in order:
            if rounds >= max_rounds and budget - used < 2048:
                break
            t = self._l1_get(int(i))
            if t is None:
                t = self._l2_text(int(i))
                self._l1_put(int(i), t)
            nb = len(t.encode("utf-8"))
            if used + nb > budget:
                continue
            out.append((int(i), float(sims[i]), t))
            used += nb
            rounds += 1
            if used >= budget * 0.9:
                break
        # 记账 L0
        self.l0 = [(i, len(t.encode("utf-8"))) for i, s, t in out]
        self.l0_bytes = sum(b for _, b in self.l0)
        self.st["blocks_used"] += len(out)
        self.st["chars_used"] += sum(len(t) for _, _, t in out)
        return out

    def stats(self):
        return {
            "L2_总块数": self.n,
            "L2_索引_KB": round(self.vindex.nbytes / 1024, 1),
            "L1_预算_MB": round(self.l1_budget / 1e6, 1),
            "L1_已用_MB": round(self.l1_bytes / 1e6, 2),
            "L1_块数": len(self.l1),
            "L1_命中": self.st["l1_hits"],
            "L1_淘汰": self.st["l1_evict"],
            "L2_读取": self.st["l2_reads"],
            "L0_本轮块数": len(self.l0),
            "L0_本轮_KB": round(self.l0_bytes / 1024, 1),
            "查询次数": self.st["queries"],
        }


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "memory.qjmem")
    book = MemBook(path, l1_budget_mb=128)
    print("  加载 %s ｜ %d 块 × %d token" % (path, book.n, book.block_size), flush=True)
    # 造 3 次查询：重复查询应命中 L1
    qs = ["台湾最高的建筑", "台湾最高的建筑", "法国大革命"]
    for q in qs:
        t0 = time.time()
        hits = book.retrieve(q, budget_kb=12, topk=3, max_rounds=3)
        print("  Q: %-12s → %d 块 ｜ %.2f 秒" % (q, len(hits), time.time() - t0), flush=True)
    for k, v in book.stats().items():
        print("    %-14s %s" % (k, v), flush=True)
