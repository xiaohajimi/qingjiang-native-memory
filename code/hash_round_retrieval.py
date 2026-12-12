# -*- coding: utf-8 -*-
"""1GB 轮次检索（哈希向量版）：内存固定，建索引分钟级

原理：
  每个 4096-token 块 → 字 2-gram → 特征哈希到 D=8192 维 → L2 归一化 → uint8 存储
  查询同样哈希 → 矩阵乘找 top 块 → 按轮聚合（最多 3 轮）→ 拼 ≤48KB

内存：122,000 块 × 8192 字节 ≈ 1.0 GB（uint8），可接受
为什么不用 BM25：5 亿字符的倒排表约 30 GB

用法：
  python hash_round_retrieval.py --tokens 50000000 --questions 6
  python hash_round_retrieval.py --tokens 500000000 --questions 6   # ≈1GB
"""
import argparse
import os
import random
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
from tokenizers import Tokenizer  # noqa: E402

CHUNK_TOK = 512
CHUNKS_PER_ROUND = 650
MAX_ROUNDS = 3
BUDGET_CHARS = 48 * 1024
D = 4096


def hash_embed(text):
    v = np.zeros(D, dtype=np.float32)
    s = re.sub(r"\s+", "", text)
    if len(s) < 2:
        return v
    arr = np.frombuffer(s.encode("utf-16-le"), dtype=np.uint16)
    g = arr[:-1].astype(np.uint64) * 1315423911 + arr[1:]
    idx = (g * 2654435761) % D
    np.add.at(v, idx.astype(np.int64), 1.0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=50000000)
    ap.add_argument("--questions", type=int, default=6)
    ap.add_argument("--topk", type=int, default=100)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tokenizer.json"))
    d = np.memmap(os.path.join(ROOT, "data", "packed_clean_1024.bin.wiki"),
                  dtype=np.uint16, mode="r")
    nb = len(d) // 1024
    random.seed(7)

    n_chunks = a.tokens // CHUNK_TOK
    n_rounds = max(1, n_chunks // CHUNKS_PER_ROUND)
    print("  【哈希轮次检索】%.0f 万 token ｜ 轮 %d ｜ 块 %d × %d token ｜ 维度 %d" %
          (a.tokens / 1e4, n_rounds, n_chunks, CHUNK_TOK, D), flush=True)

    t0 = time.time()
    texts = []
    max_start = max(1, nb - CHUNK_TOK // 1024)
    for i in range(n_chunks):
        start = random.randrange(0, max_start)
        ids = [int(x) for x in d[start * 1024:start * 1024 + CHUNK_TOK]]
        texts.append(tk.decode(ids, skip_special_tokens=True))
    print("  切片 %.0f 秒" % (time.time() - t0), flush=True)

    t0 = time.time()
    M = np.zeros((n_chunks, D), dtype=np.uint8)
    for i, t in enumerate(texts):
        v = hash_embed(t)
        M[i] = np.clip(v * 255, 0, 255).astype(np.uint8)
        if i and i % 20000 == 0:
            print("    向量化 %d/%d ｜ %.0f 秒" % (i, n_chunks, time.time() - t0), flush=True)
    print("  向量化 %.0f 秒 ｜ 内存 %.2f GB" % (time.time() - t0, M.nbytes / 1e9), flush=True)

    qs = []
    idxs = list(range(n_chunks))
    random.shuffle(idxs)
    for i in idxs:
        for line in re.split(r"(?<=[。！？])", texts[i]):
            nums = re.findall(r"\d+(?:\.\d+)?", line)
            if len(line) > 25 and nums:
                qs.append((line.replace(nums[0], "多少", 1).strip(), i, i // CHUNKS_PER_ROUND))
                break
        if len(qs) >= a.questions:
            break

    hit, lat, nrounds = 0, [], []
    for q, src_chunk, src_round in qs:
        t1 = time.time()
        qv = hash_embed(q).astype(np.float32)
        sims = M.astype(np.float32) @ qv
        top = np.argsort(-sims)[: a.topk]
        best = {}
        for ci in top:
            r = int(ci) // CHUNKS_PER_ROUND
            if r not in best:
                best[r] = float(sims[ci])
        top_rounds = sorted(best, key=lambda r: -best[r])[:MAX_ROUNDS]
        picked, used = [], 0
        for ci in top:
            if int(ci) // CHUNKS_PER_ROUND not in top_rounds:
                continue
            t = texts[int(ci)]
            if used + len(t) > BUDGET_CHARS:
                continue
            picked.append(int(ci))
            used += len(t)
            if used >= BUDGET_CHARS * 0.9:
                break
        dt = time.time() - t1
        lat.append(dt)
        nrounds.append(len(top_rounds))
        ok = (src_round in top_rounds) and (src_chunk in picked)
        hit += ok
        print("    源轮 %4d ｜ 命中轮 %s ｜ 块 %d ｜ %d 字 ｜ %s ｜ %.3f 秒" %
              (src_round, top_rounds, len(picked), used, "命中" if ok else "未命中", dt), flush=True)
    lat.sort()
    print("\n  命中 %d/%d ｜ 平均轮数 %.1f ｜ 延迟 中位 %.3f 秒 最大 %.3f 秒" %
          (hit, len(qs), sum(nrounds) / max(1, len(nrounds)), lat[len(lat) // 2], lat[-1]), flush=True)


if __name__ == "__main__":
    main()
