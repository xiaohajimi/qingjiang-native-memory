# -*- coding: utf-8 -*-
"""轮次检索：1GB 分 1024 轮，每轮 1MB 文本；检索命中最多 3 轮，拼装 ≤48KB

结构：
  1GB 文本 = 1024 轮 × 1MB（≈500K 字 ≈ 33 万 token/轮）
  每轮再分 4096 token 的块（≈81 块/轮），BM25 建在块上
检索：
  query → BM25 块打分 → 归到轮 → 取前 3 轮 → 在轮内按分数取块，直到 48KB 字符

用法：
  python round_retrieval.py --gb 1.0 --questions 6
"""
import argparse
import math
import os
import random
import re
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
from tokenizers import Tokenizer  # noqa: E402

CHUNK_TOK = 4096              # 块（检索单位）
CHUNKS_PER_ROUND = 81         # 每轮 ≈ 33 万 token ≈ 1MB 文本
MAX_ROUNDS = 3                # 最多 3 轮
BUDGET_CHARS = 48 * 1024      # 48KB 字符预算


def grams(s, n=2):
    s = re.sub(r"\s+", "", s)
    return [s[i:i + n] for i in range(len(s) - n + 1)]


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.posting = defaultdict(list)
        self.dl = []
        for i, d in enumerate(docs):
            gs = grams(d)
            self.dl.append(max(1, len(gs)))
            cnt = defaultdict(int)
            for g in gs:
                cnt[g] += 1
            for g, f in cnt.items():
                self.posting[g].append((i, f))
        self.avgdl = sum(self.dl) / max(1, self.N)
        self.idf = {g: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5))
                    for g, p in self.posting.items()}

    def topk(self, q, k=200):
        gs = set(grams(q))
        sc = defaultdict(float)
        for g in gs:
            pl = self.posting.get(g)
            if not pl:
                continue
            idf = self.idf[g]
            for doc, f in pl:
                sc[doc] += idf * (f * (self.k1 + 1)) / (
                    f + self.k1 * (1 - self.b + self.b * self.dl[doc] / self.avgdl))
        return sorted(sc.items(), key=lambda x: -x[1])[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb", type=float, default=1.0)
    ap.add_argument("--questions", type=int, default=6)
    ap.add_argument("--topk-chunks", type=int, default=200)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tokenizer.json"))
    d = np.memmap(os.path.join(ROOT, "data", "packed_clean_1024.bin.wiki"),
                  dtype=np.uint16, mode="r")
    nb = len(d) // 1024
    random.seed(7)

    total_tok = int(a.gb * 1e9 / 2)                 # 2 字节/token（约）
    n_chunks = total_tok // CHUNK_TOK
    n_rounds = max(1, n_chunks // CHUNKS_PER_ROUND)
    print("  【轮次检索】%.1f GB ≈ %.0f 万 token ｜ 轮 %d × %.0f 万 token ｜ 块 %d × %d token" %
          (a.gb, total_tok / 1e4, n_rounds, CHUNKS_PER_ROUND * CHUNK_TOK / 1e4,
           n_chunks, CHUNK_TOK), flush=True)

    t0 = time.time()
    chunk_texts, chunk_round = [], []
    max_start = max(1, nb - CHUNK_TOK // 1024)
    for i in range(n_chunks):
        start = random.randrange(0, max_start)
        ids = [int(x) for x in d[start * 1024:start * 1024 + CHUNK_TOK]]
        chunk_texts.append(tk.decode(ids, skip_special_tokens=True))
        chunk_round.append(i // CHUNKS_PER_ROUND)
        if i and i % 20000 == 0:
            print("    切片 %d/%d ｜ %.0f 秒" % (i, n_chunks, time.time() - t0), flush=True)
    print("  切片完成 %.0f 秒" % (time.time() - t0), flush=True)

    t0 = time.time()
    bm = BM25(chunk_texts)
    print("  BM25 建索引 %.0f 秒 ｜ 词项 %d" % (time.time() - t0, len(bm.posting)), flush=True)

    # 造题：从随机块里挖带数字的句子
    qs = []
    idxs = list(range(n_chunks))
    random.shuffle(idxs)
    for i in idxs:
        for line in re.split(r"(?<=[。！？])", chunk_texts[i]):
            nums = re.findall(r"\d+(?:\.\d+)?", line)
            if len(line) > 25 and nums:
                qs.append((line.replace(nums[0], "多少", 1).strip(), i, chunk_round[i]))
                break
        if len(qs) >= a.questions:
            break

    hit, lat, rounds_used, bytes_used = 0, [], [], []
    for q, src_chunk, src_round in qs:
        t1 = time.time()
        cand = bm.topk(q, k=a.topk_chunks)
        # 按轮聚合（取每轮最高分）
        best = {}
        for ci, sc in cand:
            r = chunk_round[ci]
            if r not in best or sc > best[r][1]:
                best[r] = (ci, sc)
        top_rounds = [r for r, _ in sorted(best.items(), key=lambda x: -x[1][1])[:MAX_ROUNDS]]
        # 在选中的轮内按分数取块，直到预算
        picked, used = [], 0
        for ci, sc in cand:
            if chunk_round[ci] not in top_rounds:
                continue
            t = chunk_texts[ci]
            if used + len(t) > BUDGET_CHARS:
                continue
            picked.append(ci)
            used += len(t)
            if used >= BUDGET_CHARS * 0.9:
                break
        dt = time.time() - t1
        lat.append(dt)
        rounds_used.append(len(top_rounds))
        bytes_used.append(used)
        ok = src_round in top_rounds and src_chunk in picked
        hit += ok
        print("    源轮 %4d ｜ 命中轮 %s ｜ 块 %d ｜ 预算 %d 字 ｜ %s ｜ %.3f 秒" %
              (src_round, top_rounds, len(picked), used, "命中" if ok else "未命中", dt), flush=True)
    lat.sort()
    print("\n  命中 %d/%d ｜ 平均轮数 %.1f ｜ 平均预算 %d 字 ｜ 延迟 中位 %.3f 秒 最大 %.3f 秒" %
          (hit, len(qs), sum(rounds_used) / max(1, len(rounds_used)),
           sum(bytes_used) / max(1, len(bytes_used)), lat[len(lat) // 2], lat[-1]), flush=True)


if __name__ == "__main__":
    main()
