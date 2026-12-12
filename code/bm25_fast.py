# -*- coding: utf-8 -*-
"""BM25 倒排索引版：查询只看包含查询词的文档，毫秒级

对比旧版：每次查询扫全部 61K 子块 → 0.7~514 秒
新版：倒排表 posting[gram] = [(doc_id, tf)]，只算命中文档

用法：python bm25_fast.py --tokens 31457280 --questions 8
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

SUB = 512
COARSE = 32768


def grams(text, n=2):
    text = re.sub(r"\s+", "", text)
    return [text[i:i + n] for i in range(len(text) - n + 1)]


class BM25Fast:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.posting = defaultdict(list)      # gram -> [(doc, tf)]
        self.dl = []
        for i, d in enumerate(docs):
            gs = grams(d)
            self.dl.append(len(gs))
            cnt = defaultdict(int)
            for g in gs:
                cnt[g] += 1
            for g, f in cnt.items():
                self.posting[g].append((i, f))
        self.avgdl = sum(self.dl) / max(1, self.N)
        self.idf = {g: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5))
                    for g, p in self.posting.items()}

    def topk(self, q, k=50):
        gs = set(grams(q))
        scores = defaultdict(float)
        for g in gs:
            plist = self.posting.get(g)
            if not plist:
                continue
            idf = self.idf[g]
            for doc, f in plist:
                scores[doc] += idf * (f * (self.k1 + 1)) / (
                    f + self.k1 * (1 - self.b + self.b * self.dl[doc] / self.avgdl))
        top = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [(s, d) for d, s in top]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=31457280)
    ap.add_argument("--questions", type=int, default=8)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--coarse-only", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tokenizer.json"))
    d = np.memmap(os.path.join(ROOT, "data", "packed_clean_1024.bin.wiki"),
                  dtype=np.uint16, mode="r")
    nb = len(d) // 1024
    random.seed(5)
    n_coarse = a.tokens // COARSE

    t0 = time.time()
    subs, owner, texts = [], [], []
    for i in range(n_coarse):
        start = random.randrange(0, max(1, nb - COARSE // 1024))
        ids = [int(x) for x in d[start * 1024:(start * 1024 + COARSE)]]
        texts.append(tk.decode(ids, skip_special_tokens=True))
        for j in range(0, len(ids), SUB):
            seg = ids[j:j + SUB]
            if len(seg) < 64:
                continue
            subs.append(tk.decode(seg, skip_special_tokens=True))
            owner.append(i)
    print("  切片 %.0f 秒 ｜ 粗块 %d ｜ 子块 %d" % (time.time() - t0, n_coarse, len(subs)), flush=True)

    if a.coarse_only:
        print("  （粗块级 BM25：%d 块）" % len(texts), flush=True)
        t0 = time.time()
        bm = BM25Fast(texts)
        print("  倒排索引 %.0f 秒 ｜ 词项 %d" % (time.time() - t0, len(bm.posting)), flush=True)
        qs = []
        for ci, txt in enumerate(texts):
            for line in re.split(r"(?<=[。！？])", txt):
                nums = re.findall(r"\d+(?:\.\d+)?", line)
                if len(line) > 25 and nums:
                    qs.append((line.replace(nums[0], "多少", 1).strip(), ci))
                    break
            if len(qs) >= a.questions:
                break
        hit, lat = 0, []
        for q, src in qs:
            t1 = time.time(); cand = bm.topk(q, k=a.topk); dt = time.time() - t1
            lat.append(dt); blocks = [i for _, i in cand]
            ok = src in blocks; hit += ok
            print("    源块 %4d ｜ 候选 %d ｜ %s ｜ %.3f 秒" % (src, len(cand), "命中" if ok else "未命中", dt), flush=True)
        lat.sort()
        print("\n  粗块候选命中 %d/%d ｜ 延迟 中位 %.3f 秒 ｜ 最大 %.3f 秒" %
              (hit, len(qs), lat[len(lat)//2], lat[-1]), flush=True)
        return
    t0 = time.time()
    bm = BM25Fast(subs)
    print("  倒排索引 %.0f 秒 ｜ 词项 %d ｜ posting 条数 %d" %
          (time.time() - t0, len(bm.posting), sum(len(v) for v in bm.posting.values())), flush=True)

    qs = []
    for ci, txt in enumerate(texts):
        for line in re.split(r"(?<=[。！？])", txt):
            nums = re.findall(r"\d+(?:\.\d+)?", line)
            if len(line) > 25 and nums:
                qs.append((line.replace(nums[0], "多少", 1).strip(), ci))
                break
        if len(qs) >= a.questions:
            break

    hit, lat = 0, []
    for q, src in qs:
        t1 = time.time()
        cand = bm.topk(q, k=a.topk)
        dt = time.time() - t1
        lat.append(dt)
        blocks = [owner[i] for _, i in cand]
        ok = src in blocks
        hit += ok
        print("    源块 %2d ｜ 候选 %d ｜ %s ｜ %.3f 秒" %
              (src, len(cand), "命中" if ok else "未命中", dt), flush=True)
    lat.sort()
    print("\n  候选命中 %d/%d ｜ 查询延迟 中位 %.3f 秒 ｜ 最大 %.3f 秒" %
          (hit, len(qs), lat[len(lat) // 2], lat[-1]), flush=True)


if __name__ == "__main__":
    main()
