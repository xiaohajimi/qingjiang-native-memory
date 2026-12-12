# -*- coding: utf-8 -*-
"""磁盘索引（mmap）：索引落盘，内存只留热区

结构（三层）：
  L0 显存：权重 + 当前轮 KV
  L1 内存：热块文本 + 热块向量（默认 128 MB 预算，用户可调）
  L2 磁盘：全量向量（.npy mmap）+ 全量文本（.bin）

为什么：33 万块 × 4096 维 = 2.66 GB，常驻内存会让系统换页
       mmap 后只读命中的页，内存占用随查询量变化

用法：
  python disk_index.py --build --tokens 333000000      # 建盘上索引
  python disk_index.py --query "某问题" --budget-mb 128
"""
import argparse
import io
import json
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

IDX_DIR = os.path.join(ROOT, "data", "disk_index")
CHUNK_TOK = 512
D = 4096
CHUNKS_PER_ROUND = 650


def hash_embed(text, dim=D):
    v = np.zeros(dim, dtype=np.float32)
    s = re.sub(r"\s+", "", text)
    if len(s) < 2:
        return v
    arr = np.frombuffer(s.encode("utf-16-le"), dtype=np.uint16)
    g = arr[:-1].astype(np.uint64) * 1315423911 + arr[1:]
    idx = (g * 2654435761) % dim
    np.add.at(v, idx.astype(np.int64), 1.0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def build(tokens, dim=D):
    os.makedirs(IDX_DIR, exist_ok=True)
    tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tokenizer.json"))
    d = np.memmap(os.path.join(ROOT, "data", "packed_clean_1024.bin.wiki"),
                  dtype=np.uint16, mode="r")
    nb = len(d) // 1024
    random.seed(7)
    n_chunks = tokens // CHUNK_TOK
    vec_path = os.path.join(IDX_DIR, "vec.u8")
    txt_path = os.path.join(IDX_DIR, "text.bin")
    meta_path = os.path.join(IDX_DIR, "meta.json")
    fv = open(vec_path, "wb")
    ft = open(txt_path, "wb")
    offsets = [0]
    t0 = time.time()
    max_start = max(1, nb - CHUNK_TOK // 1024)
    for i in range(n_chunks):
        start = random.randrange(0, max_start)
        ids = [int(x) for x in d[start * 1024:start * 1024 + CHUNK_TOK]]
        txt = tk.decode(ids, skip_special_tokens=True)
        b = txt.encode("utf-8")
        ft.write(b)
        offsets.append(offsets[-1] + len(b))
        v = hash_embed(txt, dim)
        fv.write(np.clip(v * 255, 0, 255).astype(np.uint8).tobytes())
        if i and i % 50000 == 0:
            print("   建盘 %d/%d ｜ %.0f 秒 ｜ 向量 %.2f GB" %
                  (i, n_chunks, time.time() - t0, fv.tell() / 1e9), flush=True)
    fv.close()
    ft.close()
    np.save(os.path.join(IDX_DIR, "offsets.npy"), np.asarray(offsets, dtype=np.int64))
    json.dump({"chunks": n_chunks, "dim": dim, "chunk_tok": CHUNK_TOK,
               "chunks_per_round": CHUNKS_PER_ROUND, "vec_dtype": "uint8",
               "vec_bytes_per_chunk": dim, "tokens": n_chunks * CHUNK_TOK},
              io.open(meta_path, "w", encoding="utf-8"), ensure_ascii=False)
    print("   完成：%d 块 ｜ 向量 %.2f GB ｜ 文本 %.0f MB ｜ %.0f 秒" %
          (n_chunks, os.path.getsize(vec_path) / 1e9,
           os.path.getsize(txt_path) / 1e6, time.time() - t0), flush=True)


def query(q, budget_mb=128, topk=200, max_rounds=3, budget_chars=48 * 1024):
    meta = json.loads(io.open(os.path.join(IDX_DIR, "meta.json"), encoding="utf-8").read())
    dim = meta["dim"]
    n = meta["chunks"]
    vec = np.memmap(os.path.join(IDX_DIR, "vec.u8"), dtype=np.uint8, mode="r",
                    shape=(n, dim))
    offs = np.load(os.path.join(IDX_DIR, "offsets.npy"))
    txt = open(os.path.join(IDX_DIR, "text.bin"), "rb")
    qv = hash_embed(q, dim).astype(np.float32)
    # 分页扫描：每次读 budget_mb 块，保持内存占用可控
    per = max(1, int(budget_mb * 1e6 / dim))
    best_scores = []
    t0 = time.time()
    for lo in range(0, n, per):
        hi = min(n, lo + per)
        block = np.asarray(vec[lo:hi], dtype=np.float32)
        s = block @ qv
        k = min(topk, len(s))
        idx = np.argpartition(-s, k - 1)[:k]
        best_scores.append((s[idx], idx + lo))
    s_all = np.concatenate([x[0] for x in best_scores])
    i_all = np.concatenate([x[1] for x in best_scores])
    order = np.argsort(-s_all)[:topk]
    top = i_all[order]
    scan_t = time.time() - t0
    # 按轮聚合
    best_round = {}
    for ci in top:
        r = int(ci) // meta["chunks_per_round"]
        best_round.setdefault(r, 0)
    rounds = list(best_round.keys())[:max_rounds]
    picked, used = [], 0
    for ci in top:
        r = int(ci) // meta["chunks_per_round"]
        if r not in rounds:
            continue
        a, b = int(offs[ci]), int(offs[ci + 1])
        txt.seek(a)
        piece = txt.read(b - a).decode("utf-8", "ignore")
        if used + len(piece) > budget_chars:
            continue
        picked.append((int(ci), piece))
        used += len(piece)
        if used >= budget_chars * 0.9:
            break
    return {"rounds": rounds, "chunks": picked, "chars": used,
            "scan_sec": scan_t, "total_sec": time.time() - t0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--tokens", type=int, default=33000000)
    ap.add_argument("--query", default="")
    ap.add_argument("--budget-mb", type=int, default=128)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.build:
        build(a.tokens)
    if a.query:
        r = query(a.query, budget_mb=a.budget_mb)
        print("  命中轮 %s ｜ 块 %d ｜ %d 字 ｜ 扫描 %.2f 秒 ｜ 总 %.2f 秒" %
              (r["rounds"], len(r["chunks"]), r["chars"], r["scan_sec"], r["total_sec"]), flush=True)
