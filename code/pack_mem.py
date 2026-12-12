# -*- coding: utf-8 -*-
"""把记忆块打包成 .mem 单文件（mmap 友好）

格式：
  [header 64B]  魔数 QJMEM1 + 版本 + 块数 + 块大小 + 索引维度 + meta 长度 + 保留
  [meta]        JSON：{block_size, recall_blocks, max_rounds, budget_kb, blocks:[{id,ts,topic,n_tok,off,len}]}
  [offsets]     int64[n+1] 文本偏移
  [vindex]      fp16[n × idx_dim] 索引向量（用模型 idx_proj 或哈希桶）
  [text]        全部块文本 UTF-8

用法：
  python pack_mem.py --tokens 1000000 --out data/memory.qjmem
  python pack_mem.py --tokens 1000000 --out data/memory.qjmem --source wiki
"""
import argparse
import io
import json
import os
import random
import re
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from tokenizers import Tokenizer  # noqa: E402

MAGIC = b"QJMEM1\x00\x00"
BLOCK = 512
IDX_DIM = 256


def hash_index(text, dim=IDX_DIM):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=1000000)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "memory.qjmem"))
    ap.add_argument("--block", type=int, default=BLOCK)
    ap.add_argument("--dim", type=int, default=IDX_DIM)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    random.seed(a.seed)
    tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tokenizer.json"))
    d = np.memmap(os.path.join(ROOT, "data", "packed_clean_1024.bin.wiki"),
                  dtype=np.uint16, mode="r")
    nb = len(d) // 1024
    n = a.tokens // a.block
    print("  打包 %d 块 × %d token = %.0f 万 token" % (n, a.block, n * a.block / 1e4), flush=True)

    t0 = time.time()
    texts, vecs = [], []
    max_start = max(1, nb - a.block // 1024)
    for i in range(n):
        st = random.randrange(0, max_start)
        ids = [int(x) for x in d[st * 1024:st * 1024 + a.block]]
        txt = tk.decode(ids, skip_special_tokens=True)
        texts.append(txt)
        vecs.append(hash_index(txt, a.dim))
        if i and i % 2000 == 0:
            print("    %d/%d ｜ %.0f 秒" % (i, n, time.time() - t0), flush=True)

    blobs = [t.encode("utf-8") for t in texts]
    offs = np.zeros(n + 1, dtype=np.int64)
    for i, b in enumerate(blobs):
        offs[i + 1] = offs[i] + len(b)
    total_text = int(offs[-1])
    blocks_meta = []
    for i, b in enumerate(blobs):
        blocks_meta.append({
            "id": i, "ts": "2026-12-12", "topic": "wiki",
            "n_tok": a.block, "off": int(offs[i]), "len": int(len(b))})
    meta = {"version": 1, "block_size": a.block, "recall_blocks": 3, "max_rounds": 3,
            "budget_kb": 48, "l1_budget_mb": 128, "l2_size_gb": round(n * a.block / 1e9, 3),
            "idx_dim": a.dim, "created": time.strftime("%Y-%m-%d %H:%M"), "blocks": blocks_meta}
    meta_b = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    V = np.asarray(vecs, dtype=np.float16)

    with open(a.out, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<IIIIIQ", 1, n, a.block, a.dim, len(meta_b), total_text))
        f.write(b"\x00" * (64 - 8 - 28))
        f.write(meta_b)
        f.write(offs.tobytes())
        f.write(V.tobytes())
        for b in blobs:
            f.write(b)
    sz = os.path.getsize(a.out)
    print("  完成：%d 块 ｜ 文本 %.1f MB ｜ 索引 %.1f MB ｜ 总 %.1f MB ｜ %.0f 秒" %
          (n, total_text / 1e6, V.nbytes / 1e6, sz / 1e6, time.time() - t0), flush=True)
    print("  → %s" % a.out, flush=True)


if __name__ == "__main__":
    main()
