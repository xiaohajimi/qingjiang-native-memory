# -*- coding: utf-8 -*-
"""原生记忆本 · 最小实现（对应 docs/memory_block_spec.md v0.1）

三个件：
  MemoryStore  块读写 + manifest
  Indexer      建索引（子块向量 + 时间戳 + 主题）
  Retriever    检索（cosine × 时间衰减 × 主题加权 → top-k 子块 → 粗块）

用法（自测）：
  python memory_qj.py --selftest
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))

COARSE = 32768
FINE = 512
TOPK = 8
DIM = 1024


# ---------------------------------------------------------------- store
class MemoryStore:
    def __init__(self, root):
        self.root = root
        self.blocks = os.path.join(root, "blocks")
        self.index = os.path.join(root, "index")
        os.makedirs(self.blocks, exist_ok=True)
        os.makedirs(self.index, exist_ok=True)
        self.manifest_p = os.path.join(root, "manifest.json")
        self.manifest = self._load_manifest()

    def _load_manifest(self):
        if os.path.exists(self.manifest_p):
            return json.loads(open(self.manifest_p, encoding="utf-8").read())
        return {"version": "0.1", "blocks": 0, "tokens": 0, "updated": ""}

    def _save_manifest(self):
        self.manifest["updated"] = time.strftime("%Y-%m-%d %H:%M")
        open(self.manifest_p, "w", encoding="utf-8").write(
            json.dumps(self.manifest, ensure_ascii=False, indent=1))

    def put(self, block_id, tokens, ts_created, round_id, topics, source, lang="zh", quality=0.5):
        """存一个粗块（tokens: list[int]）"""
        text_sha1 = hashlib.sha1(np.asarray(tokens, dtype=np.uint16).tobytes()).hexdigest()
        meta = {
            "block_id": block_id, "ts_created": ts_created, "ts_last_used": ts_created,
            "round_id": round_id, "topic": topics, "source": source, "lang": lang,
            "token_count": len(tokens), "quality": quality,
            "n_sub": math.ceil(len(tokens) / FINE), "text_sha1": text_sha1,
        }
        np.asarray(tokens, dtype=np.uint16).tofile(os.path.join(self.blocks, block_id + ".bin"))
        open(os.path.join(self.blocks, block_id + ".json"), "w", encoding="utf-8").write(
            json.dumps(meta, ensure_ascii=False))
        self.manifest["blocks"] += 1
        self.manifest["tokens"] += len(tokens)
        self._save_manifest()
        return meta

    def get(self, block_id):
        mp = os.path.join(self.blocks, block_id + ".json")
        if not os.path.exists(mp):
            return None, None
        meta = json.loads(open(mp, encoding="utf-8").read())
        tokens = np.fromfile(os.path.join(self.blocks, block_id + ".bin"), dtype=np.uint16).tolist()
        meta["ts_last_used"] = time.strftime("%Y-%m-%d %H:%M")
        open(mp, "w", encoding="utf-8").write(json.dumps(meta, ensure_ascii=False))
        return meta, tokens

    def list_blocks(self):
        return sorted(f[:-5] for f in os.listdir(self.blocks) if f.endswith(".json"))


# ---------------------------------------------------------------- indexer
class Indexer:
    def __init__(self, store):
        self.store = store

    @staticmethod
    @torch.no_grad()
    def _vec(model, ids, device):
        import torch as T
        from model import rope_cache
        with T.autocast("cuda", dtype=T.bfloat16):
            t = ids.shape[1]
            cos, sin = rope_cache(t, model.cfg.d_model // model.cfg.n_heads,
                                  model.cfg.rope_theta, device, T.float32)
            x = model.emb(ids)
            for i, blk in enumerate(model.blocks):
                if model.cfg.ple_dim > 0:
                    x = x + model.ple_proj[i](model.ple[i](ids))
                x = blk(x, cos, sin, ids)
        return x.float().mean(dim=1)

    def build(self, model, device="cuda"):
        import torch as T
        subvec, submap, ts = [], [], []
        for bid in self.store.list_blocks():
            meta, tokens = self.store.get(bid)
            if not tokens:
                continue
            n_sub = math.ceil(len(tokens) / FINE)
            for k in range(n_sub):
                seg = tokens[k * FINE:(k + 1) * FINE]
                ids = T.tensor([seg], device=device, dtype=T.long)
                v = self._vec(model, ids, device)[0].cpu().numpy().astype(np.float16)
                subvec.append(v)
                submap.append({"sub_id": "%s-%03d" % (bid, k), "block_id": bid, "offset": k * FINE})
                ts.append(int(time.mktime(time.strptime(meta["ts_created"], "%Y-%m-%d %H:%M"))))
        V = np.stack(subvec) if subvec else np.zeros((0, DIM), np.float16)
        np.save(os.path.join(self.store.index, "subvec.f16.npy"), V)
        np.save(os.path.join(self.store.index, "ts.npy"), np.asarray(ts, dtype=np.int64))
        open(os.path.join(self.store.index, "submap.json"), "w", encoding="utf-8").write(
            json.dumps(submap, ensure_ascii=False))
        return V.shape


# ---------------------------------------------------------------- retriever
class Retriever:
    def __init__(self, store, model=None, device="cuda"):
        self.store = store
        self.model = model
        self.device = device
        self.V = np.load(os.path.join(store.index, "subvec.f16.npy")).astype(np.float32)
        self.ts = np.load(os.path.join(store.index, "ts.npy"))
        self.submap = json.loads(open(os.path.join(store.index, "submap.json"), encoding="utf-8").read())
        self.V /= (np.linalg.norm(self.V, axis=1, keepdims=True) + 1e-8)

    def search(self, qvec, topk=TOPK, decay_per_day=0.995, now=None, threshold=0.35):
        q = np.asarray(qvec, dtype=np.float32)
        q /= (np.linalg.norm(q) + 1e-8)
        sim = self.V @ q
        now = now or time.time()
        days = np.maximum(0, (now - self.ts) / 86400.0)
        score = sim * np.power(decay_per_day, days)
        idx = np.argsort(-score)[:topk]
        hits, seen = [], set()
        for i in idx.tolist():
            sid = self.submap[i]["sub_id"]
            bid = self.submap[i]["block_id"]
            hits.append({"sub_id": sid, "block_id": bid, "score": float(score[i])})
            seen.add(bid)
        best = float(score[idx[0]]) if len(idx) else 0.0
        return {"hits": hits, "blocks": sorted(seen), "best_score": best,
                "miss": best < threshold}


# ---------------------------------------------------------------- selftest
def selftest():
    sys.path.insert(0, os.path.join(ROOT, "code"))
    from model import Config, MiniMoE
    from tokenizers import Tokenizer

    ck = os.path.join(ROOT, "ckpt", "sft_full5.pt")
    st = torch.load(ck, map_location="cpu", weights_only=False)
    cfg = Config()
    for k, v in (st.get("cfg") or {}).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    m = MiniMoE(cfg).cuda().to(torch.bfloat16).eval()
    m.load_state_dict(st["model"])
    tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tokenizer.json"))

    root = os.path.join(ROOT, "data", "memory_demo")
    store = MemoryStore(root)
    d = np.memmap(os.path.join(ROOT, "data", "packed_clean_1024.bin.wiki"), dtype=np.uint16, mode="r")
    # 4 个粗块（每块 8K token，够测）
    for i in range(4):
        seg = [int(x) for x in d[i * 8192:(i + 1) * 8192]]
        store.put("bj-20261211-%04d" % (i + 1), seg, "2026-12-11 05:00", i + 1,
                  ["百科"], "wiki_demo", "zh")
    print("  块数：", len(store.list_blocks()), "｜ manifest：", store.manifest)

    t0 = time.time()
    shape = Indexer(store).build(m)
    print("  索引：%s ｜ %.0f 秒" % (shape, time.time() - t0))

    r = Retriever(store, m)
    q = "历史的定义是什么"
    qids = torch.tensor([tk.encode(q).ids[:128]], device="cuda")
    qv = Indexer._vec(m, qids, "cuda")[0].cpu().numpy()
    res = r.search(qv)
    print("  query：%s" % q)
    print("  top 命中：", [(h["block_id"], round(h["score"], 3)) for h in res["hits"][:4]])
    print("  best=%.3f ｜ miss=%s" % (res["best_score"], res["miss"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
