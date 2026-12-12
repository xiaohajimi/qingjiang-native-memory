# -*- coding: utf-8 -*-
"""记忆本代理：外挂记忆本 + 官方 llama-server（验证"官方 cpp 能跑外挂记忆本"）

流程：
  用户问题 → 读 .mem（mmap）→ 哈希索引检索 top-k 块 → 拼进 prompt 前文
           → 调 llama-server /v1/chat/completions → 返回答案

用法：
  python mem_proxy.py --mem data/memory.qjmem --server http://127.0.0.1:8080 \
      --ask "台湾最高的是什么？" --budget-kb 48
  python mem_proxy.py --mem ... --bench     # 跑内置 5 题，对比"有记忆/无记忆"
"""
import argparse
import io
import json
import os
import re
import struct
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mem_module import MemBook  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAGIC = b"QJMEM1\x00\x00"


class MemFile:
    def __init__(self, path):
        self.f = open(path, "rb")
        head = self.f.read(64)
        assert head[:8] == MAGIC, "不是 .mem 文件"
        ver, n, bs, dim, meta_len, total_text = struct.unpack("<IIIIIQ", head[8:36])
        self.n, self.block_size, self.dim = n, bs, dim
        self.meta = json.loads(self.f.read(meta_len).decode("utf-8"))
        self.offsets = np.frombuffer(self.f.read(8 * (n + 1)), dtype=np.int64)
        self.vindex = np.frombuffer(self.f.read(dim * n * 2), dtype=np.float16).reshape(n, dim)
        self.text_off = self.f.tell()
        self.f.seek(0, 2)
        self.total = self.f.tell()

    def text(self, i):
        a, b = self.offsets[i], self.offsets[i + 1]
        self.f.seek(self.text_off + a)
        return self.f.read(b - a).decode("utf-8", "ignore")

    def vec(self, i):
        return self.vindex[i].astype(np.float32)


def hash_index(text, dim):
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


def retrieve(mem, q, budget_kb=48, topk=8):
    qv = hash_index(q, mem.dim)
    sims = mem.vindex.astype(np.float32) @ qv
    order = np.argsort(-sims)[:topk]
    budget = budget_kb * 1024
    out, used = [], 0
    for i in order:
        t = mem.text(int(i))
        if used + len(t.encode("utf-8")) > budget:
            continue
        out.append((int(i), float(sims[i]), t))
        used += len(t.encode("utf-8"))
        if used >= budget * 0.9:
            break
    return out


def ask(server, prompt, max_tokens=120, temp=0.2, api="llamacpp"):
    if api == "openai":
        body = json.dumps({"model": "local-model", "prompt": prompt, "max_tokens": max(300, max_tokens),
                           "temperature": temp, "stream": False}).encode("utf-8")
        req = urllib.request.Request(server.rstrip("/") + "/v1/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.loads(r.read().decode("utf-8"))
        m = d["choices"][0]
        return (m.get("text") or "") + " " + (m.get("reasoning_content") or "")
    body = json.dumps({"prompt": prompt, "n_predict": max_tokens, "temperature": temp,
                       "stream": False}).encode("utf-8")
    req = urllib.request.Request(server.rstrip("/") + "/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d.get("content", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem", default=os.path.join(ROOT, "data", "memory.qjmem"))
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--ask", default="")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--budget-kb", type=int, default=12)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--l1-mb", type=int, default=128)
    ap.add_argument("--api", choices=["llamacpp","openai"], default="llamacpp")
    ap.add_argument("--chat", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    mem = MemBook(a.mem, l1_budget_mb=a.l1_mb)
    print("  .mem：%d 块 × %d token ｜ 索引 %d 维 ｜ 文件 %.1f MB" %
          (mem.n, mem.block_size, mem.dim, os.path.getsize(a.mem) / 1e6), flush=True)

    if a.chat:
        print("  交互模式：输入问题回车；/mem 切换显示检索细节；/quit 退出", flush=True)
        show = True
        while True:
            try:
                q = input("\n你> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                continue
            if q in ("/quit", "/exit"):
                break
            if q == "/mem":
                show = not show
                print("  （显示检索细节：%s）" % show)
                continue
            hits = mem.retrieve(q, a.budget_kb, a.topk)
            if show:
                print("  [检索] %d 块，共 %.1f KB" %
                      (len(hits), sum(len(h[2]) for h in hits) / 1024), flush=True)
                for i, s, t_ in hits:
                    print("    块 %-6d 相似度 %.3f ｜ %s" % (i, s, t_[:80].replace("\n", " ")), flush=True)
            ctx = "\n\n".join("【记忆块 %d】%s" % (i, t_) for i, s, t_ in hits)
            prompt = "资料：\n%s\n\n只根据上面的资料回答，直接给答案，不要解释。\n问题：%s\n答案：" % (ctx, q)
            try:
                ans = ask(a.server, prompt, api=a.api)
            except Exception as e:
                print("  调用失败：%s" % str(e)[:100])
                continue
            print("  青鳉(带记忆)> " + ans.strip()[:400], flush=True)
        for k, v in mem.stats().items():
            print("    %-14s %s" % (k, v), flush=True)
        return

    if a.ask:
        hits = mem.retrieve(a.ask, a.budget_kb, a.topk)
        print("  检索到 %d 块（%.1f KB）" % (len(hits), sum(len(h[2]) for h in hits) / 1024), flush=True)
        ctx = "\n\n".join("【记忆块 %d】%s" % (i, t) for i, s, t in hits)
        prompt = "以下是参考资料：\n%s\n\n请根据资料回答：%s\n回答：" % (ctx, a.ask)
        t0 = time.time()
        ans = ask(a.server, prompt, api=a.api)
        print("  有记忆（%.1f 秒）：%s" % (time.time() - t0, ans.strip()[:300]), flush=True)
        t0 = time.time()
        ans2 = ask(a.server, "只给答案，不要解释。\n问题：%s\n答案：" % a.ask, api=a.api)
        print("  无记忆（%.1f 秒）：%s" % (time.time() - t0, ans2.strip()[:300]), flush=True)
        return

    if a.bench:
        # 从块里挖 5 个带数字的句子做问题
        qs = []
        for i in range(0, mem.n, max(1, mem.n // 200)):
            t = mem._l2_text(i)
            for line in re.split(r"(?<=[。！？])", t):
                nums = re.findall(r"\d+(?:\.\d+)?", line)
                if len(line) > 25 and nums:
                    qs.append((line.replace(nums[0], "多少", 1).strip(), int(i), nums[0]))
                    break
            if len(qs) >= 5:
                break
        hit_with = hit_without = 0
        lat = []
        for q, src, gold in qs:
            hits = mem.retrieve(q, a.budget_kb, a.topk)
            ctx = "\n\n".join("【记忆块 %d】%s" % (i, t) for i, s, t in hits)
            t0 = time.time()
            p1 = "资料：\n%s\n\n只根据上面的资料回答，直接给答案，不要解释。\n问题：%s\n答案：" % (ctx, q)
            try:
                a1 = ask(a.server, p1, api=a.api)
            except Exception as e:
                print("  调用失败：%s" % str(e)[:80]); return
            lat.append(time.time() - t0)
            ok_mem = src in [h[0] for h in hits]
            hit_with += (gold in a1)
            try:
                a2 = ask(a.server, "只给答案，不要解释。\n问题：%s\n答案：" % q, api=a.api)
            except Exception:
                a2 = ""
            hit_without += (gold in a2)
            print("  Q: %s" % q[:40], flush=True)
            print("    检索命中源块：%s ｜ 有记忆答对：%s ｜ 无记忆答对：%s" %
                  (ok_mem, gold in a1, gold in a2), flush=True)
        n = len(qs)
        print("\n  合计：有记忆 %d/%d ｜ 无记忆 %d/%d ｜ 平均延迟 %.2f 秒" %
              (hit_with, n, hit_without, n, sum(lat) / max(1, len(lat))), flush=True)
        print("  三层统计：", flush=True)
        for k, v in mem.stats().items():
            print("    %-14s %s" % (k, v), flush=True)


if __name__ == "__main__":
    main()
