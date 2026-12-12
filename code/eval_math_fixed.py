# -*- coding: utf-8 -*-
"""固定题集心算评测：同一批 30 题、同一生成策略，可跨 ckpt 对比

用法：
  python eval_math_fixed.py --ckpt ckpt\sft_mix4.pt            # 评测
  python eval_math_fixed.py --make                              # 重建题集（一般不用）
"""
import argparse
import json
import os
import random
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
from model import Config, MiniMoE  # noqa: E402
from sft_train import build_tokenizer  # noqa: E402

SET = os.path.join(ROOT, "data", "eval_math_fixed.json")


def make_set(n=60):
    import importlib
    sys.path.insert(0, HERE)
    bm = importlib.import_module("build_math_blocks")
    random.seed(20260101)
    items = []
    for _ in range(n):
        q, think, truth = random.choice(bm.GENS)()
        items.append({"q": q, "a": str(truth)})
    json.dump(items, open(SET, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("   生成 %d 题 → %s" % (len(items), SET), flush=True)


@torch.no_grad()
def gen(m, tk, prompt, eos, n=60):
    ids = tk.encode(prompt).ids[-2000:]
    cur = list(ids)
    for _ in range(n):
        x = torch.tensor([cur[-2000:]], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = m(x)[0, -1].float()
        t = int(torch.argmax(lg))
        if t == eos:
            break
        cur.append(t)
    return tk.decode(cur[len(ids):])


def answer_of(text):
    mm = re.search(r"回答[:：]\s*([\-0-9\.]+)", text)
    if mm:
        return mm.group(1)
    nums = re.findall(r"[\-0-9\.]+", text)
    return nums[-1] if nums else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.make or not os.path.exists(SET):
        make_set()
        if not a.ckpt:
            return
    items = json.load(open(SET, encoding="utf-8"))
    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = Config()
    for k, v in (st.get("cfg") or {}).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    m = MiniMoE(cfg).cuda().to(torch.bfloat16).eval()
    m.load_state_dict(st["model"])
    tk = build_tokenizer()
    eos = tk.token_to_id("<eos>") or 1
    ok = 0
    wrong = []
    for it in items:
        out = gen(m, tk, "问题：%s\n思考：" % it["q"], eos)
        got = answer_of(out)
        try:
            hit = abs(float(got) - float(it["a"])) < 1e-6
        except Exception:
            hit = False
        ok += hit
        if not hit:
            wrong.append((it["q"], it["a"], got, out[:40].replace("\n", " ")))
    print("   %s ｜ 心算 %d/%d = %.0f%%" % (os.path.basename(a.ckpt), ok, len(items), 100 * ok / len(items)), flush=True)
    for w in wrong[:5]:
        print("     错：%s ｜ 应 %s ｜ 得 %s ｜ %s" % w, flush=True)


if __name__ == "__main__":
    main()
