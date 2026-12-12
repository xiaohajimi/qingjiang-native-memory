# -*- coding: utf-8 -*-
"""1B 模型 SFT：双模（思考 / 直接）

数据格式（sft_builder 产出）：
  {"id":..., "messages":[{"role":"system","content":"模式：思考"}, {"role":"user",...}, {"role":"assistant",...}]}

模板（自定义，和 tokenizer 一致）：
  <|system|>模式：思考<|user|>问题<|assistant|>思考：...回答：...<|eos|>

训练：只在 assistant 段算 loss；bf16 + 梯度检查点 + Adafactor + warmup/cosine
用法：
  python sft_train.py --data data/sft/built/sft_train.jsonl --steps 3000 --bs 2 --seq 1024 \
      --base-ckpt ckpt_cloud/cloud_final.pt --out ckpt/sft.pt
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.utils.checkpoint import checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def _free_gb(path):
    import shutil
    try:
        return shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free / 1e9
    except Exception:
        return 999.0


def _safe_save(state, out, min_free=4.0):
    """磁盘不足就跳过（不崩），写临时文件再改名，避免半截 ckpt"""
    if _free_gb(out) < min_free:
        print("   [跳过存档] 磁盘只剩 %.1f GB（要求 %.1f GB）" % (_free_gb(out), min_free), flush=True)
        return False
    tmp = out + ".tmp"
    try:
        torch.save(state, tmp)
        os.replace(tmp, out)
        return True
    except Exception as e:
        print("   [存档失败] %s" % str(e)[:120], flush=True)
        try:
            os.remove(tmp)
        except Exception:
            pass
        return False

from model import Config, MiniMoE  # noqa: E402

TOK_PATH = os.path.join(ROOT, "data", "tokenizer.json")
IGNORE = -100

TAGS = {"system": "【系统】", "user": "【用户】", "assistant": "【助手】"}


def build_tokenizer():
    tk = Tokenizer.from_file(TOK_PATH)
    vocab = tk.get_vocab()
    specials = list(TAGS.values())
    missing = [s for s in specials if s not in vocab]
    if missing:
        print("   警告：tokenizer 里缺特殊 token %s" % missing)
        print("   → 需要重训 tokenizer 加这些符号，或改用换行模板")
    return tk


def encode_sample(tk, rec, seq):
    """把一条样本编成 (input_ids, labels)，labels 只在 assistant 段有效"""
    msgs = rec["messages"]
    ids, labels = [], []
    for m in msgs:
        role = m["role"]
        prefix = TAGS.get(role, "")
        body = m["content"]
        p_ids = tk.encode(prefix).ids if prefix else []
        b_ids = tk.encode(body).ids
        ids += p_ids + b_ids
        if role == "assistant":
            labels += [IGNORE] * len(p_ids) + b_ids
        else:
            labels += [IGNORE] * (len(p_ids) + len(b_ids))
    eos = tk.token_to_id("<eos>") or 0
    ids.append(eos)
    labels.append(eos)
    ids, labels = ids[:seq], labels[:seq]
    return ids, labels


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, path, tk, seq):
        self.rows = []
        self.seq = seq
        self.tk = tk
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if not rec.get("messages"):
                    continue
                self.rows.append(rec)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        ids, labels = encode_sample(self.tk, self.rows[i], self.seq)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def collate(batch, pad_id=0):
    maxlen = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), maxlen), IGNORE, dtype=torch.long)
    for i, (a, b) in enumerate(batch):
        ids[i, :len(a)] = a
        labels[i, :len(b)] = b
    return ids, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "sft", "built", "sft_train.jsonl"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--accum-schedule", default="")   # 例："500:1,1500:2,3000:3"
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--base-ckpt", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "ckpt", "sft.pt"))
    ap.add_argument("--save-every", type=int, default=500)
    a = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from gpu_lock import acquire
        acquire("sft_train")
    except SystemExit:
        raise
    except Exception:
        pass
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config()
    _st = None
    if a.base_ckpt and not os.path.exists(a.base_ckpt):
        raise SystemExit("   错误：--base-ckpt 不存在：%s（拒绝从随机初始化开始）" % a.base_ckpt)
    if a.base_ckpt and os.path.exists(a.base_ckpt):
        _st = torch.load(a.base_ckpt, map_location="cpu", weights_only=False)
        # 结构必须从 ckpt 里读（PLE 扩容后 d_model/ple_dim 可能变了）
        for k, v in (_st.get("cfg") or {}).items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    model = MiniMoE(cfg).to(device).to(torch.bfloat16)
    if _st is not None:
        model.load_state_dict(_st["model"])
        print("   已加载基座 ckpt（step %s ｜ ple_dim %s）" % (_st.get("step"), getattr(cfg, "ple_dim", "?")), flush=True)
    else:
        print("   没给基座 ckpt，从随机初始化开始（只适合测流程）", flush=True)

    tk = build_tokenizer()
    print("   词表 %d ｜ 特殊 token：%s" % (tk.get_vocab_size(), " ".join(TAGS.values())), flush=True)

    ds = SFTDataset(a.data, tk, a.seq)
    print("   样本数 %d" % len(ds), flush=True)
    if len(ds) == 0:
        print("   数据为空，退出")
        return

    from transformers.optimization import Adafactor
    opt = Adafactor([p for p in model.parameters() if p.requires_grad], lr=a.lr,
                    scale_parameter=False, relative_step=False, warmup_init=False,
                    weight_decay=0.0)
    pad_id = tk.token_to_id("<pad>") or 0

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / max(1, a.warmup)
        prog = (step - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr_min + (a.lr - a.lr_min) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    loader = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True,
                                         collate_fn=lambda b: collate(b, pad_id), drop_last=True)
    it = iter(loader)
    t0 = time.time()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    model.train()
    sched = []
    if a.accum_schedule:
        for part in a.accum_schedule.split(","):
            upto, acc = part.split(":")
            sched.append((int(upto), int(acc)))

    def accum_at(step):
        for upto, acc in sched:
            if step <= upto:
                return max(1, acc)
        return max(1, getattr(a, "accum", 1))

    accum = max(1, getattr(a, "accum", 1))
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        accum = accum_at(step)
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _ in range(accum):                      # 梯度累积：等效 batch = bs × accum
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(loader)
                x, y = next(it)
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = checkpoint(model, x, use_reentrant=False)
                # 必须错位：logits[:, :-1] 预测 y[:, 1:]
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size).float(),
                                       y[:, 1:].reshape(-1), ignore_index=IGNORE)
            (loss / accum).backward()
            loss_val += loss.item() / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss = type("L", (), {"item": lambda self, v=loss_val: v})()
        if hasattr(model, "step_bias"):
            model.step_bias()
        if step % 20 == 0:
            print("   step %5d ｜ loss %.4f ｜ lr %.1e ｜ %.0fs" %
                  (step, loss.item(), lr_at(step), time.time() - t0), flush=True)
        if step % a.save_every == 0:
            if _safe_save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": step}, a.out):
                print("   存 ckpt %s" % a.out, flush=True)
    _safe_save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": a.steps}, a.out)
    print("   完成，最终 ckpt：%s" % a.out, flush=True)


if __name__ == "__main__":
    main()
