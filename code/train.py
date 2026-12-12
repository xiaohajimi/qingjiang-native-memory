# -*- coding: utf-8 -*-
"""1B MoE 验证工程 · 冒烟 + 训练脚本

用法：
  冒烟（小模型，几分钟看 loss 掉不掉）：
    python train.py --smoke
  正式（1B，按计划书参数）：
    python train.py --steps 20000 --data data/train.bin
  续训：
    python train.py --resume ckpt/last.pt

设计：bf16 + 梯度检查点 + Adafactor；每 N 步存 ckpt；
数据是 uint16 token 流（.bin），随机切 seq=1024 的片段。
"""
import argparse
import math
import subprocess
import glob
import random
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Config, MiniMoE, count_params  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(HERE, "ckpt")


def gpu_busy_by_others(threshold_mb=1500):
    """别的程序占着显存就让训练等一等（他打游戏/直播时自动让路）"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return False
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            pid, mb = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if pid != os.getpid() and mb > threshold_mb:
            return True
    return False



class BatchPrefetcher:
    """后台线程预取 batch（pinned memory），让数据准备和 GPU 计算重叠"""

    def __init__(self, path, seq, bs, device, gen, depth=4, packed_seq=0,
                 cut_prob=0.0, multi_len=False, short_dir='', annex_dir='',
                 alternate=False, replay_data='', second_data=''):
        import threading
        import queue
        import numpy as _np

        self.seq = seq
        self.bs = bs
        self.device = device
        self.gen = gen
        self.data = _np.memmap(path, dtype="uint16", mode="r")
        self.packed_seq = packed_seq
        self.cut_prob = cut_prob
        self.multi_len = multi_len
        self.alternate = alternate
        self._alt_i = 0
        self.short_dir = short_dir
        self.annex_dir = annex_dir
        self.annex_files = []
        self._scan_annex()
        self.use_replay = False
        self.use_second = False
        self.second = None
        if second_data and os.path.exists(second_data):
            blk = packed_seq or 1024
            n2 = os.path.getsize(second_data) // 2
            self.second = (n2 // blk, blk,
                           _np.memmap(second_data, dtype='uint16', mode='r'))
            print('   阶段B数据：%s ｜ %d 块' % (os.path.basename(second_data),
                                               self.second[0]), flush=True)
        self.replay = None
        if replay_data and os.path.exists(replay_data):
            n = os.path.getsize(replay_data) // 2
            blk = packed_seq or 1024
            self.replay = (n // blk, blk,
                           _np.memmap(replay_data, dtype='uint16', mode='r'))
            print('   回放数据：%s ｜ %d 块' % (os.path.basename(replay_data),
                                               self.replay[0]), flush=True)
        self.short_maps = {}
        if short_dir:
            for L in (64, 128, 256):
                p2 = os.path.join(short_dir, 'cedict_blocks_%d.bin' % L)
                if os.path.exists(p2):
                    self.short_maps[L] = _np.memmap(p2, dtype='uint16', mode='r')
            print('   短窗词典：%s' % sorted(self.short_maps), flush=True)
        # 主档：1024 的倍数（1024/2048/3072/4096）
        # 短档：少量 32–512，压“长篇大论”的倾向
        # 主力 1024（实测最快）；其余为 8 的倍数的短窗，压长篇大论
        # 长窗 1024（完整块）+ 短窗 256/128/64（词典块，条目完整）
        self.lens = [1024] * 70 + [256] * 10 + [128] * 6 + [64] * 4
        if packed_seq:
            self.n_blocks = len(self.data) // packed_seq
            self.n = self.n_blocks
        else:
            self.n = len(self.data) - seq - 2
        self.q = queue.Queue(maxsize=depth)
        self.stop_flag = False
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _scan_annex(self):
        """扫描 annex 目录，加载没加载过的 bin（块对齐检查）"""
        import glob as _glob
        import numpy as _np
        if not self.annex_dir or not os.path.isdir(self.annex_dir):
            return 0
        added = 0
        for f in sorted(_glob.glob(os.path.join(self.annex_dir, "*.bin"))):
            if f in [x[0] for x in self.annex_files]:
                continue
            size = os.path.getsize(f)
            blk = self.packed_seq or 1024
            if size % (blk * 2) != 0:
                print("   [annex] 跳过（未对齐）：%s" % os.path.basename(f), flush=True)
                continue
            arr = _np.memmap(f, dtype="uint16", mode="r")
            self.annex_files.append((f, arr, len(arr) // blk))
            added += 1
            print("   [annex] 加入 %s ｜ %d 块" % (os.path.basename(f), len(arr) // blk), flush=True)
        return added

    def _make(self):
        import torch as _t
        import numpy as _np
        if self.use_second and self.second is not None:
            nb_s, blk_s, arr_s = self.second
            b = _random.randrange(nb_s)
            seg = _np.asarray(arr_s[b * blk_s:(b + 1) * blk_s], dtype=_np.int64)
            xs_s = _t.from_numpy(seg[:-1]).unsqueeze(0).expand(self.bs, -1).clone()
            ys_s = _t.from_numpy(seg[1:]).unsqueeze(0).expand(self.bs, -1).clone()
            return xs_s, ys_s
        if self.use_replay and self.replay is not None:
            nb_r, blk_r, arr_r = self.replay
            b = _random.randrange(nb_r)
            seg = _np.asarray(arr_r[b * blk_r:(b + 1) * blk_r], dtype=_np.int64)
            xs_r = _t.from_numpy(seg[:-1]).unsqueeze(0).expand(self.bs, -1).clone()
            ys_r = _t.from_numpy(seg[1:]).unsqueeze(0).expand(self.bs, -1).clone()
            return xs_r, ys_r
        if self.packed_seq:
            import random as _random
            # 有 annex 时按块数加权抽样
            if self.annex_files:
                total_w = self.n_blocks + sum(x[2] for x in self.annex_files)
                r0 = _random.random() * total_w
                if r0 > self.n_blocks:
                    acc = self.n_blocks
                    for fpath, arr_f, nb_f in self.annex_files:
                        acc += nb_f
                        if r0 <= acc:
                            L = (self.packed_seq - 1)
                            bs_e = self.bs
                            b = _random.randrange(0, max(1, nb_f))
                            seg = arr_f[b * self.packed_seq:(b + 1) * self.packed_seq]
                            a3 = _np.asarray(seg, dtype=_np.int64)
                            xs3 = _t.from_numpy(a3[:-1]).unsqueeze(0).expand(bs_e, -1).clone()
                            ys3 = _t.from_numpy(a3[1:]).unsqueeze(0).expand(bs_e, -1).clone()
                            return xs3, ys3
            if self.alternate:
                self._alt_i += 1
                L = self.packed_seq if self._alt_i % 2 == 0 else _random.choice([64, 128, 256])
            else:
                L = _random.choice(self.lens) if self.multi_len else self.packed_seq
            L = min(L, self.packed_seq)
            # 短窗（<=256）优先用词典块（条目完整）
            if L in self.short_maps:
                arr_src = self.short_maps[L]
                nb2 = len(arr_src) // L
                bs_eff2 = max(1, 2048 // L)
                xs2 = _t.empty((bs_eff2, L - 1), dtype=_t.long)
                ys2 = _t.empty((bs_eff2, L - 1), dtype=_t.long)
                b2 = _t.randint(0, max(1, nb2 - 1), (bs_eff2,), generator=self.gen)
                for j, b in enumerate(b2.tolist()):
                    seg = arr_src[b * L:(b + 1) * L]
                    a2 = _np.asarray(seg, dtype=_np.int64)
                    xs2[j] = _t.from_numpy(a2[:-1])
                    ys2[j] = _t.from_numpy(a2[1:])
                return xs2, ys2
            if self.multi_len:
                bs_eff = max(1, 2048 // L)          # 每步约 4096 token，按长度自动调 batch
                xs = _t.empty((bs_eff, L), dtype=_t.long)
                ys = _t.empty((self.bs, L), dtype=_t.long)
                nb = len(self.data) // 1024
                bids = _t.randint(0, max(1, nb - 2), (bs_eff,), generator=self.gen)
                for j, b in enumerate(bids.tolist()):
                    seg = self.data[b * 1024:b * 1024 + L + 1]
                    arr = _np.asarray(seg, dtype=_np.int64).copy()
                    if len(arr) < L + 1:
                        arr = _np.pad(arr, (0, L + 1 - len(arr)), constant_values=0)
                    xs[j] = _t.from_numpy(arr[:L])
                    ys[j] = _t.from_numpy(arr[1:L + 1])
                return xs, ys
            xs = _t.empty((self.bs, self.packed_seq - 1), dtype=_t.long)
            ys = _t.empty((self.bs, self.packed_seq - 1), dtype=_t.long)
            bids = _t.randint(0, self.n - 1, (self.bs,), generator=self.gen)
            eos = 2 if len(self.data) > 2 else 0
            for j, b in enumerate(bids.tolist()):
                seg = self.data[b * self.packed_seq:(b + 1) * self.packed_seq]
                arr = _np.asarray(seg, dtype=_np.int64).copy()
                if self.cut_prob > 0 and _np.random.rand() < self.cut_prob:
                    cut = int(len(arr) * _np.random.uniform(0.5, 0.9))
                    arr[cut:] = eos          # 人为切断：后半段换成 EOS，让模型猜
                xs[j] = _t.from_numpy(arr[:-1])
                ys[j] = _t.from_numpy(arr[1:])
            return xs, ys
        idx = _t.randint(0, self.n, (self.bs,), generator=self.gen)
        xs = _t.empty((self.bs, self.seq), dtype=_t.long)
        ys = _t.empty((self.bs, self.seq), dtype=_t.long)
        for j, i in enumerate(idx.tolist()):
            seg = _t.from_numpy(self.data[i:i + self.seq + 1].astype("int64"))
            xs[j] = seg[:-1]
            ys[j] = seg[1:]
        return xs, ys

    def _worker(self):
        while not self.stop_flag:
            try:
                xs, ys = self._make()
                if self.device == "cuda":
                    xs = xs.pin_memory()
                    ys = ys.pin_memory()
                self.q.put((xs, ys))
            except Exception:
                break

    def next(self):
        xs, ys = self.q.get()
        if self.device == "cuda":
            xs = xs.to(self.device, non_blocking=True)
            ys = ys.to(self.device, non_blocking=True)
        return xs, ys

    def close(self):
        self.stop_flag = True


def get_batch(path, seq, bs, device, gen):
    data = torch.from_numpy(__import__("numpy").memmap(path, dtype="uint16", mode="r"))
    n = len(data) - seq - 1
    idx = torch.randint(0, n, (bs,), generator=gen)
    x = torch.stack([data[int(i):int(i) + seq].long() for i in idx])
    y = torch.stack([data[int(i) + 1:int(i) + 1 + seq].long() for i in idx])
    return x.to(device), y.to(device)


@torch.no_grad()
def eval_val(model, path, seq, bs, device, vocab, n_batches=10):
    """在验证集上算 loss（不参与训练）"""
    if not os.path.exists(path):
        return None
    data = torch.from_numpy(__import__("numpy").memmap(path, dtype="uint16", mode="r"))
    total, cnt = 0.0, 0
    for _ in range(n_batches):
        ix = torch.randint(0, len(data) - seq - 1, (bs,))
        x = torch.stack([data[i:i + seq].long() for i in ix]).to(device)
        y = torch.stack([data[i + 1:i + seq + 1].long() for i in ix]).to(device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, vocab), y.reshape(-1))
        total += loss.item()
        cnt += 1
    return total / max(1, cnt)


def make_model(smoke):
    if smoke:
        cfg = Config(vocab_size=3000, d_model=128, n_layers=3, n_heads=4, n_kv_heads=1,
                     n_experts=4, top_k=2, ffn_hidden=256, ple_dim=32, max_seq=256)
    else:
        cfg = Config()
    return cfg, MiniMoE(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--logit-chunk", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--data", default=os.path.join(HERE, "data", "train.bin"))
    ap.add_argument("--val", default="", help="验证集 bin（可选）")
    ap.add_argument("--packed-seq", type=int, default=0,
                    help="按块对齐采样，块大小（如 1024/4096）")
    ap.add_argument("--second-data", default="",
                    help="阶段切换后的主数据（先学 A 再学 B）")
    ap.add_argument("--switch-at", type=int, default=0)
    ap.add_argument("--replay-data", default="",
                    help="旧数据回放文件（防遗忘）")
    ap.add_argument("--replay-every", type=int, default=3000)
    ap.add_argument("--replay-steps", type=int, default=500)
    ap.add_argument("--annex-dir", default="",
                    help="热加载目录：每 1000 步扫一次 *.bin 自动加入")
    ap.add_argument("--short-dir", default="",
                    help="短窗词典块目录（cedict_blocks_<L>.bin）")
    ap.add_argument("--alternate", action="store_true",
                    help="大小块交替：奇偶步分别用 1024 与 64/128/256")
    ap.add_argument("--multi-len", action="store_true",
                    help="多尺度上下文采样（32–4096 混合）")
    ap.add_argument("--cut-prob", type=float, default=0.0,
                    help="随机切断概率（教模型猜后续），只影响训练样本")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--resume", default="")
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--log_every", type=int, default=20)
    args = ap.parse_args()

    if args.smoke:
        cfg, model = make_model(True)
    else:
        cfg, model = make_model(False)
        # 结构必须从 ckpt 读（PLE 扩容后默认 Config 对不上）
        if args.resume and os.path.exists(args.resume):
            _st = torch.load(args.resume, map_location="cpu", weights_only=False)
            changed = []
            for k, v in (_st.get("cfg") or {}).items():
                if hasattr(cfg, k) and getattr(cfg, k) != v:
                    setattr(cfg, k, v)
                    changed.append(k)
            if changed:
                print("   结构从 ckpt 读：%s" % ",".join(changed[:6]), flush=True)
                model = MiniMoE(cfg)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.dropout = args.dropout
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = args.dropout
    model = model.to(device)
    if device == "cuda":
        model = model.to(torch.bfloat16)   # 权重 bf16：8GB 装 1.5B 的唯一办法
    model.gradient_checkpointing = True
    print("   参数: %.0f M ｜ 设备: %s" % (count_params(model) / 1e6, device), flush=True)

    if args.resume and not os.path.exists(args.resume):
        raise SystemExit("   错误：--resume 指定的文件不存在：%s（拒绝从随机初始化开始）" % args.resume)
    if args.resume and os.path.exists(args.resume):
        st = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        start = st["step"]
        print("   续训：从 step %d" % start, flush=True)
    else:
        start = 0

    try:
        from transformers.optimization import Adafactor
        opt = Adafactor([p for p in model.parameters() if p.requires_grad],
                        lr=args.lr, scale_parameter=False, relative_step=False,
                        warmup_init=False, weight_decay=0.01)
        print("   优化器: Adafactor", flush=True)
    except Exception as e:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        print("   Adafactor 不可用(%s)，退回 AdamW" % str(e)[:40], flush=True)

    import math as _math

    def lr_lambda(step):
        # 线性 warmup 后接 cosine 衰减到 lr_min
        if step < args.warmup:
            return (step + 1) / max(1, args.warmup)
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        floor = args.lr_min / max(1e-12, args.lr)
        return floor + (1 - floor) * 0.5 * (1 + _math.cos(_math.pi * min(1.0, prog)))

    def set_lr(step):
        lr = args.lr * lr_lambda(step)
        for g in opt.param_groups:
            g["lr"] = lr
        return lr
    print("   学习率调度：warmup %d 步 → cosine 到 %.1e" % (args.warmup, args.lr_min), flush=True)

    gen = torch.Generator().manual_seed(1234)
    os.makedirs(CKPT_DIR, exist_ok=True)

    if args.smoke:
        # 冒烟不依赖真实数据：用随机 token 验证前向/反向/loss 下降
        t0 = time.time()
        for step in range(1, 61):
            x = torch.randint(0, cfg.vocab_size, (2, 128), device=device)
            y = torch.roll(x, -1, dims=1)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 10 == 0:
                print("   step %3d ｜ loss %.4f ｜ %.1fs" % (step, loss.item(), time.time() - t0), flush=True)
        torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": 60},
                   os.path.join(CKPT_DIR, "smoke.pt"))
        print("   冒烟完成，ckpt: ckpt/smoke.pt", flush=True)
        return

    if not os.path.exists(args.data):
        print("   缺数据文件：" + args.data + "（先跑 data_prep.py）")
        return

    prefetcher = BatchPrefetcher(args.data, args.seq, args.bs, device, gen,
                                 packed_seq=args.packed_seq, cut_prob=args.cut_prob,
                                 multi_len=args.multi_len, short_dir=args.short_dir or '',
                                 alternate=args.alternate, replay_data=args.replay_data or '',
                                 second_data=args.second_data or '',
                                 annex_dir=args.annex_dir or '')
    t0 = time.time()
    for step in range(start + 1, args.steps + 1):
        if step % 1000 == 0 and args.annex_dir:
            prefetcher._scan_annex()
        if step % 100 == 0:                      # 每 100 步才查一次（原来每步都开子进程）
            while gpu_busy_by_others():
                print("   显存被别处占用，暂停 60 秒等他自己让出来", flush=True)
                time.sleep(60)
        prefetcher.use_second = bool(args.switch_at) and step >= args.switch_at
        prefetcher.use_replay = bool(args.replay_data) and \
            ((step % max(1, args.replay_every)) < args.replay_steps)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(args.accum):
            x, y = prefetcher.next()
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                chunk = getattr(args, "logit_chunk", 0)
            if chunk and chunk > 0:
                hidden = checkpoint(model, x, use_reentrant=False, return_hidden=True)
                loss_total = 0.0
                for s in range(0, x.shape[1], chunk):
                    h = hidden[:, s:s + chunk]
                    tgt = y[:, s:s + chunk]
                    lg = model.head(h)
                    if cfg.logit_softcap > 0:
                        c = cfg.logit_softcap
                        lg = c * torch.tanh(lg / c)
                    loss_total = loss_total + F.cross_entropy(
                        lg.reshape(-1, cfg.vocab_size).float(), tgt.reshape(-1)) * (h.shape[1] / x.shape[1])
                loss = loss_total / args.accum
            else:
                logits = checkpoint(model, x, use_reentrant=False)
                loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.reshape(-1)) / args.accum
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        set_lr(step)
        if step % args.log_every == 0:
            print("   step %6d ｜ loss %.4f ｜ %.0fs" % (step, total, time.time() - t0), flush=True)
        if args.val and step % args.val_every == 0:
            model.eval()
            vl = eval_val(model, args.val, args.seq, args.bs, device, cfg.vocab_size)
            model.train()
            if vl is not None:
                print("   step %5d ｜ val loss %.4f" % (step, vl), flush=True)
        if step % args.save_every == 0:
            import shutil as _sh0
            _free = _sh0.disk_usage(CKPT_DIR).free / 1e9
            if _free < 3.0:
                print("   [警告] 磁盘不足（%.1f GB），跳过本次保存" % _free, flush=True)
                continue
            _tmp = os.path.join(CKPT_DIR, "last.pt.tmp")
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": step}, _tmp)
            os.replace(_tmp, os.path.join(CKPT_DIR, "last.pt"))   # 原子替换，避免半写坏文件
            # 每 3000 步另存一份供外部读取（外部只读 archive，不碰 last.pt）
            if step % 3000 == 0:
                import shutil as _sh
                _arch = os.path.join(CKPT_DIR, "archive")
                os.makedirs(_arch, exist_ok=True)
                _sh.copy2(os.path.join(CKPT_DIR, "last.pt"),
                          os.path.join(_arch, "step_%06d.pt" % step))
                print("   归档快照 ckpt/archive/step_%06d.pt" % step, flush=True)
                _archs = sorted(glob.glob(os.path.join(_arch, "step_*.pt")))
                for _old in _archs[:-2]:          # 只留最近 2 份
                    try:
                        os.remove(_old)
                        print("   清理旧归档 %s" % os.path.basename(_old), flush=True)
                    except Exception:
                        pass
            print("   存 ckpt step %d" % step, flush=True)


if __name__ == "__main__":
    main()
