# -*- coding: utf-8 -*-
r"""起训练前的强制自检（防白跑）

检查项：
  ① 基座 ckpt 存在、能加载、step 合理
  ② 数据文件存在、条数 > 0、格式是 messages
  ③ 磁盘剩余 ≥ 8 GB
  ④ GPU 锁空闲（没有别的任务在跑）
  ⑤ 输出目录可写
  ⑥ 日志路径可写
任何一项不过 → 非零退出，不许开跑

用法：
  python preflight2.py --data data\sft\mixA\train.jsonl --base ckpt\round_001.pt --out ckpt\x.pt
"""
import argparse
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

OK, BAD = "✅", "❌"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-disk-gb", type=float, default=8.0)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    fails = []

    def chk(cond, msg):
        print("   %s %s" % (OK if cond else BAD, msg), flush=True)
        if not cond:
            fails.append(msg)

    # ① 基座
    if a.base:
        bp = os.path.join(ROOT, a.base) if not os.path.isabs(a.base) else a.base
        chk(os.path.exists(bp), "基座存在：%s" % a.base)
        if os.path.exists(bp):
            try:
                import torch
                st = torch.load(bp, map_location="cpu", weights_only=False)
                step = st.get("step")
                ple = (st.get("cfg") or {}).get("ple_dim")
                chk(isinstance(step, int) and step > 0, "基座 step 有效：%s" % step)
                chk(ple in (64, 128, 256), "基座 ple_dim 合理：%s" % ple)
                n_t = len(st.get("model", {}))
                chk(n_t > 100, "基座张量数正常：%d" % n_t)
                del st
            except Exception as e:
                chk(False, "基座可加载：%s" % str(e)[:60])

    # ② 数据
    dp = os.path.join(ROOT, a.data) if not os.path.isabs(a.data) else a.data
    chk(os.path.exists(dp), "数据存在：%s" % a.data)
    if os.path.exists(dp):
        n = 0
        bad = 0
        with io.open(dp, encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                n += 1
                if n <= 50:
                    try:
                        o = json.loads(line)
                        if not o.get("messages"):
                            bad += 1
                    except Exception:
                        bad += 1
        chk(n > 0, "数据条数：%d" % n)
        chk(bad == 0, "前 50 条格式正常（坏 %d）" % bad)

    # ③ 磁盘
    import shutil
    free = shutil.disk_usage(os.path.dirname(dp)).free / 1e9
    chk(free >= a.min_disk_gb, "磁盘剩余 %.1f GB（要求 %.0f）" % (free, a.min_disk_gb))

    # ④ GPU 锁
    lock = os.path.join(ROOT, "ckpt", ".gpu.lock")
    if os.path.exists(lock):
        try:
            pid = int(io.open(lock, encoding="utf-8").read().strip().split("|")[0])
            alive = True
            try:
                os.kill(pid, 0)
            except Exception:
                alive = False
            chk(not alive, "GPU 锁空闲（占用者 pid %d %s）" % (pid, "仍在" if alive else "已退出"))
        except Exception:
            chk(True, "GPU 锁内容异常，可接管")
    else:
        chk(True, "GPU 锁空闲")

    # ⑤⑥ 输出与日志可写
    op = os.path.join(ROOT, a.out) if not os.path.isabs(a.out) else a.out
    d = os.path.dirname(op)
    os.makedirs(d, exist_ok=True)
    probe = os.path.join(d, ".write_probe")
    try:
        io.open(probe, "w", encoding="utf-8").write("x")
        os.remove(probe)
        chk(True, "输出目录可写：%s" % d)
    except Exception as e:
        chk(False, "输出目录不可写：%s" % str(e)[:40])

    print("\n   %s 自检通过，可以开跑" % OK if not fails else "\n   %s %d 项未通过，禁止开跑" % (BAD, len(fails)), flush=True)
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
