# -*- coding: utf-8 -*-
"""mem 自动挂载守候：检测 LM Studio 服务起来后，自动启动记忆本网关

逻辑：
  每 5 秒探测 http://127.0.0.1:1234/v1/models
    起来了 && 网关 1235 没在跑 → 启动网关
    服务关了 → 网关保留（不折腾），下次起来继续用

用法：
  python mem_autostart.py            # 前台守候（Ctrl+C 退出）
  python mem_autostart.py --once     # 只检查一次
启动后客户端把 base_url 改成 http://127.0.0.1:1235/v1 即可
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
GW_PORT = 1235
LM_PORT = 1234


def lm_up(port=LM_PORT):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % port, timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def gw_up(port=GW_PORT):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def start_gateway(mem, mem_tokens, topk):
    args = [PY, "-u", os.path.join(HERE, "mem_gateway.py"),
            "--mem", mem, "--upstream", "http://127.0.0.1:%d" % LM_PORT,
            "--port", str(GW_PORT), "--mem-tokens", str(mem_tokens), "--topk", str(topk)]
    log = os.path.join(ROOT, "..", "..", "日志", "mem_gateway.log")
    log = os.path.abspath(log)
    os.makedirs(os.path.dirname(log), exist_ok=True)
    p = subprocess.Popen(args, stdout=open(log, "ab"), stderr=subprocess.STDOUT,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    print("  已启动网关 PID %d（日志 %s）" % (p.pid, log), flush=True)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem", default=os.path.join(ROOT, "data", "memory_10m.qjmem"))
    ap.add_argument("--mem-tokens", type=int, default=4800)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=5)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("  mem 自动挂载守候：LM %d → 网关 %d" % (LM_PORT, GW_PORT), flush=True)
    while True:
        up = lm_up()
        if up and not gw_up():
            print("  [%s] 检测到 LM Studio 服务，启动网关" % time.strftime("%H:%M:%S"), flush=True)
            start_gateway(a.mem, a.mem_tokens, a.topk)
            time.sleep(6)
            print("  网关状态：%s" % ("就绪" if gw_up() else "启动失败（看日志）"), flush=True)
        if a.once:
            print("  LM 服务：%s ｜ 网关：%s" % ("在线" if up else "离线",
                                                 "在线" if gw_up() else "离线"), flush=True)
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
