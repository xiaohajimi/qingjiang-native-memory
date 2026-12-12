# -*- coding: utf-8 -*-
"""GPU/RAM 并发锁：同一时间只允许一个重任务

用法（在训练/评测/合并脚本开头）：
    from gpu_lock import acquire, release
    acquire("train")      # 拿不到就退出
    try: ...
    finally: release()

实现：在 ckpt/.gpu.lock 写 pid + 用途；进程不存在或超时（6 小时）就自动接管。
"""
import atexit
import io
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOCK = os.path.join(ROOT, "ckpt", ".gpu.lock")
STALE_SEC = 6 * 3600


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def acquire(tag="job", wait_sec=0):
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    t0 = time.time()
    while True:
        if os.path.exists(LOCK):
            try:
                info = io.open(LOCK, encoding="utf-8").read().strip().split("|")
                pid = int(info[0])
                ts = float(info[2]) if len(info) > 2 else 0
                stale = (not _alive(pid)) or (time.time() - ts > STALE_SEC)
            except Exception:
                stale = True
                pid = -1
            if not stale:
                if time.time() - t0 >= wait_sec:
                    print("   [GPU 锁] 已被 pid %d（%s）占用，本任务退出" %
                          (pid, info[1] if len(info) > 1 else "?"), flush=True)
                    sys.exit(3)
                time.sleep(10)
                continue
            print("   [GPU 锁] 接管过期锁（pid %s）" % pid, flush=True)
            try:
                os.remove(LOCK)
            except Exception:
                pass
        io.open(LOCK, "w", encoding="utf-8").write("%d|%s|%.0f" % (os.getpid(), tag, time.time()))
        atexit.register(release)
        print("   [GPU 锁] 已获取（%s）" % tag, flush=True)
        return True


def release():
    try:
        if os.path.exists(LOCK):
            info = io.open(LOCK, encoding="utf-8").read().strip().split("|")
            if int(info[0]) == os.getpid():
                os.remove(LOCK)
    except Exception:
        pass


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--status" in sys.argv:
        if os.path.exists(LOCK):
            print("   锁内容：", io.open(LOCK, encoding="utf-8").read().strip(), flush=True)
        else:
            print("   没有锁", flush=True)
    elif "--release" in sys.argv:
        os.remove(LOCK) if os.path.exists(LOCK) else None
        print("   已释放", flush=True)
