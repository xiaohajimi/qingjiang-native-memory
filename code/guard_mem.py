# -*- coding: utf-8 -*-
"""运行前的资源护栏：显存/内存必须留出总体的 5%

用法：
  from guard_mem import assert_headroom
  assert_headroom(vram_ratio=0.05, ram_ratio=0.05)   # 不满足直接抛错
或命令行：
  python guard_mem.py            # 打印当前余量
  python guard_mem.py --check    # 不足则退出码 1
"""
import argparse
import os
import sys

RESERVE_RATIO = 0.05      # 硬规矩：始终留 5%


def stats():
    out = {}
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            out["vram_free_gb"] = free / 1e9
            out["vram_total_gb"] = total / 1e9
            out["vram_free_ratio"] = free / total
    except Exception:
        pass
    try:
        import psutil
        vm = psutil.virtual_memory()
        out["ram_free_gb"] = vm.available / 1e9
        out["ram_total_gb"] = vm.total / 1e9
        out["ram_free_ratio"] = vm.available / vm.total
    except Exception:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        out["ram_free_gb"] = st.ullAvailPhys / 1e9
        out["ram_total_gb"] = st.ullTotalPhys / 1e9
        out["ram_free_ratio"] = st.ullAvailPhys / st.ullTotalPhys
    return out


def assert_headroom(vram_ratio=RESERVE_RATIO, ram_ratio=RESERVE_RATIO, hard=True):
    s = stats()
    bad = []
    if "vram_free_ratio" in s and s["vram_free_ratio"] < vram_ratio:
        bad.append("显存余量 %.1f%% < %.0f%%（空闲 %.2f/%.2f GB）" %
                   (s["vram_free_ratio"] * 100, vram_ratio * 100,
                    s["vram_free_gb"], s["vram_total_gb"]))
    if "ram_free_ratio" in s and s["ram_free_ratio"] < ram_ratio:
        bad.append("内存余量 %.1f%% < %.0f%%（可用 %.1f/%.1f GB）" %
                   (s["ram_free_ratio"] * 100, ram_ratio * 100,
                    s["ram_free_gb"], s["ram_total_gb"]))
    if bad:
        msg = "资源护栏：\n  " + "\n  ".join(bad)
        if hard:
            raise RuntimeError(msg + "\n（规矩：运行时始终留出总体 5% 的余量）")
        print("  [警告] " + msg, flush=True)
    return not bad, s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    ok, s = assert_headroom(hard=not a.check) if a.check else (None, stats())
    for k, v in stats().items():
        print("  %-16s %.2f" % (k, v), flush=True)
    if a.check and not ok:
        sys.exit(1)
