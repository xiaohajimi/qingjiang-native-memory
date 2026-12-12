# -*- coding: utf-8 -*-
"""工具沙盒：让模型跑代码时不能自杀、不能乱改文件、不能联网

三层防护：
  ① AST 静态检查：黑名单模块/函数、绝对路径、上级目录、写文件到沙盒外
  ② 运行隔离：独立临时目录为 cwd，清理环境变量，超时 3 秒，输出截断
  ③ 审计日志：每次调用写 sandbox_audit.jsonl（含时间、代码、结果、拒绝原因）

用法：
  from sandbox import check_code, run_python
  ok, why = check_code(code)
  out = run_python(code)
"""
import ast
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

AUDIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", "sandbox_audit.jsonl")

# 完全禁止的模块（能碰文件系统/网络/进程/系统）
BANNED_MODULES = {
    "os", "sys", "subprocess", "shutil", "socket", "ctypes", "importlib",
    "builtins", "pathlib", "glob", "tempfile", "multiprocessing", "threading",
    "signal", "resource", "platform", "getpass", "pickle", "marshal",
    "urllib", "http", "requests", "ftplib", "smtplib", "telnetlib",
    "pty", "fcntl", "mmap", "sqlite3", "winreg", "msvcrt",
}
# 允许的模块（纯计算）
ALLOWED_MODULES = {
    "math", "cmath", "random", "statistics", "fractions", "decimal",
    "itertools", "functools", "collections", "re", "string", "datetime",
    "json", "heapq", "bisect", "copy", "typing", "dataclasses",
    "operator", "numbers", "time",
}
# 禁止的内置函数（能读写文件/执行代码/反射）
BANNED_BUILTINS = {
    "open", "exec", "eval", "compile", "input", "__import__", "globals",
    "locals", "vars", "getattr", "setattr", "delattr", "dir", "help",
    "memoryview", "breakpoint", "exit", "quit",
}
# 允许的路径前缀（沙盒目录内）
SANDBOX_ROOT = os.path.join(tempfile.gettempdir(), "qingjiang_sandbox")


def _audit(rec):
    try:
        os.makedirs(os.path.dirname(AUDIT), exist_ok=True)
        rec["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with io.open(AUDIT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def check_code(code):
    """静态检查：返回 (ok, 原因)"""
    if len(code) > 4000:
        return False, "代码过长（>4000 字符）"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, "语法错误：%s" % str(e)[:80]
    for node in ast.walk(tree):
        # 导入检查
        if isinstance(node, ast.Import):
            for n in node.names:
                top = n.name.split(".")[0]
                if top in BANNED_MODULES:
                    return False, "禁止导入模块：%s" % top
                if top not in ALLOWED_MODULES:
                    return False, "未在允许列表的模块：%s" % top
        if isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top in BANNED_MODULES:
                return False, "禁止导入模块：%s" % top
            if top and top not in ALLOWED_MODULES:
                return False, "未在允许列表的模块：%s" % top
        # 内置函数检查
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BANNED_BUILTINS:
                return False, "禁止调用：%s()" % node.func.id
        # 属性访问检查（obj.system / obj.remove 之类）
        if isinstance(node, ast.Attribute):
            if node.attr in {"system", "popen", "remove", "unlink", "rmdir",
                             "rmtree", "rename", "replace", "chmod", "chown",
                             "kill", "terminate", "write", "writelines"}:
                return False, "禁止调用方法：.%s" % node.attr
        # 字符串里的绝对路径 / 上级目录
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value
            if ".." in s and ("/" in s or "\\" in s):
                return False, "禁止使用上级目录路径：%s" % s[:40]
            if len(s) > 1 and s[1] == ":" and s[0].isalpha():
                return False, "禁止使用绝对路径：%s" % s[:40]
    return True, ""


def run_python(code, timeout=3):
    """在沙盒目录里执行（已通过静态检查）"""
    ok, why = check_code(code)
    if not ok:
        _audit({"kind": "python", "code": code[:500], "result": "REJECT", "why": why})
        return "沙盒拒绝：%s" % why
    os.makedirs(SANDBOX_ROOT, exist_ok=True)
    work = tempfile.mkdtemp(dir=SANDBOX_ROOT)
    path = os.path.join(work, "main.py")
    with io.open(path, "w", encoding="utf-8") as f:
        f.write(code)
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8",
           "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": work, "TEMP": work, "TMP": work}
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "-I", "-S", path], capture_output=True,
                           text=True, timeout=timeout, cwd=work, env=env)
        out = (r.stdout or "").strip() or (r.stderr or "").strip()
        out = out[:800] if out else "(无输出)"
        _audit({"kind": "python", "code": code[:500], "result": "OK",
                "seconds": round(time.time() - t0, 2), "out": out[:300]})
        return out
    except subprocess.TimeoutExpired:
        _audit({"kind": "python", "code": code[:500], "result": "TIMEOUT"})
        return "沙盒超时（>%s 秒）" % timeout
    except Exception as e:
        _audit({"kind": "python", "code": code[:500], "result": "ERROR", "why": str(e)[:100]})
        return "沙盒出错：%s" % str(e)[:120]
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = [
        ("print(1+1)", True),
        ("import os\nos.remove('C:/Windows/System32/x.dll')", False),
        ("open('D:/大肥鱼专用/x.txt','w').write('hi')", False),
        ("import math\nprint(math.sqrt(2))", True),
        ("import subprocess\nsubprocess.run(['calc'])", False),
        ("x = [1,2,3]\nprint(sum(x))", True),
    ]
    for code, expect in tests:
        ok, why = check_code(code)
        flag = "✅" if ok == expect else "❌"
        print("  %s %-50s → %s %s" % (flag, code.replace("\n", " | ")[:50],
                                      "放行" if ok else "拒绝", why[:40]), flush=True)
    print("  运行示例：", run_python("import math\nprint(round(math.sqrt(2)*3, 2))"), flush=True)
