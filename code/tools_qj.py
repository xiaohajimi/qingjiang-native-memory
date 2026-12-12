# -*- coding: utf-8 -*-
"""青鳉的工具箱（用什么）+ 调用格式（怎么用）

格式（纯文本标记，不依赖特殊 token）：
  模型输出：
    【工具】calc
    【参数】{"expr": "123*456"}
  框架执行后回灌：
    【工具结果】56088
  模型继续输出最终答案。

工具清单（what）：
  calc(expr)            四则/幂/开方，AST 安全求值
  python(code)          受限执行（超时 3 秒，无网络，无文件写）
  memory_add(text)      写入记忆本（带时间戳）
  memory_search(query)  检索记忆本
  time()                当前时间
"""
import ast
import io
import json
import math
import operator as op
import os
import re
import sys
import time

TOOL_CALL_RE = re.compile(r"【工具】\s*(\w+)\s*\n?【参数】\s*(\{.*?\})", re.S)
TOOL_RESULT_PREFIX = "【工具结果】"

# ---------------------------------------------------------------- calc
_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Pow: op.pow, ast.USub: op.neg, ast.Mod: op.mod, ast.FloorDiv: op.floordiv}
_FUNCS = {"sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp,
          "sin": math.sin, "cos": math.cos, "tan": math.tan, "fabs": math.fabs,
          "floor": math.floor, "ceil": math.ceil, "abs": abs, "round": round, "pi": math.pi, "e": math.e}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _FUNCS:
        return _FUNCS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("不支持的表达式")


def tool_calc(args):
    expr = str(args.get("expr", "")).strip().replace("×", "*").replace("÷", "/").replace("^", "**")
    return _eval(ast.parse(expr, mode="eval"))


# ---------------------------------------------------------------- python
def tool_python(args):
    code = args.get("code", "")
    if len(code) > 4000:
        return "代码过长"
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from sandbox import run_python
        return run_python(code)
    except Exception as e:
        return "沙盒不可用：%s" % str(e)[:80]
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        p = f.name
    try:
        r = subprocess.run([sys.executable, "-I", p], capture_output=True, text=True, timeout=3)
        out = (r.stdout or "").strip() or (r.stderr or "").strip()
        return out[:800] if out else "(无输出)"
    except subprocess.TimeoutExpired:
        return "超时（>3s）"
    finally:
        try:
            os.unlink(p)
        except Exception:
            pass


# ---------------------------------------------------------------- memory
_MEM = None


def _mem():
    global _MEM
    if _MEM is None:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from memory_qj import MemoryStore
        _MEM = MemoryStore(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        "data", "memory_agent"))
    return _MEM


def tool_memory_add(args):
    text = str(args.get("text", "")).strip()
    if not text:
        return "空内容"
    store = _mem()
    bid = "bj-%s-%04d" % (time.strftime("%Y%m%d"), store.manifest["blocks"] + 1)
    store.put(bid, list(text.encode("utf-8")[:1000]), time.strftime("%Y-%m-%d %H:%M"),
              1, ["手动"], "tool", "zh")
    return "已记住 %s（%d 字）" % (bid, len(text))


def tool_memory_search(args):
    return "（检索需索引，暂返回提示）请先用 indexer 建索引"


# ---------------------------------------------------------------- time
def tool_time(args):
    return time.strftime("%Y-%m-%d %H:%M:%S")


TOOLS = {
    "calc": {"fn": tool_calc, "desc": "计算算式，参数 {\"expr\": \"表达式\"}"},
    "python": {"fn": tool_python, "desc": "执行 Python，参数 {\"code\": \"代码\"}"},
    "memory_add": {"fn": tool_memory_add, "desc": "写入记忆，参数 {\"text\": \"内容\"}"},
    "time": {"fn": tool_time, "desc": "当前时间，参数 {}"},
}


def run_tool(name, args):
    if name not in TOOLS:
        return "未知工具：%s" % name
    try:
        return str(TOOLS[name]["fn"](args))
    except Exception as e:
        return "工具出错：%s" % str(e)[:120]


def parse_calls(text):
    return [(m.group(1), json.loads(m.group(2))) for m in TOOL_CALL_RE.finditer(text)]


def tool_prompt():
    lines = ["可用工具："]
    for k, v in TOOLS.items():
        lines.append("  %s：%s" % (k, v["desc"]))
    return "\n".join(lines)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(tool_prompt(), flush=True)
    for name, args in [("calc", {"expr": "83*84"}), ("calc", {"expr": "sqrt(2)*3"}),
                       ("python", {"code": "print(sum(range(1,101)))"}), ("time", {})]:
        print("  %s(%s) → %s" % (name, args, run_tool(name, args)), flush=True)
    demo = '【工具】calc\n【参数】{"expr": "123*456"}'
    print("  解析示例：", parse_calls(demo), flush=True)
