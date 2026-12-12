# -*- coding: utf-8 -*-
"""记忆本网关：LM Studio / 任意 OpenAI 兼容服务前挂一层

作用（按大肥鱼要求）：
  ① LM 启动主体模型时，网关自动挂上 mem（主模型 3.2K 上下文 + mem 4.8K 关联上下文）
  ② 按内容决定是否启用记忆（闲聊不检索，知识类才检索）
  ③ 支持"存储/调整"：以"记住：..."开头的消息会写进 .mem
  ④ 全程 OpenAI 兼容，客户端只改端口（1235 → 转发到 LM 的 1234）

用法：
  python mem_gateway.py --mem data/memory_10m.qjmem --upstream http://127.0.0.1:1234 --port 1235
  # 客户端 base_url 填 http://127.0.0.1:1235/v1

参数：
  --main-ctx 3200     主模型上下文（只记录用，不硬限制）
  --mem-tokens 4800   mem 提供的关联上下文预算（token，≈1.5 字/token）
  --topk 6            检索块数上限
  --always            每条都检索（默认按内容判断）
"""
import argparse
import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mem_module import MemBook  # noqa: E402

# 需要查资料的问题特征
NEED_PAT = re.compile(
    r"(什么|是谁|哪年|哪个|多少|多远|多大|哪里|在哪|如何|为什么|怎么|介绍|"
    r"定义|含义|区别|原因|历史|什么时候|列出|举例|根据|资料|文档|记录)")
CHITCHAT_PAT = re.compile(r"^(你好|hi|hello|在吗|谢谢|早上好|晚上好|晚安|再见|哈哈|嗯|好)$", re.I)


class Gateway:
    def __init__(self, mem_path, upstream, mem_tokens=4800, topk=6, always=False,
                 main_ctx=3200, l1_mb=128):
        self.book = MemBook(mem_path, l1_budget_mb=l1_mb)
        self.upstream = upstream.rstrip("/")
        self.mem_chars = int(mem_tokens * 1.5)      # 中文约 1.5 字/token
        self.topk = topk
        self.always = always
        self.main_ctx = main_ctx
        self.st = {"requests": 0, "with_mem": 0, "skipped": 0, "stored": 0, "errors": 0}

    def need_memory(self, text):
        if self.always:
            return True
        t = text.strip()
        # 去掉标点和空白后再判断
        core = re.sub(r"[\s，。！？、,.!?~～…]+", "", t)
        if not core:
            return False
        if len(core) <= 8 and CHITCHAT_PAT.match(core):
            return False
        # 短句（≤6 字）且没有疑问/知识特征 → 不检索
        if len(core) <= 6 and not NEED_PAT.search(core):
            return False
        return bool(NEED_PAT.search(t))

    def store(self, text):
        """把内容追加进 .mem（重建到临时文件后替换）"""
        # 简化实现：追加到同目录的 extra.jsonl，下次打包时并入
        p = os.path.join(os.path.dirname(self.book.path), "mem_extra.jsonl")
        rec = {"text": text, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        with io.open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.st["stored"] += 1

    MIN_SCORE = 0.30

    def build_context(self, query):
        hits = self.book.retrieve(query, budget_kb=self.mem_chars / 1024,
                                  topk=self.topk, max_rounds=3)
        # 相似度太低 → 当作没有相关资料（避免塞无关内容）
        hits = [h for h in hits if h[1] >= self.MIN_SCORE]
        if not hits:
            return "", []
        ctx = "\n\n".join("【记忆块 %d｜相似度 %.2f】%s" % (i, s, t) for i, s, t in hits)
        return ctx, hits

    def forward(self, path, payload, headers):
        url = self.upstream + path
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"},
                                     method="POST")
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.read().decode("utf-8"), r.status

    def process_chat(self, payload):
        msgs = payload.get("messages") or []
        user_txt = ""
        for m in reversed(msgs):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    user_txt = c
                elif isinstance(c, list):
                    user_txt = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
                break
        self.st["requests"] += 1
        # 存储指令
        m_store = re.match(r"^\s*(记住|存一下|记下)[:：]\s*(.+)$", user_txt, re.S)
        if m_store:
            self.store(m_store.group(2).strip())
            msgs = msgs + [{"role": "assistant", "content": "已记住。"}]
            payload["messages"] = msgs
            return payload, 0
        if not self.need_memory(user_txt):
            self.st["skipped"] += 1
            return payload, 0
        ctx, hits = self.build_context(user_txt)
        if not ctx:
            self.st["skipped"] += 1
            return payload, 0
        self.st["with_mem"] += 1
        sys_msg = {"role": "system",
                   "content": ("以下是从记忆本检索到的资料，回答时优先依据它；"
                               "资料里没有就说没有，不要编造。\n\n" + ctx)}
        payload["messages"] = [sys_msg] + msgs
        return payload, len(hits)


def make_handler(gw):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code, body, ctype="application/json"):
            b = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path in ("/health", "/v1/health"):
                return self._send(200, json.dumps({"status": "ok", "stats": gw.st,
                                                   "mem": gw.book.stats()}, ensure_ascii=False))
            try:
                with urllib.request.urlopen(gw.upstream + self.path, timeout=60) as r:
                    return self._send(r.status, r.read(), r.headers.get("Content-Type", "application/json"))
            except Exception as e:
                return self._send(502, json.dumps({"error": str(e)}))

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b"{}"
            try:
                payload = json.loads(body.decode("utf-8", "ignore") or "{}")
            except Exception:
                return self._send(400, json.dumps({"error": "bad json"}))
            t0 = time.time()
            nb = 0
            try:
                if self.path.startswith("/v1/chat/completions"):
                    payload, nb = gw.process_chat(payload)
                out, code = gw.forward(self.path, payload, self.headers)
                sys.stderr.write("  [网关] %s ｜ 注入 %d 块 ｜ %.2f 秒\n" % (
                    "chat" if nb else "pass", nb, time.time() - t0))
                sys.stderr.flush()
                return self._send(code, out)
            except Exception as e:
                gw.st["errors"] += 1
                return self._send(500, json.dumps({"error": str(e)}))

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem", default=os.path.join(ROOT, "data", "memory_10m.qjmem"))
    ap.add_argument("--upstream", default="http://127.0.0.1:1234")
    ap.add_argument("--port", type=int, default=1235)
    ap.add_argument("--mem-tokens", type=int, default=4800)
    ap.add_argument("--main-ctx", type=int, default=3200)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--l1-mb", type=int, default=128)
    ap.add_argument("--always", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    gw = Gateway(a.mem, a.upstream, a.mem_tokens, a.topk, a.always, a.main_ctx, a.l1_mb)
    print("  记忆本网关启动：http://127.0.0.1:%d → %s" % (a.port, a.upstream), flush=True)
    print("  主模型上下文 %d token ｜ mem 关联上下文 %d token（≈%d 字）｜ topk %d" %
          (a.main_ctx, a.mem_tokens, gw.mem_chars, a.topk), flush=True)
    print("  客户端 base_url 填：http://127.0.0.1:%d/v1" % a.port, flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(gw))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n  退出。统计：", gw.st, flush=True)


if __name__ == "__main__":
    main()
