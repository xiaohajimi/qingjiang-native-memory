# 青鳉原生记忆本（QingJiang Native Memory Book）

给本地大模型（LM Studio / Ollama / llama.cpp，**文本/视觉等任一多模态模型通用**）加一个**可分层的长记忆**：模型主上下文不变，记忆放在显存/内存/磁盘三层，按需取用。

**实测**：同一套 5 题，带记忆 4/5，不带 0/5（gemma-4-E4B Q6K，官方 llama-server）。
**1 亿 token 记忆**：检索命中 4/5，查询延迟 1.25 秒。

## 它解决什么

```
普通模型：上下文用完就忘了
RAG 工具：要改客户端、要向量库、记忆和模型两张皮
本项目：两层文件（模型 + .qjmem）+ 一个网关，任何 OpenAI 兼容客户端都能用
```

## 结构

```
模型 gguf（不动）
qingjiang.mem / memory_10m.qjmem   记忆本（块文本 + 索引 + 时间戳）
mem_gateway.py                    网关（1235 → 转发到 LM Studio 1234，自动注入记忆）
```

三层额度（`config/memory_cfg.json`，热加载）：

| 层 | 内容 | 默认 |
|---|---|---|
| L0 显存 | 权重 + 32K 邻近 + 48K 相关 + 1GB 缓存 | 不进主上下文 |
| L1 内存 | 热块 LRU | 128 MB（可调 16 GB） |
| L2 磁盘 | 全量块文本 mmap | 1 GB ≈ 3 亿 token |

## 快速开始

```bash
pip install numpy tokenizers

# 1) 打包记忆本（从你已有的语料 .bin 生成 .qjmem）
python pack_mem.py --tokens 10000000 --out data/memory_10m.qjmem

# 2) 起网关（LM Studio 先开 Local Server，默认 1234）
python mem_gateway.py --mem data/memory_10m.qjmem --upstream http://127.0.0.1:1234 --port 1235

# 3) 客户端 base_url 改成 http://127.0.0.1:1235/v1
```

自动挂载（LM 起来后自动起网关）：

```bash
python mem_autostart.py --mem data/memory_10m.qjmem
```

## 行为

```
· 闲聊/常识 → 不检索，直接答
· 知识类问题 → 检索 top-k 块，预算 48KB，最多 3 轮
· 说"记住：xxx" → 写入 mem_extra.jsonl（下次打包并入）
· /health 看三层统计（L1 命中、L2 读取、L0 本轮块数）
```

## 实测（2026-12-12）

| 记忆规模 | .mem 大小 | 有记忆 | 无记忆 | 延迟 |
|---|---|---|---|---|
| 1M token | 5.4 MB | 4/5 | 0/5 | 0.98 秒 |
| 10M token | 54 MB | 4/5 | 1/5 | 0.55 秒 |
| 100M token | 537 MB | 4/5 | 0/5 | 1.25 秒 |

模型：Qwen2.5-VL-3B / gemma-4-E4B，均在**官方 llama.cpp**（未改一行 cpp）上验证。

## 已知限制（诚实说）

```
· 检索是词面哈希索引，不是语义向量：同义改写会漏
· 块一旦有噪声（表格/列表），模型容易答偏
· "记住：" 只写本地 jsonl，需要重新打包才进索引
· 不是"训进权重"，换机器带走的是两个文件（模型 + .mem）
```

## 文件

```
pack_mem.py        .qjmem 打包（header/meta/offsets/vindex/text）
mem_module.py      三层 MemBook（L0 记账 / L1 LRU / L2 mmap）
mem_gateway.py     OpenAI 兼容网关（自动注入）
mem_proxy.py       命令行测试（--ask / --bench / --chat）
mem_autostart.py   自动挂载守候
memory_cfg.json    热加载配置
```

## 协议

- `.qjmem`：64B header（`QJMEM1` + 版本 + 块数 + 块大小 + 索引维度 + meta 长度）+ JSON meta + int64 offsets + fp16 索引 + UTF-8 文本
- 检索：字 2-gram 哈希到 256 维，余弦相似度；预算内取块

## 许可

Apache-2.0

