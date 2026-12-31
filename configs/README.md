# configs

ini 文件直接抄进 `<engine_dir>\configs\`；相对路径（`models/...`）相对 `<engine_dir>`。
所有配置都是参考机（RTX 5060 Laptop 8GB / 24GB RAM / i7-13700HX）的口径。

## 交付档

| 文件 | 上下文 | 用途 |
|---|---|---|
| `qwen4-8gb-final.ini` | 32K | **日常推荐**：IQ3_S + IQ4_NL 表 + chunk 128 + dflash2 7@0.6 + prefix 开 |
| `qwen4-8gb-final-long.ini` | 32K | 长 prompt：chunk 1024（prefill ~3.4k tok/s） |
| `qwen4-8gb-final-iq2s.ini` | 32K | 速度档：IQ2_S 模型，+25% decode，稳门 ΔNLL +0.0256 |
| `qwen4-8gb-128k-idxint8.ini` | 128K | **128K 推荐**：`qsa-indexer-dtype = int8`，decode 87.7 |
| `qwen4-8gb-128k-quasar.ini` | 128K | 研究档：QUASAR IQ2_S 是 QAT 专化件，不作质量推荐（见 docs/results.md §4.3 更正） |
| `qwen4-8gb-128k.ini` | 128K | 128K 对照（无 idxint8），decode ~79 |

### Heretic v3 档（需引擎 2026-12-28.13+）

| 文件 | 上下文 | 用途 |
|---|---|---|
| `qwen4-8gb-heretic3.ini` | 32K | Heretic v3 日常：chunk 128 + dflash2 7@0.6 |
| `qwen4-8gb-heretic3-64k.ini` | 64K | Heretic v3 长文：chunk 1024 + qsa-indexer int8 |
| `qwen4-8gb-heretic3-128k.ini` | 128K | Heretic v3 128K：chunk 1024 + qsa-indexer int8 |

## 扫描 / 对比档（被 `tools/jobs/` 引用）

| 文件 | 说明 |
|---|---|
| `qwen4-8gb-a.ini` | B1 起点：无 spec、`no-prefix-reuse = true`（所有扫描的基线） |
| `qwen4-8gb-a-prefix.ini` | 同 a 但 prefix 开（prefix 对照） |
| `qwen4-8gb-iq2s.ini` / `qwen4-8gb-xxsu.ini` / `qwen4-8gb-q8t.ini` | 32K 模型/表对比 |
| `qwen4-8gb-128k-iq2s.ini` / `qwen4-8gb-128k-xxsu.ini` / `qwen4-8gb-128k-swift.ini` | 128K 模型对比 |

## 关键键（详见 docs/deployment.md §5）

```
max-context / kv-capacity   32768 或 131072
kv-dtype                    int8
expert-residency            host
embedding-residency         host（Heretic v3 档：token 嵌入表放主机内存）
expert-cpu-threads          12
prefill-chunk               128（对话）/ 1024（长文）
spec                        dflash2
draft-tokens                7
draft-min-p                 0.6
qsa-indexer-dtype           int8（仅 128K 档）
```
