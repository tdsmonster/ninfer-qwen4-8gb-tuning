# 实测数据

参考机：i7-13700HX / RTX 5060 Laptop 8GB (sm_120) / 24GB RAM / Win11 / 驱动 621.47
引擎：`ninfer-serve 2026-12-27.9+b250172`（iamwavecut/ninfer-all）
除非特别注明：greedy（`temperature=0`），三个固定 prompt（code / zh_chat / digits），max_tokens 512，n≥3 取中位。

## 1. 32K 主结果

| 配置 | code | zh_chat | digits |
|---|---:|---:|---:|
| Strata 0.1.79（换引擎前） | 53.8 | 46.5 | 90.7 |
| NInfer 首跑（上游 8GB recipe） | 72.1 | 64.0 | 135.3 |
| **final · 冷**（`qwen4-8gb-final.ini`） | **111.1** | **81.0** | **196.8** |
| **final · 热**（prefix 命中） | **126.4** | **81.6** | **194.4** |

相对 Strata：冷 ×2.07 / ×1.74 / ×2.17。相对 NInfer 首跑：冷 +54% / +27% / +46%。

## 2. 扫描表

### B1（21 配置，节选）

| 配置 | code | zh | digits |
|---|---:|---:|---:|
| base（auto MTP 6@0.9 + lookup8） | 73.0 | 62.5 | 134.5 |
| dflash2 4@0.7 | 96.1 | 74.3 | 152.5 |
| dflash2 6@0.6 | 97.7 | 74.6 | 164.3 |
| mtp 7@0.9 | 77.6 | 63.2 | 137.4 |
| spec none | 53.3 | 51.9 | 58.5 |
| threads 16 | 46.1 | 41.5 | 88.6 |
| cache 1024 | 64.0 | 52.7 | 107.8 |
| chunk 512 | 74.0 | 65.6 | 131.0 |
| chunk 2048 | 72.8 | 60.5 | 128.7 |

### B4（chunk，底层 dflash2 7@0.6）

| chunk | code | zh | digits |
|---|---:|---:|---:|
| 1024 | 97.3–99.8 | 72.6–75.2 | 167.8–170.6 |
| 512 | 100.9–101.2 | 75.6–76.7 | 173.2–178.5 |
| 256 | 104.8–106.9 | 78.2–79.8 | 189.1–189.4 |
| **128** | **110.9–111.1** | **81.0–81.7** | **195.0–203.8** |

### B6（模型/表，chunk 128，no-prefix）

| 模型/表 | code | zh | digits | 稳门 ΔNLL |
|---|---:|---:|---:|---:|
| IQ3_S + IQ4_NL | 108.3–110.9 | 79.7–81.7 | 193.5–199.6 | 0 |
| IQ3_S + Q8_0 表 | 111.3–115.6 | 80.3–80.9 | 198.8–203.2 | −0.0008 |
| IQ3_XXS-Uncensored | 116.9–123.1 | 83.4–84.1 | 205.3–207.4 | +0.0161 |
| IQ2_S | 136.3–140.0 | 92.2–92.6 | 240.2–243.9 | +0.0256 |

### warm A/B（prefix 命中）

| 配置 | code | zh | digits |
|---|---:|---:|---:|
| Q8_0 表 + chunk128 | 107.1 | 78.2 | 201.3 |
| IQ4_NL 表 + chunk128（= final） | 126.4 | 81.6 | 194.4 |
| Q8_0 表 + chunk1024 | 96.0 | 71.5 | 175.8 |

### 被否：expert-route-bias

| 配置 | code | zh | digits | 稳门 NLL |
|---|---:|---:|---:|---:|
| `--expert-route-bias 0.1` | 289.5 | 236.1 | 224.1 | 3.651（基线 1.5658，+2.09） |

## 3. 质量门

| 门 | 规模 | 基线 mean_nll | ppl | 耗时 |
|---|---:|---:|---:|---:|
| gate-quick（1m --quick） | 261,161 tok | 1.551582 | 4.7189 | 252 s |
| gate-steady（zh+code） | 130,855 tok | 1.565831 | 4.7867 | 135 s |

| 变体 | 稳门 ΔNLL |
|---|---:|
| Q8_0 ngram 表 | −0.0008 |
| no-gdn-state-fp16 | −0.0013 |
| kv rk4v4 | +0.0017 |
| IQ3_XXS-Uncensored | +0.0161 |
| GSQ-RCO IQ2_S | +0.0256 |
| expert-route-bias 0.1 | +2.085 |
| lm-head-q6 / mlp-a8 | ≈0 |

## 4. 128K 上下文

### 4.1 内存（128K 配置启动日志）

- `weights ready | 15.5 GiB | 7.9s`；`engine ready | total 11.3s | weights 3.01 GiB`
- `capacity | KV 131,072 tokens, int8, explicit | runtime 1.35 GiB | free 385.0 MiB`
- `sparse-attention KV in pinned host memory (1320 MiB), 330 MiB of its blocks on the device (32768 positions a layer)`
- `expert cache 2057.5 MiB (elastic 982.0 MiB, workspace loans 1075.5 MiB)`
- `context cache | host images 1.43 GiB ... prefix cache file off`
- nvidia-smi：启动后 7,079 / 8,151 MiB；128,676-token prefill 中 7,077 MiB（util 100%）；杀进程后 328 MiB

### 4.2 速度（118,864 token prompt）

| 运行 | 配置 | 冷 TTFT (s) | decode 样本 | 中位 |
|---|---|---:|---|---:|
| k3 | int8 基线 | 43.92 | 77.3 / 80.5 / 80.1 | 80.1 |
| k5 | int8 复测 | 42.85 | 76.9 / 80.8 / 80.8 | 80.8 |
| k4 | int8 复测 | 43.75 | 74.0 / 78.0 / 81.6 | 78.0 |
| k3 | int8 + `qsa-indexer-dtype int8` | 43.25 | 83.3 / 89.8 / 87.7 | **87.7** |
| k3 | int8 + `qsa-indexer-dtype bf16` | 43.82 | 81.6 / 79.5 / 84.9 | 81.6 |
| k3 | `kv-dtype rk4v4` | 49.37 | 76.9 / 79.0 / 81.6 | 79.0 |
| k2 | `kv-dtype rk8v4`（单次） | 54.07 | 73.2 | 73.2 |
| k2 | `kv-resident 16384`（单次） | 42.97 | 78.1 | 78.1 |
| k2 | `kv-resident 65536`（单次） | 43.39 | 71.0 | 71.0 |

- 冷 prefill 13 次观测里 10 次在 42.85–43.92 s → **118,864 token ≈ 43 s ≈ 2.76k tok/s**
- 热前缀命中 TTFT **0.09–0.14 s**（n=37）
- 顶满：128,676 token（98.2% of 131,072）prefill 46.16 s / 2,788 tok/s（复测 46.09 s / 2,792）

### 4.3 128K PPL（单窗口 `--context 131072 --stride 65536`，118,841 tok，wikipedia_en）

| 变体 | mean_nll | Δ |
|---|---:|---:|
| IQ3_S int8 基线 | 1.875447 | — |
| IQ3_S + idx int8 | 1.875575 | +0.00013 |
| IQ3_S + idx bf16 | 1.875847 | +0.00040 |
| IQ3_S rk4v4 | 1.876922 | +0.00147 |
| Swift IQ3_XXS | 1.875344 | −0.00010 |
| IQ3_XXS-Uncensored | 1.888045 | +0.01260 |
| GSQ-RCO IQ2_S | 1.891791 | +0.01634 |
| **QUASAR IQ2_S** | **1.815277** | **−0.06017** |

### 4.4 4K 质量门（130,855 tok 稳门）

| 模型 | mean_nll | Δ vs IQ3_S |
|---|---:|---:|
| IQ3_S | 1.565831 | — |
| IQ3_S + idx int8 | 1.564843 | −0.00099 |
| QUASAR IQ2_S | **1.531040** | **−0.03479** |
| Swift IQ3_XXS | 1.572649 | +0.00682 |
| IQ3_XXS-Uncensored | 1.581979 | +0.01615 |
| GSQ-RCO IQ2_S | 1.591480 | +0.02565 |

### 4.5 128K 召回（10 题，needle，`enable_thinking=false`）

| 模型 | 通过 | 失败题 |
|---|---:|---|
| IQ3_S | 9/10 | multicode-one-B7 → 4HGC-MPD5 |
| IQ3_XXS-U | 9/10 | multicode-one-B7 → 4HGC-MPD5 |
| GSQ-RCO IQ2_S | 9/10 | multicode-one-B7 → 4HGC-MPD5 |
| Swift IQ3_XXS | 9/10 | multicode-one-B7 → 4HGC-MPD5 |
| QUASAR IQ2_S | **10/10** | — |
| IQ3_S + idx int8 | 9/10 | multicode-one-B7 → 4HGC-MPD5 |
| data2（seed 777）IQ3_S + idx int8 | **10/10** | — |
| data2 QUASAR IQ2_S | **10/10** | — |

`multicode-one-B7` 问 Reference list B 第 7 项（正确 NE52-TVBQ），4 个模型都答第 5 项——是数序号的硬题，8K/30K 也一样错。128K prompt_tokens 118,914–119,144。

### 4.6 上下文阶梯（IQ3_S，同 seed 同套题）

| 上下文 | prompt_tokens | 通过 | 平均单题 | 失败 |
|---|---:|---:|---:|---|
| 8K | 7,448–7,671 | 9/10 | 2.8 s | multicode-one-B7 |
| 30K | 28,492–28,715 | 9/10 | 6.4 s | multicode-one-B7 |
| 128K | 118,914–119,137 | 9/10 | 37.6 s | multicode-one-B7 |

### 4.7 模型对比（128K，其余配置相同）

| 模型 | 体积 | spec | 冷 prefill (s) | decode (tok/s) | NLL128 | gate4K | needle128 |
|---|---|---:|---:|---:|---:|---:|---:|
| IQ3_S | 16.98 GiB | dflash2 7@0.6 | 42.85–43.92 | 78.0–80.8 | 1.875447 | 1.565831 | 9/10 |
| IQ3_XXS-Uncensored | 16.10 GiB | dflash2 | 39.97 | 74.1 | 1.888045 | 1.581979 | 9/10 |
| GSQ-RCO IQ2_S | 13.94 GiB | dflash2 | 36.66 | **93.5** | 1.891791 | 1.591480 | 9/10 |
| Swift IQ3_XXS | 17.04 GiB | mtp 7@0.6 | 46.15 | 73.1 | 1.875344 | 1.572649 | 9/10 |
| **QUASAR IQ2_S** | **13.93 GiB** | dflash2 | 39.66 | 87.3 | **1.815277** | **1.531040** | **10/10** |

注：k4–k6 计时时有 scp 在跑，±5% 内的差别不作结论。

### 4.8 思考开（128K）

- 默认 `enable_thinking=true`；§4.2 的 88 基准本身就是开思考（256 token 里 171 reasoning）。
- 开思考 128K needle（max_tokens 1024）：`niah-single-vault7-d05` PASS（128 reasoning；ttft 43.03 s；总 45.11 s）；`multicode-one-B7` PASS（38 reasoning；ttft 43.14 s；总 43.81 s）——后者关思考时 IQ3_S 等 4 个模型都挂。
- 同题关思考：10 completion，0 reasoning，ttft 42.66 s，总 42.86 s。
- 暖前缀（cached 118,909）：ttft 0.109 s，1.854 s 完答，decode 79.1。
- decode：冷 prefill 同请求 66.4–75.2；先 prefill 再暖请求 82.0 / 87.9 / 88.3。

## 5. Prefill-chunk 的代价（32K，`prefill_probe.py`）

| chunk | 4k | 8k | 16k | 30k | 速度 |
|---|---:|---:|---:|---:|---:|
| 1024 | 1.37 s | 2.19 s | 4.38 s | 8.12 s | ~3.4k tok/s |
| 512 | 1.75 s | 3.00 s | 6.16 s | — | ~2.5k tok/s |
| 256 | 2.46 s | 4.14 s | 8.54 s | — | ~1.8k tok/s |
| 128（final，prefix 开） | 17.86 s | 19.20 s* | 40.32 s* | 66.92 s* | ~215 tok/s 冷 |

`*` prefix 复用后只 prefill 新增部分。纯冷（no-prefix）：8k 34.1 s / 16k 70.4 s / 30k 135.3 s。

长上下文 decode（4k prompt，冷）：chunk 1024 → ttft 1.51 s、70.0 tok/s；chunk 128 → ttft 17.81 s、82.8 tok/s。热态（4k 前缀命中，chunk128）：ttft 0.089 s、82.2 tok/s。

32K 容量：28,441 token prompt 正常返回。KV/显存：chunk128 → KV runtime 596.5 MiB；chunk1024 → 1.44 GiB；prefix 开会另占 host images 2.7 GiB。

## 6. 并发（chunk 1024 + dflash2 7@0.6）

| max-concurrency | 聚合 tok/s |
|---:|---:|
| 1 | 79.9 |
| 2 | 87.7 |
| 4 | 116.5 |
| 8 | 117.5 |

4 路是拐点，8 路只在排队（部分 TTFT 20.6 s）。单流场景保持 `max-concurrency 1`。
