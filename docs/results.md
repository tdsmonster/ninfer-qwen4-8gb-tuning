# 实测数据

参考机：i7-13700HX / RTX 5060 Laptop 8GB (sm_120) / 24GB RAM / Win11 / 驱动 621.47
引擎：`ninfer-serve 2026-12-27.9+b250172`（iamwavecut/ninfer-all）
除非特别注明：greedy（`temperature=0`），三个固定 prompt（code / zh_chat / digits），max_tokens 512，n≥3 取中位。

> **2027-01-02 起：日常复测只跑 128K / 64K（p120k / p60k），32K 三题 bench 停用**（见 [tuning.md](tuning.md) §2）；下文 §1、§7–§9 的 32K 数字只作历史参考。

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

> **更正（2026-12-31 晚）：QUASAR IQ2_S 不当质量档用。** 它是 QUASAR-QAT 的量化感知训练专化件，PPL 和 needle 数字不能当作质量提升：NInfer 文档对 BF16 算 KL（106 条模型自己写的回答，145,149 token）QUASAR IQ2_S 是 0.1424 / 首 token 一致 88.8%，比 GSQ-RCO IQ3_S（0.0816 / 92.3%）差，也不如 UD-IQ2_M（0.0932）和 OrbitQuant 3bit（0.0699）；AIME 2025 65.8% vs BF16 75.0%。PPL 更低的原因是训练把分布往这些考核文本上挪了。下面的表只作研究记录，默认仍用 IQ3_S / heretic v3。

| 变体 | mean_nll | Δ |
|---|---:|---:|
| IQ3_S int8 基线 | 1.875447 | — |
| IQ3_S + idx int8 | 1.875575 | +0.00013 |
| IQ3_S + idx bf16 | 1.875847 | +0.00040 |
| IQ3_S rk4v4 | 1.876922 | +0.00147 |
| Swift IQ3_XXS | 1.875344 | −0.00010 |
| IQ3_XXS-Uncensored | 1.888045 | +0.01260 |
| GSQ-RCO IQ2_S | 1.891791 | +0.01634 |
| QUASAR IQ2_S † | 1.815277 | −0.06017 |

### 4.4 4K 质量门（130,855 tok 稳门）

| 模型 | mean_nll | Δ vs IQ3_S |
|---|---:|---:|
| IQ3_S | 1.565831 | — |
| IQ3_S + idx int8 | 1.564843 | −0.00099 |
| QUASAR IQ2_S † | 1.531040 | −0.03479 |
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
| QUASAR IQ2_S † | 10/10 | — |
| IQ3_S + idx int8 | 9/10 | multicode-one-B7 → 4HGC-MPD5 |
| data2（seed 777）IQ3_S + idx int8 | **10/10** | — |
| data2 QUASAR IQ2_S † | 10/10 | — |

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
| QUASAR IQ2_S † | 13.93 GiB | dflash2 | 39.66 | 87.3 | 1.815277 | 1.531040 | 10/10 |

注：k4–k6 计时时有 scp 在跑，±5% 内的差别不作结论。
† QUASAR IQ2_S 的 NLL/needle 是 QAT 专化结果，不构成质量优势（见 §4.3 更正），不采用为默认。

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

## 7. B8 新 knob 扫描（2026-12-31，heretic3 32K，3 prompt × 3 次中位）

| job | 改动 | code | zh_chat | digits |
|---|---|---:|---:|---:|
| b8-base | 基线 | 112.4 | 72.4 | 186.6 |
| b8-base-end | 基线（收尾重跑） | 119.6 | 79.9 | 206.3 |
| b8-lookup8 | `--lookup-ngram 8` | 111.6 | 73.6 | 189.9 |
| b8-ngrammmap | `--ngram-io mmap` | 121.2 | 80.8 | 201.6 |
| b8-ngramram1024 | `--ngram-ram-mib 1024` | 121.9 | 78.8 | 197.3 |
| b8-ngramram2048 | `--ngram-ram-mib 2048` | 122.8 | 78.9 | 200.7 |
| b8-idxint8 | `--qsa-indexer-dtype int8`（32K） | 114.5 | 74.9 | 176.6 |
| b8-rounds4 | `--decode-rounds-per-prefill 4` | 111.6 | 73.9 | 185.8 |
| b8-kvfp8 | `--kv-dtype fp8` | 118.1 | 76.3 | 171.3 |

- base 与 base-end 是同一配置却漂了 6–10%（112.4→119.6）→ 本轮所有差异都在噪声带内，无新杠杆。
- `--kv-dtype fp8` 输出 sha 变了（3 条 prompt 全部）→ 有损，且 digits 掉 15%，弃。
- `--lookup-ngram 8` 可启动、输出与基线一致（这几条 prompt 无抄写内容）；engine 日志另说 Qwen4 不支持 `--ngram-draft-tokens` 的 n-gram copy proposals。
- `--draft-tokens 8 / 10` 被拒：`--spec dflash2 drafts 1 to 7 tokens a round`（dflash2 上限就是 7）。

## 8. 引擎 12-31.2 升级测试（B9，2026-12-31）

- 下载 `ninfer-windows-x64-cuda13.4-...-7ccbb645e3a2.7z`（829 MB），解到 D:\infer-all-2（models 走 junction）。
- 新引擎拒绝 `--draft-min-p`：`requires Qwen3.8-Flash-Next or dense Qwen4 drafts or a DSpine drafter of Gemma 4, Flint, DeepSeek-V4.1 or Inkling 2` → 用去掉该行的配置 `qwen4-8gb-heretic3-nomp.ini`。
- 新旧交替 2 轮（同 config、同 prompt）：

| 引擎 | 轮 | code | zh_chat | digits |
|---|---|---:|---:|---:|
| 12-28.13（现役） | A | 114.0 | 74.4 | 179.7 |
| 12-28.13（现役） | B | 110.8 | 73.5 | 183.5 |
| 12-31.2（新） | A | 89.3 | 70.3 | 177.3 |
| 12-31.2（新） | B | 96.7 | 70.9 | 173.1 |

结论：新版对 Qwen4 dflash2 反而慢 15–20% → **不升级**，留在 12-28.13。

副作用与处理：新引擎把 `%LOCALAPPDATA%\ninfer\device-profiles.json` 写成 schema v3，旧引擎只读 v2 →
启动时 Warning "schema_version 3, this build reads only version 2" 并重新校准（约 7 分钟），且无法写回（文件已是 v3）。
处理：把 v3 文件改名为 `device-profiles.schema3.bak.json`，重启让旧引擎重新校准并写回 v2。**测试新引擎前先备份该文件。**

## 9. B10 128K 新旋钮（2026-12-31，heretic3-128k，118,864 token，每 job 1 冷 prefill + 3 decode）

| job | ttft s | decode tok/s | 中位 |
|---|---:|---|---:|
| b10-128k-base | 46.088 | 74.4 / 88.8 / 85.8 | 85.8 |
| b10-128k-lookup8 | 45.927 | 81.2 / 84.9 / 90.5 | 84.9 |
| b10-128k-ngramram2048 | 45.439 | 79.9 / 96.5 / 99.0 | 96.5 |
| b10-128k-ngrammmap | 40.258 | 78.3 / 93.6 / 93.3 | 93.3 |
| b10-128k-rounds4 | 44.711 | 74.6 / 85.3 / 86.4 | 85.3 |
| b10-128k-base-end | 45.203 | 78.5 / 88.4 / 90.1 | 88.4 |
| b10b-128k-base | 45.472 | 73.2 / 88.9 / 88.5 | 88.5 |
| b10b-128k-ram2048 | 45.214 | 75.3 / 93.6 / 97.7 | 93.6 |
| b10b-128k-mmap | 40.498 | 76.0 / 97.5 / 94.5 | 94.5 |
| b10b-128k-ram2048mmap | 40.394 | 77.2 / 98.9 / 93.0 | 93.0 |
| b10b-128k-ram4096 | — | 启动失败：`bad allocation`（RAM 不够） | — |
| b10b-128k-base-end | 45.362 | 82.8 / 83.3 / 85.2 | 83.3 |
| b10c-128k-base | 45.22 | 77.2 / 85.7 / 84.8 | 84.8 |
| b10c-128k-mmap | 40.209 | 76.0 / 96.0 / 94.7 | 94.7 |
| b10c-128k-base | 44.301 | 80.4 / 86.7 / 83.7 | 83.7 |
| b10c-128k-mmap | 40.025 | 75.6 / 97.2 / 95.0 | 95.0 |
| b10d-128k-config-mmap | 40.138 | 72.4 / 97.2 / 96.2 | 96.2 |

汇总（中位 of job 中位）：

- **base 6 job**：decode **85.3**（83.3–88.5），ttft **45.3 s**（44.3–46.1）
- **`--ngram-io mmap` 5 job**（4 次 CLI + 1 次 ini 配置）：decode **94.7**（93.3–96.2），ttft **40.2 s**（40.0–40.5）
  → decode **+11%**，prefill **−11%**
- `--ngram-ram-mib 2048` 2 job：93.6 / 96.5（≈ 同 mmap，但 prefill 不变）；`ram2048+mmap` 93.0（不叠加）；`ram 4096` 启动失败
- `--lookup-ngram 8` 84.9、`--decode-rounds-per-prefill 4` 85.3 → 无变化
- 已落盘：`configs/qwen4-8gb-heretic3-128k.ini` 加 `ngram-io = mmap`（已同步 D:\ninfer-all\configs，重启后 /v1/models 200；配置生效的 b10d 复测 96.2）
- 32K 时 ngrammmap 无变化（§7），所以只改 128K 配置

## 10. 多路并发 C 系列（2026-12-31，heretic3 32K，code prompt 121 tok，512 out）

c1 并发扩展（`conc_runner.py`，每 job 起服务、warming、n 路同时发）：

| 配置 | n | 每路 decode | wall 聚合 | 稳态聚合 |
|---|---:|---:|---:|---:|
| mc1（基线） | 1 | 114.6 | 113.0 | 114.6 |
| mc2 + kv 65536 | 2 | 57.6 | 114.1 | 115.2 |
| mc2 + kv 65536 + chunk 1024 | 2 | 47.7 | 93.8 | — |
| mc4 + kv 131072 | 4 | 44.9 | 176.5 | 179.6 |
| mc4 + kv 131072 + chunk 1024 | 4 | 36.8 | 145.5 | — |
| mc8 + kv 262144 | 8 | 35.0 | 209.1 | 280.0 |

c2 单路检查：mc4 配置下 n=1 → 113.4；mc8 配置下 n=1 → 118.2（与基线 114.6 相当，单路不降）；
mc4 配置下 n=2 → 58.7×2 = 117.4（2 路仍不涨）。

c3 128K 并发（128k 配置 + mc2 + kv 262144，p120k prompt 118,864 tok，256 out）：
- n=1：TTFT 46.3 s，decode 72.5（冷 prefill 请求）
- n=2：req#3 TTFT 51.0 s / decode 17.9；req#2 TTFT 99.4 s / decode 80.3；wall 102.6 s（两次单跑 49.8×2=99.6）
- context cache 能 pin 的只剩 216 MiB（"7.79 GiB ... could not be pinned"）
- → 128K 并发无收益，保持 max-concurrency 1

结论与落盘：
- 32K 侧把 4 路并发开出来：`configs/qwen4-8gb-heretic3.ini` 改 `max-concurrency = 4`、`kv-capacity = 131072`（已同步 D:\ninfer-all\configs）
- 4 路 → 聚合 176–180（1.57×），每路 45；8 路 → 聚合 280（2.44×），每路 35（需 kv 262144）
- 2 路不涨是引擎现状（dflash2 接受率没掉 44.9–50.8%，不是投机的问题）；chunk 1024 在并发下更差，维持 128
- 128K 配置保持 max-concurrency 1

### 10.1 64K 双路并发（c4，2026-12-31，heretic3-64k，p60k=59,528 tok，256 out）

| job | n | decode | TTFT | wall |
|---|---:|---|---|---|
| c4-64k-mc1-n1（基线 config） | 1 | 62.0 | 22.0 s | 26.1 s |
| c4-64k-mc2-n1（mc2 + kv 131072） | 1 | 62.6 | 23.2 s | 27.2 s |
| c4-64k-mc2-n2 | 2 | 35.5 / 35.2 | 24.7 s | 32.1 s |

- 双路聚合 decode 70.7（1.13×）；两条各 256 token 并发 32.1 s，串行要 52.2 s（**wall 1.63×**）
- prefill 吞吐：单 2.72k tok/s → 双路 4.8k tok/s（1.77×，两道 prefill 并行分摊 GPU）
- dflash2 接受率 64K 下只有 20.5–21.0%（32K 是 44.9–50.8%）
- 内存：context cache pinned 2.14 GiB（mc1）→ 1.50 GiB（mc2）
- 已改 `configs/qwen4-8gb-heretic3-64k.ini`：max-concurrency 2、kv-capacity 131072

### 10.2 64K 单路 heretic3 vs 原版（c5/c6/c7，p60k，256 out）

| job | cold | warm 1 | warm 2 |
|---|---:|---:|---:|
| c7-her3-64k | 64.9 | 70.6 | 71.2 |
| c7-orig-64k | 71.1 | 77.2 | 77.4 |
| c7-her3-64k-mmap | 62.9 | 72.6 | 75.0 |
| c7-orig-64k-mmap | 65.6 | 83.6 | 83.6 |

- 冷单次（c5）：原版 73.6 / v3 65.8；加 mmap（c6）原版 65.0 / v3 62.6 —— 单次冷 decode 波动大（62–74）
- `dflash2 accepted`：原版 139/595（23.4%）vs v3 134/637（21.0%）→ 速度差主要来自接受率
- 结论：**64K 单路原版比 v3 快约 10–12%**（mmap 下 83.6 vs 73.8；无 mmap 77.3 vs 70.9）
- mmap 在 64K 两边都有收益（v3 +4%，原版 +8%）→ 64K 配置也已加 `ngram-io = mmap`
- 128K 档相反：同引擎 A/B v3 85.4 vs 原版 76.6（v3 +11.5%）；v3+mmap 94.7

### 10.3 128K heretic3 vs 原版（c8，k128_runner2，p120k=118,864 tok，3 次暖 decode）

| job | 冷 TTFT (s) | decode 样本 | 中位 |
|---|---:|---|---:|
| c8-her3-128k（配置含 mmap） | 38.96 | 73.6 / 97.6 / 97.1 | **97.1** |
| c8-orig-128k（原版 + idx int8 + emb host） | 45.21 | 75.8 / 84.7 / 83.8 | 83.8 |
| c8-orig-128k-mmap（+ ngram-io mmap） | 40.61 | 75.0 / 91.8 / 92.4 | 91.8 |

- 128K：v3+mmap 97.1 > 原版+mmap 91.8（+5.8%）> 原版无 mmap 83.8（+15.9%）
- mmap 对原版同样有效（+9.5%），但 v3 仍领先
- 对照 64K：原版 83.6 > v3 73.8（§10.2）→ 两个档位胜者相反

## 11. 2027-01-02 复测（清理后台后，焕16）

- 背景：焕16 在 2027-01-01 21:37 重启后 Qwen4Serve 没起（任务无触发器，状态 Ready），05:52 用 `schtasks /Run /TN Qwen4Serve` 拉起（128K heretic3 配置）。
- 清理：结束 msedge×11、msedgewebview2×12、QQ×4、Weixin×1、WeChatAppEx×3、delta_force_launcher×1、ACE-Tray×1、NVIDIA Overlay×5、lghub×3、lghub_agent×1、DeltaForce browser×5，工作集合计约 4.7 GB；空闲内存 15.9 → 18.3 GB（NVIDIA Overlay 和 msedgewebview2 随后自动重生，未再杀）。GameViewer（UU 远程）、Tailscale、Firebat 控制中心、Sunshine 保留。
- 32K（`qwen4-8gb-heretic3.ini`，sweep_runner，3 prompt × 3 次，512 tokens，中位）：
  - code **113.8**（101.5 / 113.8 / 115.0）、zh_chat **76.9**（69.1 / 76.9 / 77.9）、digits **182.6**（167.6 / 182.6 / 184.8）
  - 对照：B8 base 112.4/72.4/186.6，B8 base-end 119.6/79.9/206.3，B9 现役 A 114.0/74.4/179.7、B 110.8/73.5/183.5 → 在历史噪声带内，无退化。
- 128K（`qwen4-8gb-heretic3-128k.ini`，k128_runner2，p120k = 118,864 tok，3 次 256-token decode）：
  - 冷 prefill TTFT **40.7 s**；decode 71.4 / 93.8 / 90.5，中位 **90.5**
  - 对照：c8（12-31）38.96 s / 73.6-97.6-97.1（中位 97.1）；B10 mmap 40.2 s / 中位 94.7 → 低 4–7%，在噪声内。
- 服务状态：128K 配置在跑（pid 26936，~12.8 GB 内存，GPU 7350/8151 MiB，free RAM 2.5 GB）；Mac 18081 隧道与 18082 guard 的 `/health` 都是 200。

## 12. 2027-01-02 第二轮：128K/64K 新旋钮（ram-hot / fast-prefill-kernel / chunk 2048）

同一天 06:2x–06:4x，服务停止后由 `k128_runner2.py` / `conc_runner.py` 起服务测；同一批里带 base 做同批基线。

### 12.1 128K（p120k = 118,864 tok，1 冷 prefill + 3×256 decode）

| 配置 | 冷 prefill TTFT | decode 三次 | 中位 | 备注 |
|---|---|---|---|---|
| base（128k.ini） | 40.38 s | 73.5 / 96.1 / 98.1 | 96.1 | 同批基线 |
| `--fast-prefill-kernel` | 38.34 s (−5.1%) | 74.4 / 101.7 / 97.9 | 97.9 | TTFT 小降，decode 噪声内 |
| `--prefill-chunk 2048` | 35.76 s (−11.4%) | 64.2 / 82.7 / 80.6 | 80.6 | decode −16%，不采用 |
| `--ngram-residency ram-hot`（无 profile） | 启动失败 | — | — | `needs a profile in the table artifact or --ngram-hot-profile PATH`：Qwen4 表里没有内嵌 hot profile |
| ram-hot 512 + p120k profile | **33.64 s (−16.7%)** | 72.9 / 96.7 / 96.4 | 96.4 | decode 不变，TTFT 大降 |
| ram-hot 512 + profile + fast-prefill-kernel | 33.57 s (−16.9%) | 71.9 / 98.6 / 95.5 | 95.5 | 与上一条相同，fpk 不叠加 |

- profile 生成：`ninfer-ngram-profile.exe <主模型> --out cache\qwen4-p120k.hot bench\prompts_long\p120k.txt`（1.1 s）：118,842 token → 1,901,472 次行读、1,195,564 个不同行 → 4.78 MB 文件（1.2M 行 × 72 B ≈ 86 MB）。
- `--evaluate`（profile 来自 p120k）：p120k 100% 命中、p60k 100%（同一篇 wiki 前缀）、zh_chat 6.6%、code 9.6%；同样预算下 OS page cache 理论最高只到 59.4%（p120k，1 GiB）。
- 注意：`--ngram-hot-profile` 给绝对路径（`D:\infer-all\cache\...`）引擎报 `cannot open the hot-row profile`，相对路径（`cache\qwen4-p120k.hot`，cwd = D:\infer-all）可以 —— 引擎路径处理的问题，配置文件里用相对路径。
- 结论：ram-hot 是**只加速长 prompt prefill**的选项（−17%），对 decode 无影响；profile 是「按语料选行」，跨语料基本不命中（zh_chat 6.6%），对 novel-bot 这类短 prompt 无意义（短 prompt 页缓存本来就 100% 命中）。对 128K 档可作为可选低 TTFT 配置。

### 12.2 64K（p60k = 59,528 tok，conc_runner n=1 rounds=3，max_tokens 256）

| 配置 | round0 wall（含冷 prefill） | round1 / round2 decode | 中位 |
|---|---|---|---|
| base（64k.ini） | 24.8 s | 77.4 / 75.0 | 75.0 |
| ram-hot 512 + p120k profile | 21.6 s | 77.7 / 76.6 | 76.6 |
| 上一条 + fast-prefill-kernel | 21.4 s | 76.3 / 77.1 | 76.3 |

- 冷 prefill 约 −13%，decode 噪声内（+2%）。

## 13. 2027-01-02 HAGS 开关 A/B（128K 基线，焕16）

上午改了 HwSchMode（HAGS 2→1）后重启，机器 7 小时没回网、13:43 手动开机；开机后 HwSchMode=1 状态下补测 128K 基线（`qwen4-8gb-heretic3-128k.ini`，k128_runner2，p120k = 118,864 tok，1 冷 prefill + 3×256 decode）。

| 配置（job） | 冷 prefill TTFT | decode 三次 | 中位 |
|---|---:|---|---:|
| HAGS off q0102e | 44.26 s | 84.5 / 96.9 / 100.1 | 96.9 |
| HAGS off q0102f | 39.37 s | 76.8 / 100.4 / 101.7 | 100.4 |
| HAGS off q0102g | 38.12 s | 75.2 / 99.1 / 99.1 | 99.1 |
| HAGS on 历史同配置（c8 / §11 / §12 base） | 38.96 / 40.7 / 40.38 s | 中位 97.1 / 90.5 / 96.1 | 96.1（中位） |

- HAGS off 三次中位：TTFT 39.37 s、decode 99.1；HAGS on 历史中位：40.38 s、96.1 → TTFT −2.5%、decode +3.1%，在历史噪声带内
- 引擎日志确认：`hardware-accelerated GPU scheduling off`（q0102e/f/g）vs `on`（q0102b）
- 结论：**关 HAGS 没有可测收益**，没到「更差」的阈值 → 不回滚（HwSchMode 保持 1）
- 测完已 `schtasks /Run /TN Qwen4Serve` 恢复 128K 服务（pid 14472，13.3 GB RAM；Mac 18081/18082 health 200）
