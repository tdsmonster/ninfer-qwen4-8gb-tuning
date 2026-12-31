# 部署方案：8GB 显存笔记本跑 Qwen4-35B-A3B

## 1. 目标与参考机器

把 **Qwen4-35B-A3B**（MoE：35B 总参 / 3B 激活）用 **NInfer-all** 跑在一台 8GB 显存的 Windows 笔记本上，日常对话 + 32K 上下文可用，并留出一套 128K 上下文档。

参考机（下称"参考机"）：

| 项 | 值 |
|---|---|
| CPU | Intel i7-13700HX（16C/24T，8P+8E） |
| GPU | NVIDIA RTX 5060 Laptop 8GB（sm_120，8151 MiB 可见） |
| RAM | 24 GB |
| OS | Windows 11，驱动 621.47 |
| 引擎 | NInfer-all 2026-12-27.9（`ninfer-serve 2026-12-27.9+b250172`，Windows CUDA 13.4 包，sm_75…sm_120a） |

> 这套配置和所有数字都长在参考机上。**换设备请重扫**，见 [adapt.md](adapt.md)。下文路径以 `D:\ninfer-all\` 为例。

## 2. 为什么是 NInfer-all

- 有 sm_120（Blackwell）的官方 Windows 构建；
- MoE 支持 **expert 驻留主机内存**（8GB 显存装不下 35B 全量权重，expert 必须放 RAM）；
- 支持 **dflash2 投机解码**（本轮调优最大的一刀）；
- 提供 OpenAI 兼容 API（`/v1/chat/completions`、`/health`）和 `ninfer-perplexity.exe` 质量测；
- 许可 Apache-2.0。

同机对照：旧引擎 Strata 0.1.79（IQ3_XXS，现役配置）三个固定 prompt 是 53.8 / 46.5 / 90.7 tok/s；NInfer 首跑 72.1 / 64.0 / 135.3；调优后 111.1 / 81.0 / 196.8（详见 [results.md](results.md)）。

## 3. 需要的文件

### 3.1 引擎

从 [NInfer-all releases](https://github.com/iamwavecut/ninfer-all/releases) 下载 Windows CUDA 13.4 包（带 sm_120a 的那个），解压到 `D:\ninfer-all\`。目录里有 `ninfer-serve.exe`、`ninfer-perplexity.exe` 等。

```
ninfer-serve.exe --version   →  ninfer-serve 2026-12-27.9+b250172
```

### 3.2 模型与 ngram 表（`.ninfer` v3）

参考机上我们下载过的文件（`models/`）：

| 文件 | 字节数 | 说明 |
|---|---:|---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer` | 18,232,594,688 | 主模型（32K 与 128K 默认） |
| `Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer` | 11,520,262,144 | ngram 表（当默认档） |
| `Qwen4-35B-A3B-QUASAR-IQ2_S-ninfer-v3.ninfer` | 14,957,195,520 | 研究档：QAT 专化件，不作质量档（见 results.md §4.3 更正） |
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-ninfer-v3.ninfer` | 14,969,385,216 | 32K 速度版（+25% decode，ΔNLL +0.026） |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-ninfer-v3.ninfer` | 17,282,912,512 | 对比档 |
| `Swift-Qwen4-35B-A3B-IQ3_XXS-ninferall-v3.ninfer` | 18,298,357,504 | 对比档（只有 MTP，没有 DFlash2） |
| `Qwen4-35B-A3B-ngram-table-Q8_0-ninfer-v3.ninfer` | 21,760,491,520 | 对比用 ngram 表（更大，没有更快） |
| `Qwen4-35B-A3B-DMTP-BF16-ninfer-v3.ninfer` | 717,755,392 | Drafter，实测更慢，弃用 |

- 这些文件在 Hugging Face 上（搜 `Qwen4-35B-A3B` 的 ninfer 工件，WaveCut 等发布）。
- 下载后建议按 HF 上的 LFS sha256 校验；我们下的时候逐个对过。
- **最小可用**：主模型 + IQ4_NL 表（约 30 GB 磁盘）。

## 4. 目录布局

```
D:\ninfer-all\
  ninfer-serve.exe
  ninfer-perplexity.exe
  models\
    Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
    Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer
  configs\      ← 本仓库 configs/*.ini
  bench\        ← 本仓库 tools/*（见 tools/README.md）
```

## 5. 配置键说明（ini）

| 键 | 参考值 | 含义 |
|---|---|---|
| `model` | `models/…IQ3_S…ninfer` | 主模型文件（相对 `<engine_dir>`） |
| `ngram-table` | `models/…ngram-table-IQ4_NL…` | ngram 表；**磁盘驻留**，不占显存 |
| `model-id` | `qwen4-35b-a3b` | `/v1` 请求里的 `model` 名 |
| `max-context` | `32768` / `131072` | 上下文窗口 |
| `kv-capacity` | 同上 | KV cache 容量 |
| `max-concurrency` | `1` | 单流（我们只测了单流） |
| `kv-dtype` | `int8` | KV 量化（8GB 必选；`rk4v4` 我们试过，不更快、还有损） |
| `gdn-state-fp16` | `true` | 线性注意力（GDN）状态用 fp16 |
| `prefill-cublas` | `true` | prefill 用 cuBLAS |
| `expert-residency` | `host` | MoE expert 放主机内存（显存不够） |
| `expert-cpu-threads` | `12` | expert 计算线程；参考机上 12 最优，16 崩到 46 tok/s |
| `prefill-chunk` | `128`（对话）/ `1024`（长 prompt） | 见下 |
| `spec` | `dflash2` | 投机解码方式（内建 drafter） |
| `draft-tokens` | `7` | 每步 draft 长度 |
| `draft-min-p` | `0.6` | draft 接受阈值 |
| `qsa-indexer-dtype` | `int8`（仅 128K 档） | 稀疏注意力 indexer dtype，+9.5% decode |
| `no-prefix-reuse` | 不写（= 默认开） | 扫描/可复现时加 `true` |

两个关键取舍：

- **`prefill-chunk 128`**：decode 快 13%，但长 prompt 的 prefill 从 ~3.4k 掉到 ~215 tok/s（慢约 15×）。
  所以交付两套：`qwen4-8gb-final.ini`（chunk 128）与 `qwen4-8gb-final-long.ini`（chunk 1024）。
- **prefix 复用**（默认开）：重复前缀 TTFT 0.8 s → 0.05 s；但冷/热两次输出的 sha 会不同。
  需要逐位可复现时加 `--no-prefix-reuse`（我们 B4–B6 的扫描都是这个口径）。

## 6. 交付的配置

| 配置 | 用途 |
|---|---|
| `qwen4-8gb-final.ini` | **32K 日常推荐**（IQ3_S + IQ4_NL + chunk 128 + dflash2 7@0.6 + prefix 开） |
| `qwen4-8gb-final-long.ini` | 长 prompt 的 32K 档（chunk 1024） |
| `qwen4-8gb-final-iq2s.ini` | 32K 速度档（IQ2_S；+25% decode，稳门 ΔNLL +0.0256） |
| `qwen4-8gb-128k-idxint8.ini` | **128K 推荐**（= 128K 基础 + `qsa-indexer-dtype int8`） |
| `qwen4-8gb-128k-quasar.ini` | 128K 研究档（QUASAR IQ2_S 为 QAT 专化件，不作质量推荐；见 results.md §4.3 更正） |
| `qwen4-8gb-128k.ini` | 128K 对照（无 idx int8） |
| `qwen4-8gb-a.ini` | B1 扫描的起点（无 spec、no-prefix-reuse） |
| 其余 `qwen4-8gb-{iq2s,xxsu,q8t}.ini`、`qwen4-8gb-128k-{iq2s,xxsu,swift}.ini`、`qwen4-8gb-a-prefix.ini` | 扫描/对比档，被 `tools/jobs/` 引用 |

启动（每个 bat 都会 `cd` 到引擎目录，然后 `pause` 保持窗口可见）：

```
scripts\start-best.bat           → configs\qwen4-8gb-final.ini
scripts\start-best-long.bat      → configs\qwen4-8gb-final-long.ini
scripts\start-best-iq2s.bat      → configs\qwen4-8gb-final-iq2s.ini
scripts\start-128k.bat           → configs\qwen4-8gb-128k-idxint8.ini
scripts\start-128k-quasar.bat    → configs\qwen4-8gb-128k-quasar.ini
```

## 7. 启动与验收

启动约 **11 s** 就绪（128K 档日志：`weights ready | 15.5 GiB | 7.9s`，`engine ready | total 11.3s | weights 3.01 GiB`）。然后：

- `curl http://127.0.0.1:8080/health`
- `http://127.0.0.1:8080/v1/models` 应返回 `qwen4-35b-a3b`

128K 档启动日志里应能看到：

```
capacity | KV 131,072 tokens, int8, explicit | runtime 1.35 GiB | free 385.0 MiB
sparse-attention KV in pinned host memory (1320 MiB), 330 MiB of its blocks on the device
expert cache 2057.5 MiB (elastic 982.0 MiB, workspace loans 1075.5 MiB)
```

显存（nvidia-smi）：启动后空闲 **7,079 / 8,151 MiB**；128,676 token prefill 中 7,077 MiB；杀进程后回到 328 MiB。

32K 档（chunk 128，prefix 开）：KV runtime **596.5 MiB**，prefix context cache 另占 host images **2.7 GiB**（chunk 1024 时 KV 1.44 GiB）。

## 8. 常见坑

- **Windows WDDM 的共享显存预算**：`--expert-host-mib 11000` 起不来（超 shared 预算）；9000 可以但无收益。
- **扫描时别同时上传/下载**：后台网络/磁盘负载会让数字掉 10–20%（我们 B3 踩过）。
- **端口 8080 只能有一个**：Strata 的计划任务也会占 8080，用 NInfer 前先别让它们同时起。
- **prefix 复用会让冷/热输出 sha 不同**：要复现就 `--no-prefix-reuse`。
- **chunk 128 的 prefill 很慢**：长文档换 `start-best-long.bat`。
- 32K 档开 `start-best.bat` 后，上下文超过 32,768 的请求会被拒；要长文请起 128K 档。
