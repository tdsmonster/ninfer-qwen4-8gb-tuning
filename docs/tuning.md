# 调优思路（Tuning playbook）

本文记录我们怎么从「能跑」调到「这台 8GB 机器上的最好结果」：先定测量规则，再用规则淘汰 20 多个参数，最后给 128K 单独开一条线。所有数字来自参考机（i7-13700HX / RTX 5060 Laptop 8GB / 24GB RAM / Win11 / 驱动 621.47，NInfer-all 2026-12-27.9），**换设备要重扫**（见 [adapt.md](adapt.md)）。

## 1. 问题

- 8GB 显存装不下 35B 的 MoE：expert 只有放主机内存（24GB），KV cache 只能 int8。
- 目标：单流 decode 速度；长 prompt prefill 能忍；**质量不掉**；128K 能用。
- 日常口径：三个固定 prompt（code / zh_chat / digits），greedy `temperature=0`，max_tokens 512，看 decode tok/s。

## 2. 测量纪律（先定规矩，再动手）

- **一次只动一个变量**，同一会话里 A/B；配置之间重启服务。
- 每个配置 **n≥3**（端到端 n≥6）取**中位数**；**±8% 以内写「未证明差异」**，不算收益。
- **无损改动要求 sha256 一致**（投机解码、kernel 开关这类）；有损改动必须过质量门（§3）。
- 每个配置独立起服务：`sweep_runner.py` 走 `ready → warmup → 9 请求 → 杀进程 → 写 JSON`。
- **扫描期间禁止任何后台网络/磁盘任务**：我们在 B3 后半段一边传 IQ2_S 一边测，掉了 10–20%，之后全部静默复测（B4 起波动 ±2%）。
- 每个数字必须带条件：冷/热（prefix 是否命中）、上下文长度、`no-prefix-reuse` 与否。
- **2027-01-02 起停用 32K 三题 bench**：日常复测只跑 **128K**（`k128_runner2.py`，p120k = 118,864 token，冷 prefill + 3 次 256-token decode）和 **64K**（`conc_runner.py` + `jobs_c7.json` 式配置，p60k = 59,528 token，`n:1, rounds:3, max_tokens:256`）；32K 数据只作历史参考（results.md §1、§7–§9）。

## 3. 质量门

速度可以「作弊」（把路由改坏当然快），所以每个有损改动都要过 NLL / 召回：

- **稳门**：`ninfer-perplexity`，自建 heldout `zh + code` 130,855 token，mean NLL **1.565831**（135 s）。
- **快门**：`perplexity-1m --quick`，261,161 token，1.551582（252 s）。
- 判定（数值开关）：ΔNLL ≤ **+0.01** 绿；0.01–0.02 黄；> 0.02 红。
  跨工件（换模型）可放宽（≤ +0.30 nats），但要写清。
- **128K 的 PPL**：单窗口 `--context 131072 --stride 65536`（118,841 scored tokens，wikipedia_en）。
- **长上下文召回**：`tools/longctx/`，needle-in-a-haystack + 多码回召，10 题/套，两套 seed；再加 8K/30K/128K 上下文阶梯。

## 4. 探索顺序与发现（按发生顺序）

### 4.1 起点

| 配置 | code | zh | digits |
|---|---:|---:|---:|
| Strata 0.1.79（旧引擎） | 53.8 | 46.5 | 90.7 |
| NInfer 首跑（上游 8GB recipe，auto MTP 6@0.9，chunk 1024） | 72.1 | 64.0 | 135.3 |

### 4.2 B1：21 个配置粗扫 → 唯一大杠杆是 dflash2

| 配置 | code | zh | digits | 判定 |
|---|---:|---:|---:|---|
| base（auto MTP 6@0.9 + lookup8） | 73.0 | 62.5 | 134.5 | 基线 |
| **dflash2 4@0.7** | 96.1 | 74.3 | 152.5 | +32/+19/+13%，sha 一致 |
| **dflash2 6@0.6** | 97.7 | 74.6 | 164.3 | +34/+19/+22%，sha 一致 |
| mtp 7@0.9 | 77.6 | 63.2 | 137.4 | 噪声内 |
| spec none | 53.3 | 51.9 | 58.5 | 投机值 +80% |

同批其它 15 个（cache 1024/1792、kv rk4v4、ctx 16k/8k、chunk 512/2048、threads 8/16、no-cublas、fastprefill kernel、mlp-a8、no-gdnfp16）**全部在噪声内或更差**；threads 16 崩到 46 tok/s。
`--adaptive-mtp` 报错（需要显式 `--spec`）；`--expert-cache-adaptive` 报错（Qwen4 不支持 native host experts）。

### 4.3 B2：dflash2 细化

4@0.7 96.3、5@0.6 97.6、6@0.5 98.9、6@0.6 98.3、7@0.6 98.4、7@0.7 98.2（code 全在 ~98；digits 164→172）→ 取平台上的 **7@0.6**。
负面：`--adaptive-mtp` 87.7、`--expert-dma-share 0.5/0.7` 88/74、threads 8 90、cache 1792 94。

### 4.4 B4：chunk 从 1024 压到 128 → +13%

（同底：dflash2 7@0.6，静默复测）

| prefill-chunk | code | zh | digits |
|---|---:|---:|---:|
| 1024 | 97.3–99.8 | 72.6–75.2 | 167.8–170.6 |
| 512 | 100.9–101.2 | 75.6–76.7 | 173.2–178.5 |
| 256 | 104.8–106.9 | 78.2–79.8 | 189.1–189.4 |
| **128** | **110.9–111.1** | **81.0–81.7** | **195.0–203.8** |

**代价**：长 prompt prefill 从 ~3.4k 掉到 ~215 tok/s（慢 15×）。所以留两套配置（对话用 128，长文用 1024）。

### 4.5 B5：在 chunk 128 上再叠 13 个 knob → 平台期

全部无 >8% 增益：d6@0.6 109.5、d7@0.5 111.0、ngram63/0 107.8/110.0、fastprefillkernel 110.1、lmheadq6 109.8、embedq6 109.2、ctx16k 108.5、threads10 103.6、rk4v4 103.9（zh 89.1 但 code 掉 7%，有损，弃）。→ 停。

### 4.6 B6：模型/量化横比（同配置 dflash2 7@0.6 + chunk128，no-prefix）

| 模型/表 | code | zh | digits | 稳门 ΔNLL |
|---|---:|---:|---:|---:|
| IQ3_S + IQ4_NL（基线） | 108.3–110.9 | 79.7–81.7 | 193.5–199.6 | 0 |
| IQ3_S + Q8_0 表 | 111.3–115.6 | 80.3–80.9 | 198.8–203.2 | −0.0008 |
| IQ3_XXS-Uncensored | 116.9–123.1 | 83.4–84.1 | 205.3–207.4 | +0.0161 |
| **IQ2_S** | **136.3–140.0** | **92.2–92.6** | **240.2–243.9** | **+0.0256** |

IQ2_S 快 25% 但 ΔNLL 超了 +0.01 的绿线 → 只作为可选速度档（`qwen4-8gb-final-iq2s.ini`），不当默认。

### 4.7 warm A/B：热态下 ngram 表的选择会反过来

| 配置 | code | zh | digits |
|---|---:|---:|---:|
| Q8_0 表 + chunk128 | 107.1 | 78.2 | 201.3 |
| **IQ4_NL 表 + chunk128（= final）** | **126.4** | **81.6** | **194.4** |
| Q8_0 表 + chunk1024 | 96.0 | 71.5 | 175.8 |

冷态两张表差不多（B6），热态 IQ4_NL 的 code 快 18%（zh +4%、digits −3%）。→ 最终用 IQ4_NL。

### 4.8 被否的例子

- `--expert-route-bias 0.1`：code 289.5 / zh 236.1 / digits 224.1（3× 速度），但 **PPL 3.651 vs 1.566（+2.09 nats）**，输出长度还乱跳（895/1559/2425）→ 判死。0.3/0.5 同样坏。
- `--expert-host-mib 9000` 无差；`11000` 起不来（超 Windows shared 显存预算）。
- `--wddm-evictable-budget` 掉速；`DMTP` drafter（+0.68GB）55.2/44.0/100.6 慢很多。

### 4.9 128K 支线

1. **容量**：`max-context / kv-capacity 131072`，`kv-dtype int8`。needle prompt（118,914–119,137 token）都能进能答；**128,676 token（窗口 98.2%）prefill 46.2 s 成功**。冷 prefill 118,864 token = **42.85–43.92 s**（≈2.76k tok/s）；热前缀 TTFT 0.09–0.14 s。
2. **decode @128K**：IQ3_S 基线 78.0–80.8 → **`--qsa-indexer-dtype int8` → 87.7（+9.5%）**，128K NLL 只 +0.00013 → 采用；impl 见 `qwen4-8gb-128k-idxint8.ini`。idx bf16 81.6、rk4v4 79.0、kv-resident 16k/64k 78.1/71.0 都不赢。
3. **质量**：128K NLL 1.8756 vs 1.8754（无差）；needle 9/10（挂在「数序号」题 `multicode-one-B7`，8K/30K 也挂同一题）；换 seed 的 data2 10/10 → 128K 召回本身没掉。
4. **模型对比 @128K**：GSQ-RCO IQ2_S 最快 93.5 但 NLL 1.8918（+0.016）；Swift 只有 MTP，73.1。QUASAR IQ2_S 的 NLL/needle 看起来最好（1.8153、10/10），但它是 QAT 专化件，KL 对 BF16 是 0.1424（IQ3_S 0.0816）、AIME 2025 65.8% vs BF16 75.0%——**不当质量档用**（详见 [results.md](results.md) §4.3 更正）。默认仍是 IQ3_S / heretic v3。
5. **思考开**：引擎默认 `enable_thinking=true`（88 tok/s 基准本身就是开思考：256 tok 里 171 是 reasoning）。128K needle 开思考 2/2 过（含关思考会挂的 B7），thinking 38–128 token（+1–2 s）。**max_tokens 要给够**（64 会被思考吃光）。

### 4.10 另一条线：Heretic v3 追平原版

社区去拒绝化微调版 Heretic v3 初测 128K decode 66.8（比原版慢 13–15%）。`--spec none` 下两者一样快 → 差距在 DFlash2 环节；瓶颈是显存专家缓存。**引擎 2026-12-28.13 + `embedding-residency = host`**（嵌入表挪到主机内存，专家缓存 1997 → 2864 MiB）后 128K decode 85.4（同引擎原版 76.6）。详见 [heretic-v3-speedup.md](heretic-v3-speedup.md)。

## 5. 真收益汇总

| 杠杆 | 收益 | 代价 |
|---|---|---|
| dflash2 7@0.6 | decode +34%（sha 一致） | 无 |
| prefill-chunk 128 | decode +13% | 长 prompt prefill 慢 ~15× |
| prefix 复用（默认开） | 重复前缀 TTFT 0.8 → 0.05 s | 冷/热输出 sha 不同 |
| qsa-indexer-dtype int8（128K） | decode +9.5% | NLL +0.00013 |
| QUASAR IQ2_S（128K） | ~~NLL −0.060、小 3 GiB、needle 10/10~~ 已更正：QAT 专化，不作质量档 | 不采用 |
| IQ2_S（32K 可选） | decode +25% | ΔNLL +0.0256 |

## 6. 局限

- 没有测 131,072 满窗和超窗拒绝；needle 只 2 套 × 10 题、全关思考。
- 128K 没测并发（`max-concurrency 1`）、没测长时间满载热降频。
- 未试更大的量化（Q3_K / Q4_K_S，需 >18 GB 模型和 24GB+ RAM）。
- 计时里 k4–k6 受当时 scp 干扰（±5%），其余静默。
- 复用 prefix 时 greedy 不保证逐位一致（引擎如此）。
