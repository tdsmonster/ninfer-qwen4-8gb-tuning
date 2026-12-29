# Heretic v3 提速记录：128K decode 66.8 → 85.4 tok/s

补记一条支线：社区去拒绝化（uncensored）微调版 **Qwen4-35B-A3B OS-Software Heretic v3**
（GSQ-RCO IQ3_S，DFlash2 Q8_0 + Vision 内嵌）在这台机器上初测比原版慢 13–15%。
最终靠 **引擎升级 + `embedding-residency = host`** 追平并反超同引擎的原版，128K decode 从 66.8 到 85.4 tok/s。

参考机同 [results.md](results.md)：i7-13700HX / RTX 5060 Laptop 8GB (sm_120) / 24GB RAM / Win11 / 驱动 621.47。

## 结论

| 指标 | v3 旧引擎基线 | v3 最终配置 | 同引擎原版对照 |
|---|---:|---:|---:|
| 128K decode 中位（n=9） | 66.8 | **85.4**（73.7–91.1） | 76.6（71.8–79.5） |
| 128K 冷 prefill TTFT | 43.0–44.5 s | 44.3–44.6 s | 46.2–46.3 s |
| 64K decode 中位 | 63.8 | 70.7（61.6 / 70.7 / 73.5） | — |
| 32K 短问 code / zh | 105.3 / 70.7 | 109.3 / 73.8 | — |
| 稳门 PPL zh-code（门 ≤ 1.6367） | 1.6367 | 1.63645 | — |
| PPL en | 1.9504 | 1.94949 | — |
| 拒答 | 0/7 | 0/7 | — |

- 最终 A/B：同会话、同引擎（2026-12-28.13），v3 与「原版 + `qsa-indexer-dtype int8`」交替各 3 job × 3 次 decode，中位按 9 个样本取。
- 每次 prefill 之后的 3 次 decode，第一次通常偏低（73–77），后两次 85–91。
- 「v3 旧引擎基线」与「原版旧引擎最好 85.7」来自早前会话的记录，本轮没有重跑；本轮同引擎对照是 85.4 对 76.6（+11.5%）。

## 改了什么

1. **引擎** 2026-12-27.9 → **2026-12-28.13**（新 build 需重新校准 device profile：默认 profile 换成新 catalog 条目）。
2. **配置加一行** `embedding-residency = host`：token 嵌入表（约 0.9 GiB）从显存挪到主机内存，
   显存专家缓存 1997 → **2864 MiB（+43%）**。

其余不变：`configs/qwen4-8gb-heretic3*.ini` 三档都是 dflash2 7@0.6、kv int8、expert-residency host、expert-cpu-threads 12；
32K 档 chunk 128，64K / 128K 档 chunk 1024 + `qsa-indexer-dtype int8`。

## 根因

- `--spec none`：v3 42.5 vs 原版 42.1 tok/s → 非投机路径一样快，差距全在 DFlash2 投机解码环节。
- 同引擎同参数，v3 接受率 29–30% vs 原版 31.5%（旧引擎）；`--expert-profile` 计数否定了「路由分布漂移」
  （top10/25/50/100 占比、熵 6.839 vs 6.835 几乎一致）。
- 瓶颈是显存专家缓存太小（1997.5 MiB，对 12.5 GiB 专家）：腾出 0.9 GiB 后缓存容量 +43%，round 时间下降 → 85.4。
- 新引擎 12-28.13 对 v3 另有增益（79.9 → 83.4），对原版反而略降（85.7 → 76.6，接受率 31.5 → 29.2%）。

## 没采用的尝试

| 尝试 | 结果 |
|---|---|
| `--expert-dma-share 1` | 启动失败：device 槽位只装得下 70/256 专家 |
| `--host-cache-mib 0 / 1024` | 73.5 / 71.3（更慢） |
| `--kv-dtype rk8v4` | 67.4（更慢） |
| `--adaptive-mtp` | 71.9 |
| `--qsa-indexer-dtype fp8_e4m3` | 71.4 |
| 去掉 `expert-cpu-threads=12` / 改 16 | 74.7 / 37.7–42.3 |
| `--kv-resident 16384` | 82.7（无增益） |
| `--lm-head-q4` | 83.4（无增益，还要 +0.69% PPL） |
| `--gpu-clock-floor 2000` | 77.5（无增益，时钟已够高） |
| `--expert-cache-mib 2200` | 76.5（无增益） |
| `--expert-profile v3prof.json` | 70.5（更慢） |
| draft 调参 d4p07 / d6p07 / d7p07 | 79–80 vs 基线 76.5，约 +3%；新引擎 + embhost 下 87.6 vs 86.0–86.6，噪声内，未采用 |

## 复现

- 配置：`configs/qwen4-8gb-heretic3.ini`（32K）、`qwen4-8gb-heretic3-64k.ini`、`qwen4-8gb-heretic3-128k.ini`
- 启动：`scripts/start-best-heretic3.bat`、`scripts/start-128k-heretic3.bat`
- A/B job：`tools/jobs/jobs_final_ab.json`

```bat
cd /d D:\ninfer-all
python bench\k128_runner2.py bench\jobs_final_ab.json
```

工件：`Qwen4-35B-A3B-OS-Software-Heretic-v3-GSQ-RCO-IQ3_S-DFlash2-Q8_0-Vision-NInfer-v3.ninfer`（16.32 GiB）
+ `Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer`（10.73 GiB）。需要 NInfer-all 2026-12-28.13 及以上。

## 遗留

- 原版在新引擎上从 85.7 掉到 76.6（接受率 31.5 → 29.2%）未深究。
- MMLU 396 题未重跑（权重未动，PPL 与拒答一致）。
- 与主线相同的口径限制：单流 `max-concurrency 1`、单机。
