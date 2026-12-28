# 换一台设备怎么调（Adapt to your device）

**先重复一遍：本仓库的配置是「我们这台机器的极限」，不是通用最优。**
参考机是 i7-13700HX（16C/24T）+ RTX 5060 Laptop 8GB（sm_120）+ 24GB RAM + Win11。硬件的每一个数字都会改变最终答案。
下面写清楚：哪些东西不能照抄、哪些方向可以照着走。

## 1. 哪些是本机专属（不要抄）

| 我们的选择 | 本机约束 | 你该怎么做 |
|---|---|---|
| `expert-residency = host` | 8GB 显存装不下 35B 权重 | 显存更大可试 GPU/混合驻留，按显存算账 |
| `kv-dtype = int8` | 8GB | 大显存可上 bf16/fp16，再测速度与 NLL |
| `qsa-indexer-dtype = int8` | 128K 时省带宽 | 128K 上先测 decode 再测 128K NLL（我们 +0.00013） |
| `expert-cpu-threads = 12` | i7-13700HX 16C/24T | 从物理核数起，扫 8 / 10 / 12 / 16（我们 16 崩到 46 tok/s） |
| `prefill-chunk = 128` / `1024` | 这台机器上的 decode↔prefill 取舍 | 重新扫 1024→512→256→128 找拐点 |
| Windows + WDDM | shared 显存预算（`expert-host-mib 11000` 起不来） | Linux 的边界不同 |
| sm_120a 构建 | Blackwell | 引擎按你的 GPU 架构选对包 |

## 2. 可以照走的调优顺序（我们验证过的主次）

0. **先建尺子**：3 个固定 prompt（`tools/prompts/`，code / zh_chat / digits），greedy，n≥3 取中位，记 sha；
   噪声带 ±8%（带内不算收益）；扫描时不跑任何后台网络/磁盘任务。
1. **投机解码**（最大一刀）：`--spec dflash2 --draft-tokens 4→8 --draft-min-p 0.5→0.7`。
   我们 7@0.6 最好（+34%，sha 一致，无质量代价）。
2. **prefill-chunk**：从 1024 向下扫。收益越大，长 prompt 的 prefill 代价越大——两头都要量。
3. **模型 / 量化档**：只用 PPL 门判（ΔNLL ≤ +0.01 绿），别只看 tok/s。
4. **prefix 复用**：验证 warm TTFT（我们 0.8 → 0.05 s）。
5. **小项**：kv-dtype、gdn-state-fp16、prefill-cublas、expert-cpu-threads、expert-residency、max-concurrency。
6. **要 128K**：`max-context / kv-capacity 131072` → `qsa-indexer-dtype` → 用 needle 套件（`tools/longctx/`）+ 128K PPL 验收。

## 3. 每项的判据（我们用的）

| 改什么 | 看什么 | 通过线 |
|---|---|---|
| 投机解码 | decode tok/s + 输出 sha | sha 一致才算无损；≥ +8% 才记收益 |
| chunk | decode + prefill TTFT 曲线 | 两头都记，别只报 decode |
| 模型/量化 | decode + NLL（稳门 130k tok） | 数值开关 ΔNLL ≤ +0.01；跨工件 ≤ +0.30 且标注 |
| prefix | 第 2 次起的 TTFT | 同 prompt 重复请求 |
| 128K 开关 | decode@128K + NLL128 + needle | NLL Δ ≤ +0.01；needle 不掉 |
| 路由类（route-bias 等） | NLL + 输出长度稳定性 | 我们被否：PPL +2.09，直接判死 |

## 4. 我们的数字是"此机极限"的依据

- 21+18+12+13+6 个配置扫描后，超过噪声带只有 3 个杠杆（§2）；B5 在最终底子上再叠 13 个开关全是噪声内。
- 同一配置重复测量波动 ±2%（静默）到 ±8%（有负载）。
- 质量门没红项：final 的 NLL 与基线一致（1.565831）。
- 128K 上，`qsa-indexer int8` 是唯一 >8% 的 decode 收益（+9.5%，NLL +0.00013）。

## 5. 工具（都在 `tools/`）

```
bench_client.py        单次 OpenAI 兼容请求计时（TTFT + tok/s）
sweep_runner.py        jobs 批量：起服务→health→9 请求→杀进程→JSON
ppl_runner.py          ninfer-perplexity 批量（质量门）
prefill_probe.py       不同长度 prompt 的 prefill TTFT（max_tokens=1）
concurrency_probe.py   max-concurrency 1/2/4/8 聚合吞吐
warm_ab.py             prefix 热态 A/B
k128_runner2.py        128K：起服务→p120k 冷 prefill→3 次 decode
modelctx_run.py        128K needle 按模型批量
longctx/               needle-in-a-haystack + 多码回召（10 题/套，自动判分）
jobs/                  例：jobs_b1.json（B1 21 配置）、jobs_b4.json（chunk）、jobs_k3.json（128K）
prompts/ prompts_long/ 固定 prompt 与长 prompt（p4k…p130k）
```

用法详见 [tools/README.md](../tools/README.md)。拷贝方式：把 `tools/` 里的内容放进 `<engine_dir>\bench\`（脚本假设自己在 `bench\` 下、引擎在上一级）。

## 6. 如果你的机器和参考机几乎一样

可以先用我们的 `configs/qwen4-8gb-final.ini`，但**至少要复验**：3 个 prompt × 3 次，和 `docs/results.md` 的数字对一下（同硬件应该在 ±5% 内）。对得上再用；对不上就从头扫。
