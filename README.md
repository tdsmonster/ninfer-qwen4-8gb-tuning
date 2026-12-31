# Qwen4-35B-A3B · 8GB 显存笔记本上的 NInfer 部署与调优

[English](README.en.md)

在一台 **RTX 5060 Laptop 8GB + 24GB RAM** 的 Windows 笔记本上，用 [NInfer-all](https://github.com/iamwavecut/ninfer-all) 跑 **Qwen4-35B-A3B**（MoE，35B 总参数 / 3B 激活）的配置、调优过程、工具与实测数据。

> **先说清楚：** 这里的每一条数字都只在**我们这一台机器**（i7-13700HX / RTX 5060 Laptop 8GB / 24GB RAM / Win11 / 驱动 621.47）上测过。
> 换一台设备，能迁移的是**方法、方向与取舍**，不是这些数字。请按 [docs/tuning.md](docs/tuning.md) 的顺序在你自己的机器上重新扫描，见 [docs/adapt.md](docs/adapt.md)。

## 结果速览

| 场景 | 配置 | 结果 |
|---|---|---|
| 32K 日常 · 冷 | `configs/qwen4-8gb-final.ini` | code 111.1 / 中文 81.0 / 数字 196.8 tok/s |
| 32K 日常 · 热（前缀命中） | 同上 | 126.4 / 81.6 / 194.4 tok/s |
| 128K 上下文 · decode @118.9K | `configs/qwen4-8gb-128k-idxint8.ini` | 87.7 tok/s；冷 prefill 118,864 token 约 43 s |
| 128K 顶满 | 128,676 token（窗口的 98.2%） | prefill 46.2 s |
| 128K 召回 | needle 10 题 × 2 套 seed | 推荐档 19/20（另测 QUASAR 20/20，QAT 专化，不作质量依据） |
| 128K 质量 | PPL 118,841 token | NLL 1.8756（IQ3_S 基线 1.8754） |
| Heretic v3 · 128K decode | `configs/qwen4-8gb-heretic3-128k.ini`（引擎 2026-12-28.13） | 85.4 tok/s（同引擎原版 76.6）；见 [docs/heretic-v3-speedup.md](docs/heretic-v3-speedup.md) |

完整数据见 [docs/results.md](docs/results.md)。

同机对照：换引擎前用 Strata 0.1.79 是 53.8 / 46.5 / 90.7 tok/s；NInfer 首跑 72.1 / 64.0 / 135.3；调优后到上面的数字。

## 真正有效的只有三件事

20 多个参数扫描里，超过 ±8% 噪声带的只有三个：

1. **dflash2 投机解码** `--spec dflash2 --draft-tokens 7 --draft-min-p 0.6` → +34%，输出与无投机逐位一致
2. **`prefill-chunk 128`** → +13%；代价是长 prompt 的 prefill 慢约 15×，所以另留了一套 chunk 1024 的长 prompt 档
3. **前缀复用**（引擎默认开）→ 重复前缀 TTFT 0.8 s → 0.05 s

被否的例子：`--expert-route-bias` 有 3× 速度但 PPL 从 1.566 炸到 3.651，直接判死。

## 仓库内容

```
configs/    ini 配置（32K 日常 / 长 prompt / 128K / 研究档 / 对比档）
scripts/    Windows 启动 bat（对应 configs/）
tools/      测速、扫描、PPL、长上下文（needle）测试脚本；jobs 与 prompts
docs/       部署方案、调优思路、结果数据、换设备指南
```

**模型工件（Heretic v3 的 NInfer 转换件，我们本地转的）已上传 Hugging Face：**
[monster924/Qwen4-35B-A3B-Heretic-v3-NInfer-v3](https://huggingface.co/monster924/Qwen4-35B-A3B-Heretic-v3-NInfer-v3)
（16.32 GiB 主文件 + 10.73 GiB ngram 表，Apache-2.0；model card 里有免责声明与"仅我们这台机器的实测"口径，调试细节见 [docs/heretic-v3-speedup.md](docs/heretic-v3-speedup.md)）。

## 快速开始

1. 到 [NInfer-all](https://github.com/iamwavecut/ninfer-all) releases 下载 Windows CUDA 13.4 包（含 sm_120a），解压到例如 `D:\ninfer-all\`
2. 下载模型与 ngram 表（`.ninfer` v3，Hugging Face 上搜 `Qwen4-35B-A3B` 的 ninfer 工件）放进 `models/`，见 [docs/deployment.md](docs/deployment.md) 的文件清单
3. 把 `configs/` 里的 ini 放进 `<engine_dir>\configs\`
4. 双击 `scripts\start-best.bat`（= `ninfer-serve.exe --config configs\qwen4-8gb-final.ini`）
5. 默认地址 `http://127.0.0.1:8080`，OpenAI 兼容 `/v1`

```
<engine_dir>\
  ninfer-serve.exe
  models\
  configs\        ← 本仓库 configs/*.ini
  bench\          ← 本仓库 tools/*（测速和测试脚本放这）
```

## 特点与限制（诚实的部分）

- 测的是**单流**（`max-concurrency 1`）。128K 下没测并发，也没测长时间满载的热降频。
- needle 只有两套 seed 各 10 题，全部关思考；128K 顶满只到 98.2% 的窗口。
- 这是一台机器的调优记录，不是「通用最优配置」。硬件不同的地方在 [docs/adapt.md](docs/adapt.md) 里逐条写了。

## 许可与致谢

- 本仓库的文档、配置与脚本：**MIT**（见 [LICENSE](LICENSE)）
- 引擎 [NInfer-all](https://github.com/iamwavecut/ninfer-all)：Apache-2.0，版权归其作者
- Qwen4-35B-A3B 模型与量化工件：由 Qwen 团队及社区（WaveCut 等）发布，遵循各自许可
- 详见 [NOTICE.md](NOTICE.md)
