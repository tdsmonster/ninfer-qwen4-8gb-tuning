# Qwen4-35B-A3B on an 8 GB laptop: NInfer deployment & tuning notes

[中文](README.md)

Deployment configs, tuning notes, tools and measured numbers for running **Qwen4-35B-A3B** (MoE, 35B total / 3B active) with [NInfer-all](https://github.com/iamwavecut/ninfer-all) on a Windows laptop with an **RTX 5060 Laptop 8 GB** and **24 GB RAM**.

> **Read this first:** every number here was measured on **our one machine** (i7-13700HX / RTX 5060 Laptop 8GB / 24GB RAM / Win11 / driver 621.47).
> On another device, what transfers is the **method, the direction of each knob, and the trade-offs — not the numbers**. Re-run the sweeps on your own hardware (see [docs/tuning.md](docs/tuning.md), [docs/adapt.md](docs/adapt.md)).

## Results at a glance

| Scenario | Config | Result |
|---|---|---|
| 32K daily · cold | `configs/qwen4-8gb-final.ini` | code 111.1 / Chinese chat 81.0 / digits 196.8 tok/s |
| 32K daily · warm prefix | same | 126.4 / 81.6 / 194.4 tok/s |
| 128K context · decode @118.9K | `configs/qwen4-8gb-128k-idxint8.ini` | 87.7 tok/s; cold prefill 118,864 tokens ≈ 43 s |
| 128K full window test | 128,676 tokens (98.2% of 131,072) | prefill 46.2 s |
| 128K recall | needle, 10 questions × 2 seeds | 19/20 for the recommended profile; 20/20 with QUASAR |
| 128K quality | PPL on 118,841 tokens | NLL 1.8756 (IQ3_S baseline 1.8754) |
| Heretic v3 · 128K decode | `configs/qwen4-8gb-heretic3-128k.ini` (engine 2026-12-28.13) | 85.4 tok/s (same-engine original 76.6); see [docs/heretic-v3-speedup.md](docs/heretic-v3-speedup.md) |

Full tables: [docs/results.md](docs/results.md).

Same-machine reference: with the previous engine (Strata 0.1.79) 53.8 / 46.5 / 90.7 tok/s; first NInfer run 72.1 / 64.0 / 135.3; tuned as above.

## Only three things really mattered

Out of 20+ parameter sweeps, only three beat the ±8% noise band:

1. **dflash2 speculative decoding** `--spec dflash2 --draft-tokens 7 --draft-min-p 0.6` → +34%, bit-identical output to the non-speculative path
2. **`prefill-chunk 128`** → +13%; costs ~15× slower prefill on long prompts, so a separate chunk-1024 profile is kept for those
3. **prefix reuse** (engine default) → repeated-prefix TTFT 0.8 s → 0.05 s

Rejected example: `--expert-route-bias` gave 3× speed but blew PPL up from 1.566 to 3.651.

## Repository layout

```
configs/    ini files (32K daily / long prompt / 128K / QUASAR / comparison profiles)
scripts/    Windows .bat launchers
tools/      benchmark, sweep, PPL and long-context (needle) tooling + jobs + prompts
docs/       deployment, tuning playbook, results, adapting to your device
```

**Model artifact (our local NInfer conversion of Heretic v3) is on Hugging Face:**
[monster924/Qwen4-35B-A3B-Heretic-v3-NInfer-v3](https://huggingface.co/monster924/Qwen4-35B-A3B-Heretic-v3-NInfer-v3)
(16.32 GiB main + 10.73 GiB ngram table, Apache-2.0; the model card carries the disclaimers and the "our-machine-only" measurement scope; tuning details in [docs/heretic-v3-speedup.md](docs/heretic-v3-speedup.md)).

## Quick start

1. Download the Windows CUDA 13.4 build (with sm_120a) of [NInfer-all](https://github.com/iamwavecut/ninfer-all) releases; extract to e.g. `D:\ninfer-all\`
2. Get the model and ngram table (`.ninfer` v3 artifacts; search `Qwen4-35B-A3B` on Hugging Face) into `models/` — file list in [docs/deployment.md](docs/deployment.md)
3. Copy `configs/*.ini` into `<engine_dir>\configs\`
4. Run `scripts\start-best.bat` (= `ninfer-serve.exe --config configs\qwen4-8gb-final.ini`)
5. Server at `http://127.0.0.1:8080`, OpenAI-compatible `/v1`

## Limits (the honest part)

- Single stream (`max-concurrency 1`). No concurrency at 128K, no long-run thermal-throttle test.
- Needle: 2 seeds × 10 questions, thinking off; the top-of-window test only reached 98.2% of 131,072.
- This is one machine's tuning record, not a universal "best config". See [docs/adapt.md](docs/adapt.md).

## License & credits

- Our docs, configs and scripts: **MIT** ([LICENSE](LICENSE))
- Engine [NInfer-all](https://github.com/iamwavecut/ninfer-all): Apache-2.0, by its authors
- Qwen4-35B-A3B weights and quantized artifacts: published by the Qwen team and community (WaveCut etc.) under their own licenses — see [NOTICE.md](NOTICE.md)
