# tools

都在 Windows、Python 3.9+ 标准库下跑（不装包）。把 `tools/` 的内容放到 `<engine_dir>\bench\`（脚本假设自己在 `bench\` 下、引擎 exe 在上一级；日志写到 `bench\logs\`）。

```
<engine_dir>\
  ninfer-serve.exe
  ninfer-perplexity.exe
  configs\      ← configs/*.ini
  bench\        ← tools/*（本目录全部内容：*.py, prompts/, prompts_long/, longctx/, jobs/）
```

## 主要脚本

| 脚本 | 干什么 | 用法（cwd = `<engine_dir>`） |
|---|---|---|
| `bench_client.py` | 单次 OpenAI 兼容 chat 计时（流式 TTFT、tok/s；非流式总时长） | `python bench\bench_client.py --base http://127.0.0.1:8080/v1 --model qwen4-35b-a3b --prompt-file bench\prompts\code.md --max-tokens 512 --repeat 3` |
| `sweep_runner.py` | 按 jobs 批量：起服务→等 `/health`→每 prompt×repeat→存 JSON→杀进程 | `python bench\sweep_runner.py bench\jobs\jobs_b1.json` |
| `ppl_runner.py` | `ninfer-perplexity.exe` 批量（质量门）；`--check` 只检查路径 | `python bench\ppl_runner.py bench\jobs\jobs_ppl_gate4.json` |
| `prefill_probe.py` | 不同长度 prompt 的 prefill TTFT（max_tokens=1） | `python bench\prefill_probe.py` |
| `concurrency_probe.py` | `--max-concurrency 1/2/4/8` 聚合吞吐 | `python bench\concurrency_probe.py` |
| `warm_ab.py` | prefix 热态的 A/B | `python bench\warm_ab.py` |
| `k128_runner2.py` | 128K：起服务→`prompts_long/p120k.txt` 冷 prefill→3 次 256 token decode | `python bench\k128_runner2.py bench\jobs\jobs_k3.json` |
| `modelctx_run.py` | 128K needle 按模型批量（调 longctx 套件） | `python bench\modelctx_run.py bench\jobs\jobs_ctx_models1.json` |
| `k128_think_probe.py` / `k128_think_ab.py` / `k128_warm_repro.py` | 128K 开思考的补测（needle、A/B、暖前缀复现） | 见脚本 docstring |
| `longctx/` | needle-in-a-haystack + 多码回召（10 题/套，自动判分） | 见 `longctx/README.md` |

## jobs 文件格式（sweep_runner.py）

```json
[
  {
    "name": "b1-dflash2-7",
    "args": ["--config", "configs\\qwen4-8gb-a.ini",
             "--spec", "dflash2", "--draft-tokens", "7", "--draft-min-p", "0.6"],
    "prompts": ["code", "zh_chat", "digits"],
    "repeat": 3,
    "max_tokens": 512
  }
]
```

- `bench\jobs\jobs_b1.json`：B1 的 21 个配置（dflash2 粗扫）
- `jobs_b4.json`：chunk 扫描；`jobs_b6.json`：模型/表对比
- `jobs_k3.json`：128K 变体（int8 / idxint8 / idxbf16 / rk4v4）
- `jobs_ctx_models1.json`、`jobs_ctx_data2.json`：128K needle 的模型对比 / 第二套 seed
- `jobs_ppl_gate4.json`、`jobs_ppl128.json`：质量门（需要引擎自带 eval 语料）

## prompts 与长 prompt

- `prompts/code.md`、`zh_chat.md`、`digits.md`：固定 3 个基准 prompt（512 token 左右）
- `prompts_long/p4k|p8k|p16k|p30k|p60k|p120k|p130k.txt`：英文维基文本的前缀（token 数如名字；p60k = 59,528 token，p120k = 118,864 token，p130k = 128,676 token）
- `longctx/base/p120k.txt`：needle 测试的 haystack 原文（与 p120k.txt 相同）

## 注意

- 一次只跑一个服务（8080），别让别的程序占着。
- 扫描时别同时下载/上传（会掉 10–20%）。
- 所有日志写到 `bench\logs\`；sweep_runner 已存在的结果会跳过（删了才会重跑）。
