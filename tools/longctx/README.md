# longctx — 128k 长上下文保真度测试套件

给本地 Qwen4-35B-A3B（NInfer serve，OpenAI 兼容 `http://127.0.0.1:8080/v1`，
model `qwen4-35b-a3b`，greedy）做长上下文自动化评测：needle-in-a-haystack +
多码回召。纯 Python 标准库，Python 3.9+ / 3.12 均可跑，无需安装任何包。

生成好的 `data/` 不随仓库分发（每条 ~500KB），先跑一次 `python gen_prompts.py` 即可重建（seed 20261228；`--seed 777 --out data2` 得到复测用的第二套）。

## 目录

```
longctx/
  README.md
  run_longctx.py      # runner：发请求、计时、自动判分、写结果
  gen_prompts.py      # 重新生成 data/*.jsonl（固定 seed 20261228）
  mock_server.py      # 本地 mock /v1/chat/completions（自测用）
  mock_test.py        # 端到端自测（mock smart/fixed + 过滤参数 + 死端口）
  base/p120k.txt      # 原文素材副本（来自 ../prompts_long/p120k.txt，自包含）
  data/
    needles_single.jsonl  # 4 条：单 needle，深度 5/35/65/95%
    needles_multi.jsonl   # 3 条：4 个 needle 同时在 5/35/65/95%，问 1 个 / 2 个 / 全 4 个
    multicode.jsonl       # 3 条：20 个随机 code 分 A/B 两表（开头 ~1.3% 与中间 ~50%）
    manifest.json         # 种子、事实/代码清单、每条字符数与 token 估算
  results/                # 运行结果输出目录（自动创建）
```

## 测试设计

- **haystack**：`p120k.txt`（508,670 字符，约 118.9k tokens 的英文维基文本）。
  needle / code 列表 / 问题通过段落插入追加，未删除原文。
- **needles_single**（max_tokens=64）：每条只埋 1 条独特事实，分别位于深度
  5% / 35% / 65% / 95%（按 `\n\n` 段落边界对齐），末尾问该事实的 code。
  4 条事实（`data/manifest.json` 可查）：
  - `42F9-84-JK` — Vault 7 archive passphrase
  - `RQ5P-CB-TZ` — Trelawney Observatory backup beacon frequency
  - `RJBJ-PR-LX` — Project Halberd spare parts locker combination
  - `B6KE-KC-JK` — Bergholm ferry manifest stamp
- **needles_multi**（max_tokens 64/64/128）：同一条 prompt 中 4 条事实分别埋在
  5/35/65/95%，问题分别为：只问 95% 的那条；问 5% + 65% 两条；按顺序列全 4 条。
- **multicode**（max_tokens 64/64/256）：20 个随机大写字母数字 code（32 字符集，
  已确认不出现在原文中），10 个放开头（~1.3%）的 Reference list A，10 个放
  中间（~50%）的 Reference list B；问题分别为：A 第 3 个；B 第 7 个（跨 50%
  深度回召）；按 A1..A10, B1..B10 顺序列全 20 个。
- **自动判分**：响应文本归一化（转大写、只保留 `[A-Z0-9]`）后做子串匹配——
  `4821-QX-RM` 与 `4821 qx rm` 等价，带编号/换行/多余解释不影响。每条
  `expected_answers` 的 `match` 为 `"all"`（全部出现才算 PASS）。
  多行答案不强制顺序，只要求所有 code 都实际出现。
- **token 预算**：按保守 4.25 字符/token 估算，最长一条 119,842 tokens
  （≤ 123k 目标）；问题/needle 只加了 ~0.5k 字符。实际 `usage.prompt_tokens`
  会写入结果，`fits_context` 字段核对 `prompt_tokens + max_tokens <= 131072`。
  若真实 tokenizer 比估算略多，仍有 ~11k tokens 余量。
- **指标**：`stream=false`（按需求），因此 `ttft_s` 恒为 `null`；
  记录 `total_s`（整请求墙钟）、`time_to_headers_s`、`prompt_tokens`、
  `completion_tokens`、`wall_s`、完整响应、`finish_reason`、`attempts`。
  需要 TTFT 请另用流式探针（项目里的 `bench_client.py`）。

## 拷贝与运行（Windows）

把整个 `longctx/` 目录复制到 `<engine_dir>\bench\longctx\`（保持目录结构）。

PowerShell：

```powershell
cd <engine_dir>\bench\longctx

# 0) 语法/自测（不碰真模型；起本地 mock 服务器，10/10 应 PASS）
python mock_test.py

# 1) 看会跑哪些题（不发请求）
python run_longctx.py --dry-run

# 2) 先小规模验证：1 条（第一条是 niah-single-vault7-d05，约 45s prefill）
python run_longctx.py --base http://127.0.0.1:8080/v1 --model qwen4-35b-a3b --limit 1 --out results/smoke.json

# 3) 全量 10 条（约 8–12 分钟；每请求超时默认 900s）
python run_longctx.py --base http://127.0.0.1:8080/v1 --model qwen4-35b-a3b --out results/qwen4_35b_full.json
```

常用参数：

```
--limit N              只跑前 N 条
--category needles_single,multicode   按类别过滤
--ids niah-multi-one-95,multicode-one-B7   按 id 过滤
--files needles_single.jsonl           指定文件
--timeout 900          单请求超时（秒）
--retries 1            超时/断连/5xx/429 时的额外重试次数（默认 1）
--extra-body '...'     额外字段合并进请求体（见下）
--out results/x.json   结果路径（默认 results/run_<host>_<ts>.json）
```

结果：`--out` 指定的 JSON（含 `meta`、`summary`、逐条 `results`），同时边跑边写
`<out>.partial.jsonl`，Ctrl-C 或被杀也能保留已完成条目。中途中断仍会生成汇总 JSON。
每条结果关键字段：`prompt_tokens`、`completion_tokens`、`total_s`、
`time_to_headers_s`、`fits_context`、`passed`、`matched`、`missing`、`response`、
`error`。`summary` 给出总体和分类的通过率、prompt_tokens 范围、总时最大值。

### 如果模型默认开 thinking

若响应 `finish_reason` 为 `length` 且 `response` 为空、`reasoning_chars > 0`
（思考内容吃光了 max_tokens），在命令里加（PowerShell 写法）：

```powershell
python run_longctx.py ... --extra-body "{\"chat_template_kwargs\": {\"enable_thinking\": false}}"
```

是否生效取决于 NInfer 的 chat template 是否支持该字段；不支持时忽略即可。
不要在不知道服务端字段名时乱加，默认请求体和项目里 `bench_client.py` 保持一致。

## 重新生成数据（可选）

```powershell
python gen_prompts.py                 # 用 ./base/p120k.txt，seed 20261228，输出 ./data
python gen_prompts.py --base path\to\p120k.txt --seed 123 --out data2
```

生成时会自检：expected 在 haystack 中出现、不在问题段泄漏、code 在原文中不存在
（归一化后查重）、每条估算 token ≤ 123000。改种子会得到一套新的随机 code 和事实
code，判分字段随之更新。

## 排障

- `Connection refused`：确认 NInfer serve 在 8080，`http://127.0.0.1:8080/v1/models`
  可达；结果里该条会记 `error`，不影响其余条目。
- `HTTP 400` 且 body 提到 context/长度：检查结果里的 `prompt_tokens` 是否超出
  服务端 `--ctx-size`；本套件 prompt 约 119k，max_tokens 最多 256。
- 通过率 0 但响应看起来正常：看结果里的 `missing`（归一化后的 code），
  以及 `response` 是否被截断（`finish_reason=length`）。
- 某条 `prompt_tokens` 比估算高很多：把 `data/manifest.json` 里的 `est_tokens`
  当参考，用实测 `prompt_tokens` 判断是否接近 131072。
- 需要原始结果汇总：`python -c "import json;d=json.load(open('results/qwen4_35b_full.json'));print(d['summary'])"`。
