#!/usr/bin/env python3
"""OpenAI-compatible chat benchmark client (stdlib only).

Usage:
  python3 bench_client.py --base http://127.0.0.1:18888/v1 --model MODEL \
      --prompt-file prompts/code.md --max-tokens 512 --repeat 3 --out logs/x.json

Modes:
  - streaming (default): measures TTFT + total time; tok/s = completion_tokens / (t_last - t_first)
  - non-streaming: measures total only
Prints one JSON per run plus a summary line.
"""
import argparse, hashlib, json, sys, time, urllib.request, urllib.error


def run_once(base, model, prompt, max_tokens, temperature, stream=True, timeout=600):
    url = base.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": bool(stream),
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    chunks = []
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if stream:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    j = json.loads(payload)
                except Exception:
                    continue
                if "usage" in j and j["usage"]:
                    usage = j["usage"]
                for ch in j.get("choices", []):
                    d = ch.get("delta", {})
                    piece = d.get("content") or d.get("reasoning_content") or ""
                    if piece:
                        if first is None:
                            first = time.time()
                        chunks.append(piece)
            t_end = time.time()
        else:
            j = json.loads(resp.read().decode("utf-8", "replace"))
            t_end = time.time()
            first = t0
            usage = j.get("usage", {}) or {}
            chunks = [j["choices"][0]["message"]["content"]]
    text = "".join(chunks)
    ct = usage.get("completion_tokens")
    pt = usage.get("prompt_tokens")
    if not ct:
        # rough fallback: treat each chunk as ~1 token if usage missing
        ct = len(chunks)
    decode_s = max(1e-6, t_end - (first or t0))
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_s": round((first or t0) - t0, 3),
        "total_s": round(t_end - t0, 3),
        "decode_tok_s": round(ct / decode_s, 1) if stream else round(ct / max(1e-6, t_end - t0), 1),
        "sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
        "text_len": len(text),
        "usage": usage,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18888/v1")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out", default=None)
    ap.add_argument("--warmup", type=int, default=1)
    a = ap.parse_args()
    prompt = a.prompt
    if a.prompt_file:
        prompt = open(a.prompt_file, "r", encoding="utf-8").read()
    if not prompt:
        sys.exit("need --prompt or --prompt-file")

    results = []
    for _ in range(a.warmup):
        r = run_once(a.base, a.model, prompt, min(16, a.max_tokens), a.temperature, not a.no_stream, a.timeout)
        results.append({"phase": "warmup", **r})
        print(json.dumps(results[-1]), flush=True)
    for i in range(a.repeat):
        r = run_once(a.base, a.model, prompt, a.max_tokens, a.temperature, not a.no_stream, a.timeout)
        results.append({"phase": "run", **r})
        print(json.dumps(results[-1]), flush=True)

    runs = [x for x in results if x["phase"] == "run"]
    if runs:
        ts = sorted(x["decode_tok_s"] for x in runs)
        med = ts[len(ts) // 2]
        print(f"SUMMARY n={len(runs)} decode_tok_s_median={med} min={ts[0]} max={ts[-1]} "
              f"completion_tokens={runs[0]['completion_tokens']} sha_set={len(set(x['sha256'] for x in runs))}",
              flush=True)
    if a.out:
        json.dump({"args": vars(a), "results": results}, open(a.out, "w"), ensure_ascii=False, indent=1)
        print("saved:", a.out)


if __name__ == "__main__":
    main()
