#!/usr/bin/env python3
"""Prefill probe (Windows, stdlib): send prompts_long/*.txt with max_tokens=1 to the
running ninfer-serve on 127.0.0.1:8080 and report prompt_tokens, ttft, prefill tok/s."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_client  # noqa: E402

BASE = "http://127.0.0.1:8080"
MODEL = "qwen4-35b-a3b"


def main():
    names = sys.argv[1:] or ["p4k", "p8k", "p16k", "p30k"]
    out = []
    for name in names:
        path = os.path.join(HERE, "prompts_long", name + ".txt")
        text = open(path, "r", encoding="utf-8").read()
        r = bench_client.run_once(BASE + "/v1", MODEL, text, 1, 0.0, True, 1800)
        r["name"] = name
        out.append(r)
        pt = r.get("prompt_tokens") or 0
        print("%s prompt_tokens=%s ttft=%.2fs prefill=%.0f tok/s" % (
            name, pt, r["ttft_s"], pt / max(r["ttft_s"], 1e-3)), flush=True)
    json.dump(out, open(os.path.join(HERE, "logs", "prefill_probe.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
