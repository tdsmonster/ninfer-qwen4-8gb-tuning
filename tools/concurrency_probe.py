#!/usr/bin/env python3
"""Concurrency probe (Windows, stdlib): N simultaneous chat requests to the running server.

Usage: python concurrency_probe.py <n> [prompt_name] [max_tokens]
Prints wall time, total completion tokens, aggregate tok/s and per-request decode tok/s.
"""
import json, os, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_client  # noqa: E402

BASE = "http://127.0.0.1:8080"


def one(i, prompt, max_tokens, out):
    try:
        r = bench_client.run_once(BASE + "/v1", "qwen4-35b-a3b", prompt, max_tokens, 0.0, True, 1800)
    except Exception as e:  # noqa: BLE001
        r = {"error": repr(e)}
    out[i] = r


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    pname = sys.argv[2] if len(sys.argv) > 2 else "code"
    max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 512
    prompt = open(os.path.join(HERE, "prompts", pname + ".md"), encoding="utf-8").read()
    out = {}
    ths = [threading.Thread(target=one, args=(i, prompt, max_tokens, out)) for i in range(n)]
    t0 = time.time()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = time.time() - t0
    toks = sum(x.get("completion_tokens", 0) for x in out.values())
    print("n=%d prompt=%s wall=%.2fs tokens=%d aggregate=%.1f tok/s" % (n, pname, wall, toks, toks / wall))
    for i in sorted(out):
        x = out[i]
        print("  #%d decode=%.1f ttft=%.2f ct=%s err=%s" % (
            i, x.get("decode_tok_s", float("nan")), x.get("ttft_s", float("nan")),
            x.get("completion_tokens"), x.get("error")))


if __name__ == "__main__":
    main()
