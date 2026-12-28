#!/usr/bin/env python3
"""Replicate k128 decode measurement flow with default (thinking-on) requests:
start server -> prefill p120k with max_tokens=1 -> 3 warm decodes of 256 tokens.
Prints per-run usage details (reasoning_tokens included) and writes logs/k128_warm_repro.json.
"""
import json, os, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(HERE, "logs")
EXE = os.path.join(ROOT, "ninfer-serve.exe")
BASE = "http://127.0.0.1:8080"
sys.path.insert(0, HERE)
import bench_client  # noqa: E402


def health(t=2.0):
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=t) as r:
            return r.status == 200
    except Exception:
        return False


def wait_ready(p, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            return False
        if health():
            return True
        time.sleep(1.0)
    return False


def main():
    text = open(os.path.join(HERE, "prompts_long", "p120k.txt"), encoding="utf-8").read()
    lp = os.path.join(LOGS, "k128_warm_repro_serve.log")
    log = open(lp, "wb")
    p = subprocess.Popen(
        [EXE, "--config", r"configs\qwen4-8gb-128k-idxint8.ini"],
        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
    )
    rec = {"ready": False, "runs": []}
    try:
        rec["ready"] = wait_ready(p)
        if rec["ready"]:
            a = bench_client.run_once(BASE + "/v1", "qwen4-35b-a3b", text, 1, 0.0, True, 1800)
            rec["prefill"] = {k: a.get(k) for k in ("prompt_tokens", "ttft_s", "completion_tokens")}
            print("prefill", json.dumps(rec["prefill"]), flush=True)
            for _ in range(3):
                b = bench_client.run_once(BASE + "/v1", "qwen4-35b-a3b", text, 256, 0.0, True, 1800)
                rec["runs"].append(b)
                print(json.dumps(b), flush=True)
    finally:
        try:
            p.terminate(); p.wait(timeout=20)
        except Exception:
            p.kill()
        log.close()
        rec["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        json.dump(rec, open(os.path.join(LOGS, "k128_warm_repro.json"), "w", encoding="utf-8"), indent=1)
        print("wrote logs/k128_warm_repro.json", flush=True)


if __name__ == "__main__":
    main()
