#!/usr/bin/env python3
"""128K thinking A/B probe: same needle prompt thinking OFF vs ON, plus p120k continuation.

Prints per-request prompt/completion tokens, ttft, total, decode tok/s.
Saves logs/k128_think_ab.json.
"""
import json, os, re, subprocess, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(HERE, "logs")
EXE = os.path.join(ROOT, "ninfer-serve.exe")
BASE = "http://127.0.0.1:8080"
DATA = os.path.join(HERE, "longctx", "data")
OUT = os.path.join(LOGS, "k128_think_ab.json")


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


def load_item(fname, id_):
    for line in open(os.path.join(DATA, fname), encoding="utf-8"):
        it = json.loads(line)
        if it["id"] == id_:
            return it
    raise KeyError(id_)


def stream_chat(prompt, max_tokens, thinking, timeout=1800):
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": bool(thinking),
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    first = None
    first_content = None
    n_chunks = 0
    usage = {}
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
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
            if j.get("usage"):
                usage = j["usage"]
            for ch in j.get("choices", []):
                finish = ch.get("finish_reason") or finish
                d = ch.get("delta", {})
                r = d.get("reasoning_content") or d.get("reasoning") or ""
                c = d.get("content") or ""
                if r or c:
                    now = time.time()
                    first = first or now
                    if c and not first_content and not r:
                        first_content = now
                    n_chunks += 1
    t_end = time.time()
    ct = usage.get("completion_tokens") or 0
    return {
        "thinking": bool(thinking),
        "max_tokens": max_tokens,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": ct,
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "finish_reason": finish,
        "ttft_s": round(first - t0, 3) if first else None,
        "total_s": round(t_end - t0, 3),
        "decode_tok_s": round(ct / max(1e-6, t_end - first), 1) if first else None,
        "chunks": n_chunks,
    }


def main():
    item = load_item("needles_single.jsonl", "niah-single-vault7-d05")
    p120 = open(os.path.join(HERE, "prompts_long", "p120k.txt"), encoding="utf-8").read()
    lp = os.path.join(LOGS, "k128_think_ab_serve.log")
    log = open(lp, "wb")
    p = subprocess.Popen(
        [EXE, "--config", r"configs\qwen4-8gb-128k-idxint8.ini"],
        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
    )
    rec = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "ready": False, "runs": []}
    try:
        rec["ready"] = wait_ready(p)
        if rec["ready"]:
            cases = [
                ("needle_think_off", item["prompt"], 1024, False),
                ("needle_think_on", item["prompt"], 1024, True),
                ("needle_think_on_2", item["prompt"], 1024, True),
                ("p120k_think_on", p120, 256, True),
            ]
            for name, prompt, mt, th in cases:
                r = stream_chat(prompt, mt, th)
                r["name"] = name
                rec["runs"].append(r)
                print(json.dumps(r), flush=True)
    finally:
        try:
            p.terminate(); p.wait(timeout=20)
        except Exception:
            p.kill()
        log.close()
        rec["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        json.dump(rec, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
