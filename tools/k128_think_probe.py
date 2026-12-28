#!/usr/bin/env python3
"""128K thinking-on probe (Windows, stdlib).

Starts the 128k idxint8 server, sends longctx needle prompts with
enable_thinking=true, records ttft / first-content time / decode tok/s /
completion tokens / pass. Writes logs/k128_think_on.json.
"""
import json, os, re, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(HERE, "logs")
os.makedirs(LOGS, exist_ok=True)
EXE = os.path.join(ROOT, "ninfer-serve.exe")
BASE = "http://127.0.0.1:8080"
DATA = os.path.join(HERE, "longctx", "data")
OUT = os.path.join(LOGS, "k128_think_on.json")


def norm(s):
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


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


def stream_chat(prompt, max_tokens, enable_thinking=True, timeout=1800):
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": bool(enable_thinking),
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    first = None
    first_content = None
    reasoning, content = [], []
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
                now = time.time()
                if r:
                    first = first or now
                    reasoning.append(r)
                if c:
                    first = first or now
                    first_content = first_content or now
                    content.append(c)
    t_end = time.time()
    text = "".join(content)
    return {
        "max_tokens": max_tokens,
        "enable_thinking": enable_thinking,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": finish,
        "ttft_s": round(first - t0, 3) if first else None,
        "first_content_s": round(first_content - t0, 3) if first_content else None,
        "total_s": round(t_end - t0, 3),
        "decode_tok_s": round((usage.get("completion_tokens") or 0) / max(1e-6, t_end - first), 1) if first else None,
        "reasoning_chars": len("".join(reasoning)),
        "content_chars": len(text),
        "reasoning_head": "".join(reasoning)[:600],
        "content": text[:600],
        "usage": usage,
    }


def grade(item, text):
    exp = item.get("expected_answers") or []
    got = norm(text)
    hit = [e for e in exp if norm(e) and norm(e) in got]
    if item.get("match", "all") == "any":
        return len(hit) > 0, hit
    return (len(hit) == len(exp) and len(exp) > 0), hit


def main():
    items = [
        load_item("needles_single.jsonl", "niah-single-vault7-d05"),
        load_item("multicode.jsonl", "multicode-one-B7"),
    ]
    lp = os.path.join(LOGS, "k128_think_on_serve.log")
    log = open(lp, "wb")
    p = subprocess.Popen(
        [EXE, "--config", r"configs\qwen4-8gb-128k-idxint8.ini"],
        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
    )
    rec = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "ready": False, "runs": []}
    try:
        rec["ready"] = wait_ready(p)
        if rec["ready"]:
            for it in items:
                for mt in (1024, 2048, 4096):
                    r = stream_chat(it["prompt"], mt, True)
                    ok, hit = grade(it, r["content"])
                    r.update({"id": it["id"], "category": it.get("category"),
                              "passed": ok, "matched": hit})
                    rec["runs"].append(r)
                    print(json.dumps({k: r[k] for k in (
                        "id", "max_tokens", "prompt_tokens", "completion_tokens",
                        "finish_reason", "ttft_s", "first_content_s", "total_s",
                        "decode_tok_s", "reasoning_chars", "content_chars", "passed")},
                        ensure_ascii=False), flush=True)
                    if r["finish_reason"] != "length" and r["content_chars"] > 0:
                        break
    finally:
        try:
            p.terminate()
            p.wait(timeout=20)
        except Exception:
            p.kill()
        log.close()
        try:
            lines = open(lp, errors="ignore").read().splitlines()
            rec["log_notes"] = [l[24:200] for l in lines if any(
                k in l for k in ("capacity | KV", "engine ready", "expert cache", "ERROR", "refus"))][:12]
        except Exception:
            pass
        rec["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        json.dump(rec, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
