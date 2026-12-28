#!/usr/bin/env python3
"""Long-context fidelity test runner (stdlib only, Python 3.9+).

Sends every item of the JSONL files in ./data to an OpenAI-compatible
/v1/chat/completions endpoint (stream=false, temperature=0), measures
prompt_tokens / total time, auto-grades the answer by normalised
substring match, and writes a result JSON (+ a streaming .partial.jsonl
that survives Ctrl-C / a kill).

Typical use on the Windows box (Qwen4-35B-A3B, NInfer serve):
  python run_longctx.py --base http://127.0.0.1:8080/v1 --model qwen4-35b-a3b --limit 1
  python run_longctx.py --base http://127.0.0.1:8080/v1 --model qwen4-35b-a3b
Options:
  --data-dir data          directory with *.jsonl
  --files a.jsonl b.jsonl  explicit files (relative to --data-dir or absolute)
  --category needles_single,multicode   filter by category
  --ids niah-multi-one-95  filter by exact id (repeatable / comma separated)
  --timeout 900            per-request timeout in seconds (120k prefill ~45 s)
  --retries 1              extra attempts on timeout / connection / 5xx
  --out results/xyz.json   result file (default results/run_<host>_<ts>.json)
  --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'
                           merged into the request body (e.g. disable thinking)
  --dry-run                do not call the server, just list the selected items
"""
import argparse
import glob
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CTX_WINDOW = 131072


def norm(s):
    """Uppercase and keep [A-Z0-9] only: '4821-QX-RM' -> '4821QXRM'."""
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def grade(item, response_text):
    exp = item.get("expected_answers") or []
    mode = item.get("match", "all")
    got = norm(response_text)
    matched = [e for e in exp if norm(e) and norm(e) in got]
    missing = [e for e in exp if e not in matched]
    if mode == "any":
        passed = len(matched) > 0
    else:
        passed = len(missing) == 0 and len(exp) > 0
    return {
        "passed": passed,
        "match": mode,
        "expected_answers": exp,
        "matched": matched,
        "missing": missing,
    }


def post_chat(base, model, item, timeout, temperature, extra_body):
    url = base.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": item["prompt"]}],
        "max_tokens": int(item.get("max_tokens", 64)),
        "temperature": float(temperature),
        "stream": False,
    }
    if extra_body:
        body.update(extra_body)
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            t_headers = time.time()
            raw = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:1000]
        except Exception:
            pass
        err = RuntimeError("HTTP %s: %s" % (e.code, detail))
        err.status = e.code
        raise err
    t_end = time.time()
    j = json.loads(raw)
    choices = j.get("choices") or []
    msg = {}
    finish_reason = None
    if choices:
        msg = choices[0].get("message") or {}
        finish_reason = choices[0].get("finish_reason")
    text = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = j.get("usage") or {}
    return {
        "response": text,
        "reasoning": reasoning,
        "finish_reason": finish_reason,
        "usage": usage,
        "ttft_s": None,  # stream=false: first token time is not observable
        "time_to_headers_s": round(t_headers - t0, 3),
        "total_s": round(t_end - t0, 3),
    }


def retryable(err):
    if isinstance(err, (TimeoutError, socket.timeout, urllib.error.URLError,
                        ConnectionError, OSError)):
        return True
    status = getattr(err, "status", None)
    return status is not None and (status == 429 or 500 <= status <= 599)


def call_with_retries(base, model, item, timeout, temperature, extra_body,
                      retries, retry_delay, quiet=False):
    attempt = 0
    while True:
        attempt += 1
        try:
            out = post_chat(base, model, item, timeout, temperature, extra_body)
            out["attempts"] = attempt
            return out
        except Exception as e:  # noqa: BLE001 - recorded into the result file
            if attempt <= retries and retryable(e):
                if not quiet:
                    print("  retry %d/%d after error: %s" % (
                        attempt, retries, str(e)[:200]), flush=True)
                time.sleep(retry_delay * attempt)
                continue
            return {
                "response": "",
                "reasoning": "",
                "finish_reason": None,
                "usage": {},
                "ttft_s": None,
                "time_to_headers_s": None,
                "total_s": None,
                "attempts": attempt,
                "error": "%s: %s" % (type(e).__name__, str(e)[:1000]),
            }


def load_items(data_dir, files, categories, ids):
    if files:
        paths = []
        for f in files:
            p = f if os.path.isabs(f) else os.path.join(data_dir, f)
            if not os.path.exists(p):
                p = os.path.join(HERE, f)
            paths.append(p)
    else:
        preferred = ["needles_single.jsonl", "needles_multi.jsonl", "multicode.jsonl"]
        paths = [os.path.join(data_dir, f) for f in preferred
                 if os.path.exists(os.path.join(data_dir, f))]
        if not paths:
            paths = sorted(glob.glob(os.path.join(data_dir, "*.jsonl")))
    items = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                it = json.loads(line)
                it["_file"] = os.path.basename(p)
                items.append(it)
    if categories:
        cats = set(categories)
        items = [it for it in items if it.get("category") in cats]
    if ids:
        idset = set(ids)
        items = [it for it in items if it.get("id") in idset]
    return items


def summarize(results):
    def blank():
        return {"total": 0, "passed": 0, "errors": 0,
                "prompt_tokens": [], "total_s": []}
    agg = {"all": blank(), "by_category": {}}
    for r in results:
        key = r["category"]
        for bucket in (agg["all"], agg["by_category"].setdefault(key, blank())):
            bucket["total"] += 1
            bucket["passed"] += 1 if r["passed"] else 0
            bucket["errors"] += 1 if r.get("error") else 0
            if r.get("prompt_tokens"):
                bucket["prompt_tokens"].append(r["prompt_tokens"])
            if r.get("total_s") is not None:
                bucket["total_s"].append(r["total_s"])

    def finish(b):
        pt = b.pop("prompt_tokens", [])
        ts = b.pop("total_s", [])
        b["pass_rate"] = round(b["passed"] / b["total"], 3) if b["total"] else 0.0
        b["prompt_tokens_min"] = min(pt) if pt else None
        b["prompt_tokens_max"] = max(pt) if pt else None
        b["total_s_avg"] = round(sum(ts) / len(ts), 3) if ts else None
        b["total_s_max"] = max(ts) if ts else None
        return b
    agg["all"] = finish(agg["all"])
    for k in list(agg["by_category"]):
        agg["by_category"][k] = finish(agg["by_category"][k])
    return agg


def main():
    ap = argparse.ArgumentParser(description="Long-context fidelity runner")
    ap.add_argument("--base", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--category", default="",
                    help="comma separated categories")
    ap.add_argument("--ids", action="append", default=None,
                    help="exact id (repeatable / comma separated)")
    ap.add_argument("--limit", type=int, default=0, help="first N items only")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--retry-delay", type=float, default=5.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--extra-body", default="",
                    help="JSON object merged into the request body")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    categories = [c.strip() for c in args.category.split(",") if c.strip()]
    ids = []
    for v in (args.ids or []):
        ids.extend([x.strip() for x in v.split(",") if x.strip()])
    items = load_items(args.data_dir, args.files, categories, ids)
    if args.limit and args.limit > 0:
        items = items[:args.limit]
    if not items:
        print("no items selected", file=sys.stderr)
        return 2
    extra_body = json.loads(args.extra_body) if args.extra_body else None
    if extra_body is None and os.environ.get("LONGCTX_NOTHINK"):
        extra_body = {"enable_thinking": False}

    if args.dry_run:
        for it in items:
            print("%-28s %-16s chars=%-7d max_tokens=%-3d depth=%s" % (
                it["id"], it["category"], len(it["prompt"]),
                it.get("max_tokens", 64), it.get("depth")))
        return 0

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = args.out or os.path.join(
        HERE, "results", "run_%s_%s.json" % (socket.gethostname(), ts))
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    partial_path = os.path.splitext(out_path)[0] + ".partial.jsonl"

    meta = {
        "base": args.base, "model": args.model, "temperature": args.temperature,
        "timeout_s": args.timeout, "extra_body": extra_body,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": socket.gethostname(), "items_planned": len(items),
        "data_dir": os.path.abspath(args.data_dir),
    }
    print("running %d items -> %s (timeout %.0fs/request)" % (
        len(items), out_path, args.timeout), flush=True)

    results = []
    t_start = time.time()
    interrupted = False
    try:
        for idx, it in enumerate(items, 1):
            t0 = time.time()
            out = call_with_retries(
                args.base, args.model, it, args.timeout, args.temperature,
                extra_body, args.retries, args.retry_delay)
            usage = out.get("usage") or {}
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens", None)
            g = grade(it, out["response"])
            max_tokens = int(it.get("max_tokens", 64))
            fits = None
            if prompt_tokens is not None:
                fits = (prompt_tokens + max_tokens) <= CTX_WINDOW
            rec = {
                "id": it["id"],
                "file": it.get("_file"),
                "category": it.get("category"),
                "depth": it.get("depth"),
                "max_tokens": max_tokens,
                "planned": True,
                "prompt_chars": len(it["prompt"]),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "usage": usage,
                "fits_context": fits,
                "ttft_s": None,
                "time_to_headers_s": out.get("time_to_headers_s"),
                "total_s": out.get("total_s"),
                "wall_s": round(time.time() - t0, 3),
                "finish_reason": out.get("finish_reason"),
                "attempts": out.get("attempts"),
                "response": out["response"],
                "reasoning_chars": len(out.get("reasoning") or ""),
                "error": out.get("error"),
            }
            rec.update(g)
            results.append(rec)
            with open(partial_path, "a", encoding="utf-8") as pf:
                pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                pf.flush()
            status = "PASS" if rec["passed"] else ("ERR " if rec["error"] else "FAIL")
            print("[%d/%d] %-28s %s  ptok=%s ctok=%s total=%ss resp=%r%s" % (
                idx, len(items), it["id"], status, prompt_tokens,
                completion_tokens, rec["total_s"], rec["response"][:80],
                ("  err=" + rec["error"][:120]) if rec["error"] else ""),
                flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted; saving partial results", flush=True)

    elapsed = round(time.time() - t_start, 1)
    summary = summarize(results)
    payload = {
        "meta": meta,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": elapsed,
        "interrupted": interrupted,
        "summary": summary,
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("elapsed %.1fs | passed %d/%d (%.1f%%) | wrote %s" % (
        elapsed, summary["all"]["passed"], summary["all"]["total"],
        100.0 * summary["all"]["pass_rate"], out_path), flush=True)
    for cat, s in summary["by_category"].items():
        print("  %-16s %d/%d passed  prompt_tokens %s..%s  total_s max %s" % (
            cat, s["passed"], s["total"], s["prompt_tokens_min"],
            s["prompt_tokens_max"], s["total_s_max"]), flush=True)
    return 1 if interrupted else 0


if __name__ == "__main__":
    sys.exit(main())
