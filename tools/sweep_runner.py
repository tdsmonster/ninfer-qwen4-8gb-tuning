#!/usr/bin/env python3
"""NInfer sweep runner (Windows, stdlib only).

Usage (on Windows, cwd = <engine_dir>):
    python bench\\sweep_runner.py bench\\jobs_b1.json

jobs file: list of {"name": str, "args": [str,...], "prompts": ["code",...],
                    "repeat": 3, "max_tokens": 512}
For each job: start ninfer-serve.exe with args (cwd = parent of bench/),
wait for http://127.0.0.1:8080/health, run bench_client.run_once per prompt x repeat,
write bench\\logs\\<name>.json + serve_<name>.log, terminate server.
Skips a job if bench\\logs\\<name>.json already exists.
"""
import json, os, subprocess, sys, time, urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # <engine_dir>
LOGS = os.path.join(HERE, "logs")
PROMPTS = os.path.join(HERE, "prompts")
EXE = os.path.join(ROOT, "ninfer-serve.exe")
BASE = "http://127.0.0.1:8080"

sys.path.insert(0, HERE)
import bench_client  # noqa: E402


def health(timeout=2.0):
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def wait_ready(proc, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        if health():
            return True
        time.sleep(1.0)
    return False


def run_job(job):
    name = job["name"]
    out_json = os.path.join(LOGS, name + ".json")
    if os.path.exists(out_json):
        print("[skip] %s exists" % name, flush=True)
        return
    if health():
        print("[error] port 8080 busy before %s" % name, flush=True)
        return
    log_path = os.path.join(LOGS, "serve_%s.log" % name)
    args = job["args"]
    print("[start] %s : %s" % (name, " ".join(args)), flush=True)
    with open(log_path, "wb") as lf:
        proc = subprocess.Popen([EXE] + args, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
        ok = wait_ready(proc)
        result = {"name": name, "args": args, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "ready": ok, "results": [], "error": None}
        if not ok:
            result["error"] = "server did not become ready (exit=%r)" % proc.poll()
            print("[fail] %s not ready" % name, flush=True)
        else:
            # tiny warmup
            try:
                bench_client.run_once(BASE + "/v1", job.get("model", "qwen4-35b-a3b"),
                                      "hi", 16, 0.0, True, 120)
            except Exception as e:
                result["error"] = "warmup failed: %r" % (e,)
            if result["error"] is None:
                t0 = time.time()
                for p in job.get("prompts", []):
                    text = open(os.path.join(PROMPTS, p + ".md"), "r", encoding="utf-8").read()
                    for i in range(job.get("repeat", 3)):
                        try:
                            r = bench_client.run_once(BASE + "/v1", job.get("model", "qwen4-35b-a3b"),
                                                      text, job.get("max_tokens", 512), 0.0, True,
                                                      job.get("timeout", 900))
                            r["prompt"] = p
                            result["results"].append(r)
                            print("  %s %s #%d: %.1f tok/s (ct=%s ttft=%.2f sha=%s)" % (
                                name, p, i, r["decode_tok_s"], r["completion_tokens"],
                                r["ttft_s"], r["sha256"]), flush=True)
                        except Exception as e:
                            result["results"].append({"prompt": p, "error": repr(e)})
                            print("  %s %s #%d ERROR %r" % (name, p, i, e), flush=True)
                result["elapsed_s"] = round(time.time() - t0, 1)
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        json.dump(result, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("[done] %s ready=%s err=%s" % (name, ok, result["error"]), flush=True)
        time.sleep(2)


def summarise(jobs):
    rows = []
    for job in jobs:
        p = os.path.join(LOGS, job["name"] + ".json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        rs = [r for r in d.get("results", []) if "decode_tok_s" in r]
        if not rs:
            rows.append((d["name"], "ERR:%s" % d.get("error")))
            continue
        by = {}
        for r in rs:
            by.setdefault(r["prompt"], []).append(r["decode_tok_s"])
        s = " ".join("%s=%.1f" % (k, sorted(v)[len(v) // 2]) for k, v in by.items())
        rows.append((d["name"], s))
    for n, s in rows:
        print("%-24s %s" % (n, s))


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: sweep_runner.py jobs.json")
    os.makedirs(LOGS, exist_ok=True)
    jobs = json.load(open(sys.argv[1], encoding="utf-8"))
    for job in jobs:
        run_job(job)
    print("== SUMMARY ==")
    summarise(jobs)


if __name__ == "__main__":
    main()
