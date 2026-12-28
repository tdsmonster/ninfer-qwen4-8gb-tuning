#!/usr/bin/env python3
"""128k bench runner (Windows, stdlib): per job -> start server, cold TTFT on p120k (max_tokens=1),
then warm decode on p120k (256 tokens), record log memory lines, kill server.

Usage: python k128_runner.py jobs_k2.json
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
    jobs = json.load(open(sys.argv[1], encoding="utf-8"))
    text = open(os.path.join(HERE, "prompts_long", "p120k.txt"), encoding="utf-8").read()
    out = []
    for job in jobs:
        name = job["name"]
        lp = os.path.join(LOGS, "k128_%s.log" % name)
        log = open(lp, "wb")
        p = subprocess.Popen([EXE] + job["args"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        rec = {"name": name, "args": job["args"], "ready": False}
        if wait_ready(p):
            rec["ready"] = True
            try:
                a = bench_client.run_once(BASE + "/v1", "qwen4-35b-a3b", text, 1, 0.0, True, 1800)
                rec["prefill"] = {k: a.get(k) for k in ("prompt_tokens", "ttft_s", "completion_tokens")}
                n_dec = int(job.get("decodes", 1))
                rec["decodes"] = []
                for _ in range(n_dec):
                    b = bench_client.run_once(BASE + "/v1", "qwen4-35b-a3b", text, 256, 0.0, True, 1800)
                    rec["decodes"].append({k: b.get(k) for k in (
                        "prompt_tokens", "ttft_s", "decode_tok_s", "completion_tokens", "total_s")})
                rec["decode"] = rec["decodes"][0]
            except Exception as e:  # noqa: BLE001
                rec["error"] = repr(e)
        try:
            p.terminate(); p.wait(timeout=20)
        except Exception:
            p.kill()
        log.close()
        time.sleep(2)
        lines = open(lp, errors="ignore").read().splitlines()
        keys = ("capacity | KV", "sparse-attention KV", "pinned host memory", "expert cache",
                "could not be pinned", "expert-resident", "released", "engine ready", "ERROR", "refus")
        rec["log_notes"] = [l[24:200] for l in lines if any(k in l for k in keys)][:10]
        out.append(rec)
        print(json.dumps(rec, ensure_ascii=False)[:900], flush=True)
    json.dump(out, open(os.path.join(LOGS, "k128_results2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
