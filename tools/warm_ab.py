#!/usr/bin/env python3
"""Warm-prefix A/B runner (Windows, stdlib).

jobs json: [{"name": "q8", "args": [...]}, {"name": "iq4", "args": [...]}, ...]
For each round: for each job: start server -> for each prompt (code/zh/digits)
  send 1 warmup (16 tok) + 2 runs (512 tok) using bench_client.run_once -> record decode tok/s -> kill server.
Outputs bench\\logs\\warm_ab.json and prints per variant medians.
"""
import json, os, subprocess, sys, time, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(HERE, "logs")
EXE = os.path.join(ROOT, "ninfer-serve.exe")
BASE = "http://127.0.0.1:8080"
sys.path.insert(0, HERE)
import bench_client  # noqa: E402
import urllib.request  # noqa: E402


def health(t=2.0):
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=t) as r:
            return r.status == 200
    except Exception:
        return False


def wait_ready(p, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            return False
        if health():
            return True
        time.sleep(1.0)
    return False


def run_variant(job, prompts, runs=2):
    if health():
        raise SystemExit("port busy before %s" % job["name"])
    log = open(os.path.join(LOGS, "warm_%s.log" % job["name"]), "wb")
    p = subprocess.Popen([EXE] + job["args"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    out = {"name": job["name"], "args": job["args"], "results": [], "ready": False}
    if wait_ready(p):
        out["ready"] = True
        for pname in prompts:
            text = open(os.path.join(HERE, "prompts", pname + ".md"), encoding="utf-8").read()
            bench_client.run_once(BASE + "/v1", "qwen4-35b-a3b", text, 16, 0.0, True, 600)
            for i in range(runs):
                r = bench_client.run_once(BASE + "/v1", "qwen4-35b-a3b", text, 512, 0.0, True, 600)
                r["prompt"] = pname
                out["results"].append(r)
    try:
        p.terminate(); p.wait(timeout=15)
    except Exception:
        p.kill()
    log.close()
    time.sleep(2)
    return out


def main():
    jobs = json.load(open(sys.argv[1], encoding="utf-8"))
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    prompts = ["code", "zh_chat", "digits"]
    allruns = []
    for rd in range(rounds):
        for job in jobs:
            o = run_variant(job, prompts)
            o["round"] = rd
            allruns.append(o)
            print("round %d %s: %s" % (rd, job["name"], [(x["prompt"], x["decode_tok_s"]) for x in o["results"]]), flush=True)
    json.dump(allruns, open(os.path.join(LOGS, "warm_ab.json"), "w"), indent=1)
    print("== SUMMARY ==")
    names = [j["name"] for j in jobs]
    for nm in names:
        rs = [x for o in allruns if o["name"] == nm for x in o["results"]]
        if not rs:
            print(nm, "no results"); continue
        line = []
        for pn in prompts:
            xs = sorted(x["decode_tok_s"] for x in rs if x["prompt"] == pn)
            line.append("%s=%s(med %.1f)" % (pn, xs, xs[len(xs)//2]))
        print(nm, " | ".join(line))


if __name__ == "__main__":
    main()
