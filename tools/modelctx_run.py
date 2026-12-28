#!/usr/bin/env python3
"""Per model config: start ninfer-serve, run longctx suite (thinking disabled), kill server.

Usage: python modelctx_run.py jobs_ctx.json
jobs_ctx.json: [{"name":"iq2s","args":["--config","configs\\qwen4-8gb-128k-iq2s.ini"],
                 "out":"results/iq2s_int8_nothink.json", "extra_ctx":["--category","needles_single"]}]
"""
import json, os, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(HERE, "logs")
EXE = os.path.join(ROOT, "ninfer-serve.exe")
BASE = "http://127.0.0.1:8080"
CTX = os.path.join(HERE, "longctx")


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
    for job in jobs:
        name = job["name"]
        lp = os.path.join(LOGS, "mctx_%s.serve.log" % name)
        log = open(lp, "wb")
        p = subprocess.Popen([EXE] + job["args"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        ok = wait_ready(p)
        print("[%s] ready=%s" % (name, ok), flush=True)
        if ok:
            env = dict(os.environ)
            env["LONGCTX_NOTHINK"] = "1"
            cmd = [sys.executable, os.path.join(CTX, "run_longctx.py"), "--base", BASE + "/v1",
                   "--model", "qwen4-35b-a3b", "--out", job["out"]] + job.get("extra_ctx", [])
            r = subprocess.run(cmd, cwd=CTX, env=env, capture_output=True, text=True)
            tail = (r.stdout or "").strip().splitlines()[-6:]
            print("\n".join(tail), flush=True)
            if r.returncode != 0:
                print("RC", r.returncode, (r.stderr or "")[-500:], flush=True)
        try:
            p.terminate(); p.wait(timeout=20)
        except Exception:
            p.kill()
        log.close()
        time.sleep(2)


if __name__ == "__main__":
    main()
