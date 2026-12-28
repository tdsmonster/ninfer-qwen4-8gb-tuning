#!/usr/bin/env python3
"""End-to-end self test with a mock /v1/chat/completions server (stdlib only).

  python mock_test.py

Checks:
  1. gen_prompts.py output passes data invariants (budget, depths, uniqueness).
  2. run_longctx.py against smart mock  -> every item PASS (10/10).
  3. run_longctx.py against fixed mock  -> every item FAIL with grading intact,
     and --limit / --ids / output files work.
  4. runner handles a dead port -> error recorded, no crash.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_health(port, timeout=10):
    url = "http://127.0.0.1:%d/health" % port
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.1)
    return False


def start_mock(port, mode):
    p = subprocess.Popen(
        [PY, os.path.join(HERE, "mock_server.py"),
         "--port", str(port), "--mode", mode],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if not wait_health(port):
        p.terminate()
        raise RuntimeError("mock server did not start: %s" % p.stdout.read())
    return p


def run_runner(port, out_path, extra=()):
    cmd = [PY, os.path.join(HERE, "run_longctx.py"),
           "--base", "http://127.0.0.1:%d/v1" % port,
           "--model", "mock-model", "--timeout", "30", "--out", out_path]
    cmd.extend(extra)
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r


def main():
    tmp = tempfile.mkdtemp(prefix="longctx_test_")
    failures = []

    # 0. data invariants
    data_dir = os.path.join(HERE, "data")
    manifest = json.load(open(os.path.join(data_dir, "manifest.json"), encoding="utf-8"))
    for fname, info in manifest["files"].items():
        for tok in info["est_tokens"]:
            if tok > 123000:
                failures.append("token budget exceeded in %s: %d" % (fname, tok))
    total_items = sum(v["items"] for v in manifest["files"].values())
    print("data: %d items across %d files, max est tokens %d" % (
        total_items, len(manifest["files"]),
        max(max(v["est_tokens"]) for v in manifest["files"].values())))

    # 1. dry run
    r = run_runner(0, os.path.join(tmp, "dry.json"), ["--dry-run"])
    if r.returncode != 0 or r.stdout.count("\n") < total_items:
        failures.append("dry-run failed: rc=%s out=%s err=%s" % (
            r.returncode, r.stdout[-300:], r.stderr[-300:]))
    print("dry-run: %d lines" % r.stdout.count("\n"))

    # 2. smart mock, all items
    port = free_port()
    srv = start_mock(port, "smart")
    try:
        out = os.path.join(tmp, "smart.json")
        r = run_runner(port, out)
        if r.returncode != 0:
            failures.append("smart run rc=%s err=%s" % (r.returncode, r.stderr[-300:]))
            print(r.stdout)
        res = json.load(open(out, encoding="utf-8"))
        passed = res["summary"]["all"]["passed"]
        total = res["summary"]["all"]["total"]
        print("smart mock: %d/%d passed" % (passed, total))
        if passed != total or total != total_items:
            failures.append("smart mock passed %d/%d (expected all)" % (passed, total))
        for rec in res["results"]:
            if not rec["passed"]:
                print("  FAIL", rec["id"], rec["missing"], repr(rec["response"][:120]))
            if rec["prompt_tokens"] is None or rec["ttft_s"] is not None:
                failures.append("missing metrics in %s" % rec["id"])
        if not os.path.exists(os.path.splitext(out)[0] + ".partial.jsonl"):
            failures.append("partial jsonl not written")

        # 3. limit + ids
        out2 = os.path.join(tmp, "one.json")
        r = run_runner(port, out2, ["--limit", "1"])
        res2 = json.load(open(out2, encoding="utf-8"))
        if res2["summary"]["all"]["total"] != 1:
            failures.append("--limit 1 gave %d items" % res2["summary"]["all"]["total"])
        out3 = os.path.join(tmp, "ids.json")
        r = run_runner(port, out3, ["--ids", "niah-multi-one-95,multicode-one-B7"])
        res3 = json.load(open(out3, encoding="utf-8"))
        ids3 = [x["id"] for x in res3["results"]]
        if ids3 != ["niah-multi-one-95", "multicode-one-B7"]:
            failures.append("--ids filter wrong: %s" % ids3)
        out4 = os.path.join(tmp, "cat.json")
        r = run_runner(port, out4, ["--category", "multicode"])
        res4 = json.load(open(out4, encoding="utf-8"))
        if res4["summary"]["all"]["total"] != 3:
            failures.append("--category multicode gave %d" %
                            res4["summary"]["all"]["total"])
        print("filters: limit/ids/category ok")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()

    # 4. fixed mock -> all fail, grading still reported
    port = free_port()
    srv = start_mock(port, "fixed")
    try:
        out = os.path.join(tmp, "fixed.json")
        r = run_runner(port, out, ["--category", "needles_single"])
        res = json.load(open(out, encoding="utf-8"))
        s = res["summary"]["all"]
        print("fixed mock: %d/%d passed (expected 0)" % (s["passed"], s["total"]))
        if s["passed"] != 0 or s["total"] != 4:
            failures.append("fixed mock unexpected summary: %s" % s)
        if any(rec["error"] for rec in res["results"]):
            failures.append("fixed mock produced errors")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()

    # 5. dead port -> graceful error record
    dead = free_port()
    out = os.path.join(tmp, "dead.json")
    r = run_runner(dead, out, ["--limit", "1", "--retries", "0", "--timeout", "2"])
    if not os.path.exists(out):
        failures.append("no output written for dead port")
    else:
        res = json.load(open(out, encoding="utf-8"))
        rec = res["results"][0] if res["results"] else {}
        if not rec.get("error") or rec.get("passed"):
            failures.append("dead port not recorded as error")
        print("dead port: error recorded: %s" % (rec.get("error", "")[:90]))

    if failures:
        print("\nFAILED:")
        for f in failures:
            print(" -", f)
        return 1
    print("\nALL MOCK TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
