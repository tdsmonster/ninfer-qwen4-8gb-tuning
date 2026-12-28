#!/usr/bin/env python3
"""NInfer perplexity gate runner (Windows, Python 3.12, stdlib only).

Usage (on Windows, cwd = <engine_dir>):
    python bench\\ppl_runner.py bench\\jobs_ppl_demo.json
    python bench\\ppl_runner.py bench\\jobs_ppl_demo.json --check
    python bench\\ppl_runner.py bench\\jobs_ppl_demo.json --force

Jobs file: JSON list of
    {"name": str,
     "args": [str, ...],          # model / config / option flags
     "corpus": "eval/corpora/.../manifest.json",
     "extra": [str, ...]}         # corpus flags, e.g. ["--quick"] (optional)

For each job: run ninfer-perplexity.exe with
    <args> --corpus <corpus> <extra> --output bench\\logs\\ppl_out\\<name>
(cwd = <engine_dir>), capture stdout/stderr to bench\\logs\\ppl_<name>.log,
then save the report and key fields to bench\\logs\\ppl_<name>.json.
Existing bench\\logs\\ppl_<name>.json is skipped unless --force is given.
--check validates manifests / stream files / exe / config paths only; it never
starts the engine and never touches the GPU.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # <engine_dir>
LOGS = os.path.join(HERE, "logs")
OUT_BASE = os.path.join(LOGS, "ppl_out")
EXE = os.path.join(ROOT, "ninfer-perplexity.exe")


def resolve(path):
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(ROOT, path))


def check_job(job):
    """Validate a job without running the engine. Returns list of error strings."""
    errors = []
    name = job.get("name")
    if not isinstance(name, str) or not name:
        errors.append("job has no name")
        return errors
    if not isinstance(job.get("args", []), list):
        errors.append("%s: args must be a list" % name)
    if not isinstance(job.get("extra", []), list):
        errors.append("%s: extra must be a list" % name)
    args = list(job.get("args", []))
    for i, a in enumerate(args):
        if a in ("--config", "--ngram-table") and i + 1 < len(args):
            p = resolve(args[i + 1])
            if not os.path.isfile(p):
                errors.append("%s: missing file for %s: %s" % (name, a, p))
    corpus = job.get("corpus")
    if not corpus:
        errors.append("%s: corpus is required" % name)
        return errors
    manifest = resolve(corpus)
    if not os.path.isfile(manifest):
        errors.append("%s: missing corpus manifest: %s" % (name, manifest))
        return errors
    try:
        with open(manifest, "r", encoding="utf-8") as fh:
            root = json.load(fh)
    except Exception as exc:  # noqa: BLE001
        errors.append("%s: bad manifest JSON %s: %r" % (name, manifest, exc))
        return errors
    streams = root.get("streams")
    modes = root.get("modes")
    if not isinstance(streams, list) or not isinstance(modes, dict):
        errors.append("%s: manifest needs streams[] and modes{}" % name)
        return errors
    by_id = {}
    for stream in streams:
        if not isinstance(stream, dict) or "id" not in stream or "path" not in stream:
            errors.append("%s: malformed stream entry in %s" % (name, manifest))
            continue
        by_id[stream["id"]] = stream
    quick = "--quick" in job.get("extra", [])
    mode = "quick" if quick else "full"
    selected = modes.get(mode)
    if not isinstance(selected, list) or not selected:
        errors.append("%s: manifest has no '%s' stream list" % (name, mode))
        return errors
    base = os.path.dirname(manifest)
    for sid in selected:
        if sid not in by_id:
            errors.append("%s: mode %s names unknown stream %s" % (name, mode, sid))
            continue
        rel = by_id[sid].get("path", "")
        if os.path.isabs(rel):
            errors.append("%s: stream %s path is absolute (must be relative)" % (name, sid))
            continue
        path = os.path.normpath(os.path.join(base, rel))
        if not os.path.isfile(path):
            errors.append("%s: missing stream file %s -> %s" % (name, sid, path))
            continue
        try:
            with open(path, "rb") as fh:
                data = fh.read()
            if not data:
                errors.append("%s: empty stream file %s" % (name, path))
            else:
                data.decode("utf-8")
        except UnicodeDecodeError:
            errors.append("%s: stream file is not UTF-8: %s" % (name, path))
        except OSError as exc:
            errors.append("%s: cannot read stream file %s: %r" % (name, path, exc))
    return errors


def run_job(job, force=False):
    name = job["name"]
    out_json = os.path.join(LOGS, "ppl_%s.json" % name)
    if os.path.exists(out_json) and not force:
        print("[skip] %s exists" % os.path.basename(out_json), flush=True)
        try:
            with open(out_json, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return None

    out_dir = os.path.join(OUT_BASE, name)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(LOGS, "ppl_%s.log" % name)
    cmd = [EXE] + list(job.get("args", [])) + ["--corpus", job["corpus"]] + \
          list(job.get("extra", [])) + ["--output", out_dir]
    print("[start] %s : %s" % (name, " ".join(cmd)), flush=True)
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    t0 = time.time()
    rc = None
    err = None
    try:
        with open(log_path, "wb") as lf:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
            rc = proc.returncode
    except Exception as exc:  # noqa: BLE001
        err = repr(exc)
    elapsed = time.time() - t0

    report_path = os.path.join(out_dir, "report.json")
    summary = {
        "name": name,
        "cmd": cmd,
        "corpus": job["corpus"],
        "args": job.get("args", []),
        "extra": job.get("extra", []),
        "started": started,
        "elapsed_s": round(elapsed, 1),
        "returncode": rc,
        "error": err,
        "report_path": report_path if os.path.isfile(report_path) else None,
        "log": log_path,
    }
    if rc == 0 and os.path.isfile(report_path):
        try:
            with open(report_path, "r", encoding="utf-8") as fh:
                report = json.load(fh)
            overall = report.get("overall", {})
            summary.update({
                "mean_nll": overall.get("mean_nll"),
                "perplexity": overall.get("perplexity"),
                "scored_tokens": overall.get("scored_tokens"),
                "artifact": report.get("artifact", {}).get("name"),
                "kv_dtype": report.get("execution", {}).get("kv_dtype"),
                "context_tokens": report.get("execution", {}).get("context_tokens"),
                "stride_tokens": report.get("execution", {}).get("stride_tokens"),
                "scored_tokens_per_second": report.get("timing", {}).get("scored_tokens_per_second"),
                "load_seconds": report.get("timing", {}).get("load_seconds"),
                "corpus_id": report.get("corpus", {}).get("id"),
                "corpus_mode": report.get("corpus", {}).get("mode"),
                "domains": {d.get("domain"): {
                    "scored_tokens": d.get("scored_tokens"),
                    "mean_nll": d.get("mean_nll"),
                    "perplexity": d.get("perplexity"),
                } for d in report.get("domains", [])},
                "report": report,
            })
        except Exception as exc:  # noqa: BLE001
            summary["error"] = "cannot read report.json: %r" % (exc,)
    elif summary["error"] is None:
        summary["error"] = "exit code %r (report.json %s)" % (
            rc, "missing" if not os.path.isfile(report_path) else "present")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("[done] %s rc=%r elapsed=%.1fs %s" % (
        name, rc, elapsed, summary.get("error") or ""), flush=True)
    return summary


def fmt_row(s):
    if not s:
        return "%-28s %s" % ("?", "FAIL")
    nll = s.get("mean_nll")
    ppl = s.get("perplexity")
    tok = s.get("scored_tokens")
    status = "ok" if s.get("error") in (None, "") else "FAIL"
    return "%-28s %12s %12s %10s %8s  %s" % (
        s.get("name", "?"),
        "%.6f" % nll if isinstance(nll, (int, float)) else "-",
        "%.6f" % ppl if isinstance(ppl, (int, float)) else "-",
        tok if tok is not None else "-",
        "%.0fs" % s["elapsed_s"] if s.get("elapsed_s") is not None else "-",
        status)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jobs", nargs="?", default=os.path.join(HERE, "jobs_ppl_demo.json"),
                        help="path to jobs JSON (default bench\\jobs_ppl_demo.json)")
    parser.add_argument("--check", action="store_true",
                        help="validate jobs/corpora/exe only; do not run GPU work")
    parser.add_argument("--force", action="store_true",
                        help="rerun jobs whose bench\\logs\\ppl_<name>.json already exists")
    args = parser.parse_args()

    jobs_path = args.jobs
    if not os.path.isabs(jobs_path) and not os.path.exists(jobs_path):
        jobs_path = os.path.join(ROOT, jobs_path)
    with open(jobs_path, "r", encoding="utf-8") as fh:
        jobs = json.load(fh)
    if not isinstance(jobs, list):
        sys.exit("jobs file must be a JSON list")

    errors = []
    if not os.path.isfile(EXE):
        errors.append("missing executable: %s" % EXE)
    for job in jobs:
        errors.extend(check_job(job))

    if args.check:
        for line in errors:
            print("[check][FAIL] " + line)
        if not errors:
            print("[check] OK: %d job(s), exe/config/corpus/stream files present" % len(jobs))
        sys.exit(1 if errors else 0)

    if errors:
        for line in errors:
            print("[preflight][FAIL] " + line)
        sys.exit(1)

    os.makedirs(OUT_BASE, exist_ok=True)
    results = []
    for job in jobs:
        results.append(run_job(job, force=args.force))

    print("\n%-28s %12s %12s %10s %8s  %s" % (
        "name", "mean_nll", "perplexity", "tokens", "elapsed", "status"))
    print("-" * 90)
    for item in results:
        print(fmt_row(item))


if __name__ == "__main__":
    main()
