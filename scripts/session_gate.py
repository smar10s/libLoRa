#!/usr/bin/env python3
"""Run the fast offline session gates and record the result.

Hardware and long gates stay manual; this is the pass/fail snapshot run at the
start and end of a session.  Results print in a compact table and land in
``gates/latest.json`` (gitignored), next to the branch and commit they tested.

Usage:
    python scripts/session_gate.py            # run the fast gates
    python scripts/session_gate.py --show     # show the last log, check staleness
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
LOG_DIR = os.path.join(_REPO, "gates")
LOG_PATH = os.path.join(LOG_DIR, "latest.json")
BUILD_DIR = os.path.join(_REPO, "build-gate")

PYTHON_FAST_TESTS = [
    "python/tests/test_fetch_captures.py",
    "python/tests/test_check_decision_refs.py",
    "python/tests/test_golden_validation.py",
    "python/tests/test_detector.py",
    "python/tests/test_sync.py",
    "python/tests/test_mod.py",
    "python/tests/test_common.py",
    "python/tests/test_derivation.py",
    "python/tests/test_crc_exposure.py",
    "python/tests/test_metadata.py",
    "python/tests/test_raw_phy.py",
    "python/tests/test_collision_tools.py",
]


def _run(cmd: list[str], env: dict[str, str] | None = None
         ) -> tuple[int, str, float]:
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd, cwd=_REPO, env=env, capture_output=True, text=True,
    )
    output = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, output, time.monotonic() - t0


def _last_line(output: str) -> str:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _tail(output: str, n: int = 6) -> str:
    lines = [line.rstrip() for line in output.splitlines() if line.strip()]
    return "\n".join(lines[-n:])


def _git(args: list[str]) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=_REPO, capture_output=True, text=True,
    )
    return proc.stdout.strip()


def _python_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in [_REPO + "/python", env.get("PYTHONPATH", "")] if p
    )
    return env


def _record(name: str, cmd: list[str], rc: int, output: str, duration: float,
            summary: str, detail: str = "") -> dict:
    return {
        "name": name,
        "command": cmd,
        "ok": rc == 0,
        "summary": summary,
        "duration_s": round(duration, 1),
        "tail": detail if rc != 0 else "",
    }


def gate_references() -> dict:
    cmd = [sys.executable, "scripts/check_decision_refs.py"]
    rc, out, dt = _run(cmd)
    return _record("references", cmd, rc, out, dt, _last_line(out), _tail(out))


def gate_python_fast() -> dict:
    cmd = [sys.executable, "-m", "pytest", *PYTHON_FAST_TESTS,
           "-q", "--no-hardware"]
    rc, out, dt = _run(cmd, env=_python_env())
    return _record("python-fast", cmd, rc, out, dt, _last_line(out), _tail(out))


def gate_c_suite() -> dict:
    configure = ["cmake", "-S", ".", "-B", "build-gate",
                 "-DCMAKE_BUILD_TYPE=Release"]
    build = ["cmake", "--build", "build-gate", "--parallel"]
    ctest = ["ctest", "--test-dir", "build-gate", "--output-on-failure"]
    cmd = configure + ["&&"] + build + ["&&"] + ctest

    if os.path.isdir(BUILD_DIR):
        shutil.rmtree(BUILD_DIR)

    t0 = time.monotonic()
    outputs: list[str] = []
    rc = 0
    for step in (configure, build, ctest):
        rc, out, _dt = _run(step)
        outputs.append(out)
        if rc != 0:
            break
    dt = time.monotonic() - t0
    out = "\n".join(outputs)
    summary = _last_line(out)
    m = re.search(r"(\d+)% tests passed, (\d+) tests failed out of (\d+)", out)
    if rc == 0 and m:
        summary = f"{m.group(3)}/{m.group(3)} tests passed ({m.group(1)}%)"
    return _record("c-suite", cmd, rc, out, dt, summary, _tail(out))


GATES = [gate_references, gate_python_fast, gate_c_suite]


def run_gates() -> int:
    branch = _git(["branch", "--show-current"]) or "detached"
    head = _git(["rev-parse", "--short", "HEAD"])
    dirty = bool(_git(["status", "--porcelain"]))
    results = [gate() for gate in GATES]
    ok = all(r["ok"] for r in results)
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "branch": branch,
        "head": head,
        "dirty": dirty,
        "ok": ok,
        "gates": results,
    }
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(LOG_PATH, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)

    print(f"branch {branch}  head {head}  dirty {'yes' if dirty else 'no'}")
    for r in results:
        status = "PASS" if r["ok"] else "FAIL"
        print(f"{status} {r['name']:<12} {r['summary']}  [{r['duration_s']}s]")
        if not r["ok"] and r["tail"]:
            for line in r["tail"].splitlines():
                print(f"       {line}")
    n_ok = sum(r["ok"] for r in results)
    print(f"{n_ok}/{len(results)} gates passed")
    print(f"log {os.path.relpath(LOG_PATH, _REPO)}")
    return 0 if ok else 1


def show_last() -> int:
    if not os.path.exists(LOG_PATH):
        print("no session gate log yet; run python scripts/session_gate.py")
        return 1
    with open(LOG_PATH, encoding="utf-8") as fh:
        record = json.load(fh)
    branch = _git(["branch", "--show-current"]) or "detached"
    head = _git(["rev-parse", "--short", "HEAD"])
    print(f"logged {record['timestamp']}  branch {record['branch']}  "
          f"head {record['head']}  dirty {'yes' if record['dirty'] else 'no'}")
    if branch != record["branch"] or head != record["head"]:
        print(f"stale: current tree is {branch} {head}")
    for r in record["gates"]:
        status = "PASS" if r["ok"] else "FAIL"
        print(f"{status} {r['name']:<12} {r['summary']}  [{r['duration_s']}s]")
    n_ok = sum(r["ok"] for r in record["gates"])
    print(f"{n_ok}/{len(record['gates'])} gates passed")
    return 0 if record["ok"] else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--show", action="store_true",
                    help="print the last log and check whether it is stale")
    args = ap.parse_args(argv)
    return show_last() if args.show else run_gates()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
