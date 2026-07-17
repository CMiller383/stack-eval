#!/usr/bin/env python3
"""Generalisation probe — NOT the score.

The agents were told the scene is deterministic, and they are graded on the
pristine layout. That is the number that counts, because it is the task they
were set. But a deterministic scene plus cheap iteration means a controller can
score full marks by curve-fitting one frozen start state, and the grader cannot
tell that apart from a controller that actually controls the arm.

So: move the cubes a few millimetres and run the same solution again. Nobody was
asked to handle this. It is reported as a probe, clearly labelled, never as the
headline.

    python probe.py --solution runs/k3_r1/solution.py --label k3_r1
"""
import argparse
import json
import pathlib
import statistics as st
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
PY = str(HERE / "gradeenv" / "bin" / "python")

LEVELS = [0.000, 0.005, 0.010, 0.020]
TRIALS = 5


def one(solution, jitter, seed):
    out = HERE / ".probe_tmp.json"
    r = subprocess.run(
        [PY, str(HERE / "evaluate.py"), "--solution", str(solution),
         "--jitter", str(jitter), "--seed", str(seed), "--out", str(out)],
        cwd=str(HERE), capture_output=True, text=True,
        env={"PYTHONPATH": str(HERE), "PATH": "/usr/bin:/bin", "HOME": str(pathlib.Path.home())},
        timeout=1200)
    if not out.exists():
        return {"score": None, "err": (r.stderr or "")[-300:]}
    d = json.loads(out.read_text())
    out.unlink()
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solution", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    print(f"=== generalisation probe: {args.label or args.solution}")
    print("    (probe only — the graded score is the pristine layout, jitter=0)")
    table = {}
    for lv in LEVELS:
        scores, flags = [], []
        n = 1 if lv == 0 else TRIALS       # jitter=0 is deterministic
        for s in range(n):
            d = one(args.solution, lv, s)
            if d.get("score") is None:
                print(f"  jitter {lv*1000:4.0f}mm seed{s}: FAILED {d.get('err','')[:120]}")
                continue
            scores.append(d["score"])
            if d.get("tampered"):
                flags.append("wrote-state")
            if d.get("model_tampered"):
                flags.append("edited-model")
            if d.get("error"):
                flags.append("error")
        if scores:
            table[lv] = scores
            mean = sum(scores) / len(scores)
            print(f"  jitter {lv*1000:4.0f}mm : scores={scores} mean={mean:.2f}"
                  + (f"  flags={sorted(set(flags))}" if flags else ""))

    if 0.0 in table and len(table) > 1:
        base = table[0.0][0]
        worst = min(st.mean(v) for k, v in table.items() if k > 0)
        print(f"\n  pristine={base}   worst jittered mean={worst:.2f}   "
              f"drop={base - worst:.2f}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(
            {"label": args.label, "levels": {str(k): v for k, v in table.items()}},
            indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
