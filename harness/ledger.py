#!/usr/bin/env python3
"""Per-run turns/cost/tokens straight out of OpenCode's own session database.

These are the harness's numbers, not a hand tally. Sessions are mapped to runs
by the workspace directory each session ran in.

    python ledger.py

Note: K3 launched the day these runs happened and OpenRouter was queueing it, so
its wall-clock (and possibly its cost) reflect the queue, not the model. Turn
counts and capability are safe to read; K3 latency/cost are NOT publishable.
"""
import json
import os
import statistics as st
import sys
from collections import defaultdict

db = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/.local/share/opencode/opencode.db")

import sqlite3
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
cur = con.cursor()

sess = {sid: (d or "") for sid, d in cur.execute("SELECT id, directory FROM session")}
agg = defaultdict(lambda: dict(cost=0.0, out=0, inp=0, reason=0, cread=0, n=0))
for sid, data in cur.execute("SELECT session_id, data FROM message"):
    try:
        m = json.loads(data)
    except Exception:
        continue
    if m.get("role") != "assistant":
        continue
    a = agg[sid]
    a["n"] += 1
    a["cost"] += float(m.get("cost") or 0)
    t = m.get("tokens") or {}
    a["out"] += int(t.get("output") or 0)
    a["inp"] += int(t.get("input") or 0)
    a["reason"] += int(t.get("reasoning") or 0)
    a["cread"] += int((t.get("cache") or {}).get("read") or 0)

RUNS = ["k3_r1", "k3_r2", "k3_r3", "sonnet_r1", "sonnet_r2", "sonnet_r3"]

# Match on the FULL workspace path, not the basename. The go1 walking experiment
# used workspaces named sonnet_r2/sonnet_r3 too, and a basename match silently
# pulled ITS numbers (23 turns/$0.43) into this experiment's table.
# Workspaces live outside the harness tree so agents cannot walk up into ref/.
RUNS_DIR = os.environ.get("EVAL_ROOT", os.path.expanduser("~/.stack-eval"))

rows = {}
for sid, a in agg.items():
    d = os.path.abspath(sess.get(sid, "").rstrip("/")) if sess.get(sid) else ""
    if not d.startswith(RUNS_DIR + os.sep):
        continue
    base = os.path.basename(d)
    if base in RUNS:
        # a workspace may hold more than one session; keep the biggest
        if base not in rows or a["n"] > rows[base]["n"]:
            rows[base] = a

print(f"{'run':<11}{'turns':>7}{'cost$':>9}{'out_tok':>9}{'reason':>9}{'cache_read':>12}")
for k in RUNS:
    a = rows.get(k)
    if a:
        print(f"{k:<11}{a['n']:>7}{a['cost']:>9.4f}{a['out']:>9}{a['reason']:>9}{a['cread']:>12}")
    else:
        print(f"{k:<11}{'-':>7}")

for mdl, keys in (("Kimi-K3", ["k3_r1", "k3_r2", "k3_r3"]),
                  ("Sonnet-5", ["sonnet_r1", "sonnet_r2", "sonnet_r3"])):
    ks = [k for k in keys if k in rows]
    if not ks:
        continue
    t = [rows[k]["n"] for k in ks]
    c = [rows[k]["cost"] for k in ks]
    print(f"\n{mdl}: turns median={st.median(t):.0f} range={min(t)}-{max(t)} | "
          f"cost median=${st.median(c):.2f} range=${min(c):.2f}-${max(c):.2f}"
          + ("   [cost/latency confounded by launch-day queue - do not publish]"
             if mdl == "Kimi-K3" else ""))
