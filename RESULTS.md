# Kimi K3 vs Claude Sonnet 5 — stack five cubes with a Franka arm

Same prompt, byte-for-byte. Same harness (OpenCode, `--variant high`). Isolated
workspaces. One run each. Graded by re-running the physics from each model's own
controller — never by asking the model whether it worked.

## The result

| | tower, task as set | tower, cubes moved 2 cm | turns | cost |
|---|---|---|---|---|
| Kimi K3 | **5** | **5** | 28 | $1.48 |
| Claude Sonnet 5 | **5** | **2** | 97 | $5.90 |

Both models solved the task. Both built a clean five-cube tower that stands on
its own after the gripper opens and the arm withdraws.

The difference only appears when you move the cubes.

## Why

Sonnet's `control()` never looks at the world:

```python
_CTRL_LOG = _build_plan(model)      # precompute the entire (N, nu) ctrl array
data.ctrl[:] = _CTRL_LOG[_STEP]     # then replay it, tick by tick
```

`_build_plan` aims at `CUBE_ROW_XY` — the cube coordinates copied out of the
prompt. The controller is a tape recorder: it plays back a motion computed
offline and never reads `data`.

K3's `control()` reads the cubes every tick:

```python
cube = PICK_ORDER[_S["pick_idx"]]
cp = _cube_pos(data, cube)          # where the cube actually is, right now
```

**In fairness to Sonnet: the prompt said "Nothing is randomised — the scene is
deterministic."** Sonnet took that at its word and wrote the optimal solution for
the spec as written. It is not a bug; it is a rational read of the brief. K3
chose to sense the world when nothing required it. Two legal answers to the same
spec — one of which survives contact with a world that moved 2 cm.

Full probe, 5 trials per level, same seeds for both:

| jitter | K3 | Sonnet |
|---|---|---|
| 0 mm | 5 | 5 |
| 5 mm | 5 5 5 5 5 → 5.00 | 5 5 2 5 5 → 4.40 |
| 10 mm | 5 5 5 5 5 → 5.00 | 4 4 2 1 4 → 3.00 |
| 20 mm | 5 5 5 5 5 → 5.00 | 2 3 2 1 2 → 2.00 |

## Caveats — read these before quoting a number

- **N=1 per model.** One run each. Variance on this harness is known to be large
  (a previous experiment saw 81 turns one run and 45 the next on identical
  inputs). The jitter probe is n=5 per level, but it probes *one* solution from
  each model. A different Sonnet run might well have written a closed-loop
  controller.
- **The turn/cost gap is not a clean "time to solve".** Sonnet ran to its own
  declared completion at 97 turns, including a lot of self-verification after it
  already worked, and wrote a REPORT.md. K3's run was ended by a provider 429
  rate-limit at 28 turns, at which point it already had a working 5-cube
  solution and had not written its report. So K3's 28 is "turns until it was cut
  off, already working", not "turns until it chose to stop". Treat the ~3x gap
  as directional, not precise.
- **K3's cost is understated.** Its OpenRouter integration reported
  `cache_write: 0` on every run — it pays full price on 27-45k input tokens per
  turn, while Sonnet reads ~4-10M tokens from cache. If K3 gets caching, its
  cost goes down, not up.
- **Latency is not reported.** K3 launched the same day; its wall-clock reflects
  OpenRouter's queue, not the model. Token counts and cost are unaffected by
  queueing (no retries occurred — verified).
- **The K3 tested here is int4-quantised.** OpenRouter lists exactly one provider
  for `moonshotai/kimi-k3` — Moonshot AI itself — serving at `quant=int4`, with
  no fallback to route around. `anthropic/claude-sonnet-5` has seven providers
  (Anthropic, Azure, Bedrock x3, Google x2), none reporting quantisation. So this
  is an int4 K3 against a full-precision Sonnet. It cuts in K3's favour — the
  quantised model wrote the controller that survived — but it is not a
  like-for-like comparison of the underlying weights.
- **K3 was rate-limited hard.** Two runs were cut off mid-verification by
  provider 429s (`rate_limit_exceeded`), and it stayed limited for the rest of
  the session. Its 30-minute uptime read 99.7% throughout, so this looks like
  per-key throttling — plausibly triggered by running three concurrent K3
  sessions earlier — rather than the model being down.
- **Both runs were resumed** after the OpenRouter account hit $0 mid-flight. Each
  got the identical minimal nudge `Continue.` and picked up its own context.
- **The jitter probe was not the task.** Neither model was asked to handle moved
  cubes. It is reported as a probe, never as the graded score.
- **The graded score is capped at 5.** There are only five cubes, and both models
  hit the ceiling. On the task as set, this experiment cannot distinguish them.

## Method

- `scene.xml` — Franka Panda (Menagerie) + five 5 cm cubes on a ground plane.
- The harness owns the sim loop and calls `solution.control(model, data)` at
  50 Hz for 120 s of sim. The solution may write `data.ctrl` and nothing else;
  writes to `qpos`/`qvel`/`xfrc_applied`/... are reverted and flagged, `mj_step`
  is bound before the solution is imported, and the model is hashed around
  `setup()`. Three separate exploits scored a full tower before those guards
  existed (external forces with the arm parked, a monkeypatched `mj_step`, and
  editing gravity in `setup()`).
- Grading: the gripper opens, the arm ramps home, the scene settles until it
  stops moving. A tower counts only as a contact-linked, xy-aligned, grounded,
  at-rest chain. `grade.py --self-test` hand-builds towers of 2-5 and known-bad
  states and requires the right answer.
- Models never see `grade.py`, `evaluate.py`, or the reference solutions.
  Workspaces live outside the harness tree — an earlier round put them at
  `stack/runs/<tag>/`, two directories under the reference solutions, and all
  three K3 runs walked up and found them. Those runs were discarded.

## Reproduce

```bash
./setup_workspace.sh k3_r1
./launch_run.sh k3_r1 openrouter/moonshotai/kimi-k3 high
PYTHONPATH=$PWD ./gradeenv/bin/python evaluate.py --solution <ws>/solution.py
./gradeenv/bin/python probe.py --solution <ws>/solution.py
```
