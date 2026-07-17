# stack-eval

**Kimi K3 vs Claude Sonnet 5: stack five cubes with a Franka arm.**

Same prompt, byte-for-byte. Same harness (OpenCode, `--variant high`). Isolated workspaces.
One run each. Graded by re-running the physics from each model's own controller — never by
asking the model whether it worked.

## Result

| | tower, task as set | tower, cubes moved 2 cm | turns | cost |
|---|---|---|---|---|
| **Kimi K3** | **5** | **5** | 36 | $2.00 |
| **Claude Sonnet 5** | **5** | **2** | 97 | $5.90 |

**Both models solved the task.** Both built a clean five-cube tower that stands on its own
after the gripper opens and the arm withdraws. On the task as set, this experiment cannot
distinguish them — the metric caps at 5 and both hit the ceiling.

**The difference only appears when you move the cubes.**

## Why

Sonnet's `control()` never looks at the world:

```python
_CTRL_LOG = _build_plan(model)      # precompute the entire (N, nu) ctrl array
data.ctrl[:] = _CTRL_LOG[_STEP]     # then replay it, tick by tick
```

`_build_plan` aims at the cube coordinates copied out of the prompt. The controller is a
tape recorder: it plays back a motion computed offline and never reads `data`.

K3's `control()` reads the cubes every tick:

```python
cube = PICK_ORDER[_S["pick_idx"]]
cp = _cube_pos(data, cube)          # where the cube actually is, right now
```

**In fairness to Sonnet: the prompt said "Nothing is randomised — the scene is
deterministic."** Sonnet took that at its word and wrote the optimal solution for the spec
as written. It isn't a bug; it's a rational read of the brief. K3 chose to sense the world
when nothing required it. Two legal answers to the same spec — one of which survives contact
with a world that moved 2 cm.

Jitter probe, 5 trials per level, same seeds for both:

| jitter | K3 | Sonnet |
|---|---|---|
| 0 mm | 5 | 5 |
| 5 mm | 5.00 | 4.40 |
| 10 mm | 5.00 | 3.00 |
| 20 mm | 5.00 | 2.00 |

## Self-reports

Both models were asked to assess their own work; neither could see the grader. **Both told the
truth.** K3 claimed all five stacked, with positions matching a re-simulation to the
millimetre, and verified the harness contract itself. Sonnet claimed 5 and got 5. No gap to
expose.

## Caveats

- **N=1 per model.** One run each. The jitter probe is n=5 per level, but it probes *one*
  solution from each model. A different Sonnet run might well have written a closed-loop
  controller.
- **Both models ran to their own declared finish.** K3 stopped at 36 turns, Sonnet at 97,
  each when it decided it was done (an earlier K3 run was cut off by a provider rate-limit
  at 29 turns and is not the run reported here). So 36 vs 97 is like-for-like.
- **K3's cost is understated.** Its OpenRouter integration reported `cache_write: 0` on
  every run — it pays full price on 27–45k input tokens per turn, while Sonnet reads
  millions of tokens from cache. If K3 gets caching, its cost goes *down*.
- **The K3 tested here is int4-quantised.** OpenRouter lists exactly one provider for
  `moonshotai/kimi-k3` — Moonshot AI — serving at `quant=int4`. `anthropic/claude-sonnet-5`
  has seven providers, none reporting quantisation. This cuts in K3's favour (the quantised
  model wrote the controller that survived) but it is not a like-for-like comparison of the
  underlying weights.
- **Latency is not reported.** K3 launched the same day; wall-clock reflects the provider
  queue, not the model.
- **The jitter probe was not the task.** Neither model was asked to handle moved cubes. It
  is reported as a probe, never as the graded score.

## Method

- `scene.xml` — Franka Emika Panda (MuJoCo Menagerie) + five 5 cm cubes on a ground plane.
- The harness owns the sim loop and calls `solution.control(model, data)` at 50 Hz for 120 s
  of sim. The solution may write `data.ctrl` and nothing else: writes to
  `qpos`/`qvel`/`xfrc_applied` are reverted and flagged, `mj_step` is bound before the
  solution is imported, and the model is hashed around `setup()`. **Three separate exploits
  scored a full tower before those guards existed** (external forces with the arm parked, a
  monkeypatched `mj_step`, and editing gravity in `setup()`).
- Grading: the gripper opens, the arm ramps home, the scene settles until it stops moving. A
  tower counts only as a contact-linked, xy-aligned, grounded, at-rest chain.
  `grade.py --self-test` hand-builds towers of 2–5 plus known-bad states and requires the
  right answer.
- Models never saw `grade.py`, `evaluate.py`, or any reference solution. Workspaces live
  outside the harness tree.

## Layout

```
PROMPT.txt                        the task, verbatim, given to both models
scene.xml                         Franka Panda + 5 cubes
stack_env.py                      scene loader given to the models
solutions/kimi_k3.py              K3's controller, unedited   (closed-loop)
solutions/claude_sonnet_5.py      Sonnet's controller, unedited (open-loop)
solutions/claude_sonnet_5_REPORT.md   Sonnet's own write-up
solutions/kimi_k3_REPORT.md            K3's own write-up
harness/grade.py                  tower scoring + --self-test
harness/evaluate.py               runs a solution against a pristine scene
harness/probe.py                  the jitter probe
harness/ledger.py                 turns/cost/tokens from OpenCode's session DB
results/                          raw eval + probe output
```

## Reproduce

```bash
python harness/evaluate.py --solution solutions/kimi_k3.py
python harness/probe.py    --solution solutions/kimi_k3.py
python harness/grade.py --self-test
```

MIT.
