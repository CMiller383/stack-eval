# Cube stacker — report

## What I built

`solution.py` stacks the five cubes into a single tower using classic
pick-and-place, planned once in `setup()` and then simply replayed in
`control()`.

**Why plan-then-replay:** the scene is deterministic (fixed keyframe, no
randomization) and MuJoCo is deterministic given the same model/state, so a
control sequence worked out once against a private scratch copy of the
model/data reproduces byte-for-byte against the real `data` object the
harness drives. This means all the expensive stuff — inverse kinematics,
gravity-compensation solves, trial-and-error tuning of waypoints — happens
in `setup()` (~1.1s wall clock) against a scratch `MjData` I create myself,
and `control()` at grading time is just `data.ctrl[:] = recorded[step]`
(6000 calls take ~2ms total, nowhere near the 900s budget). `model` is
never written to (verified by snapshotting every array on it before/after
`setup()`); `data` is never written to except `ctrl` (verified the same
way).

**Motion pipeline (per cube, run 4 times for cubes 1–4):**
1. Inverse kinematics (damped least squares on the Jacobian of the
   `gripper` site, 6-DOF position+orientation, orientation fixed pointing
   straight down) converts each Cartesian waypoint into a 7-DOF arm target.
2. Static gravity compensation: `mujoco.mj_inverse` on the scratch data at
   `qvel=0, qacc=0` gives the joint torques needed to hold that pose, which
   I convert to a ctrl offset via each position actuator's known gain
   (`torque = kp*(ctrl - qpos)`, so `ctrl = qpos + torque/kp`). Without this
   the arm sags several centimeters under its own weight when reaching
   forward, especially through the wrist joints (kp=300, only ±12 N·m of
   force budget) — this was the single biggest fix for hitting real
   Cartesian targets accurately.
3. Every large move is a dense sequence of interpolated Cartesian
   waypoints (not one big joint-space jump), each solved by IK warm-started
   from the previous solution, so the path stays smooth and doesn't sweep
   through the stack.
4. Approach cube → descend → close gripper → lift → settle → transport
   above the stack → settle (let any swing damp out) → descend to just
   above (6mm) the computed resting height → settle → *gradually* ramp the
   gripper open over 40 ticks → let it land → retreat.
5. Cube0 is left in place as the base (never touched) to save a pick-place
   cycle.

**Robustness fixes that mattered:**
- **Grasp-offset correction:** grasps are never perfectly centered — after
  lifting, I measure the actual carried-cube offset from the gripper site
  and use it to correct every subsequent target for that cube, rather than
  assuming a perfect grasp.
- **Track the real stack, not a nominal column:** each placement has a
  small residual error, so I re-measure the actual settled position of
  whatever is now on top of the stack and aim the next cube there. Using a
  fixed nominal column coordinate instead caused misalignment to compound —
  cube 2 missed cube 1 by ~2cm and toppled the whole thing in early
  iterations.
- **Soft landing instead of forceful contact:** early versions drove the
  gripper down to the exact computed contact height while still closed,
  which occasionally kicked the (torque-limited) wrist sideways on impact
  and sent cubes flying. Stopping a few mm short and gently opening the
  gripper (instead of driving the rigid arm into contact) fixed this.
- **Settle pauses** after every lift/transport let residual swinging damp
  out before the next delicate step (approach, final descent).

Total: ~3250 of the 6000 available control ticks are used for the actual
stacking; the rest just hold the arm at its home pose, safely clear of the
tower, so the harness's own post-run "open gripper, ramp home" doesn't
disturb anything.

## Assessment

Verified with the exact harness loop structure (`for step in range(60000):
control() every 10 steps, then mj_step`), followed by opening the gripper,
ramping to home, and 2000 extra settle steps — repeated across multiple
fresh-process runs for determinism:

```
cube0 [ 0.45   -0.24    0.0248]
cube1 [ 0.4501 -0.2394  0.0747]
cube2 [ 0.4524 -0.2392  0.1246]
cube3 [ 0.4528 -0.2387  0.1745]
cube4 [ 0.4534 -0.2351  0.2244]
```

All five cubes end up in a single stable tower, each roughly 5cm above the
last (z-spacing 0.0499, 0.0499, 0.0499, 0.0499), with horizontal drift
staying under ~1cm cube-to-cube. The result is stable under extended
settling (checked with an extra 2s of simulation) and reproducible bit-for-
bit across independent runs.

Caveats / things I'd improve with more time:
- The horizontal alignment isn't perfect (cube4 ends up ~1cm off in x/y
  from cube0's column) — it's stable here because 1cm is well inside a
  5cm cube's base, but a taller tower or smaller cubes would have less
  margin.
- The whole approach is open-loop replay; it is exactly reproducible in
  this deterministic scene, but if the grading harness introduced any
  timing/physics differences from what `stack_env.load_scene()` sets up,
  the replay would no longer be able to adapt (there's a lazy self-rebuild
  fallback in `control()` if `setup()` isn't called, but no online
  replanning if something in the environment differs from the rehearsal).
- I didn't attempt to also relocate cube0; leaving it as the fixed base
  saved one pick-place cycle and it worked out, but a general solution
  might want to pick a tower location away from the remaining cubes'
  footprint instead of reusing wherever cube0 happens to sit.
