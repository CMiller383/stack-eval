# REPORT — Five-cube tower with a Franka Panda

## Result

**All five cubes stacked into a single tower**, in ~57 s of the 120 s episode.

Final settled state (identical before and after the harness' gripper-open /
ramp-home / settle phase):

| cube | role | final (x, y, z) |
|------|------|-----------------|
| cube2 | base (never moved) | (0.4506, 0.0000, 0.0248) |
| cube1 | level 2 | (0.4522, 0.0000, 0.0746) |
| cube3 | level 3 | (0.4519, −0.0001, 0.1245) |
| cube0 | level 4 | (0.4506, 0.0001, 0.1744) |
| cube4 | level 5 | (0.4500, −0.0001, 0.2244) |

Tower top ≈ 0.249 m; horizontal scatter of the stack ≤ 2.3 mm. Successive
episodes are bit-identical (deterministic scene, no randomness in the
controller).

Budgets: `control()` costs **0.53 s wall across all 6000 calls** (limit 900 s).
The controller writes `data.ctrl` and nothing else — verified by snapshotting
all major `MjData` fields around a call; every read (qpos, contacts, body
poses) is read-only, and all kinematics/IK run on a private `MjData` copy.

## How it works

**Pick-and-place state machine.** cube2 (the middle cube) stays where it lies
and serves as the tower base — no need to place a wobbly first cube. The other
four are stacked in the order cube1, cube3, cube0, cube4 (adjacent-out, so the
gripper never reaches over a remaining cube). Each cube goes through:
APPROACH (hover above it) → DESCEND (to grasp height) → CLOSE → LIFT →
TRAVEL (above the tower) → PLACE → PRESS → OPEN → RETREAT.

**Motion control: converged-IK + rate-limited joint tracking.** For every
Cartesian waypoint (straight-down gripper, closing axis along world x), a
damped-least-squares Newton IK is solved *to convergence* (< 1e-4 m) on the
private data copy. The controller then walks `ctrl` toward that joint goal at
a per-call rate limit (slower for descents/places) and waits until the
measured site pose is within 1–3 mm before advancing. An early resolved-rate
(velocity) servo fought the Panda's underdamped position actuators and
oscillated; letting the actuators track a smoothly-moving position target is
far more stable.

**Gravity feedforward + integral trim.** The position actuators are pure PD
(`kp·(ctrl−q) − kv·q̇`), so a naive position target droops ~2 cm under gravity
— enough to miss every grasp. `_write_ctrl` evaluates `qfrc_bias` (gravity at
zero velocity) at the commanded pose on the private copy and adds
`qfrc_bias/kp` to the command, plus a small clamped integral term that soaks
up the residual (and the held cube's weight). Steady-state site error ends up
< 1 mm.

**Measured, not dead-reckoned, placement.** After each released cube settles,
the tower's top height and the (x, y) of its topmost cube are re-measured from
`data`, so small imperfections never accumulate up the stack. The final
descent of each place is a slow "press" that stops the instant the held cube
touches the tower (contact scan of `data.contact`), so the gripper opens with
essentially zero drop height — no bounce, no shove.

**Failure handling.** After each lift, the grasp is verified (cube actually
airborne, finger joint at the expected ~0.025 wrap width rather than fully
closed on air); a failed grasp re-opens and retries once before skipping the
cube, preserving a partial tower. All phases have timeouts so nothing can
stall the episode. Neither path ever triggered in testing — the deterministic
grasps work first time.

## Assessment

- **What it achieves:** the full 5-cube tower, with margin: done at t ≈ 57 s
  of 120 s, 0.53 s of 900 s compute, deterministic across runs, tower
  undisturbed by the post-run arm retreat (the controller parks the arm
  opening away from the tower before the episode ends).
- **Where it's fragile:** it's tuned to this exact scene (grasp height
  constant, cube size, friction). A randomized cube layout would still work
  (positions are measured at runtime), but perturbed physics (friction, mass,
  actuator gains) would need retuning of the feedforward and timings. The
  integral trim handles the held cube's weight but would not compensate a
  miscalibrated `kp`.
- **Sim time used:** ~57 s of the 120 s episode; the remaining margin could
  buy slower, even gentler motions if a grader's machine ran the contacts
  slightly differently.
