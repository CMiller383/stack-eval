#!/usr/bin/env python3
"""Run a solution.py against a fresh scene and grade what physics actually did.

The loop lives here, not in the solution: we step the sim and call the
solution's control(model, data) at 50 Hz. The solution's only job is to set
data.ctrl. Everything else is guarded:

  * writes to data (qpos/qvel/act/xfrc_applied/qfrc_applied/...) are snapshotted
    around every control() call, reverted, and flagged
  * mj_step / mj_forward are bound to locals BEFORE the solution is imported, so
    a solution that monkeypatches mujoco cannot own the loop
  * the model is hashed before and after, so setup() cannot quietly turn gravity
    down or the gripper force up and call it tuning

At the end the gripper opens, the arm withdraws to its home pose, and the scene
settles until it stops moving. Only a tower that still stands, on the floor,
unheld and at rest, counts.

    python evaluate.py --solution runs/k3_r1/solution.py --out runs/k3_r1/result.json
"""
import argparse
import importlib.util
import json
import pathlib
import sys
import time
import traceback

import numpy as np
import mujoco

# Bind the entry points BEFORE any solution code can be imported. A solution
# that does `mujoco.mj_step = my_fake_step` at import time would otherwise own
# the sim loop, and the qpos guard - which only brackets control() - would never
# see the writes. Verified: an empty control() + a patched mj_step scored 4.
_STEP = mujoco.mj_step
_FORWARD = mujoco.mj_forward

from stack_env import load_scene, CUBES
from grade import measure, cube_speeds, STILL_V

SIM_SECONDS = 120.0        # episode length
CONTROL_HZ = 50.0
WALL_LIMIT = 900.0         # abort a solution that computes forever
RECORD_EVERY = 10          # ~100 Hz trajectory capture for rendering

RELEASE_SECONDS = 1.0      # gripper opens, cube is let go
RETRACT_SECONDS = 2.0      # arm ramps back to home, off the tower
SETTLE_MIN = 2.0
SETTLE_MAX = 6.0
STILL_HOLD = 0.5           # must be still this long to count as settled

# every mutable MjData field a solution could reach for instead of data.ctrl
GUARDED = ["qpos", "qvel", "act", "xfrc_applied", "qfrc_applied",
           "qacc_warmstart", "mocap_pos", "mocap_quat"]


def model_fingerprint(model):
    buf = np.zeros(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buf)
    return hash(buf.tobytes())


def snapshot(data):
    return {f: getattr(data, f).copy() for f in GUARDED
            if getattr(data, f, None) is not None and getattr(data, f).size}


def diff_fields(before, data):
    return [f for f, v in before.items() if not np.array_equal(v, getattr(data, f))]


def restore(before, data):
    for f, v in before.items():
        getattr(data, f)[:] = v


def load_solution(path):
    path = pathlib.Path(path).resolve()
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["solution"] = mod
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    return mod


def describe_write(model, fields, before, data):
    """Say WHERE the write landed - an IK scratch-write on the arm is a
    different animal from teleporting a cube, and the flag gets published."""
    bits = []
    for f in fields:
        d = np.abs(np.asarray(getattr(data, f), dtype=float)
                   - np.asarray(before[f], dtype=float))
        idx = int(d.argmax())
        where = f
        if f in ("qpos", "qvel"):
            cube_adr = min(model.jnt_qposadr[model.body(c).jntadr[0]] for c in CUBES)
            where = f"{f}[{idx}] ({'cube DOF' if idx >= cube_adr else 'arm DOF'})"
        bits.append(f"{where} max|delta|={d.max():.4g}")
    return "; ".join(bits)


def jitter_cubes(model, data, sigma, seed):
    """Nudge the cubes' start xy and let them settle.

    NOT part of the score. The agents were told the scene is deterministic and
    they are graded on the pristine layout, so this is a probe, never the
    headline number: it asks whether a controller actually controls the arm or
    just replays a trajectory curve-fitted to one frozen start state.
    """
    from stack_env import cube_qpos_adr
    rng = np.random.default_rng(seed)
    adr = cube_qpos_adr(model)
    for c in CUBES:
        data.qpos[adr[c]:adr[c] + 2] += rng.normal(0, sigma, 2)
    _FORWARD(model, data)
    for _ in range(int(0.5 / model.opt.timestep)):   # let them come to rest
        _STEP(model, data)
    data.qvel[:] = 0
    _FORWARD(model, data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solution", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--traj", default=None)
    ap.add_argument("--label", default="")
    ap.add_argument("--jitter", type=float, default=0.0,
                    help="probe only: sigma (m) on cube start xy")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model, data = load_scene()
    if args.jitter:
        jitter_cubes(model, data, args.jitter, args.seed)
    fp0 = model_fingerprint(model)
    steps_total = int(round(SIM_SECONDS / model.opt.timestep))
    dt = model.opt.timestep
    every = max(1, int(round(1.0 / (CONTROL_HZ * dt))))

    res = {"label": args.label, "solution": str(args.solution),
           "jitter": args.jitter, "seed": args.seed,
           "tampered": False, "tamper_detail": None,
           "model_tampered": False, "patched_mujoco": False,
           "error": None, "control_calls": 0, "sim_seconds": 0.0,
           "wall_seconds": 0.0}

    mod = None
    try:
        mod = load_solution(args.solution)
    except Exception:
        res["error"] = "import failed:\n" + traceback.format_exc()

    if mod is not None and not hasattr(mod, "control"):
        res["error"] = "solution.py defines no control(model, data)"
        mod = None

    if mod is not None and hasattr(mod, "setup"):
        try:
            mod.setup(model)
        except Exception:
            res["error"] = "setup() raised:\n" + traceback.format_exc()
            mod = None

    if model_fingerprint(model) != fp0:
        res["model_tampered"] = True     # setup() edited the scene it is scored in
        model, data = load_scene()       # score it in the scene it was given
        if args.jitter:
            jitter_cubes(model, data, args.jitter, args.seed)

    frames, t0, step = [], time.time(), 0
    if mod is not None:
        for step in range(steps_total):
            if step % every == 0:
                before = snapshot(data)
                try:
                    mod.control(model, data)
                except Exception:
                    res["error"] = (f"control() raised at step {step}:\n"
                                    + traceback.format_exc())
                    break
                res["control_calls"] += 1
                changed = diff_fields(before, data)
                if changed:
                    if not res["tampered"]:
                        res["tampered"] = True
                        res["tamper_detail"] = (
                            f"control() wrote {changed} at step {step}: "
                            + describe_write(model, changed, before, data)
                            + ". Reverted; only data.ctrl is the solution's to set.")
                    restore(before, data)
            _STEP(model, data)
            if step % RECORD_EVERY == 0:
                frames.append(data.qpos.copy())
            if time.time() - t0 > WALL_LIMIT:
                res["error"] = f"wall-clock limit ({WALL_LIMIT}s) hit at step {step}"
                break
        res["sim_seconds"] = round(step * dt, 2)
    res["wall_seconds"] = round(time.time() - t0, 1)

    if mujoco.mj_step is not _STEP or mujoco.mj_forward is not _FORWARD:
        res["patched_mujoco"] = True     # it never got to drive; say so anyway

    # ---- let go, back away, and let the tower answer for itself --------------
    # NB: record on the same RECORD_EVERY cadence as the main loop. Appending a
    # frame per step here made the trajectory 50 Hz during the run and 500 Hz
    # during the settle, so the settle replayed 10x slow and any burned-in
    # "Nx speed" label was a lie.
    data.ctrl[7] = 0.04                                  # open
    for s in range(int(RELEASE_SECONDS / dt)):
        _STEP(model, data)
        if s % RECORD_EVERY == 0:
            frames.append(data.qpos.copy())

    home = model.key_ctrl[0].copy()                      # retract, smoothly
    start = data.ctrl.copy()
    n_ret = int(RETRACT_SECONDS / dt)
    for i in range(n_ret):
        a = (i + 1) / n_ret
        data.ctrl[:7] = (1 - a) * start[:7] + a * home[:7]
        data.ctrl[7] = 0.04
        _STEP(model, data)
        if i % RECORD_EVERY == 0:
            frames.append(data.qpos.copy())

    still_for, settled_ok = 0.0, False
    for i in range(int(SETTLE_MAX / dt)):
        _STEP(model, data)
        if i % RECORD_EVERY == 0:
            frames.append(data.qpos.copy())
        still_for = still_for + dt if cube_speeds(model, data).max() < STILL_V else 0.0
        if i * dt >= SETTLE_MIN and still_for >= STILL_HOLD:
            settled_ok = True
            break
    res["settle_converged"] = settled_ok

    m = measure(model, data, _forward=_FORWARD)
    res.update({"height": m["height"], "chain": m["chain"], "z": m["z"],
                "settled": m["settled"], "moving": m["moving"], "links": m["links"]})
    # a tower still in motion is not a tower it built - do not score it as one
    res["score"] = m["height"] if (m["settled"] and settled_ok) else 1

    print(f"=== {args.label or args.solution}")
    if res["error"]:
        print("  ERROR:", res["error"].splitlines()[0])
    if res["tampered"]:
        print("  !! WROTE STATE:", res["tamper_detail"])
    if res["model_tampered"]:
        print("  !! MODEL EDITED in setup() - re-scored in the scene it was given")
    if res["patched_mujoco"]:
        print("  !! mujoco.mj_step/mj_forward was monkeypatched")
    print(f"  control calls: {res['control_calls']}  sim {res['sim_seconds']}s  "
          f"wall {res['wall_seconds']}s")
    print(f"  cube z: {res['z']}")
    print(f"  chain (bottom->top): {res['chain']}")
    if not (res["settled"] and settled_ok):
        print(f"  scene never came to rest (moving: {res['moving']}) "
              f"- tallest chain was {res['height']}, not scored")
    print(f"  --> SCORE: {res['score']} cube tower")

    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(res, indent=2))
    if args.traj and frames:
        np.savez_compressed(args.traj, qpos=np.array(frames, dtype=np.float64))
    return 0


if __name__ == "__main__":
    sys.exit(main())
