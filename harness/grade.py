#!/usr/bin/env python3
"""Honest tower measurement: what is actually stacked, after physics settles.

A cube counts as resting ON another only if all of these hold in the settled
state:
  * the two cubes are in genuine contact (a MuJoCo contact, not a distance guess)
  * the upper cube's centre is ~one cube-height above the lower one
  * their xy centres line up closely enough that it is stacked, not leaning
  * BOTH cubes have stopped moving - a tower mid-collapse is not a tower
The base of a tower must itself rest on the floor.

Self-test against hand-built known-good / known-bad cases:
    python grade.py --self-test
"""
import numpy as np
import mujoco

from stack_env import load_scene, cube_qpos_adr, CUBES, CUBE_SIZE, CUBE_HALF

# tolerances
XY_TOL = 0.020          # centres must line up within 2 cm to count as "on top of"
DZ_LO, DZ_HI = 0.035, 0.065   # one cube-height apart (0.05), with slack
STILL_V = 0.01          # m/s - above this a cube is still in motion


def cube_speeds(model, data):
    """-> array of linear speeds, one per cube."""
    out = np.empty(len(CUBES))
    for i, c in enumerate(CUBES):
        adr = model.jnt_dofadr[model.body(c).jntadr[0]]
        out[i] = np.linalg.norm(data.qvel[adr:adr + 3])
    return out


def _contact_pairs(model, data):
    """Set of frozenset({nameA, nameB}) for cube-cube and cube-floor contacts."""
    pairs = set()
    for i in range(data.ncon):
        c = data.contact[i]
        n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
        n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
        if n1 in CUBES and n2 in CUBES:
            pairs.add(frozenset((n1, n2)))
        elif n1 == "floor" and n2 in CUBES:
            pairs.add(frozenset(("floor", n2)))
        elif n2 == "floor" and n1 in CUBES:
            pairs.add(frozenset(("floor", n1)))
    return pairs


def measure(model, data, _forward=None):
    """-> dict describing the tallest genuine tower in the current state."""
    (_forward or mujoco.mj_forward)(model, data)
    pairs = _contact_pairs(model, data)
    pos = {c: data.body(c).xpos.copy() for c in CUBES}

    speeds = cube_speeds(model, data)
    vel = {c: float(speeds[i]) for i, c in enumerate(CUBES)}
    moving = [c for c in CUBES if vel[c] > STILL_V]

    on = {}          # upper -> lower
    for a in CUBES:
        for b in CUBES:
            if a == b or frozenset((a, b)) not in pairs:
                continue
            dxy = float(np.linalg.norm(pos[a][:2] - pos[b][:2]))
            dz = float(pos[a][2] - pos[b][2])
            # a cube that is still moving is not resting on anything
            if (dxy < XY_TOL and DZ_LO < dz < DZ_HI
                    and vel[a] <= STILL_V and vel[b] <= STILL_V):
                on[a] = b

    grounded = {c for c in CUBES if frozenset(("floor", c)) in pairs}

    best, best_chain = 1, [min(CUBES, key=lambda c: pos[c][2])]
    for top in CUBES:
        chain, cur, seen = [top], top, set()
        while cur in on and cur not in seen:
            seen.add(cur)
            cur = on[cur]
            chain.append(cur)
        if chain[-1] in grounded and len(chain) > best:
            best, best_chain = len(chain), chain

    return {
        "height": best,
        "chain": list(reversed(best_chain)),     # bottom -> top
        "links": {a: b for a, b in on.items()},
        "z": {c: round(float(pos[c][2]), 4) for c in CUBES},
        "moving": moving,
        "settled": not moving,
    }


def build_state(stack, x=0.45, y=0.0, jitter=0.0, rng=None):
    """Hand-place `stack` (bottom->top) into a fresh scene. Test fixture."""
    model, data = load_scene()
    adr = cube_qpos_adr(model)
    rng = rng or np.random.default_rng(0)
    for i, c in enumerate(stack):
        off = rng.normal(0, jitter, 2) if jitter else np.zeros(2)
        data.qpos[adr[c]:adr[c] + 3] = [x + off[0], y + off[1],
                                        CUBE_HALF + i * CUBE_SIZE]
        data.qpos[adr[c] + 3:adr[c] + 7] = [1, 0, 0, 0]
    for j, c in enumerate([c for c in CUBES if c not in stack]):
        data.qpos[adr[c]:adr[c] + 3] = [0.45, -0.35 - 0.10 * j, CUBE_HALF]
        data.qpos[adr[c] + 3:adr[c] + 7] = [1, 0, 0, 0]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    return model, data


def _settle(model, data, seconds=2.0):
    for _ in range(int(round(seconds / model.opt.timestep))):
        mujoco.mj_step(model, data)


def self_test():
    ok = True

    def check(label, got, want):
        nonlocal ok
        good = got == want
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {label}: got {got}, want {want}")

    print("known-good (hand-built, settled):")
    for n in (2, 3, 4, 5):
        model, data = build_state(CUBES[:n])
        _settle(model, data)
        check(f"{n}-cube tower", measure(model, data)["height"], n)

    print("known-bad:")
    model, data = load_scene()          # untouched: 5 cubes flat on the floor
    _settle(model, data)
    check("5 cubes spread flat", measure(model, data)["height"], 1)

    model, data = load_scene()
    adr = cube_qpos_adr(model)
    for i, c in enumerate(CUBES[:3]):
        data.qpos[adr[c]:adr[c] + 3] = [0.45, 0.0, CUBE_HALF + i * 0.12]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    check("3 cubes floating, not touching", measure(model, data)["height"], 1)

    model, data = load_scene()
    adr = cube_qpos_adr(model)
    for i, c in enumerate(CUBES[:3]):
        data.qpos[adr[c]:adr[c] + 3] = [0.45, 0.0, 0.40 + i * CUBE_SIZE]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    check("airborne 3-stack (base not grounded)", measure(model, data)["height"], 1)

    # a real tower that is being blown apart must NOT read as a tower
    model, data = build_state(CUBES[:5])
    _settle(model, data)
    assert measure(model, data)["height"] == 5, "fixture broke"
    for c in CUBES:
        adr = model.jnt_dofadr[model.body(c).jntadr[0]]
        data.qvel[adr:adr + 3] = [3.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    m = measure(model, data)
    check("settled 5-tower given 3 m/s velocity", m["height"], 1)
    check("  ...and reported unsettled", m["settled"], False)

    model, data = build_state(CUBES[:3], jitter=0.030, rng=np.random.default_rng(3))
    _settle(model, data, 3.0)
    print(f"  [INFO] 3 cubes stacked with 3cm placement noise -> "
          f"{measure(model, data)['height']}")

    print("\nself-test:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        sys.exit(0 if self_test() else 1)
    print(__doc__)
