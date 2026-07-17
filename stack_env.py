#!/usr/bin/env python3
"""Franka Panda + five loose cubes. Pure MuJoCo on CPU, no RL, no jax.

    from stack_env import load_scene
    model, data = load_scene()

The arm has 8 actuators: 7 position-controlled arm joints + the gripper
(actuator8: 0.04 = open, 0 = closed). Cubes are cube0..cube4, 0.05 m on a side.
"""
import pathlib
import mujoco

HERE = pathlib.Path(__file__).resolve().parent
SCENE = HERE / "scene.xml"

CUBES = [f"cube{i}" for i in range(5)]
CUBE_SIZE = 0.05
CUBE_HALF = 0.025


def load_scene():
    """-> (mj_model, mj_data), arm at its home keyframe, cubes at rest."""
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return model, data


def cube_qpos_adr(model):
    """-> {cube_name: index of its freejoint's first qpos slot}."""
    return {c: model.jnt_qposadr[model.body(c).jntadr[0]] for c in CUBES}


def settle(model, data, seconds=2.0):
    for _ in range(int(round(seconds / model.opt.timestep))):
        mujoco.mj_step(model, data)


if __name__ == "__main__":
    import time
    m, d = load_scene()
    print(f"loaded: nq={m.nq} nv={m.nv} nu={m.nu} timestep={m.opt.timestep}")
    print("actuators:", [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                         for i in range(m.nu)])
    t0 = time.time()
    for _ in range(5000):
        mujoco.mj_step(m, d)
    el = time.time() - t0
    print(f"5000 CPU steps in {el:.2f}s ({5000/el:.0f} steps/s, "
          f"{5000*m.opt.timestep/el:.0f}x realtime)")
    for c in CUBES:
        print(f"  {c} rests at {d.body(c).xpos.round(4)}")
