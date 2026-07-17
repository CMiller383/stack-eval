"""Stack five cubes into a single tower with a Franka Panda.

Strategy
--------
cube2 (the middle cube) is left where it lies and used as the base of the
tower. The other four cubes (cube1, cube3, cube0, cube4) are picked one at a
time with a straight-down pinch grasp and placed on the tower.

Motion control: for every Cartesian waypoint we solve a damped-least-squares
IK *to convergence* inside a private MjData (the harness' data is only ever
read, never written), then track the resulting joint goal with a rate-limited
position command. The Panda's own position actuators smooth the motion; the
outer loop never fights the actuator dynamics.

A small state machine sequences the waypoints (hover -> descend -> close ->
lift -> travel -> place -> press -> open -> retreat) for each cube. Placement
is measured, not dead-reckoned: after every placed cube settles we re-measure
the tower top and the (x, y) of the topmost cube, so errors do not
accumulate. The final place descent presses down slowly and stops as soon as
the held cube contacts the tower, so release happens with ~zero drop height.
"""
import mujoco
import numpy as np

# ---------------------------------------------------------------- constants
R_DOWN = np.array([[0.0, 1.0, 0.0],
                   [1.0, 0.0, 0.0],
                   [0.0, 0.0, -1.0]])      # hand z -> world -z, hand y -> +x

GRASP_Z = 0.0286                   # site height when pinching a ground cube
GRIP_OPEN = 0.04
GRIP_CLOSED = 0.0
HOVER_MIN = 0.15                   # minimum travel height above the scene
CUBE_HALF = 0.025
PARK = np.array([0.55, 0.0, 0.35])  # end pose, on the way home, clear of tower

PICK_ORDER = ["cube1", "cube3", "cube0", "cube4"]
BASE = "cube2"
CUBES = ["cube%d" % i for i in range(5)]

# phases
P_APPROACH, P_DESCEND, P_CLOSE, P_LIFT, P_TRAVEL, P_PLACE, P_PRESS, \
    P_OPEN, P_RETREAT, P_DONE = range(10)

_S = {}


# ------------------------------------------------------------------ helpers
def _rotvec(R):
    """Rotation matrix -> axis-angle vector."""
    a = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    if a < 1e-9:
        return np.zeros(3)
    return a / (2.0 * np.sin(a)) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def _setup(model):
    _S.clear()
    _S.update(
        sid=model.site("gripper").id,
        plan=mujoco.MjData(model),
        dadr=np.array([model.joint("joint%d" % (i + 1)).dofadr[0]
                       for i in range(7)]),
        kp=model.actuator_gainprm[:7, 0].copy(),
        frange=model.actuator_ctrlrange[:7].copy(),
        finger_adr=model.joint("finger_joint1").qposadr[0],
        cube_body={c: model.body(c).id for c in CUBES},
        cube_geom={c: model.geom(c).id for c in CUBES},
        phase=P_APPROACH,
        pick_idx=0,
        attempt=0,
        tick=0,
        phase_tick=0,
        settle_count=0,
        phase_timeout=500,
        tower=[BASE],
        tower_top=0.05,
        stack_xy=np.array([0.45, 0.0]),
        target_p=np.zeros(3),
        q_goal=np.zeros(7),
        qdes=np.zeros(7),
        qstep=0.01,
        tol_p=2e-3,
        grip=GRIP_OPEN,
        zplace=0.08,
        corr=np.zeros(7),
        started=False,
    )


def setup(model):
    """Called once before the run. Only reads model; never modifies it."""
    _setup(model)


def _fk(model, qpos_full):
    """Site pose for a full qpos vector, using the private data copy."""
    pd = _S["plan"]
    pd.qpos[:] = qpos_full
    mujoco.mj_forward(model, pd)
    p = pd.site_xpos[_S["sid"]].copy()
    R = pd.site_xmat[_S["sid"]].reshape(3, 3).copy()
    return p, R


def _ik(model, qpos_full, tp, tR, iters=500, tol_p=1e-4, tol_r=1e-3):
    """DLS Newton IK from the given configuration. Returns (q_goal, |ep|)."""
    pd = _S["plan"]
    pd.qpos[:] = qpos_full
    ep = np.zeros(3)
    for _ in range(iters):
        mujoco.mj_forward(model, pd)
        p = pd.site_xpos[_S["sid"]]
        R = pd.site_xmat[_S["sid"]].reshape(3, 3)
        ep = tp - p
        eo = _rotvec(tR @ R.T)
        if np.linalg.norm(ep) < tol_p and np.linalg.norm(eo) < tol_r:
            break
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, pd, jacp, jacr, _S["sid"])
        J = np.vstack([jacp[:, _S["dadr"]], jacr[:, _S["dadr"]]])
        err = np.concatenate([ep, eo])
        dq = J.T @ np.linalg.solve(J @ J.T + 0.05 ** 2 * np.eye(6), err)
        n = np.linalg.norm(dq)
        if n > 0.4:
            dq *= 0.4 / n
        pd.qpos[:7] = np.clip(pd.qpos[:7] + dq,
                              _S["frange"][:, 0], _S["frange"][:, 1])
    return pd.qpos[:7].copy(), float(np.linalg.norm(ep))


def _cube_pos(data, name):
    return data.body(_S["cube_body"][name]).xpos.copy()


def _refresh_tower(data):
    """Re-measure tower top height and xy of its topmost cube."""
    best, zmax = None, -1.0
    for c in _S["tower"]:
        z = _cube_pos(data, c)[2]
        if z > zmax:
            zmax, best = z, c
    _S["tower_top"] = zmax + CUBE_HALF
    _S["stack_xy"] = _cube_pos(data, best)[:2]


def _held_contact(data, held):
    """True if `held` cube geom touches any tower cube geom."""
    g0 = _S["cube_geom"][held]
    tg = set(_S["cube_geom"][c] for c in _S["tower"])
    for i in range(data.ncon):
        g1, g2 = data.contact[i].geom1, data.contact[i].geom2
        if (g1 == g0 and g2 in tg) or (g2 == g0 and g1 in tg):
            return True
    return False


# ----------------------------------------------------------- move primitive
def _start_move(model, data, tp, qstep, tol_p, timeout, tR=None):
    q_goal, resid = _ik(model, data.qpos, tp, R_DOWN if tR is None else tR)
    _S.update(q_goal=q_goal, qdes=data.qpos[:7].copy(), qstep=qstep,
              tol_p=tol_p, target_p=np.asarray(tp, dtype=float),
              phase_timeout=timeout, move_resid=resid,
              corr=np.zeros(7))
    _S["phase_tick"] = 0
    _S["settle_count"] = 0


def _write_ctrl(model, data, qdes):
    """Position command + gravity feedforward + small integral correction."""
    pd = _S["plan"]
    pd.qpos[:] = data.qpos
    pd.qpos[:7] = qdes               # evaluate gravity torque at the command
    pd.qvel[:] = 0.0
    mujoco.mj_forward(model, pd)
    ff = pd.qfrc_bias[_S["dadr"]] / _S["kp"]
    err = qdes - data.qpos[:7]
    _S["corr"] = np.clip(_S["corr"] + np.clip(err, -0.05, 0.05) * 0.05,
                         -0.06, 0.06)
    data.ctrl[:7] = np.clip(qdes + ff + _S["corr"],
                            _S["frange"][:, 0], _S["frange"][:, 1])
    data.ctrl[7] = _S["grip"]


def _track(model, data):
    """Advance the rate-limited joint command; True when converged."""
    qdes = _S["qdes"]
    delta = _S["q_goal"] - qdes
    qdes = qdes + np.clip(delta, -_S["qstep"], _S["qstep"])
    _S["qdes"] = qdes
    _write_ctrl(model, data, qdes)

    cmd_done = bool(np.max(np.abs(_S["q_goal"] - qdes)) < 1e-9)
    p, R = _fk(model, data.qpos)
    pos_ok = np.linalg.norm(p - _S["target_p"]) < _S["tol_p"]
    return cmd_done and pos_ok


def _hold(model, data):
    _write_ctrl(model, data, _S["qdes"])


def _enter(phase, **kw):
    _S["phase"] = phase
    _S["phase_tick"] = 0
    _S["settle_count"] = 0
    for k, v in kw.items():
        _S[k] = v


def _advance_cube(model, data):
    _S["pick_idx"] += 1
    _S["attempt"] = 0
    if _S["pick_idx"] >= len(PICK_ORDER):
        _enter(P_DONE)
        _start_move(model, data, PARK, qstep=0.01, tol_p=3e-3, timeout=600)
    else:
        c = PICK_ORDER[_S["pick_idx"]]
        cp = _cube_pos(data, c)
        zt = max(HOVER_MIN, _S["tower_top"] + 0.10)
        _enter(P_APPROACH)
        _start_move(model, data, [cp[0], cp[1], zt],
                    qstep=0.01, tol_p=2e-3, timeout=500)


# ------------------------------------------------------------------ control
def control(model, data):
    """Called at 50 Hz while the sim runs. Set data.ctrl."""
    if not _S:
        _setup(model)
    _S["tick"] += 1
    _S["phase_tick"] += 1
    if not _S["started"]:
        _S["started"] = True
        _refresh_tower(data)
        c = PICK_ORDER[0]
        cp = _cube_pos(data, c)
        _start_move(model, data, [cp[0], cp[1], HOVER_MIN],
                    qstep=0.01, tol_p=2e-3, timeout=500)

    phase = _S["phase"]

    if phase == P_DONE:
        _track(model, data)
        return

    cube = PICK_ORDER[_S["pick_idx"]]
    cp = _cube_pos(data, cube)

    if phase in (P_APPROACH, P_DESCEND, P_LIFT, P_TRAVEL, P_PLACE, P_RETREAT):
        converged = _track(model, data)
    elif phase == P_PRESS:
        converged = _track(model, data)
        if _held_contact(data, cube):
            # freeze at the current pose and release
            _S["qdes"] = data.qpos[:7].copy()
            _enter(P_OPEN, grip=GRIP_OPEN, phase_timeout=50)
            _hold(model, data)
            return
    elif phase in (P_CLOSE, P_OPEN):
        _hold(model, data)
        converged = False
    else:
        _hold(model, data)
        converged = False

    if converged:
        _S["settle_count"] += 1
    else:
        _S["settle_count"] = 0
    settled = _S["settle_count"] >= 3
    timed_out = _S["phase_tick"] >= _S["phase_timeout"]

    # ------------------------------------------------------- transitions
    if phase == P_APPROACH and (settled or timed_out):
        _enter(P_DESCEND)
        _start_move(model, data, [cp[0], cp[1], GRASP_Z],
                    qstep=0.003, tol_p=1e-3, timeout=300)
    elif phase == P_DESCEND and (settled or timed_out):
        _enter(P_CLOSE, grip=GRIP_CLOSED, phase_timeout=60)
    elif phase == P_CLOSE and _S["phase_tick"] >= 35:
        zt = max(HOVER_MIN, _S["tower_top"] + 0.10)
        _enter(P_LIFT)
        _start_move(model, data, [cp[0], cp[1], zt],
                    qstep=0.006, tol_p=2e-3, timeout=300)
    elif phase == P_LIFT and (settled or timed_out):
        finger = data.qpos[_S["finger_adr"]]
        held_ok = cp[2] > 0.09 and finger > 0.015
        if not held_ok:
            _S["attempt"] += 1
            _S["grip"] = GRIP_OPEN
            if _S["attempt"] < 2:
                _enter(P_APPROACH)
                _start_move(model, data,
                            [cp[0], cp[1],
                             max(HOVER_MIN, _S["tower_top"] + 0.10)],
                            qstep=0.01, tol_p=2e-3, timeout=500)
            else:
                _advance_cube(model, data)
        else:
            _refresh_tower(data)
            xy = _S["stack_xy"]
            _enter(P_TRAVEL)
            _start_move(model, data, [xy[0], xy[1], _S["tower_top"] + 0.10],
                        qstep=0.01, tol_p=2e-3, timeout=500)
    elif phase == P_TRAVEL and (settled or timed_out):
        _S["zplace"] = _S["tower_top"] + GRASP_Z + 0.0005
        xy = _S["stack_xy"]
        _enter(P_PLACE)
        _start_move(model, data, [xy[0], xy[1], _S["zplace"]],
                    qstep=0.0025, tol_p=1e-3, timeout=400)
    elif phase == P_PLACE and (settled or timed_out):
        # gently press until the held cube touches the tower
        xy = _S["stack_xy"]
        _enter(P_PRESS)
        _start_move(model, data, [xy[0], xy[1], _S["zplace"] - 0.004],
                    qstep=0.0012, tol_p=1e-3, timeout=250)
    elif phase == P_PRESS and (settled or timed_out):
        _enter(P_OPEN, grip=GRIP_OPEN, phase_timeout=50)
    elif phase == P_OPEN and _S["phase_tick"] >= 25:
        if cube not in _S["tower"]:
            _S["tower"].append(cube)
        _refresh_tower(data)
        xy = _S["stack_xy"]
        _enter(P_RETREAT)
        _start_move(model, data, [xy[0], xy[1], _S["tower_top"] + 0.12],
                    qstep=0.006, tol_p=2e-3, timeout=300)
    elif phase == P_RETREAT and (settled or timed_out):
        _refresh_tower(data)
        _advance_cube(model, data)
