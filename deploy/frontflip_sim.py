"""Sim2sim checks of the Isaac Lab frontflip export in MuJoCo, with the exact deploy controller.

    python frontflip_sim.py check --ref isaac_ref.npz          # adapter vs an Isaac Lab rollout (obs/action match)
    python frontflip_sim.py sweep --trials 30                  # robustness: lin_vel / motor model / torque cap
    python frontflip_sim.py sweep --trials 1 --video ff.mp4    # one run of each condition, filmed

Conditions of the sweep (latency 0-20 ms and friction 0.4-1.0 randomized per trial):
    isaac_lin   Isaac Lab motors (23.5 Nm / 30 rad/s everywhere), true base_lin_vel in the observation
    isaac_zero  same motors, base_lin_vel = 0 (what the real robot can provide)
    real_nocap  real Go2 motors (calf 45.43 Nm / 15.7 rad/s), base_lin_vel = 0, no torque cap
    real_cap    real Go2 motors, base_lin_vel = 0, controller clamps the PD torque to tau_cap (deploy.json)
    real_nolin  real Go2 motors, policy without base_lin_vel input (retrained deploy policies)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from backend_mujoco import MujocoGo2  # noqa: E402
from controller import FrontflipController, Mode, MotorCmd, projected_gravity  # noqa: E402

CTRL_HZ = 500
POLICY = os.path.join(os.path.dirname(__file__), "..", "exported", "frontflip_couplemax")
ISAAC_MOTORS = dict(sat=23.5, vmax=30.0)
CONDITIONS = {
    "isaac_lin": dict(motors=ISAAC_MOTORS, lin="true", cap=False),
    "isaac_zero": dict(motors=ISAAC_MOTORS, lin="zero", cap=False),
    "real_nocap": dict(motors={}, lin="zero", cap=False),
    "real_cap": dict(motors={}, lin="zero", cap=True),
    # policies retrained without base_lin_vel on the real motor limits (Isaac-Frontflip-Deploy-Flat-Unitree-Go2-v0)
    "real_nolin": dict(motors={}, lin="none", cap=False),
}
CALF = [2, 5, 8, 11]
# same estimate as the Isaac Lab penalty (go2_frontflip_deploy/mdp/deploy.py): P = sum(max(tau*w, 0) + c*tau^2)
COPPER_COEF = np.array([0.2, 0.2, 0.2 / 2.25] * 4)
# battery model fitted on the real jump test (jump_20260926_222909, R2 0.991; R2 0.983 on the real frontflip)
FIT = dict(base=23.0, mech=0.87, regen=0.61, copper=np.array([0.568, 0.568, 0.137] * 4))
# real/MuJoCo peak ratio measured on frontflip_deploy_v2_900 (real flip 4089 W vs MuJoCo 2341 W): the real hip/thigh
# motors deliver ~28-29 Nm where the sim caps at 23.7
SIM2REAL = 1.75
R_PACK, V_FULL = 0.037, 31.3


def batt_fit(tau: np.ndarray, dq: np.ndarray) -> float:
    m = tau * dq
    return float(FIT["base"] + FIT["mech"] * np.clip(m, 0, None).sum() - FIT["regen"] * np.clip(-m, 0, None).sum()
                 + (FIT["copper"] * tau**2).sum())


def real_amps(p_sim: float) -> float:
    """Estimated real pack current (A) at full charge for a MuJoCo battery-model peak."""
    p = SIM2REAL * p_sim
    d = V_FULL**2 - 4 * R_PACK * p
    return float((V_FULL - np.sqrt(d)) / (2 * R_PACK)) if d > 0 else float("inf")


def body_lin_vel(robot: MujocoGo2) -> np.ndarray:
    """Base linear velocity in the base frame (Isaac Lab root_lin_vel_b)."""
    q = robot.data.qpos[3:7]
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3).T @ robot.data.qvel[0:3]


def make(policy: str, cond: dict, latency_ms: float, friction: float | None, video: bool):
    ctrl = FrontflipController(policy)
    ctrl.lin_vel_obs = cond["lin"]
    if not cond["cap"]:
        ctrl.tau_cap = None
    robot = MujocoGo2(latency_ms=latency_ms, friction=friction, render=video, **cond["motors"])
    return ctrl, robot


def run_once(policy: str, cond: dict, latency_ms: float, friction: float | None, video: bool = False) -> dict:
    """Deploy sequence: lying down -> STANDUP -> STAND -> FLIP at 4.5 s -> RECOVER -> STAND."""
    import builtins

    _print, builtins.print = builtins.print, lambda *a, **k: None
    try:
        ctrl, robot = make(policy, cond, latency_ms, friction, video)
        sub = int(round(1.0 / CTRL_HZ / robot.dt))
        t_flip, cum0, tick = None, 0.0, 0
        floor = {i for i in range(robot.model.ngeom) if robot.model.geom_bodyid[i] == 0}
        trunk = robot.model.body("base_link").id
        st = dict(belly_ms=0.0, peak_batt_W=0.0, peak_elec_W=0.0, peak_mech_W=0.0, peak_sum_tau2=0.0, max_sat=0, peak_calf_tau=0.0, peak_tau=0.0)
        tau_hist, pb = [], []
        while robot.time < 8.0:
            t, s = robot.time, robot.read()
            if ctrl.mode == Mode.DAMP and t >= 0.3 and t_flip is None:
                ctrl.stand_up(t, s)
            if ctrl.mode == Mode.STAND and t >= 4.5 and t_flip is None and ctrl.trigger_flip(t, s):
                t_flip, cum0, robot.max_height = t, robot.cum_pitch, 0.0
            ctrl.lin_vel_est = body_lin_vel(robot)
            robot.write(ctrl.update(t, s))
            for _ in range(sub):
                robot.step(1)
                if t_flip is not None and robot.time - t_flip <= ctrl.T:
                    tau, dq = robot.tau, robot.data.qvel[robot.vadr]
                    mech = float(np.clip(tau * dq, 0, None).sum())
                    st["peak_mech_W"] = max(st["peak_mech_W"], mech)
                    st["peak_elec_W"] = max(st["peak_elec_W"], mech + float((COPPER_COEF * tau**2).sum()))
                    pb.append(batt_fit(tau, dq))
                    d = robot.data
                    if any((d.contact[k].geom1 in floor and robot.model.geom_bodyid[d.contact[k].geom2] == trunk)
                           or (d.contact[k].geom2 in floor and robot.model.geom_bodyid[d.contact[k].geom1] == trunk)
                           for k in range(d.ncon)):
                        st["belly_ms"] += 1000.0 * robot.dt
                    st["peak_sum_tau2"] = max(st["peak_sum_tau2"], float((tau**2).sum()))
                    st["max_sat"] = max(st["max_sat"], int((np.abs(tau) > 0.97 * robot.sat).sum()))
                    st["peak_calf_tau"] = max(st["peak_calf_tau"], float(np.abs(tau[CALF]).max()))
                    st["peak_tau"] = max(st["peak_tau"], float(np.abs(tau).max()))
                    tau_hist.append(tau.copy())
            if tick % max(1, int(CTRL_HZ / 50)) == 0:
                robot.capture()
            tick += 1
    finally:
        builtins.print = _print
    if pb:  # 1 kHz -> ~500 Hz like the robot's power_a
        st["peak_batt_W"] = float(np.convolve(pb, np.ones(2) / 2, "valid").max())
    g = projected_gravity(robot.read().quat_wxyz)
    rev = (robot.cum_pitch - cum0) / (2 * np.pi)
    ok = bool(t_flip is not None and rev > 0.875 and g[2] < -0.9 and ctrl.mode == Mode.STAND)
    return dict(success=ok, revolutions=float(rev), max_height=float(robot.max_height), final_mode=ctrl.mode.name,
                final_grav=[round(float(x), 3) for x in g], final_z=float(robot.data.qpos[2]),
                **st, frames=robot.frames)


def cmd_sweep(args):
    rng = np.random.default_rng(0)
    trials = [(float(rng.uniform(0, 20)), float(rng.uniform(0.4, 1.0))) for _ in range(args.trials)]
    if args.trials == 1:
        trials = [(5.0, None)]
    summary = {}
    for name in args.conditions.split(","):
        cond = CONDITIONS[name]
        res = []
        for lat, mu in trials:
            r = run_once(args.policy, cond, lat, mu, video=bool(args.video))
            frames = r.pop("frames")
            if args.video:
                import imageio

                root, ext = os.path.splitext(args.video)
                imageio.mimsave(f"{root}_{name}{ext}", frames, fps=50)
            res.append(dict(latency_ms=lat, friction=mu, **r))
        succ = np.mean([r["success"] for r in res])
        agg = {k: float(np.mean([r[k] for r in res])) for k in ("revolutions", "max_height", "belly_ms", "peak_batt_W", "peak_elec_W", "peak_mech_W", "peak_sum_tau2")}
        worst = {k: float(np.max([r[k] for r in res])) for k in ("max_sat", "peak_calf_tau", "peak_tau")}
        fails = [f"lat={r['latency_ms']:.0f}ms mu={r['friction']} rev={r['revolutions']:.2f} end={r['final_mode']}"
                 for r in res if not r["success"]]
        summary[name] = dict(success_rate=float(succ), **agg, **worst, failures=fails, trials=res)
        print(f"{name:11s} success {succ:5.0%} | rev {agg['revolutions']:.2f} | h_max {agg['max_height']:.2f} m | "
              f"belly on floor {agg['belly_ms']:.0f} ms ({np.mean([r['belly_ms'] > 0 for r in res]):.0%} of flips) | "
              f"P_batt(fit) {agg['peak_batt_W']:.0f} W -> real ~{real_amps(agg['peak_batt_W']):.0f} A | "
              f"P_elec peak {agg['peak_elec_W']:.0f} W | P_mech peak {agg['peak_mech_W']:.0f} W | sum tau^2 peak {agg['peak_sum_tau2']:.0f} | "
              f"sat joints max {worst['max_sat']:.0f} | calf |tau| max {worst['peak_calf_tau']:.1f} Nm", flush=True)
        for f in fails[:5]:
            print("            fail:", f)
    out = os.path.join(args.policy, "frontflip_sim.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=1)
    print("saved", out)


def cmd_check(args):
    """Replay the Isaac Lab episode start: same spawn (z=0.4, default joints, t=0), Isaac motors, true lin_vel,
    50 Hz policy, no latency. Step-by-step obs/action comparison while the two sims have not diverged yet."""
    ref = np.load(args.ref)
    ctrl, robot = make(args.policy, CONDITIONS["isaac_lin"], 0.0, None, False)
    robot.data.qpos[:] = robot.model.qpos0
    robot.data.qpos[2] = 0.4
    robot.data.qpos[robot.qadr] = ctrl.default_sdk
    robot.data.qvel[:] = 0
    mujoco.mj_forward(robot.model, robot.data)
    ctrl.mode, ctrl.mode_t0 = Mode.STAND, -2.0
    ctrl._set_mode(Mode.FLIP, 0.0, robot.read())
    sub = int(round(ctrl.policy_dt / robot.dt))
    n = len(ref["act"])
    for k in range(n):
        ctrl.lin_vel_est = body_lin_vel(robot)
        cmd = ctrl.update(robot.time, robot.read())
        robot.active_cmd = cmd
        robot.cmd_queue.clear()
        robot.step(sub)
    names = ["lin_vel", "ang_vel", "grav", "q_rel", "dq", "last_act", "clock"]
    cuts = np.cumsum([0, 3, 3, 3, 12, 12, 6, 6])
    mj_obs = np.array([e["obs"] for e in ctrl.flip_log])
    mj_act = np.array([e["act"] for e in ctrl.flip_log])
    print("step | action |mj - isaac|max | obs term with largest diff")
    for k in list(range(0, 10)) + list(range(10, n, 10)):
        d = np.abs(mj_obs[k] - ref["obs"][k])
        worst = max(range(7), key=lambda i: d[cuts[i]:cuts[i + 1]].max())
        print(f"{k:4d} | {np.abs(mj_act[k] - ref['act'][k]).max():6.3f} | {names[worst]} {d[cuts[worst]:cuts[worst+1]].max():.3f}")
    print("clock term max diff over the episode:", float(np.abs(mj_obs[:, 39:45] - ref["obs"][:n, 39:45]).max()))
    print("t=0 obs max diff:", float(np.abs(mj_obs[0] - ref["obs"][0]).max()), " t=0 action max diff:",
          float(np.abs(mj_act[0] - ref["act"][0]).max()))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("check")
    pc.add_argument("--ref", required=True)
    ps = sub.add_parser("sweep")
    ps.add_argument("--trials", type=int, default=30)
    ps.add_argument("--conditions", default="isaac_lin,isaac_zero,real_nocap,real_cap")
    ps.add_argument("--video", default=None)
    for sp in (pc, ps):
        sp.add_argument("--policy", default=POLICY)
    args = p.parse_args()
    {"check": cmd_check, "sweep": cmd_sweep}[args.cmd](args)


if __name__ == "__main__":
    main()
