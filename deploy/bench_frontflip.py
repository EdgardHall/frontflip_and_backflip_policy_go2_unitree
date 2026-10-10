"""MuJoCo bench of a front-flip export against what the real Go2 showed (RAPPORT_moteurs_et_flips_reels.txt, sect. 9).

Same controller code as on the robot. Conditions:
  stock      datasheet motors (23.7 / 45.4 Nm), latency U(0, 20) ms, friction U(0.4, 1.0)
  strong     motors of the real envelope (30 / 50 Nm, ~35 rad/s), same randomization
  asym_left  strong motors, left legs x1.10 / right legs x0.90 (real flip 2026-10-04: rear-left pushed harder)
  asym_right strong motors, left x0.90 / right x1.10
  lat30      strong motors, 30 ms latency
  imu_lag20 / imu_lag40   strong motors, orientation (IMU quaternion) given to the controller 20 / 40 ms late during the
             flip (maxence292/backflip imu_test.py: 20-40 ms of lag made his backflip touch its shins)
  imu_bias5  strong motors, orientation biased by +-5 deg pitch and +-3 deg roll (random sign) during the flip
  pd15       strong motors, motor PD gains off by U(0.85, 1.15) kp / U(0.8, 1.2) kd per joint (prior_eval.py --stress)
  mass10     strong motors, trunk mass and inertia x U(0.9, 1.1)
  realgains  strong motors, the effective kp / kd of each motor fitted on the real v22_7799 flight (gain_fit.py, FLIP
             phase): left calves softer than the right ones (front kp 0.87 vs 0.94, kd 0.82 vs 1.03; rear kp 0.89 vs
             0.98, kd 0.78 vs 1.10); realgains_mirror = the same with left and right swapped
  perjoint   strong motors x an independent torque factor U(0.9, 1.1) per motor, drawn per trial
  seed       strong motors + the take-off seed measured on the real flip (roll/yaw rate kick ~U(-0.5, 0.5) rad/s at
             0.46 s): pitch is the Go2's INTERMEDIATE inertia axis (Ixx 0.17 < Iyy 0.45 < Izz 0.53 kg m2), so a
             front flip is unstable (tennis-racket effect, x7-18 over the flight); the real yaw rate went -0.35 -> -4
Per trial: full turn + upright + STAND, max rotation, heading change and max roll, trunk (and head) or other non-foot
body on the floor, estimated real pack current (frontflip_sim.py battery fit x sim2real).

    python bench_frontflip.py ../exported/frontflip_deploy_v23_8200 --trials 20
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import mujoco  # noqa: E402

from backend_mujoco import SAT, VMAX, MujocoGo2  # noqa: E402
from controller import Mode, load_controller, projected_gravity  # noqa: E402
from frontflip_sim import batt_fit, real_amps  # noqa: E402

CTRL_HZ = 500
KICK_T = float(os.environ.get("KICK_T", 0.66))  # s after the trigger: real feet leave the floor ~0.62-0.66 s
STRONG_SAT = np.array([30.0, 30.0, 50.0] * 4)
STRONG_VMAX = np.array([35.0, 35.0, 34.0] * 4)
LEFT = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1], bool)  # SDK order FR FL RR RL
FOOT_GEOMS = {"FL", "FR", "RL", "RR"}


def yaw_of(qwxyz):
    w, x, y, z = qwxyz
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def trial(policy, sat, vmax, latency_ms, friction, kick=None, extra=None):
    import collections
    import dataclasses

    import builtins

    _p, builtins.print = builtins.print, lambda *a, **k: None
    try:
        ctrl = load_controller(policy)
        robot = MujocoGo2(latency_ms=latency_ms, friction=friction, sat=sat, vmax=vmax)
        m, d = robot.model, robot.data
        floor = {i for i in range(m.ngeom) if m.geom_bodyid[i] == 0}
        trunk = m.body("base_link").id
        ex = extra or {}
        if "mass" in ex:
            m.body_mass[trunk] *= ex["mass"]
            m.body_inertia[trunk] *= ex["mass"]
        qbias = None
        if "imu_bias" in ex:
            qbias = np.zeros(4)
            mujoco.mju_euler2Quat(qbias, np.radians([ex["imu_bias"][1], ex["imu_bias"][0], 0.0]), "xyz")
        qhist = collections.deque()
        sub = int(round(1.0 / CTRL_HZ / robot.dt))
        t_flip, cum0, yaw0, kicked = None, 0.0, 0.0, False
        max_cum, roll_max, trunk_ms, nonfoot_ms = 0.0, 0.0, 0.0, 0.0
        pb = []
        while robot.time < 8.0:
            t, s = robot.time, robot.read()
            if t_flip is not None and ("imu_lag" in ex or qbias is not None):  # IMU errors during the flip only
                qhist.append((t, s.quat_wxyz.copy()))
                q = s.quat_wxyz
                if "imu_lag" in ex:
                    while len(qhist) > 1 and qhist[1][0] <= t - ex["imu_lag"] / 1000.0:
                        qhist.popleft()
                    q = qhist[0][1]
                if qbias is not None:
                    qb = np.zeros(4)
                    mujoco.mju_mulQuat(qb, q, qbias)
                    q = qb
                s = dataclasses.replace(s, quat_wxyz=q)
            if ctrl.mode == Mode.DAMP and t >= 0.3 and t_flip is None:
                ctrl.stand_up(t, s)
            if ctrl.mode == Mode.STAND and t >= 4.5 and t_flip is None and ctrl.trigger_flip(t, s):
                t_flip, cum0, yaw0 = t, robot.cum_pitch, yaw_of(s.quat_wxyz)
            cmd = ctrl.update(t, s)
            if "kp" in ex:  # motor PD gains off the commanded ones
                cmd = dataclasses.replace(cmd, kp=cmd.kp * ex["kp"], kd=cmd.kd * ex["kd"])
            robot.write(cmd)
            for _ in range(sub):
                robot.step(1)
                if t_flip is None or robot.time - t_flip > ctrl.T:
                    continue
                if kick is not None and not kicked and robot.time - t_flip >= KICK_T:
                    d.qvel[3] += kick[0]  # free joint angular velocity, body frame: roll
                    d.qvel[5] += kick[1]  # yaw
                    kicked = True
                max_cum = max(max_cum, robot.cum_pitch - cum0)
                g = projected_gravity(robot.read().quat_wxyz)
                roll_max = max(roll_max, abs(math.degrees(math.asin(max(-1.0, min(1.0, g[1]))))))
                pb.append(batt_fit(robot.tau, d.qvel[robot.vadr]))
                for k in range(d.ncon):
                    c = d.contact[k]
                    other = c.geom2 if c.geom1 in floor else c.geom1 if c.geom2 in floor else None
                    if other is None:
                        continue
                    if m.geom_bodyid[other] == trunk:
                        trunk_ms += 1000 * robot.dt
                    if m.geom(other).name not in FOOT_GEOMS:
                        nonfoot_ms += 1000 * robot.dt
                        break
    finally:
        builtins.print = _p
    s = robot.read()
    g = projected_gravity(s.quat_wxyz)
    rev = (robot.cum_pitch - cum0) / (2 * math.pi)
    yaw = math.degrees((yaw_of(s.quat_wxyz) - yaw0 + math.pi) % (2 * math.pi) - math.pi)
    p = float(np.convolve(pb, np.ones(2) / 2, "valid").max()) if len(pb) > 1 else 0.0
    return dict(success=bool(t_flip is not None and rev > 0.875 and g[2] < -0.9 and ctrl.mode == Mode.STAND),
                max_deg=math.degrees(max_cum), yaw_deg=yaw, roll_max_deg=roll_max, trunk_ms=trunk_ms,
                nonfoot_ms=nonfoot_ms, amps=real_amps(p), final_mode=ctrl.mode.name)


def conditions():
    asl = np.where(LEFT, 1.1, 0.9)
    return {
        "stock": (SAT, VMAX, None),
        "strong": (STRONG_SAT, STRONG_VMAX, None),
        "asym_left": (STRONG_SAT * asl, STRONG_VMAX, None),
        "asym_right": (STRONG_SAT / asl * 0.99, STRONG_VMAX, None),
        "lat30": (STRONG_SAT, STRONG_VMAX, 30.0),
        "seed": (STRONG_SAT, STRONG_VMAX, None),
        # strong motors x an independent factor U(0.9, 1.1) per motor, drawn per trial (deploy_v28)
        "perjoint": (STRONG_SAT, STRONG_VMAX, None),
        "imu_lag20": (STRONG_SAT, STRONG_VMAX, None),
        "imu_lag40": (STRONG_SAT, STRONG_VMAX, None),
        "imu_bias5": (STRONG_SAT, STRONG_VMAX, None),
        "pd15": (STRONG_SAT, STRONG_VMAX, None),
        "mass10": (STRONG_SAT, STRONG_VMAX, None),
        "realgains": (STRONG_SAT, STRONG_VMAX, None),
        "realgains_mirror": (STRONG_SAT, STRONG_VMAX, None),
        # 2026-10-09 calibration on 15 real flips (calib_mujoco.py): motors x1.30 fit the real pitch curves best
        "calib": (STRONG_SAT * 1.3, STRONG_VMAX, None),
        "calib_realgains": (STRONG_SAT * 1.3, STRONG_VMAX, None),
    }


# gain_fit.py on flight_logs/session_20261004_095932.jsonl, FLIP phase, SDK order FR FL RR RL x (hip, thigh, calf)
REAL_KP = np.array([0.98, 1.00, 0.94, 1.01, 1.02, 0.87, 1.00, 1.01, 0.98, 1.01, 1.00, 0.89])
REAL_KD = np.array([0.89, 0.92, 1.03, 1.02, 0.95, 0.82, 0.90, 0.93, 1.10, 0.90, 0.92, 0.78])
SWAP = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]


def extra_for(name, draw):
    """Per-trial perturbation of the conditions that need one (draw = this trial's random numbers)."""
    if name == "imu_lag20":
        return {"imu_lag": 20.0}
    if name == "imu_lag40":
        return {"imu_lag": 40.0}
    if name == "imu_bias5":
        return {"imu_bias": (5.0 * draw["sign"][0], 3.0 * draw["sign"][1])}
    if name == "pd15":
        return {"kp": draw["kp"], "kd": draw["kd"]}
    if name == "mass10":
        return {"mass": draw["mass"]}
    if name in ("realgains", "calib_realgains"):
        return {"kp": REAL_KP, "kd": REAL_KD}
    if name == "realgains_mirror":
        return {"kp": REAL_KP[SWAP], "kd": REAL_KD[SWAP]}
    return None


def _run(job):
    return job[0], trial(*job[1:6], kick=job[6], extra=job[7])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("policy")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--only", default=None, help="comma list of conditions")
    p.add_argument("--procs", type=int, default=12)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    draws = [(float(rng.uniform(0, 20)), float(rng.uniform(0.4, 1.0)), tuple(rng.uniform(-0.5, 0.5, 2)),
              rng.uniform(0.9, 1.1, 12),
              {"sign": rng.choice([-1.0, 1.0], 2), "kp": rng.uniform(0.85, 1.15, 12), "kd": rng.uniform(0.8, 1.2, 12),
               "mass": float(rng.uniform(0.9, 1.1))}) for _ in range(a.trials)]
    conds = conditions()
    names = a.only.split(",") if a.only else list(conds)
    jobs = [(n, a.policy, conds[n][0] * (jf if n == "perjoint" else 1.0), conds[n][1],
             conds[n][2] if conds[n][2] is not None else lat, mu, kick if n == "seed" else None, extra_for(n, dr))
            for n in names for lat, mu, kick, jf, dr in draws]
    with Pool(a.procs) as pool:
        res = pool.map(_run, jobs)
    out = {}
    print(f"{os.path.basename(os.path.normpath(a.policy))}  ({a.trials} trials per condition)")
    print(f"{'':11s} {'success':>8s} {'max deg':>12s} {'|yaw| deg':>12s} {'roll max':>10s} {'trunk':>7s} "
          f"{'non-foot':>9s} {'current':>9s}")
    for n in names:
        r = [x for k, x in res if k == n]
        agg = dict(success=float(np.mean([x["success"] for x in r])),
                   max_deg_mean=float(np.mean([x["max_deg"] for x in r])), max_deg_max=float(np.max([x["max_deg"] for x in r])),
                   yaw_abs_mean=float(np.mean([abs(x["yaw_deg"]) for x in r])), yaw_abs_max=float(np.max([abs(x["yaw_deg"]) for x in r])),
                   roll_max=float(np.max([x["roll_max_deg"] for x in r])),
                   trunk_rate=float(np.mean([x["trunk_ms"] > 0 for x in r])),
                   nonfoot_rate=float(np.mean([x["nonfoot_ms"] > 0 for x in r])),
                   amps_mean=float(np.mean([x["amps"] for x in r])), amps_max=float(np.max([x["amps"] for x in r])))
        out[n] = dict(**agg, trials=r)
        print(f"{n:11s} {agg['success']:8.0%} {agg['max_deg_mean']:6.0f}/{agg['max_deg_max']:<5.0f} "
              f"{agg['yaw_abs_mean']:6.1f}/{agg['yaw_abs_max']:<5.1f} {agg['roll_max']:10.1f} {agg['trunk_rate']:7.0%} "
              f"{agg['nonfoot_rate']:9.0%} {agg['amps_mean']:4.0f}/{agg['amps_max']:<4.0f}", flush=True)
    path = os.path.join(a.policy, "bench_frontflip.json")
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
