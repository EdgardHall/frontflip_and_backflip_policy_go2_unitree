"""Run the exported backflip policy.

Sim2sim (MuJoCo, same controller code as on the robot):
    python run.py sim --policy ../exported/best_v22 --video flip.mp4
    python run.py sim --policy ../exported/best_v22 --trials 50          # robustness sweep

Real Go2 (EDU, low-level DDS over Ethernet):
    python run.py real --policy ../exported/best_v22 --iface enp3s0
"""


from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from controller import Mode, load_controller, projected_gravity  # noqa: E402

CTRL_HZ = 500


# ---------------------------------------------------------------------------- sim
def run_sim_once(policy_dir: str, video: str | None, latency_ms: float, friction: float | None, verbose=True):
    from backend_mujoco import MujocoGo2

    robot = MujocoGo2(latency_ms=latency_ms, friction=friction, render=video is not None)
    ctrl = load_controller(policy_dir)
    flip_sign = 1.0 if ctrl.cfg.get("flip_direction", "back") == "front" else -1.0
    if not verbose:
        import builtins

        _print = builtins.print
        builtins.print = lambda *a, **k: None
    substeps = int(round(1.0 / CTRL_HZ / robot.dt))
    frame_every = max(1, int(round(1 / 50 / (substeps * robot.dt))))
    t_flip = None
    tick = 0
    cum_before_flip = 0.0
    try:
        while robot.time < 9.0:
            t = robot.time
            s = robot.read()
            if ctrl.mode == Mode.DAMP and t >= 0.3 and t_flip is None:
                ctrl.stand_up(t, s)
            if ctrl.mode == Mode.STAND and t >= 4.5 and t_flip is None:
                if ctrl.trigger_flip(t, s):
                    t_flip = t
                    cum_before_flip = robot.cum_pitch
                    robot.max_height = 0.0
            robot.write(ctrl.update(t, s))
            robot.step(substeps)
            if tick % frame_every == 0:
                robot.capture()
            tick += 1
    finally:
        if not verbose:
            builtins.print = _print

    s = robot.read()
    g = projected_gravity(s.quat_wxyz)
    rev = flip_sign * (robot.cum_pitch - cum_before_flip) / (2 * np.pi)
    result = {
        "flip_triggered": t_flip is not None,
        "revolutions": float(rev),
        "max_height": float(robot.max_height),
        "upright_at_end": bool(g[2] < -0.9),
        "final_mode": ctrl.mode.name,
        "success": bool(t_flip is not None and rev > 0.875 and g[2] < -0.9 and ctrl.mode == Mode.STAND),
    }
    if video:
        import imageio

        imageio.mimsave(video, robot.frames, fps=50)
        result["video"] = video
    return result


def cmd_sim(args):
    if args.trials <= 1:
        r = run_sim_once(args.policy, args.video, args.latency_ms, args.friction)
        print(json.dumps(r, indent=2))
        return
    rng = np.random.default_rng(0)
    results = []
    for i in range(args.trials):
        lat = float(rng.uniform(0.0, 20.0))
        fr = float(rng.uniform(0.4, 1.0))
        r = run_sim_once(args.policy, None, lat, fr, verbose=False)
        r.update(latency_ms=lat, friction=fr)
        results.append(r)
        print(f"trial {i:3d} lat={lat:5.1f}ms mu={fr:.2f} rev={r['revolutions']:.2f} success={r['success']}")
    rate = np.mean([r["success"] for r in results])
    print(f"sim2sim success rate: {rate:.2%} over {args.trials} trials")
    with open(os.path.join(args.policy, "sim2sim.json"), "w") as f:
        json.dump({"success_rate": float(rate), "trials": results}, f, indent=2)


# ---------------------------------------------------------------------------- real
CHECKLIST = """
==================================================================================
 GO2 {NAME} - REAL ROBOT. Read before continuing.
  * Go2 EDU with low-level access, battery >= {SOC} % (flip refused below), firmware up to date.
  * Flat, high-friction floor (rubber mat / carpet), >= 3 m clear radius, nobody near.
  * Robot will do a {DIR} flip: nothing {SIDE} it for 2 m.
  * Wireless remote in hand. B or L2 = EMERGENCY DAMP at any time.
  * First do a sim2sim check (python run.py sim ...) with this exact export folder.
  * Consider a harness/gantry for the first trials. Hardware damage is possible.
 Controls (remote):  START = stand up | R1+A = flip | B or L2 = damp | SELECT = quit
 Controls (keyboard): s + Enter = stand | f + Enter = flip | d + Enter = damp | q + Enter = quit
==================================================================================
"""


SNAPSHOT_EVERY = 10  # control ticks between full diagnostic snapshots (500 Hz / 10 = 50 Hz)


def cmd_real(args):
    ctrl = load_controller(args.policy)
    ctrl.settle = bool(getattr(args, "settle", False))
    if ctrl.settle:
        print("[real] --settle: the robot corrects its stand pose before a flip (flip refused until settled)", flush=True)
    front = ctrl.cfg.get("flip_direction", "back") == "front"
    min_soc = args.min_soc if args.min_soc is not None else ctrl.cfg.get("min_soc", 90)
    min_v = args.min_v if args.min_v is not None else ctrl.cfg.get("min_v", 30.0)
    word = "frontflip" if front else "backflip"
    print(CHECKLIST.replace("{NAME}", word.upper()).replace("{SOC}", str(min_soc))
          .replace("{DIR}", "FORWARD" if front else "BACKWARD").replace("{SIDE}", "in front of" if front else "behind"))
    print(f"[real] policy {args.policy} ({ctrl.cfg.get('variant', '?')}), flip refused below {min_soc} % / {min_v} V")
    if not args.yes and input(f"Type '{word}' to continue: ").strip() != word:
        return
    from backend_real import RealGo2

    robot = RealGo2(args.iface)
    robot.wait_for_state()
    robot.release_sport_mode()

    os.makedirs(args.log_dir, exist_ok=True)
    session_path = os.path.join(args.log_dir, f"session_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    session_log = open(session_path, "w")

    def log_event(ev: dict):
        session_log.write(json.dumps(ev) + "\n")
        session_log.flush()

    def fsync_loop():
        # flush() only reaches the page cache: when the Go2 lost power after the v34 flip on the Jetson (2026-10-08)
        # the last ~30 s of the session log (the whole flip) were lost. fsync from this thread, not the 500 Hz loop.
        while not session_log.closed:
            try:
                os.fsync(session_log.fileno())
            except (OSError, ValueError):
                return
            time.sleep(0.2)

    threading.Thread(target=fsync_loop, daemon=True).start()

    log_event({"ev": "start", "policy": args.policy, "iface": args.iface})
    print(f"[real] session log: {session_path}", flush=True)

    def print_battery(when: str) -> tuple:
        d = robot.diag()
        soc, v = d.get("battery_soc"), d.get("power_v")
        print(f"[real] BATTERY {when}: {soc} % / {v:.2f} V", flush=True)
        if soc is not None and soc >= 98:
            # 2026-10-08: v24 at 99 % -> landing regen pushed the bus to 32.2 V and the pack switched itself off
            print("[real]   warning: pack >= 98 %: the landing regen may trip the battery protection (fly at 95-97 %)",
                  flush=True)
        return soc, v

    print_battery("at launch")

    requests: list[str] = []

    def keyboard():
        for line in sys.stdin:
            requests.append(line.strip().lower()[:1])

    threading.Thread(target=keyboard, daemon=True).start()

    period = 1.0 / CTRL_HZ
    next_t = time.perf_counter()
    prev_keys: dict[str, bool] = {}
    flips = 0
    tick = 0
    try:
        while True:
            t = robot.time
            s = robot.read()
            keys = robot.keys()
            pressed = {k for k, v in keys.items() if v and not prev_keys.get(k, False)}
            prev_keys = keys
            req = requests.pop(0) if requests else None

            if pressed or req:
                log_event({"t": t, "ev": "input", "pressed": sorted(pressed), "req": req, "mode": ctrl.mode.name})

            if keys.get("B") or keys.get("L2") or req == "d":
                if ctrl.mode != Mode.DAMP:
                    ctrl.damp(t)
            elif "select" in pressed or req == "q":
                break
            elif ("start" in pressed or req == "s") and ctrl.mode == Mode.DAMP:
                print_battery("at stand-up")
                ctrl.stand_up(t, s)
            elif (("A" in pressed and keys.get("R1")) or req == "f") and ctrl.mode == Mode.STAND:
                # battery gate: the flip's current peak was only validated with a full pack (jump test, 98 %)
                # (98 % / 31.3 V: 136 A without telemetry loss; the backflip froze starting from 51 % / 28.6 V)
                d = robot.diag()
                soc, v = d.get("battery_soc"), d.get("power_v")
                if soc is None or v is None or soc < min_soc or v < min_v:
                    print(f"[real] flip refused: battery {soc} % / {v} V (need >= {min_soc} % and >= {min_v} V)", flush=True)
                    log_event({"t": t, "ev": "flip_refused", "why": "battery", "soc": soc, "v": v})
                elif ctrl.trigger_flip(t, s):
                    flips += 1
                    print(f"[real] flip #{flips} at battery {soc} % / {v:.2f} V", flush=True)
                    log_event({"t": t, "ev": "flip", "soc": soc, "v": v})

            # watchdog while standing: robot knocked over -> go limp
            if ctrl.mode in (Mode.STAND, Mode.STANDUP):
                if projected_gravity(s.quat_wxyz)[2] > -0.8:
                    print("[real] tilt limit exceeded while standing -> DAMP", flush=True)
                    ctrl.damp(t)

            was_mode = ctrl.mode
            cmd = ctrl.update(t, s)
            robot.write(cmd)
            # full-rate trace whenever we actually drive the motors: current peaks last 20-60 ms and the 50 Hz
            # snapshots missed both the flip's real peak and the shape of the stand vibration (2026-09-26)
            if was_mode != Mode.DAMP or ctrl.mode != Mode.DAMP:
                p = robot.power()
                log_event({"t": t, "ev": "fast", "mode": ctrl.mode.name, "age": t - s.t_recv, "v": p["v"], "a": p["a"],
                           "tau": p["tau"], "q": np.round(s.q, 3).tolist(), "dq": np.round(s.dq, 2).tolist(),
                           "tgt": np.round(cmd.q, 3).tolist(), "kp": cmd.kp.tolist(), "kd": cmd.kd.tolist()})
            if ctrl.mode != was_mode:
                log_event({"t": t, "ev": "mode", "from": was_mode.name, "to": ctrl.mode.name})
            if was_mode == Mode.FLIP and ctrl.mode != Mode.FLIP and ctrl.flip_log:
                path = os.path.join(args.log_dir, f"flip_{time.strftime('%Y%m%d_%H%M%S')}.json")
                with open(path, "w") as f:
                    json.dump(ctrl.flip_log, f)
                print(f"[real] flip #{flips} logged to {path}", flush=True)

            if tick % SNAPSHOT_EVERY == 0:
                snap = {"t": t, "ev": "snap", "mode": ctrl.mode.name, "telemetry_age": t - s.t_recv}
                snap.update(robot.diag())
                log_event(snap)
            tick += 1

            next_t += period
            dt = next_t - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
            else:
                next_t = time.perf_counter()
    except KeyboardInterrupt:
        pass
    finally:
        print("[real] exiting: damping", flush=True)
        ctrl.damp(robot.time)
        end = time.perf_counter() + 1.0
        while time.perf_counter() < end:
            robot.write(ctrl.update(robot.time, robot.read()))
            time.sleep(period)
        log_event({"t": robot.time, "ev": "end"})
        session_log.close()


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("sim")
    ps.add_argument("--policy", required=True, help="export folder with policy.onnx + deploy.json")
    ps.add_argument("--video", default=None)
    ps.add_argument("--latency_ms", type=float, default=5.0)
    ps.add_argument("--friction", type=float, default=None)
    ps.add_argument("--trials", type=int, default=1)
    pr = sub.add_parser("real")
    pr.add_argument("--policy", required=True)
    pr.add_argument("--iface", required=True, help="network interface wired to the robot (192.168.123.x)")
    pr.add_argument("--log_dir", default="flight_logs")
    pr.add_argument("--yes", action="store_true", help="skip the interactive safety confirmation")
    pr.add_argument("--min_soc", type=int, default=None, help="refuse the flip below this battery %% (default: deploy.json min_soc, else 90)")
    pr.add_argument("--settle", action="store_true",
                    help="in STAND, correct the joint targets until the robot really is in the default pose, and refuse "
                         "the flip until every joint is within 0.05 rad of it (repeatable start pose, 2026-10-09)")
    pr.add_argument("--min_v", type=float, default=None, help="refuse the flip below this pack voltage at rest (default: deploy.json min_v, else 30.0)")
    args = p.parse_args()
    {"sim": cmd_sim, "real": cmd_real}[args.cmd](args)


if __name__ == "__main__":
    main()
