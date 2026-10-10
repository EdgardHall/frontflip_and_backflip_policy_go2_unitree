"""Backend-agnostic backflip controller (shared by MuJoCo sim2sim and the real Go2).

All joint arrays exchanged with a backend are in Unitree SDK motor order:
    0 FR_hip 1 FR_thigh 2 FR_calf 3 FL_hip 4 FL_thigh 5 FL_calf
    6 RR_hip 7 RR_thigh 8 RR_calf 9 RL_hip 10 RL_thigh 11 RL_calf
The policy uses the Isaac Lab joint order stored in deploy.json; mapping is done by name.
"""

from __future__ import annotations

import enum
import json
import math
import os
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort

SDK_JOINTS = [
    "FR_hip", "FR_thigh", "FR_calf",
    "FL_hip", "FL_thigh", "FL_calf",
    "RR_hip", "RR_thigh", "RR_calf",
    "RL_hip", "RL_thigh", "RL_calf",
]  # fmt: skip

# Go2 joint limits (rad), SDK order
_HIP = (-1.0472, 1.0472)
_FTHIGH = (-1.5708, 3.4907)
_RTHIGH = (-0.5236, 4.5379)
_CALF = (-2.7227, -0.83776)
SDK_LOWER = np.array([l[0] for l in [_HIP, _FTHIGH, _CALF] * 2 + [_HIP, _RTHIGH, _CALF] * 2])
SDK_UPPER = np.array([l[1] for l in [_HIP, _FTHIGH, _CALF] * 2 + [_HIP, _RTHIGH, _CALF] * 2])

# pose the robot lies in after "StandDown" / power-on (SDK order)
LIE_DOWN_POSE = np.array([0.0, 1.36, -2.65] * 4)


@dataclass
class RobotState:
    q: np.ndarray  # (12,) SDK order
    dq: np.ndarray  # (12,) SDK order
    quat_wxyz: np.ndarray  # (4,) base orientation
    gyro: np.ndarray  # (3,) base angular velocity, body frame
    t_recv: float  # backend clock (same base as update()'s t) at which this reading was captured


@dataclass
class MotorCmd:
    q: np.ndarray
    kp: np.ndarray
    kd: np.ndarray


class Mode(enum.Enum):
    DAMP = 0
    STANDUP = 1
    STAND = 2
    FLIP = 3
    RECOVER = 4


def projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_wxyz
    # R^T @ [0, 0, -1]
    return np.array([-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))])


class BackflipController:
    STANDUP_TIME = 2.5
    RECOVER_TIME = 1.0
    DAMP_KD = 3.0
    STALE_TIMEOUT = 0.1  # s; no fresh telemetry for this long while actively controlling -> go limp

    def __init__(self, export_dir: str):
        with open(os.path.join(export_dir, "deploy.json")) as f:
            self.cfg = json.load(f)
        npz = os.path.join(export_dir, "policy_mlp.npz")
        if os.path.exists(npz):
            # plain ELU MLP in numpy (make_policy_npz.py): onnxruntime aborts on the Go2's Jetson when CPU cores are
            # offline (cpuinfo assertion in session creation, 2026-10-08), whatever the thread settings
            self.session = NumpyMLP(npz, self.cfg.get("policy_wrap"))
        else:
            # 1 thread: on the Go2's Jetson the default thread pool pins threads to offline cores
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                os.path.join(export_dir, "policy.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        names = [n.replace("_joint", "") for n in self.cfg["joint_names"]]
        # policy index i <-> sdk index p2s[i]
        self.p2s = np.array([SDK_JOINTS.index(n) for n in names])
        self.default_sdk = self._to_sdk(np.array(self.cfg["default_joint_pos"]))
        self.kp_sdk = self._to_sdk(np.array(self.cfg["kp"]))
        self.kd_sdk = self._to_sdk(np.array(self.cfg["kd"]))
        # optional {"t_end": s, "kp": [12, policy order]}: gains of the first t_end seconds of the flip (push-off),
        # e.g. stiffer front calves for the rear-up without a bouncy landing
        kpp = self.cfg.get("kp_push")
        self.kp_push_sdk = self._to_sdk(np.array(kpp["kp"])) if kpp else None
        self.kp_push_t = float(kpp["t_end"]) if kpp else 0.0
        # optional {"t_end": s, "cap": [12, policy order, Nm]}: PD torque cap for the first t_end seconds of the flip.
        # The uncapped push saturated all 12 motors at once and froze the real Go2's telemetry (pack 28.6 -> 17.8 V)
        tcp = self.cfg.get("tau_cap_push")
        self.tau_cap_push_sdk = self._to_sdk(np.array(tcp["cap"])) if tcp else None
        self.tau_cap_push_t = float(tcp["t_end"]) if tcp else 0.0
        self.action_scale = self.cfg["action_scale"]
        self.policy_dt = self.cfg["policy_dt"]
        self.T = self.cfg["episode_length_s"]

        self.mode = Mode.DAMP
        self.mode_t0 = 0.0
        self.mode_q0 = self.default_sdk.copy()
        self.last_action = np.zeros(12, dtype=np.float32)
        self.target_sdk = self.default_sdk.copy()
        self.next_policy_t = 0.0
        self.flip_log: list[dict] = []

    # ------------------------------------------------------------------ mapping
    def _to_sdk(self, x_policy: np.ndarray) -> np.ndarray:
        out = np.zeros(12)
        out[self.p2s] = x_policy
        return out

    def _to_policy(self, x_sdk: np.ndarray) -> np.ndarray:
        return x_sdk[self.p2s]

    @staticmethod
    def cap_torque(cmd: MotorCmd, s: RobotState, cap: np.ndarray) -> MotorCmd:
        """Move the PD target so that |kp (q_t - q) - kd dq| <= cap (the motor then never asks for more)."""
        kp = np.maximum(cmd.kp, 1e-6)
        lo = s.q + (-cap + cmd.kd * s.dq) / kp
        hi = s.q + (cap + cmd.kd * s.dq) / kp
        return MotorCmd(q=np.clip(cmd.q, lo, hi), kp=cmd.kp, kd=cmd.kd)

    # ------------------------------------------------------------------ transitions
    # 2026-10-09 "settle" (run.py --settle): in STAND, integrate the joint error so the robot ACTUALLY reaches the default
    # pose before a flip. The real stand under the PD gains sagged and splayed differently every time (rear hips +-0.20..0.35
    # instead of +-0.10, calves 0.1-0.25 rad more bent, body 3-5 deg nose-up): MuJoCo started from those real poses predicts
    # the real dives (t17_13650 375-382 deg, real 381), from the default pose it does not (362).
    settle = False
    SETTLE_RATE = 2.0   # 1/s: ~86 % of the offset removed in 1 s
    SETTLE_MAX = 0.6    # rad, max target shift per joint (the front hips needed > 0.4 in MuJoCo from the real 12:34 stand)
    SETTLE_TOL = np.array([0.10, 0.05, 0.05] * 4)  # rad (hip, thigh, calf; SDK order): within this of the default pose

    def _set_mode(self, mode: Mode, t: float, state: RobotState | None):
        print(f"[ctrl] {self.mode.name} -> {mode.name} @ {t:.2f}s", flush=True)
        if mode in (Mode.STANDUP, Mode.STAND):
            self.settle_int = np.zeros(12)
            self.settle_t = t
        self.mode = mode
        self.mode_t0 = t
        if state is not None:
            self.mode_q0 = state.q.copy()
        if mode == Mode.FLIP:
            self.last_action[:] = 0.0
            self.target_sdk = self.default_sdk.copy()
            self.next_policy_t = t
            self.flip_log = []
        if mode == Mode.RECOVER:
            self.mode_q0 = self.target_sdk.copy()

    def damp(self, t: float):
        self._set_mode(Mode.DAMP, t, None)

    def stand_up(self, t: float, state: RobotState):
        self._set_mode(Mode.STANDUP, t, state)

    def trigger_flip(self, t: float, state: RobotState) -> bool:
        if self.mode != Mode.STAND or t - self.mode_t0 < 1.0:
            print("[ctrl] flip refused: robot must be standing still for >= 1 s", flush=True)
            return False
        g = projected_gravity(state.quat_wxyz)
        if np.linalg.norm(g[:2]) > 0.15 or np.max(np.abs(state.dq)) > 1.5:
            print("[ctrl] flip refused: robot not stable/level", flush=True)
            return False
        if self.settle:
            err = np.abs(self.default_sdk - state.q)
            if np.any(err > self.SETTLE_TOL):
                print(f"[ctrl] flip refused: start pose not settled yet (joint {int(err.argmax())} off by {err.max():.2f} rad, "
                      f"target shift {np.abs(self.settle_int).max():.2f} rad) - wait a little and retry", flush=True)
                return False
        self._set_mode(Mode.FLIP, t, state)
        return True

    # ------------------------------------------------------------------ policy
    def _obs(self, t_flip: float, s: RobotState) -> np.ndarray:
        x = min(max(t_flip / self.T, 0.0), 1.0)
        obs = np.concatenate(
            [
                s.gyro * 0.25,
                projected_gravity(s.quat_wxyz),
                self._to_policy(s.q) - self._to_policy(self.default_sdk),
                self._to_policy(s.dq) * 0.05,
                self.last_action,
                [math.sin(2 * math.pi * x), math.cos(2 * math.pi * x), x],
            ]
        ).astype(np.float32)
        return obs[None]

    def _policy_step(self, t_flip: float, s: RobotState):
        obs = self._obs(t_flip, s)
        act = self.session.run(None, {"obs": obs})[0][0].astype(np.float32)
        act = np.clip(act, -10.0, 10.0)
        self.last_action = act
        target = self._to_sdk(np.array(self.cfg["default_joint_pos"]) + self.action_scale * act)
        self.target_sdk = np.clip(target, SDK_LOWER, SDK_UPPER)
        self.flip_log.append({"t": t_flip, "obs": obs[0].tolist(), "act": act.tolist()})

    # ------------------------------------------------------------------ main update
    def update(self, t: float, s: RobotState) -> MotorCmd:
        """Call at the low-level rate (>= 200 Hz). Returns the motor command in SDK order."""
        el = t - self.mode_t0
        zeros = np.zeros(12)

        if self.mode != Mode.DAMP and t - s.t_recv > self.STALE_TIMEOUT:
            print(f"[ctrl] stale telemetry ({t - s.t_recv:.3f}s old) -> DAMP", flush=True)
            self.damp(t)
            return MotorCmd(q=s.q.copy(), kp=zeros, kd=np.full(12, self.DAMP_KD))

        if self.mode == Mode.DAMP:
            return MotorCmd(q=s.q.copy(), kp=zeros, kd=np.full(12, self.DAMP_KD))

        if self.mode == Mode.STANDUP:
            a = min(el / self.STANDUP_TIME, 1.0)
            a = a * a * (3 - 2 * a)
            q = (1 - a) * self.mode_q0 + a * self.default_sdk
            if el >= self.STANDUP_TIME:
                self._set_mode(Mode.STAND, t, s)
            return MotorCmd(q=q, kp=self.kp_sdk, kd=self.kd_sdk)

        if self.mode == Mode.STAND:
            if not self.settle:
                return MotorCmd(q=self.default_sdk.copy(), kp=self.kp_sdk, kd=self.kd_sdk)
            dt = max(0.0, min(t - self.settle_t, 0.02)); self.settle_t = t
            self.settle_int = np.clip(self.settle_int + self.SETTLE_RATE * dt * (self.default_sdk - s.q),
                                      -self.SETTLE_MAX, self.SETTLE_MAX)
            return MotorCmd(q=self.default_sdk + self.settle_int, kp=self.kp_sdk, kd=self.kd_sdk)

        if self.mode == Mode.FLIP:
            # policy runs on the same clock as training: step k observes phase k * policy_dt
            while t >= self.next_policy_t - 1e-6 and self.mode == Mode.FLIP:
                t_flip = self.next_policy_t - self.mode_t0
                if t_flip >= self.T - 1e-6:
                    self._set_mode(Mode.RECOVER, t, s)
                    break
                self._policy_step(t_flip, s)
                self.next_policy_t += self.policy_dt
            kp = self.kp_push_sdk if self.kp_push_sdk is not None and el < self.kp_push_t else self.kp_sdk
            cmd = MotorCmd(q=self.target_sdk.copy(), kp=kp, kd=self.kd_sdk)
            if self.tau_cap_push_sdk is not None and el < self.tau_cap_push_t:
                cmd = self.cap_torque(cmd, s, self.tau_cap_push_sdk)
            return cmd

        if self.mode == Mode.RECOVER:
            g = projected_gravity(s.quat_wxyz)
            if g[2] > -0.5:  # landed badly (tilted > 60 deg): go limp instead of fighting
                print("[ctrl] bad landing detected -> DAMP", flush=True)
                self.damp(t)
                return MotorCmd(q=s.q.copy(), kp=zeros, kd=np.full(12, self.DAMP_KD))
            a = min(el / self.RECOVER_TIME, 1.0)
            q = (1 - a) * self.mode_q0 + a * self.default_sdk
            if el >= self.RECOVER_TIME:
                self._set_mode(Mode.STAND, t, s)
            return MotorCmd(q=q, kp=self.kp_sdk, kd=self.kd_sdk)

        raise RuntimeError(self.mode)


class FrontflipController(BackflipController):
    """Isaac Lab `Isaac-Backflip-Flat-Unitree-Go2-v0` export (policy_type "frontflip_mirrored").

    Differs from the backflip exports: 6 raw actions for the left legs, right legs mirrored; observation
    starts with base_lin_vel (not measured on the robot, see lin_vel_obs); 6-dim clock sin/cos(pi*t/{2,4,8});
    no obs scaling. Optional tau_cap clamps the PD target so the motor torque stays within the training limit.
    """

    def __init__(self, export_dir: str):
        super().__init__(export_dir)
        names = [n.replace("_joint", "") for n in self.cfg["joint_names"]]
        left = [n.replace("_joint", "") for n in self.cfg["action_joints"]]
        self.act_left = np.array([names.index(n) for n in left])  # policy-order index of each raw action
        # "frontflip_mirrored": 6 left-leg actions, the right legs are their mirror. "frontflip_sym12" (deploy_v25+):
        # 12 actions, one per joint (soft symmetry learned in training), no mirroring here.
        self.mirror = np.array(self.cfg["mirror_signs"]) if "mirror_signs" in self.cfg else None
        if self.mirror is not None:
            right = [n.replace("L_", "R_", 1) for n in left]
            self.act_right = np.array([names.index(n) for n in right])
        self.last_action = np.zeros(len(left), dtype=np.float32)
        self.lin_vel_obs = self.cfg.get("lin_vel_obs", "zero")
        self.lin_vel_est = np.zeros(3)  # set by a backend that has one (sim ground truth) when lin_vel_obs == "true"
        self.tau_cap = self.cfg.get("tau_cap")
        if self.tau_cap is not None:  # 2026-10-09: deploy.json gives a list (SDK order); "-list" crashed
            self.tau_cap = np.asarray(self.tau_cap, dtype=np.float64)
        te = self.cfg.get("tau_envelope")  # {"sat": [...], "vmax": [...], "elim": [...]} in SDK order, FLIP only
        self.tau_env = None if te is None else tuple(np.asarray(te[k], dtype=np.float64) for k in ("sat", "vmax", "elim"))
        # gains outside the flip (STANDUP / STAND / RECOVER). The policy's own kp 25 / kd 0.5 are barely damped: on the
        # real Go2 the stand went into a sustained vibration (session_20260926_224705, +-12 Nm) while kp 40 / kd 1 (backflip
        # exports, squat/jump tests) stands still. The policy gains are only used during FLIP, as in training.
        sk, sd = self.cfg.get("stand_kp"), self.cfg.get("stand_kd")
        self.stand_kp_sdk = self._to_sdk(np.array(sk)) if sk is not None else self.kp_sdk
        self.stand_kd_sdk = self._to_sdk(np.array(sd)) if sd is not None else self.kd_sdk

    def _set_mode(self, mode: Mode, t: float, state: RobotState | None):
        super()._set_mode(mode, t, state)
        if mode == Mode.FLIP:
            self.last_action = np.zeros(len(self.act_left), dtype=np.float32)

    def _obs(self, t_flip: float, s: RobotState) -> np.ndarray:
        # "none": policy trained without base_lin_vel (42 inputs); "zero"/"true": 45-input export
        lin = [] if self.lin_vel_obs == "none" else self.lin_vel_est if self.lin_vel_obs == "true" else np.zeros(3)
        w = [math.pi * t_flip / p for p in (2.0, 4.0, 8.0)]
        clock = [f(x) for x in w for f in (math.sin, math.cos)]
        obs = np.concatenate(
            [
                lin,
                s.gyro,
                projected_gravity(s.quat_wxyz),
                self._to_policy(s.q) - self._to_policy(self.default_sdk),
                self._to_policy(s.dq),
                self.last_action,
                clock,
            ]
        ).astype(np.float32)
        return obs[None]

    def _policy_step(self, t_flip: float, s: RobotState):
        obs = self._obs(t_flip, s)
        act = self.session.run(None, {"obs": obs})[0][0].astype(np.float32)
        self.last_action = act  # Isaac's last_action observation is the RAW policy output (pre-clip)
        # Isaac Lab clips the raw action (JointPositionAction clip, +-6 in the go2_backflip family) before scale+offset.
        # Optional for backward compatibility: frontflip exports without "action_clip" keep the previous behaviour.
        # 2026-09-30: the double flip policy outputs up to ~+-37; without this clip its MuJoCo targets were ~9 rad off
        # the default pose instead of 1.5 rad and every joint slammed into its limit (0/40 in doubleflip_sim).
        clip = self.cfg.get("action_clip")
        act_cmd = np.clip(act, -clip, clip) if clip is not None else act
        offset = np.zeros(12)
        offset[self.act_left] = act_cmd
        if self.mirror is not None:
            offset[self.act_right] = self.mirror * act_cmd
        target = self._to_sdk(np.array(self.cfg["default_joint_pos"]) + self.action_scale * offset)
        self.target_sdk = np.clip(target, SDK_LOWER, SDK_UPPER)
        self.flip_log.append({"t": t_flip, "obs": obs[0].tolist(), "act": act.tolist()})

    def update(self, t: float, s: RobotState) -> MotorCmd:
        cmd = super().update(t, s)
        if self.mode in (Mode.STANDUP, Mode.STAND, Mode.RECOVER):
            cmd = MotorCmd(q=cmd.q, kp=self.stand_kp_sdk, kd=self.stand_kd_sdk)
        if self.tau_cap is not None and np.any(cmd.kp > 0):
            # tau = kp*(q_t - q) - kd*dq  in [-cap, cap]  <=>  q_t in q + (+-cap + kd*dq)/kp
            kp = np.maximum(cmd.kp, 1e-6)
            lo = s.q + (-self.tau_cap + cmd.kd * s.dq) / kp
            hi = s.q + (self.tau_cap + cmd.kd * s.dq) / kp
            cmd = MotorCmd(q=np.clip(cmd.q, lo, hi), kp=cmd.kp, kd=cmd.kd)
        if self.tau_env is not None and self.mode == Mode.FLIP:
            # 2026-10-09: emulate the TRAINING DC-motor envelope (Isaac DCMotor: tau in [sat*(-1 - dq/vmax), sat*(1 - dq/vmax)]
            # clipped to +-elim): the real Go2 (and the MuJoCo fitted on real flips) is far stronger at speed than the
            # datasheet curve the policy was trained with (calf: torque 0 at 15.7 rad/s vs ~34 rad/s)
            sat, vmax, elim = self.tau_env
            kp = np.maximum(cmd.kp, 1e-6)
            t_hi = np.clip(sat * (1.0 - s.dq / vmax), -elim, elim)
            t_lo = np.clip(sat * (-1.0 - s.dq / vmax), -elim, elim)
            lo = s.q + (t_lo + cmd.kd * s.dq) / kp
            hi = s.q + (t_hi + cmd.kd * s.dq) / kp
            cmd = MotorCmd(q=np.clip(cmd.q, lo, np.maximum(lo, hi)), kp=cmd.kp, kd=cmd.kd)
        return cmd


class DoubleflipSymAsymController(FrontflipController):
    """Isaac Lab `Isaac-Double-Backflip-Deploy-Flat-Unitree-Go2-v0` export with SymAsymJointPositionAction and the
    turns_done observation (policy_type "doubleflip_symasym", 2026-10-05, STAGE82+).

    Observation (49, no scaling, no base_lin_vel): ang_vel_b(3), projected_gravity(3), joint_pos_rel(12),
    joint_vel(12), last_action(12, raw policy output), phase clock sin/cos(pi t/{2,4,8})(6), turns_done(1).
    turns_done = body pitch rate (gyro y, rad/s) integrated over the policy steps whose phase time t = k * policy_dt
    satisfies float32(k) * float32(dt) >= float32(turns_t_start) (Isaac evaluates it in float32: with dt 0.02 and
    t_start 0.3 the first integrated step is k = 16), divided by 2 pi; reset to 0 at the flip start (Isaac: zero while
    episode_length_buf <= 1).
    Action (12): raw [s(6) | d(6)] over the 6 left joints (action_joints order); left target = (s + d) * scale +
    default_left, right target = mirror * (s - d) * scale + default_right. Isaac then clamps the TARGET (not the raw
    action) to +-action_target_clip rad. Hip targets are additionally clipped to +-hip_limit (Isaac set_hip_limit
    narrows the hip range to that value; the real Go2 allows +-1.047), then all targets to the SDK joint limits.
    Optional "hip_stop_kp" / "hip_stop_kd" (deploy.json): virtual hip stop during FLIP - a hip whose Isaac target lies
    beyond +-hip_limit is held AT the limit with these stiffer gains instead of the policy kp/kd. In Isaac the policy
    keeps the hips pressed into the narrowed joint stop at full torque (rigid); with a plain clip and kp 25 the real
    hip would yield ~0.04 rad per Nm of load. With "hip_stop_press": true, a hip whose Isaac target lies beyond the
    limit keeps the UNCLIPPED Isaac target (policy kp/kd, i.e. pressing toward the stop with up to the motor torque, as
    in Isaac) while |q| is inside the limit, and switches to the stiff hold at the limit once |q| passes it.
    """

    def __init__(self, export_dir: str):
        super().__init__(export_dir)
        assert self.mirror is not None and len(self.act_left) == 6, "doubleflip_symasym needs 6 action_joints + mirror_signs"
        self.lin_vel_obs = "none"
        self.last_action = np.zeros(12, dtype=np.float32)
        self.turns_t_start = float(self.cfg.get("turns_t_start", 0.3))
        self.turns = 0.0
        tc = self.cfg.get("action_target_clip")
        self.target_clip = float(tc) if tc is not None else None
        hl = self.cfg.get("hip_limit")
        names = [n.replace("_joint", "") for n in self.cfg["joint_names"]]
        self.hip_sdk = np.array([SDK_JOINTS.index(n) for n in names if n.endswith("_hip")])
        self.hip_limit = float(hl) if hl is not None else None
        hk = self.cfg.get("hip_stop_kp")
        self.hip_stop_kp = float(hk) if hk is not None else None
        self.hip_stop_kd = float(self.cfg.get("hip_stop_kd", self.cfg["kd"][0]))
        self.hip_at_stop = np.zeros(len(self.hip_sdk), dtype=bool)
        self.hip_stop_press = bool(self.cfg.get("hip_stop_press", False))
        self.hip_raw_target = np.zeros(len(self.hip_sdk))

    def _set_mode(self, mode: Mode, t: float, state: RobotState | None):
        super()._set_mode(mode, t, state)
        if mode == Mode.FLIP:
            self.last_action = np.zeros(12, dtype=np.float32)
            self.turns = 0.0
        self.hip_at_stop = np.zeros(len(self.hip_sdk), dtype=bool)

    def _update_turns(self, t_flip: float, gyro_y: float) -> float:
        """One policy step of Isaac's turns_done_obs (call exactly once per policy step, before building the obs)."""
        k = int(round(t_flip / self.policy_dt))
        if k <= 1:
            self.turns = 0.0
        if np.float32(k) * np.float32(self.policy_dt) >= np.float32(self.turns_t_start):
            self.turns += gyro_y * self.policy_dt / (2 * math.pi)
        return self.turns

    def _obs(self, t_flip: float, s: RobotState) -> np.ndarray:
        self._update_turns(t_flip, float(s.gyro[1]))
        w = [math.pi * t_flip / p for p in (2.0, 4.0, 8.0)]
        clock = [f(x) for x in w for f in (math.sin, math.cos)]
        obs = np.concatenate(
            [
                s.gyro,
                projected_gravity(s.quat_wxyz),
                self._to_policy(s.q) - self._to_policy(self.default_sdk),
                self._to_policy(s.dq),
                self.last_action,
                clock,
                [self.turns],
            ]
        ).astype(np.float32)
        return obs[None]

    def action_to_targets(self, act: np.ndarray) -> np.ndarray:
        """Raw 12-dim policy output -> joint position targets (policy/Isaac joint order), Isaac processing only."""
        s, d = act[:6].astype(np.float64), act[6:].astype(np.float64)
        q = np.array(self.cfg["default_joint_pos"], dtype=np.float64)
        q[self.act_left] += (s + d) * self.action_scale
        q[self.act_right] += self.mirror * (s - d) * self.action_scale
        if self.target_clip is not None:
            q = np.clip(q, -self.target_clip, self.target_clip)
        return q

    def _policy_step(self, t_flip: float, s: RobotState):
        obs = self._obs(t_flip, s)
        act = self.session.run(None, {"obs": obs})[0][0].astype(np.float32)
        self.last_action = act  # Isaac last_action = raw policy output (12)
        target = self._to_sdk(self.action_to_targets(act))
        if self.hip_limit is not None:
            self.hip_at_stop = np.abs(target[self.hip_sdk]) > self.hip_limit
            self.hip_raw_target = np.clip(target[self.hip_sdk], SDK_LOWER[self.hip_sdk], SDK_UPPER[self.hip_sdk])
            target[self.hip_sdk] = np.clip(target[self.hip_sdk], -self.hip_limit, self.hip_limit)
        self.target_sdk = np.clip(target, SDK_LOWER, SDK_UPPER)
        self.flip_log.append({"t": t_flip, "obs": obs[0].tolist(), "act": act.tolist()})

    def update(self, t: float, s: RobotState) -> MotorCmd:
        cmd = super().update(t, s)
        if self.mode == Mode.FLIP and self.hip_stop_kp is not None and self.hip_at_stop.any():
            q, kp, kd = cmd.q.copy(), cmd.kp.copy(), cmd.kd.copy()
            stiff = self.hip_at_stop.copy()
            if self.hip_stop_press:  # inside the limit: press toward the stop with the Isaac target, as in training
                inside = self.hip_at_stop & (np.abs(s.q[self.hip_sdk]) < self.hip_limit)
                q[self.hip_sdk[inside]] = self.hip_raw_target[inside]
                stiff &= ~inside
            ids = self.hip_sdk[stiff]
            kp[ids], kd[ids] = self.hip_stop_kp, self.hip_stop_kd
            cmd = MotorCmd(q=q, kp=kp, kd=kd)
        # 2026-10-10: the push-off torque cap (tau_cap_push, Maxence best_v22_cap) is applied by the base update BEFORE the
        # hip stop raises the hip kp to hip_stop_kp, so it did not bound the hips there (they made ~half of the push peak).
        # Re-apply it on the final command.
        if self.mode == Mode.FLIP and self.tau_cap_push_sdk is not None and t - self.mode_t0 < self.tau_cap_push_t:
            cmd = self.cap_torque(cmd, s, self.tau_cap_push_sdk)
        return cmd


class NumpyMLP:
    """Stand-in for an onnxruntime session: the exported actor as weights (W0, b0, W1, b1, ...) with ELU between layers.

    2026-10-09: ``wrap`` = deploy.json["policy_wrap"] (double flip): the fixed layers that the ONNX contains on top of the
    MLP (symmetrization, landing posture prior, rear-hip anti-symmetry window) - numpy port of
    IsaacLab/.../go2_double_backflip/mdp/policy_wrap.py ``apply`` (must stay identical to it)."""

    def __init__(self, path: str, wrap: dict | None = None):
        d = np.load(path)
        n = len([k for k in d.files if k.startswith("W")])
        self.layers = [(d[f"W{i}"].astype(np.float32), d[f"b{i}"].astype(np.float32)) for i in range(n)]
        self.wrap = wrap

    def _mlp(self, x):
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))
        return x

    def run(self, _outputs, feed):
        x = np.asarray(feed["obs"], np.float32)
        if not self.wrap:
            return [self._mlp(x)]
        return [_policy_wrap_np(self._mlp, x, self.wrap).astype(np.float32)]


_PW_OFFSET_LEFT = (0.1, 0.1, 0.8, 1.0, -1.5, -1.5)  # FL_hip RL_hip FL_thigh RL_thigh FL_calf RL_calf
_PW_PERM = np.array([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10])
_PW_SIGN = np.array([-1.0] * 4 + [1.0] * 8, np.float32)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _pw_mirror_obs(x):
    ang = x[..., 0:3] * np.array([-1.0, 1.0, -1.0], np.float32)
    grav = x[..., 3:6] * np.array([1.0, -1.0, 1.0], np.float32)
    jpos = x[..., 6:18][..., _PW_PERM] * _PW_SIGN
    jvel = x[..., 18:30][..., _PW_PERM] * _PW_SIGN
    act = np.concatenate([x[..., 30:36], -x[..., 36:42]], axis=-1)
    return np.concatenate([ang, grav, jpos, jvel, act, x[..., 42:]], axis=-1).astype(np.float32)


def _pw_mirror_act(a):
    return np.concatenate([a[..., :6], -a[..., 6:]], axis=-1)


def _front_clamp_np(a, x, t, cfg):
    fc = cfg.get("front_clamp") or {"on": 0.0}
    if float(fc.get("on", 0.0)) <= 0.0:
        return a
    gate = float(fc["on"]) * _sigmoid((x[..., 48] - fc["turns_on"]) / cfg["tau_n"]) * _sigmoid((fc["t_off"] - t) / cfg["tau_t"])
    gate = (gate > 0.5).astype(np.float32)  # hard limit inside the window (as policy_wrap.py)
    th_min = (fc["thigh_min"] - _PW_OFFSET_LEFT[2]) / 0.25
    ca_max = (fc["calf_max"] - _PW_OFFSET_LEFT[4]) / 0.25
    a = a.copy()
    lt, rt = a[..., 2] + a[..., 8], a[..., 2] - a[..., 8]
    lc, rc = a[..., 4] + a[..., 10], a[..., 4] - a[..., 10]
    lt = lt + gate * np.maximum(th_min - lt, 0.0)
    rt = rt + gate * np.maximum(th_min - rt, 0.0)
    lc = lc - gate * np.maximum(lc - ca_max, 0.0)
    rc = rc - gate * np.maximum(rc - ca_max, 0.0)
    a[..., 2], a[..., 8] = 0.5 * (lt + rt), 0.5 * (lt - rt)
    a[..., 4], a[..., 10] = 0.5 * (lc + rc), 0.5 * (lc - rc)
    return a


def _policy_wrap_np(mlp, x, cfg):
    a0 = mlp(x)
    b = float(cfg["sym"])
    sh = cfg.get("sym_hips") or {"b": 0.0}
    bh_val = float(sh.get("b", 0.0))
    t = np.arctan2(x[..., 46], x[..., 47]) * (8.0 / math.pi)
    if b > 0.0 or bh_val > 0.0:
        am = _pw_mirror_act(mlp(_pw_mirror_obs(x)))
        a = (1.0 - 0.5 * b) * a0 + 0.5 * b * am
        if bh_val > 0.0:  # hips (raw dims 0, 1, 6, 7) with their own symmetry weight in flight (policy_wrap.py sym_hips)
            w = _sigmoid((t - sh["t_on"]) / sh["tau"])[..., None]
            bh = b + (bh_val - b) * w
            ah = (1.0 - 0.5 * bh) * a0 + 0.5 * bh * am
            a = a.copy()
            for i in sh.get("dims", (0, 1, 6, 7)):
                a[..., i] = ah[..., i]
    else:
        a = a0
    h = cfg.get("hips") or {"w": 0.0, "front_w": 0.0}
    if float(h.get("w", 0.0)) > 0.0 or float(h.get("front_w", 0.0)) > 0.0:
        win = _sigmoid((t - h["t_on"]) / h["tau"]) * _sigmoid((h["t_off"] - t) / h["tau"])
        a = a.copy()
        a[..., 6] = a[..., 6] * (1.0 - np.minimum(float(h.get("front_w", 0.0)) * win, 1.0))
        a[..., 7] = a[..., 7] * (1.0 - np.minimum(float(h.get("w", 0.0)) * win, 1.0))
    alpha = float(cfg["alpha"])
    if alpha <= 0.0:
        return _front_clamp_np(a, x, t, cfg)
    g = x[..., 3:6]
    pitch = np.arctan2(g[..., 0], -g[..., 2])
    turns = x[..., 48]
    a = a.copy()
    for leg, (i_th, i_ca) in (("front", (2, 4)), ("rear", (3, 5))):
        c = cfg[leg]
        gate = alpha * float(c.get("w", 1.0)) * _sigmoid((turns - c["turns_on"]) / cfg["tau_n"]) * _sigmoid((c["t_off"] - t) / cfg["tau_t"])
        gate = np.minimum(gate, 1.0)
        if c.get("mode", "shin_vertical") == "foot_under":  # foot under the hip (see policy_wrap.py)
            thigh = np.clip(-0.5 * c["calf"] - pitch, c["thigh_lo"], c["thigh_hi"])
        else:
            thigh = np.clip(-pitch - c["calf"], c["thigh_lo"], c["thigh_hi"])
        tgt_th = (thigh - _PW_OFFSET_LEFT[i_th]) / 0.25
        tgt_ca = (c["calf"] - _PW_OFFSET_LEFT[i_ca]) / 0.25
        s_th, s_ca, d_th, d_ca = a[..., i_th].copy(), a[..., i_ca].copy(), a[..., 6 + i_th].copy(), a[..., 6 + i_ca].copy()
        a[..., i_th] = (1.0 - gate) * s_th + gate * tgt_th
        a[..., i_ca] = (1.0 - gate) * s_ca + gate * tgt_ca
        a[..., 6 + i_th] = (1.0 - gate) * d_th
        a[..., 6 + i_ca] = (1.0 - gate) * d_ca
    return _front_clamp_np(a, x, t, cfg)


def load_controller(export_dir: str) -> BackflipController:
    with open(os.path.join(export_dir, "deploy.json")) as f:
        kind = json.load(f).get("policy_type")
    if kind in ("frontflip_mirrored", "frontflip_sym12"):
        return FrontflipController(export_dir)
    if kind == "doubleflip_symasym":
        return DoubleflipSymAsymController(export_dir)
    return BackflipController(export_dir)
