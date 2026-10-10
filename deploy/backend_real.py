"""Real Go2 backend over DDS (unitree_sdk2_python). Requires low-level access (Go2 EDU)."""

from __future__ import annotations

import struct
import threading
import time

import numpy as np

from controller import MotorCmd, RobotState

from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.go2.sport.sport_client import SportClient
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

POS_STOP_F = 2.146e9
VEL_STOP_F = 16000.0

# wireless remote key bits (bytes 2..3 of LowState.wireless_remote)
KEYS = ["R1", "L1", "start", "select", "R2", "L2", "F1", "F2", "A", "B", "X", "Y", "up", "right", "down", "left"]


def require_human_at_terminal(iface: str):
    """Refuse low-level control unless a person types a fresh random code on a real terminal (same rule and code as
    maxence292/backflip deploy/backend_real.py since 2026-10-07: no scripted or agent-launched run may ever take the
    motors; runs before any DDS publisher exists; --yes does not skip it)."""
    import secrets
    import sys
    if not sys.stdin.isatty():
        raise RuntimeError("refusing low-level control: stdin is not an interactive terminal "
                           "(launch it yourself from an ssh/tmux session)")
    try:  # separate read/write handles: a text-mode "r+" open of a tty fails (not seekable)
        tty_in, tty_out = open("/dev/tty"), open("/dev/tty", "w")
    except OSError as e:
        raise RuntimeError("refusing low-level control: no controlling terminal") from e
    code = str(1000 + secrets.randbelow(9000))
    with tty_in, tty_out:
        tty_out.write(f"\n[real] about to take LOW-LEVEL control of the motors on {iface}.\n"
                      f"[real] type {code} + Enter to confirm (anything else aborts): ")
        tty_out.flush()
        if tty_in.readline().strip() != code:
            raise RuntimeError("confirmation code mismatch: NOT taking low-level control")


class RealGo2:
    def __init__(self, iface: str):
        require_human_at_terminal(iface)
        ChannelFactoryInitialize(0, iface)
        self._lock = threading.Lock()
        self._state: LowState_ | None = None
        self._state_recv_t = 0.0
        self._n_msgs = 0
        self._cb_error: str | None = None
        self._keys: dict[str, bool] = {k: False for k in KEYS}
        self._t0 = time.monotonic()

        self.crc = CRC()
        self.cmd = unitree_go_msg_dds__LowCmd_()
        self.cmd.head[0], self.cmd.head[1] = 0xFE, 0xEF
        self.cmd.level_flag = 0xFF
        self.cmd.gpio = 0
        for i in range(20):
            m = self.cmd.motor_cmd[i]
            m.mode = 0x01
            m.q, m.dq, m.kp, m.kd, m.tau = POS_STOP_F, VEL_STOP_F, 0.0, 0.0, 0.0

        self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.pub.Init()
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._on_state, 10)

    # --------------------------------------------------------------- setup
    def release_sport_mode(self, attempts: int = 10):
        """Stop Unitree's built-in locomotion service so it does not fight our low-level commands.

        The mode is only considered released when CheckMode() itself succeeds (code 0) and reports no active mode.
        The old version ignored the return code: a failed request ("[ClientStub] send request error") returned
        result=None, skipped the loop and printed "released" while the built-in controller ('mcf') kept driving
        the motors - two controllers fighting = the stand vibration of 2026-09-26 22:47 and 23:01.
        The first requests right after connecting fail with code 3102 (DDS discovery not finished): wait first.
        """
        sc = SportClient()
        sc.SetTimeout(5.0)
        sc.Init()
        msc = MotionSwitcherClient()
        msc.SetTimeout(5.0)
        msc.Init()
        time.sleep(2.0)  # let DDS discovery finish before the first RPC
        for i in range(attempts + 1):  # last pass only verifies
            code, result = msc.CheckMode()
            if code != 0 or result is None:
                print(f"[real] CheckMode failed (code {code}), retry {i + 1}/{attempts}", flush=True)
                time.sleep(1.0)
                continue
            if not result.get("name"):
                print("[real] sport mode released (verified), low-level control active", flush=True)
                return
            if i == attempts:
                break
            print(f"[real] releasing sport mode '{result['name']}'", flush=True)
            sc.StandDown()
            time.sleep(1.0)
            msc.ReleaseMode()
            time.sleep(1.0)
        raise RuntimeError("could not verify that Unitree's sport mode is released: NOT taking low-level control "
                           "(reboot the robot / check the cable, then retry)")

    def wait_for_state(self, timeout: float = 5.0):
        t = time.monotonic()
        while self._state is None:
            if time.monotonic() - t > timeout:
                raise RuntimeError("no rt/lowstate received: check network interface / cable / robot power")
            time.sleep(0.01)

    # --------------------------------------------------------------- io
    def _on_state(self, msg: LowState_):
        # an exception here would silently kill the SDK's "ch_reader" thread (no try/except around the handler)
        try:
            with self._lock:
                self._state = msg
                self._state_recv_t = self.time
                self._n_msgs += 1
                raw = bytes(msg.wireless_remote)
                if len(raw) >= 4:
                    bits = struct.unpack("<H", raw[2:4])[0]
                    self._keys = {k: bool(bits >> i & 1) for i, k in enumerate(KEYS)}
        except Exception as e:  # noqa: BLE001
            self._cb_error = repr(e)

    @property
    def time(self) -> float:
        return time.monotonic() - self._t0

    def keys(self) -> dict[str, bool]:
        with self._lock:
            return dict(self._keys)

    def read(self) -> RobotState:
        with self._lock:
            s = self._state
            t_recv = self._state_recv_t
            q = np.array([s.motor_state[i].q for i in range(12)])
            dq = np.array([s.motor_state[i].dq for i in range(12)])
            quat = np.array(s.imu_state.quaternion, dtype=float)  # w, x, y, z
            gyro = np.array(s.imu_state.gyroscope, dtype=float)
        return RobotState(q=q, dq=dq, quat_wxyz=quat, gyro=gyro, t_recv=t_recv)

    def diag(self) -> dict:
        """Extra Unitree-specific telemetry, for logging only (not used by the controller/policy)."""
        with self._lock:
            s = self._state
            t_recv = self._state_recv_t
            motors = [
                {"temp": int(m.temperature), "tau_est": float(m.tau_est), "lost": int(m.lost), "mode": int(m.mode)}
                for m in s.motor_state[:12]
            ]
            bms = s.bms_state
            return {
                "t_recv": t_recv,
                "n_msgs": self._n_msgs,
                "cb_error": self._cb_error,
                "reader_thread_alive": any(t.name == "ch_reader" and t.is_alive() for t in threading.enumerate()),
                "tick": int(s.tick),
                "bit_flag": int(s.bit_flag),
                "battery_soc": int(bms.soc),
                "battery_current": float(bms.current),
                "power_v": float(s.power_v),
                "power_a": float(s.power_a),
                "temperature_ntc1": int(s.temperature_ntc1),
                "temperature_ntc2": int(s.temperature_ntc2),
                "motors": motors,
            }

    def power(self) -> dict:
        """Cheap electrical/torque readout, light enough to log at the full control rate during tests."""
        with self._lock:
            s = self._state
            return {
                "tick": int(s.tick),
                "v": float(s.power_v),
                "a": float(s.power_a),
                "tau": [round(float(m.tau_est), 2) for m in s.motor_state[:12]],
            }

    def write(self, cmd: MotorCmd):
        for i in range(12):
            m = self.cmd.motor_cmd[i]
            m.q = float(cmd.q[i])
            m.dq = 0.0
            m.kp = float(cmd.kp[i])
            m.kd = float(cmd.kd[i])
            m.tau = 0.0
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.pub.Write(self.cmd)
