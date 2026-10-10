"""Sim2sim: run the exact deploy controller against Unitree's Go2 MuJoCo model."""

from __future__ import annotations

import collections
import os

import mujoco
import numpy as np

from controller import SDK_JOINTS, LIE_DOWN_POSE, MotorCmd, RobotState

ASSET = os.path.join(os.path.dirname(__file__), "assets", "go2", "scene_flat.xml")

# DC motor model identical to the Isaac Lab actuator config (SDK order)
SAT = np.array([23.7, 23.7, 45.43] * 4)
VMAX = np.array([30.1, 30.1, 15.7] * 4)


class MujocoGo2:
    def __init__(self, latency_ms: float = 5.0, friction: float | None = None, render: bool = False,
                 sat: np.ndarray | None = None, vmax: np.ndarray | None = None, xml: str | None = None):
        # sat/vmax: override the motor model, e.g. 23.5 Nm / 30 rad/s on every joint = Isaac Lab Go2 DCMotorCfg
        self.sat = SAT if sat is None else np.broadcast_to(sat, (12,)).astype(float)
        self.vmax = VMAX if vmax is None else np.broadcast_to(vmax, (12,)).astype(float)
        self.tau = np.zeros(12)  # torque applied during the last physics step (SDK order)
        # xml: optional scene file (default: flat ground), e.g. assets/go2/scene_box.xml for the double flip off a box
        self.model = mujoco.MjModel.from_xml_path(xml or ASSET)
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep
        if friction is not None:
            self.model.geom_friction[:, 0] = friction
        self.qadr = np.array([self.model.jnt_qposadr[self.model.joint(f"{n}_joint").id] for n in SDK_JOINTS])
        self.vadr = np.array([self.model.jnt_dofadr[self.model.joint(f"{n}_joint").id] for n in SDK_JOINTS])
        self.act = np.array([self.model.actuator(n).id for n in SDK_JOINTS])
        self.gyro_adr = self.model.sensor_adr[self.model.sensor("imu_gyro").id]
        self.quat_adr = self.model.sensor_adr[self.model.sensor("imu_quat").id]
        # latency: a command written at time t takes effect at t + latency
        self.latency = latency_ms / 1000.0
        self.cmd_queue: collections.deque = collections.deque()
        self.active_cmd: MotorCmd | None = None
        self.renderer = mujoco.Renderer(self.model, 720, 1280) if render else None
        self.frames: list[np.ndarray] = []
        self.cum_pitch = 0.0
        self.max_height = 0.0
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = 0.12
        self.data.qpos[3:7] = [1, 0, 0, 0]
        self.data.qpos[self.qadr] = LIE_DOWN_POSE
        mujoco.mj_forward(self.model, self.data)
        self.cmd_queue.clear()
        self.active_cmd = MotorCmd(q=LIE_DOWN_POSE.copy(), kp=np.zeros(12), kd=np.full(12, 3.0))

    @property
    def time(self) -> float:
        return self.data.time

    def read(self) -> RobotState:
        d = self.data
        return RobotState(
            q=d.qpos[self.qadr].copy(),
            dq=d.qvel[self.vadr].copy(),
            quat_wxyz=d.sensordata[self.quat_adr : self.quat_adr + 4].copy(),
            gyro=d.sensordata[self.gyro_adr : self.gyro_adr + 3].copy(),
            t_recv=self.data.time,
        )

    def write(self, cmd: MotorCmd):
        self.cmd_queue.append((self.data.time + self.latency, cmd))

    def step(self, n: int = 1):
        for _ in range(n):
            while self.cmd_queue and self.cmd_queue[0][0] <= self.data.time + 1e-9:
                self.active_cmd = self.cmd_queue.popleft()[1]
            cmd = self.active_cmd
            q = self.data.qpos[self.qadr]
            dq = self.data.qvel[self.vadr]
            tau = cmd.kp * (cmd.q - q) - cmd.kd * dq
            hi = np.clip(self.sat * (1.0 - dq / self.vmax), 0.0, self.sat)
            lo = np.clip(self.sat * (-1.0 - dq / self.vmax), -self.sat, 0.0)
            self.tau = np.clip(tau, lo, hi)
            self.data.ctrl[self.act] = self.tau
            mujoco.mj_step(self.model, self.data)
            self.cum_pitch += self.data.qvel[4] * self.dt  # body-frame pitch rate (== world y for a planar flip)
            self.max_height = max(self.max_height, self.data.qpos[2])

    def capture(self):
        if self.renderer is None:
            return
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [self.data.qpos[0], self.data.qpos[1], 0.35]
        # GO2_CAM_AZIMUTH=180 films the robot from the front (left/right leg spacing visible), default side view
        cam.distance, cam.azimuth, cam.elevation = 2.2, float(os.environ.get("GO2_CAM_AZIMUTH", 90.0)), -8.0
        self.renderer.update_scene(self.data, cam)
        self.frames.append(self.renderer.render())
