<p align="center">
  <img src="media/epfl_logo.png" alt="EPFL" width="260">
</p>

<h1 align="center">Front flip and backflip policies for the Unitree Go2</h1>

<p align="center">
Reinforcement-learning policies that make a Unitree Go2 do a <b>front flip</b> and a <b>backflip</b> from standing,
trained in Isaac Lab, checked in MuJoCo and <b>flown on the real robot</b> (EPFL, October 2026).
</p>

<p align="center">
<b>To our knowledge, these are the first open-source front flip and backflip policies for the Unitree Go2 that
run on the real robot</b>: trained policy, deploy code and real-flight videos, all in this repository.
</p>

| Front flip (`frontflip_t17_14100`) | Backflip (`backflip_best_v23`) |
|:---:|:---:|
| <img src="media/frontflip.gif" width="400"> | <img src="media/backflip.gif" width="400"> |
| [full video](media/frontflip.mp4) | [full video](media/backflip.mp4) |

## Contents

```
policies/
  frontflip_t17_14100/   deploy.json + policy.onnx + policy_mlp.npz   (front flip, flown on the real Go2)
  backflip_best_v23/     deploy.json + policy.onnx                    (backflip, flown on the real Go2)
deploy/
  run.py                 runs a policy in MuJoCo (sim) or on the robot (real)
  controller.py          the 500 Hz controller used in both (stand-up, flip, landing, safety)
  backend_real.py        Unitree SDK2 low-level DDS backend (LowCmd / LowState)
  backend_mujoco.py      MuJoCo backend (same controller code as on the robot)
  bench_frontflip.py     MuJoCo bench with motors calibrated on real flips (+ frontflip_sim.py)
  assets/go2/            MuJoCo model of the Go2 (from unitree_mujoco)
scripts/jetson_run.sh    launch a flip on the Go2's own Jetson
media/                   videos of the real flips, logo
```

Each `deploy.json` holds everything the controller needs: joint order, default pose, PD gains, action scale,
observation layout, battery gates (`min_soc` 95 %, `min_v` 30 V).

## The policies

| | Front flip | Backflip |
|---|---|---|
| Folder | `frontflip_t17_14100` | `backflip_best_v23` |
| Training | Isaac Lab task `Isaac-Frontflip-Deploy-Flat-Unitree-Go2-v0`, rsl_rl PPO, checkpoint 14100 | Isaac Lab `go2_backflip` by [Maxence](https://github.com/maxence292), `best_v22` distilled so that it needs no controller torque cap, then PPO with an 80 A battery budget |
| Observation | 42 values: angular velocity, gravity, joint positions and velocities, last action, phase | 45 values |
| PD gains | kp 25, kd 0.5 | kp 40 (rear calves 60), kd 1 |
| Policy rate | 50 Hz, controller at 500 Hz | 50 Hz, controller at 500 Hz |
| Real robot | full turn, lands on its paws and stands; ~2.6 kW push (93 A, 27.5 V minimum) | full turn, lands and stands |
| MuJoCo (calibrated motors) | 100 % over 8 trials (`bench_frontflip.py --only calib`) | 1.0 revolution, success (`run.py sim`) |

The front flip was trained with real motor limits, 0–15 ms actuation delay, friction 0.4–1.0, a settled-stand start and
an electrical power penalty, so that it transfers without a motion-capture system or a linear-velocity estimate.

## Try it in simulation

```bash
pip install -r deploy/requirements.txt
cd deploy
python run.py sim --policy ../policies/backflip_best_v23 --video backflip.mp4
python bench_frontflip.py ../policies/frontflip_t17_14100 --only calib --trials 8
```

The front flip needs the calibrated motor model of `bench_frontflip.py`: with the stock datasheet motors of
`run.py sim` it under-rotates (~0.5 turn). The real Go2 motors give more torque than the datasheet.

## Run it on the real Go2

> **Warning: a flip is violent and can damage the robot.** Use a Go2 EDU (low-level access), a flat floor that grips
> (rubber, wood, concrete; not smooth metal), at least 3 m of free space, nobody within 2 m.

Tested on the Go2's Jetson (Python 3.8, `unitree_sdk2_python`, cyclonedds 0.10.x), with the Ethernet cable unplugged
before the flip:

```bash
sudo jetson_clocks
for c in 4 5 6 7; do echo 1 | sudo tee /sys/devices/system/cpu/cpu$c/online; done
tmux new -s flip                                        # any way to keep it running once the cable is out
scripts/jetson_run.sh frontflip_t17_14100 --settle      # or: scripts/jetson_run.sh backflip_best_v23
```

`run.py` prints a checklist, asks you to type the flip's name, then a random 4-digit code (it refuses to take
low-level control otherwise). Then detach tmux (`Ctrl+B`, `D`) and unplug the cable.

| Remote | Keyboard | Action |
|---|---|---|
| `START` | `s` + Enter | stand up |
| `R1` + `A` | `f` + Enter | flip |
| `B` or `L2` | `d` + Enter | damp (motors soft) |
| `SELECT` | `q` + Enter | quit |

Lessons from the real flights:

- **Battery 95–96 %.** The flip is refused below 95 % / 30 V. Above ~97 %, the current the motors send back when
  braking can trip the battery's protection, which cuts the whole robot.
- **Press `B` only once the robot is on the ground.** Damping the legs in the air brakes them hard and sends current
  back into a full battery.
- **Grip matters.** On a smooth metal surface the paws slip at take-off and the robot does about half a turn.
- **Run on the Jetson, not over the Ethernet cable.** The cable can be pulled out during the flip, and losing it cuts
  the telemetry. Turn on all CPU cores and `jetson_clocks` first: without them the 500 Hz loop stalled for up to 50 ms.
- Every run writes a session log to `deploy/flight_logs/`: joint states, commands, battery voltage and current.

## Credits

- **[Maxence](https://github.com/maxence292)**: backflip policy and the original deploy code (`run.py`,
  `controller.py`, the backends).
- Front flip policy, its training, the MuJoCo motor calibration and the Jetson launch: this repository.
- MuJoCo model of the Go2: [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco)
  (see `deploy/assets/go2/LICENSE_unitree_mujoco`).

Released under the MIT License (see `LICENSE`).
