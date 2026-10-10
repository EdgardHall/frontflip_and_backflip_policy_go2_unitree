#!/usr/bin/env bash
# Run a flip ON the Go2's Jetson (no Ethernet cable in the control loop).
#   scripts/jetson_run.sh frontflip_t17_14100 --settle
#   scripts/jetson_run.sh backflip_best_v23
# Needs a Python env with numpy, onnxruntime and unitree_sdk2_python (set PYTHON, default: python3).
set -e
POLICY=${1:?usage: jetson_run.sh <policy folder in policies/> [extra run.py args]}
cd "$(dirname "$0")/../deploy"
# The Jetson's interactive shell may point CYCLONEDDS_HOME / RMW at other builds: use the SDK's own cyclonedds.
unset CYCLONEDDS_HOME CYCLONEDDS_URI RMW_IMPLEMENTATION
# On our Go2, /usr/local/lib/libddsc.so segfaulted on the first DDS write; a cyclonedds 0.10.x build fixed it.
[ -d "$HOME/cyclonedds_ws/install/cyclonedds/lib" ] && export LD_LIBRARY_PATH=$HOME/cyclonedds_ws/install/cyclonedds/lib
exec "${PYTHON:-python3}" -u run.py real --policy ../policies/$POLICY --iface eth0 "${@:2}"
