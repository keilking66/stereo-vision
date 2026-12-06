#!/usr/bin/env bash
set -eu

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
raft_dir="${RAFT_STEREO_DIR:-$HOME/.cache/stereo-raft}"
exec "$raft_dir/venv/bin/python" depth.py --live --matcher raft --raft-dir "$raft_dir" \
  --parameters calibration_runs/run_qv_duiw4/camera_parameters "$@"
