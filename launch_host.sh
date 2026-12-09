#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export MVCAM_COMMON_RUNENV="${MVCAM_COMMON_RUNENV:-/opt/MVS/lib}"
if [[ -d "/opt/MVS/lib/64" ]]; then
  export LD_LIBRARY_PATH="/opt/MVS/lib/64:${LD_LIBRARY_PATH:-}"
fi

ARGS=(host --host "${HOST:-0.0.0.0}" --port "${PORT:-8788}" --hand "${HAND:-revo3_right}")
if [[ -n "${INIT_EXT:-}" && -f "${INIT_EXT}" ]]; then
  ARGS+=(--init-extrinsics "${INIT_EXT}")
fi
if [[ -n "${INIT_ZEROS:-}" && -f "${INIT_ZEROS}" ]]; then
  ARGS+=(--init-zeros "${INIT_ZEROS}")
fi

if command -v hand-eye-calib >/dev/null 2>&1; then
  exec hand-eye-calib "${ARGS[@]}" "$@"
fi
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
exec python3 -m dex_hand_eye_calib.cli "${ARGS[@]}" "$@"
