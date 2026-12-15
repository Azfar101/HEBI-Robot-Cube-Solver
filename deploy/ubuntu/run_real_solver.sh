#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
IMAGE_NAME="hebi-robot-agent:latest"

REBUILD=0
OPEN_BROWSER=1
PORT=8766
APP_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build)
      REBUILD=1
      shift
      ;;
    --no-browser)
      OPEN_BROWSER=0
      shift
      ;;
    --port)
      PORT="$2"
      APP_ARGS+=("--port" "$2")
      shift 2
      ;;
    *)
      APP_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "$REBUILD" -eq 1 ]] || ! docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
  echo "[Docker] Building ${IMAGE_NAME} from ${REPO_ROOT}..."
  docker build -f "${REPO_ROOT}/deploy/ubuntu/Dockerfile" -t "${IMAGE_NAME}" "${REPO_ROOT}"
fi

docker rm -f hebi-real-solver >/dev/null 2>&1 || true

# Launch Chrome/browser in background once local server responds
if [[ "$OPEN_BROWSER" -eq 1 ]]; then
  (
    for _ in $(seq 1 30); do
      if curl -sf "http://127.0.0.1:${PORT}/status.json" >/dev/null 2>&1; then
        break
      fi
      sleep 0.3
    done
    URL="http://127.0.0.1:${PORT}"
    if command -v google-chrome >/dev/null 2>&1; then
      nohup google-chrome --new-window --app="${URL}" --window-size=1380,860 >/dev/null 2>&1 </dev/null &
    elif command -v firefox >/dev/null 2>&1; then
      nohup firefox "${URL}" >/dev/null 2>&1 </dev/null &
    elif command -v xdg-open >/dev/null 2>&1; then
      nohup xdg-open "${URL}" >/dev/null 2>&1 </dev/null &
    fi
  ) &
fi

mkdir -p "${REPO_ROOT}/recordings"
echo "[Docker] Starting Standalone HEBI Real-Robot Solver on http://127.0.0.1:${PORT} ..."
echo "         Live mounts active: config/, src/hebi_isaac/, scripts/, recordings/ (edits apply on restart without rebuild)"
exec docker run --rm -it \
  --name hebi-real-solver \
  --net=host \
  --privileged \
  -e OPENBLAS_NUM_THREADS=1 \
  -e OMP_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 \
  -e NUMEXPR_NUM_THREADS=1 \
  -v /dev/bus/usb:/dev/bus/usb \
  -v "${REPO_ROOT}/config:/app/config" \
  -v "${REPO_ROOT}/assets:/app/assets:ro" \
  -v "${REPO_ROOT}/scripts:/app/scripts" \
  -v "${REPO_ROOT}/recordings:/app/recordings" \
  -v "${REPO_ROOT}/src/hebi_isaac/kinematics.py:/app/src/hebi_isaac/kinematics.py" \
  -v "${REPO_ROOT}/src/hebi_isaac/real_hardware.py:/app/src/hebi_isaac/real_hardware.py" \
  -v "${REPO_ROOT}/src/hebi_isaac/realsense_camera.py:/app/src/hebi_isaac/realsense_camera.py" \
  -v "${REPO_ROOT}/src/hebi_isaac/hand_eye_calibration.py:/app/src/hebi_isaac/hand_eye_calibration.py" \
  -v "${REPO_ROOT}/src/hebi_isaac/cube_pose_estimator.py:/app/src/hebi_isaac/cube_pose_estimator.py" \
  -v "${REPO_ROOT}/src/hebi_isaac/manipulator.py:/app/src/hebi_isaac/manipulator.py" \
  -v "${REPO_ROOT}/src/hebi_isaac/remote_protocol.py:/app/src/hebi_isaac/remote_protocol.py" \
  -v "${REPO_ROOT}/src/hebi_isaac/session_recorder.py:/app/src/hebi_isaac/session_recorder.py" \
  --entrypoint python3 \
  "${IMAGE_NAME}" \
  /app/scripts/real_solver_app.py --host 127.0.0.1 "${APP_ARGS[@]}"
