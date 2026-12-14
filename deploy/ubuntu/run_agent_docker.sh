#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
IMAGE_NAME="hebi-robot-agent:latest"

REBUILD=0
AGENT_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--build" ]]; then
    REBUILD=1
  else
    AGENT_ARGS+=("$arg")
  fi
done

if [[ "$REBUILD" -eq 1 ]] || ! docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
  echo "[Docker] Building ${IMAGE_NAME} from ${REPO_ROOT}..."
  docker build -f "${REPO_ROOT}/deploy/ubuntu/Dockerfile" -t "${IMAGE_NAME}" "${REPO_ROOT}"
fi

echo "[Docker] Starting HEBI Robot Agent (host networking + USB3 passthrough)..."
exec docker run --rm -it \
  --name hebi-robot-agent \
  --net=host \
  --privileged \
  -v /dev/bus/usb:/dev/bus/usb \
  -v "${REPO_ROOT}/config:/app/config" \
  "${IMAGE_NAME}" \
  "${AGENT_ARGS[@]}"
