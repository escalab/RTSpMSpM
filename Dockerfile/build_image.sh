#!/bin/bash
# Build the rtSpMSpM image. Pass the GPU architecture to compile for, e.g.
#   Dockerfile/build_image.sh sm_89
set -euo pipefail
GITTOP="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
IMAGE_NAME=rtspmspm_image
GPU_ARCH="${1:-sm_86}"

docker build --build-arg GPU_ARCH="${GPU_ARCH}" -f "${GITTOP}/Dockerfile/Dockerfile" -t "${IMAGE_NAME}" "${GITTOP}"
