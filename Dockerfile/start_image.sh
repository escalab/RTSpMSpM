#!/bin/bash
# Start the rtSpMSpM container with every GPU attached and open a shell in it.
# Optional: a host directory of SuiteSparse matrices, mounted as the dataset
# for `make test_tiny` / `test_medium` / `test_large`:
#   Dockerfile/start_image.sh /path/to/dataset
set -euo pipefail
IMAGE_NAME=rtspmspm_image
CONTAINER_NAME=rtspmspm_container

MOUNT=()
if [ $# -ge 1 ]; then
    MOUNT=(--mount "type=bind,source=$(realpath "$1"),target=/opt/RTSpMSpM/rtSpMSpM/dataset")
fi

if [ "$(docker ps -aq -f name="^${CONTAINER_NAME}$")" ]; then
    docker rm -f "${CONTAINER_NAME}" > /dev/null
fi

docker run -it --rm --gpus all --name "${CONTAINER_NAME}" "${MOUNT[@]}" "${IMAGE_NAME}"
