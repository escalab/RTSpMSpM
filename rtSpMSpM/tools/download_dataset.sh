#!/bin/bash
# Download the SuiteSparse matrices used by `make test_tiny`, `test_medium` and
# `test_large` into DATASET (default: rtSpMSpM/dataset), in the layout the
# Makefile expects: DATASET/<Group>/<Name>/<Name>/<Name>.mtx
#
#   tools/download_dataset.sh              # into ./dataset
#   tools/download_dataset.sh /data/ss     # into /data/ss (then: make test_medium DATASET=/data/ss)
#   tools/download_dataset.sh /data/ss SNAP/web-Google   # any other Group/Name
set -euo pipefail

DATASET="${1:-$(cd "$(dirname "$0")/.." && pwd)/dataset}"
shift || true
MATRICES=("$@")
if [ ${#MATRICES[@]} -eq 0 ]; then
    MATRICES=(Pajek/Stranke94 VDOL/hangGlider_3 TSOPF/TSOPF_RS_b300_c2)
fi

for m in "${MATRICES[@]}"; do
    group="${m%%/*}"; name="${m##*/}"
    dest="${DATASET}/${group}/${name}"
    if [ -f "${dest}/${name}/${name}.mtx" ]; then
        echo "have ${m}"
        continue
    fi
    echo "downloading ${m}"
    mkdir -p "${dest}"
    wget -q -O - "https://sparse.tamu.edu/MM/${group}/${name}.tar.gz" | tar -xz -C "${dest}"
done
