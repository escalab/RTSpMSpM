# Builds the rtSpMSpM library, its example (rtSpMSpM_bench) and its benchmark
# tool (rtSpMSpM_modes). Build from the repository root:
#
#   Dockerfile/build_image.sh                  # or: docker build -f Dockerfile/Dockerfile -t rtspmspm .
#   Dockerfile/start_image.sh                  # runs a shell in the image with the GPUs attached
#
# The image needs no GPU to build. Running needs an RTX GPU, the NVIDIA driver
# and the NVIDIA Container Toolkit on the host; the OptiX runtime comes from the
# host driver.
ARG BASE_IMG=nvidia/cuda:12.3.0-devel-ubuntu22.04
FROM ${BASE_IMG}

# GPU_ARCH: the GPU to compile the CUDA kernels for. "native" doesn't work here,
# because docker build has no GPU. sm_75 = RTX 20xx, sm_86 = RTX 30xx / A-series,
# sm_89 = RTX 40xx / L40, sm_90 = H100.
ARG GPU_ARCH=sm_86

RUN apt-get update && \
    apt-get install -y --no-install-recommends make g++ wget ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# "graphics" makes the container toolkit mount the driver's OptiX library (libnvoptix)
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

COPY rtSpMSpM /opt/RTSpMSpM/rtSpMSpM
WORKDIR /opt/RTSpMSpM/rtSpMSpM
RUN make CUDA_PATH=/usr/local/cuda GPU_ARCH=${GPU_ARCH} && make check

ENV PATH=/opt/RTSpMSpM/rtSpMSpM:${PATH}
CMD ["bash"]
