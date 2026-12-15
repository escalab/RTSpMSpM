# Static library + PTX for the RT-core SpGEMM runtime
TARGET = rtSpMSpM.a

# Compilers
NVCC = nvcc

# Paths (Update these according to your local installation)
CUDA_PATH?= /usr/local/cuda/
OPTIX_PATH?= $(abspath $(CURDIR)/../third_party/optix)

# Flags
CXXFLAGS = -O3 -std=c++17 -g
NVCCFLAGS = -O3 -std=c++17 -g --use_fast_math

# GPU architecture for the regular CUDA kernels (CUB/Thrust in expand and
# two-pass modes). Without it nvcc builds only sm_52 SASS + compute_52 PTX, so
# on any RT-core GPU the driver JIT-compiles every CUB kernel from PTX on first
# use, which costs hundreds of ms per run. "native" targets the GPU in the build
# machine (nvcc >= 11.6); otherwise set it, e.g. GPU_ARCH=sm_86 or sm_89.
GPU_ARCH ?= native

# Include directories
INCLUDES = -I$(OPTIX_PATH)/include -I$(CUDA_PATH)/include

# Source files
HOST_SRCS = rtSpMSpM.cpp rtSpMSpM_twoPass.cpp rtSpMSpM_geometry.cpp buildSpM.cpp
CUDA_SRCS = expandReduce.cu twoPassKernels.cu
HOST_OBJS = $(HOST_SRCS:.cpp=.o) $(CUDA_SRCS:.cu=.o)
HEADERS = rtSpMSpM.h rtSpMSpM_struct.h rtSpMSpM_common.h rtSpMSpM_internal.h rtSpMSpM_layout.h rtSpMSpM_geometry.h buildSpM.h
DEVICE_SRCS = shaders.cu
PTX_TARGET = shaders.ptx

.PHONY: all clean

# Default target builds both the library and the PTX file
all: $(TARGET) $(PTX_TARGET)

# Compile each host source to an object, then archive them
%.o: %.cpp $(HEADERS)
	$(NVCC) $(CXXFLAGS) $(INCLUDES) $(ADD_OPTS) -c $< -o $@

# Regular CUDA kernels (Thrust/CUB sort and reduce for expand mode, two-pass column building)
%.o: %.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(GPU_ARCH) $(INCLUDES) $(ADD_OPTS) -c $< -o $@

$(TARGET): $(HOST_OBJS)
	rm -f $@
	ar rcs $@ $^

# Compile the device-side OptiX shaders into a PTX file
$(PTX_TARGET): $(DEVICE_SRCS) rtSpMSpM_struct.h rtSpMSpM_common.h
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) $(ADD_OPTS) -ptx $(DEVICE_SRCS) -o $@

clean:
	rm -f $(TARGET) $(PTX_TARGET) *.o
