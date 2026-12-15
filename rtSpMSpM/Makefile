# rtSpMSpM: sparse matrix x sparse matrix on NVIDIA RT cores
#
#   make                      build the library, the example and the benchmark tool
#   ./rtSpMSpM_bench A.mtx    run the example (C = A * A, checked against cuSPARSE)
#   make check                CPU-only unit tests (no GPU needed)
#
# Set these for your machine (on the command line or here):
CUDA_PATH  ?= /usr/local/cuda/
OPTIX_PATH ?= $(CURDIR)/third_party/optix
# GPU_ARCH: native = the GPU in this machine; or e.g. sm_86 (RTX 30xx), sm_89 (RTX 40xx)
GPU_ARCH   ?= native
# DATASET: where the SuiteSparse matrices for the test_tiny/medium/large targets live
#          (tools/download_dataset.sh fetches them there)
DATASET    ?= $(CURDIR)/dataset

RTSPMSPM_PATH ?= $(CURDIR)/rtSpMSpM/
NVCC      = nvcc
CXXFLAGS  = -O3 -std=c++17 -g
INCLUDES  = -I$(OPTIX_PATH)/include -I$(CUDA_PATH)/include -I$(RTSPMSPM_PATH) -I.
LIBS      = -L$(CUDA_PATH)/lib64 -lcudart -lcusparse -lcuda

LIB       = $(RTSPMSPM_PATH)/rtSpMSpM.a
LIB_PTX   = $(RTSPMSPM_PATH)/shaders.ptx
LIB_SRCS  = $(wildcard $(RTSPMSPM_PATH)/*.cpp $(RTSPMSPM_PATH)/*.h $(RTSPMSPM_PATH)/*.cu $(RTSPMSPM_PATH)/Makefile)
# main.cpp: the simple example. tools/rtSpMSpM_modes.cpp: every algorithm and option, for benchmarking
EXAMPLE   = rtSpMSpM_bench
MODES     = rtSpMSpM_modes

.PHONY: all clean check test_small test_tiny test_medium test_large bench_modes host_tests

all: $(EXAMPLE) $(MODES) shaders.ptx

$(EXAMPLE): main.cpp hostUtils.h $(LIB)
	$(NVCC) $(CXXFLAGS) -arch=$(GPU_ARCH) $(INCLUDES) $(ADD_OPTS) main.cpp $(LIB) -o $@ $(LIBS)

$(MODES): tools/rtSpMSpM_modes.cpp hostUtils.h $(LIB)
	$(NVCC) $(CXXFLAGS) -arch=$(GPU_ARCH) $(INCLUDES) $(ADD_OPTS) tools/rtSpMSpM_modes.cpp $(LIB) -o $@ $(LIBS)

# The executables load shaders.ptx from their own directory
shaders.ptx: $(LIB_PTX)
	cp $(LIB_PTX) $@

# One sub-make builds both the library and the PTX (grouped target, GNU make >= 4.3)
$(LIB) $(LIB_PTX) &: $(LIB_SRCS)
	$(MAKE) -C $(RTSPMSPM_PATH) OPTIX_PATH="$(OPTIX_PATH)" CUDA_PATH="$(CUDA_PATH)" ADD_OPTS="$(ADD_OPTS)" GPU_ARCH="$(GPU_ARCH)"

# ---- C = A * A on each small matrix shipped in data/ ----
test_small: all
	@for f in data/*_small.mtx; do echo "== $$f"; ./$(EXAMPLE) $$f || exit 1; done

# ---- Example runs on SuiteSparse matrices (paths under DATASET) ----
test_tiny: all
	./$(EXAMPLE) $(DATASET)/Pajek/Stranke94/Stranke94/Stranke94.mtx
test_medium: all
	./$(EXAMPLE) $(DATASET)/VDOL/hangGlider_3/hangGlider_3/hangGlider_3.mtx
test_large: all
	./$(EXAMPLE) $(DATASET)/TSOPF/TSOPF_RS_b300_c2/TSOPF_RS_b300_c2/TSOPF_RS_b300_c2.mtx

# ---- Benchmark every algorithm and option on one input pair ----
#   make bench_modes A=a.mtx B=b.mtx
bench_modes: all
	@for m in twopass hash direct expand twopass_bsearch twopass_fused; do echo "== $$m"; ./$(MODES) $(A) $(B) $$m | tail -2; done
	@for s in 0 64 128 512 1024; do echo "== twopass, RTSPMSPM_SPLIT=$$s"; RTSPMSPM_SPLIT=$$s ./$(MODES) $(A) $(B) twopass | tail -2; done
	@for g in 1 4 64; do echo "== twopass, RTSPMSPM_GROUP=$$g"; RTSPMSPM_GROUP=$$g ./$(MODES) $(A) $(B) twopass | tail -2; done
	@echo "== twopass, ray sort";  RTSPMSPM_RAYSORT=on ./$(MODES) $(A) $(B) twopass | tail -2
	@echo "== twopass, tmax";      RTSPMSPM_TMAX=on ./$(MODES) $(A) $(B) twopass | tail -2
	@echo "== twopass, second call with the same B (GAS reused)"; RTSPMSPM_BENCH_WARMUP=1 ./$(MODES) $(A) $(B) twopass | tail -2
	@echo "== twopass, B drops 30% after a warm-up: rebuild"; RTSPMSPM_GAS=rebuild RTSPMSPM_BENCH_WARMUP=1 RTSPMSPM_BENCH_DROP=0.3 ./$(MODES) $(A) $(B) twopass | tail -2
	@echo "== twopass, B drops 30% after a warm-up: refit";   RTSPMSPM_GAS=refit RTSPMSPM_BENCH_WARMUP=1 RTSPMSPM_BENCH_DROP=0.3 ./$(MODES) $(A) $(B) twopass | tail -2

# ---- CPU-only checks (no GPU needed) ----
check: host_tests
host_tests: tests/host_tests.cpp hostUtils.h $(RTSPMSPM_PATH)/rtSpMSpM_common.h $(RTSPMSPM_PATH)/rtSpMSpM_layout.h
	g++ -O2 -std=c++17 -pthread -I. tests/host_tests.cpp -o tests/host_tests
	./tests/host_tests

# CPU replay of one call on real inputs: ./tests/cpu_emulate A.mtx B.mtx [twopass|hash|direct|expand]
tests/cpu_emulate: tests/cpu_emulate.cpp hostUtils.h $(RTSPMSPM_PATH)/rtSpMSpM_common.h $(RTSPMSPM_PATH)/rtSpMSpM_layout.h
	g++ -O2 -std=c++17 -I. tests/cpu_emulate.cpp -o $@

clean:
	rm -f $(EXAMPLE) $(MODES) shaders.ptx tests/host_tests tests/cpu_emulate
	$(MAKE) -C $(RTSPMSPM_PATH) clean
