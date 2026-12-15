# RTSpMSpM: Harnessing Ray Tracing for Efficient Sparse Matrix Computations

**RTSpMSpM** uses NVIDIA's hardware-accelerated ray tracing (RT cores) to speed up **sparse matrix × sparse matrix multiplication (SpMSpM / SpGEMM)**, by mapping the search for matching non-zeros onto the ray tracing pipeline.

The code is the [`rtSpMSpM/`](rtSpMSpM/) library. Its SpGEMM interface matches cuSPARSE call for call: `rtSpMSpM_createDescr`, `rtSpMSpM_workEstimation`, `rtSpMSpM_compute`, `rtSpMSpM_copy` and `rtSpMSpM_destroyDescr` take the same arguments, in the same order, as their `cusparseSpGEMM_*` counterparts. The original single-call `rtSpMSpM(...)` is also available.

## Repository layout

```
RTSpMSpM/
├── rtSpMSpM/                  # The library, its example and its tools (see its README)
│   ├── rtSpMSpM/              # Library sources (rtSpMSpM.a + shaders.ptx)
│   ├── main.cpp               # Example: rtSpMSpM_bench, checked against cuSPARSE
│   ├── tools/                 # rtSpMSpM_modes benchmark tool, dataset download script
│   ├── tests/                 # CPU-only unit tests (make check)
│   ├── data/                  # Small SuiteSparse test matrices (make test_small)
│   ├── third_party/optix/     # NVIDIA OptiX 8.0.0 headers
│   └── docs/ADVANCED.md       # Tuning options and alternative algorithms
└── Dockerfile/                # Docker image that builds the library
```

## Build and run

You need an NVIDIA RTX GPU (Turing or newer), CUDA 11.6 or newer, GNU make 4.3 or newer and a C++17 compiler. The OptiX headers are in the repository.

```bash
cd rtSpMSpM
make                                # builds for the GPU in this machine
./rtSpMSpM_bench data/wiki-Vote_small.mtx   # C = A * A, checked against cuSPARSE
make test_small                     # the same on every matrix in data/
make check                          # CPU-only unit tests, no GPU needed
```

See [rtSpMSpM/README.md](rtSpMSpM/README.md) for the API and build options, [rtSpMSpM/docs/ADVANCED.md](rtSpMSpM/docs/ADVANCED.md) for tuning, and [rtSpMSpM/revision.md](rtSpMSpM/revision.md) for the design history and measurements.

## Docker

The image builds the library; running it needs the NVIDIA driver and the NVIDIA Container Toolkit on the host.

```bash
Dockerfile/build_image.sh sm_86     # GPU architecture: sm_75 RTX 20xx, sm_86 RTX 30xx, sm_89 RTX 40xx
Dockerfile/start_image.sh           # shell in the container, GPUs attached, in rtSpMSpM/
make test_small                     # inside the container
```

To use larger SuiteSparse matrices, run `rtSpMSpM/tools/download_dataset.sh /path/to/dataset` on the host, start the container with `Dockerfile/start_image.sh /path/to/dataset`, and run `make test_medium` inside it.

## ISCA 2025 artifact

The artifact evaluated in the ISCA 2025 paper (the CMake-based `optixSpMSpM/` implementation, the `cuSparse/` baseline and the `scripts/` that ran the experiments) is no longer on `main`. It is preserved at commit [`216add0`](https://github.com/hungweitseng/RTSpMSpM/tree/216add0) and in the [Zenodo archive](https://zenodo.org/record/8210452).

## License

Code: MIT License (see [LICENSE](LICENSE)). The OptiX headers in `rtSpMSpM/third_party/optix` are NVIDIA's and keep their own notice. Datasets: original SuiteSparse licenses.

## Citation

If you use this code in your research, please cite the ISCA 2025 paper:

> *RT+SpMSpM: Harnessing Ray Tracing for Efficient Sparse Matrix Computations*, ISCA 2025.
