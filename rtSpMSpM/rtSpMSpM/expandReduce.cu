// Sort + reduce stage of the expand-sort-reduce (ESC) mode.
#include <cuda_runtime.h>
#include <new>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/inner_product.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/system_error.h>

__global__ void rtSpMSpMUnpackKeys(const unsigned long long* keys, unsigned long long n, int* rows, int* cols) {
    unsigned long long i = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x;
    if (i < n) {
        rows[i] = static_cast<int>(keys[i] >> 32);
        cols[i] = static_cast<int>(keys[i] & 0xFFFFFFFFull);
    }
}

// Sort the n expanded (key, value) pairs by key (stable radix sort), sum runs of
// equal keys, and write the result to outRows/outCols/outVals in (row, col)
// order. *outNnz receives the number of distinct coordinates. If that exceeds
// capacity, nothing is written and cudaErrorInvalidValue is returned.
// keys and vals are reordered in place.
extern "C" cudaError_t rtSpMSpMExpandReduce(unsigned long long* keys, float* vals, unsigned long long n,
                                            int* outRows, int* outCols, float* outVals,
                                            unsigned long long capacity, unsigned long long* outNnz) {
    *outNnz = 0;
    if (n == 0) return cudaSuccess;
    unsigned long long* uniqueKeys = nullptr;
    try {
        thrust::device_ptr<unsigned long long> k(keys);
        thrust::device_ptr<float> v(vals);
        thrust::stable_sort_by_key(thrust::device, k, k + n, v);

        // Distinct keys = 1 + number of adjacent pairs that differ
        unsigned long long distinct = 1ull + thrust::inner_product(
            thrust::device, k, k + (n - 1), k + 1, 0ull,
            thrust::plus<unsigned long long>(), thrust::not_equal_to<unsigned long long>());
        *outNnz = distinct;
        if (distinct > capacity) return cudaErrorInvalidValue;

        cudaError_t e = cudaMalloc(&uniqueKeys, distinct * sizeof(unsigned long long));
        if (e != cudaSuccess) return e;
        thrust::reduce_by_key(thrust::device, k, k + n, v,
                              thrust::device_ptr<unsigned long long>(uniqueKeys),
                              thrust::device_ptr<float>(outVals));
        const unsigned int block = 256;
        const unsigned long long grid = (distinct + block - 1) / block;
        rtSpMSpMUnpackKeys<<<static_cast<unsigned int>(grid), block>>>(uniqueKeys, distinct, outRows, outCols);
        e = cudaDeviceSynchronize();
        cudaFree(uniqueKeys);
        return e;
    } catch (const std::bad_alloc&) {
        cudaFree(uniqueKeys);
        return cudaErrorMemoryAllocation;
    } catch (const thrust::system_error&) {
        cudaFree(uniqueKeys);
        return cudaErrorUnknown;
    }
}
