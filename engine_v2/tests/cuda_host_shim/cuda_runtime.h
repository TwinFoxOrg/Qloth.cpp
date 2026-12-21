#pragma once
// Minimal fake CUDA runtime so `g++ -fsyntax-only` can type-check the .cu files without a
// CUDA toolkit (see tools/check_cuda_host_syntax.sh). Signatures mirror CUDA 12.x so that
// wrong argument types / counts are still diagnosed; nothing here is meant to execute.

#include <cmath>
#include <cstddef>
#include <cstdint>

// ---- function / variable qualifiers --------------------------------------------------
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__ __restrict
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)

// ---- vector types and launch geometry ---------------------------------------------------
struct uint2 { unsigned int x, y; };
struct uint4 { unsigned int x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
inline uint2 make_uint2(unsigned int x, unsigned int y) { return {x, y}; }
inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { return {x, y, z, w}; }
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1) : x(vx), y(vy), z(vz) {}
};
inline dim3 threadIdx, blockIdx, blockDim, gridDim;

// ---- device intrinsics -------------------------------------------------------------------
inline void __syncthreads() {}
inline float __shfl_xor_sync(unsigned int, float value, int) { return value; }
inline int __shfl_xor_sync(unsigned int, int value, int) { return value; }
inline uint2 __ldcs(const uint2* p) { return *p; }  // cache-streaming load
inline uint4 __ldcs(const uint4* p) { return *p; }
inline float __int_as_float(int value) { return static_cast<float>(value); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }

// ---- error codes, handles, enums ----------------------------------------------------------
enum cudaError { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
typedef cudaError cudaError_t;
typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;
typedef struct CUgraph_st* cudaGraph_t;
typedef struct CUgraphExec_st* cudaGraphExec_t;

enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2,
                      cudaMemcpyDeviceToDevice = 3, cudaMemcpyDefault = 4 };
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal = 0, cudaStreamCaptureModeThreadLocal = 1,
                             cudaStreamCaptureModeRelaxed = 2 };
enum cudaDeviceAttr { cudaDevAttrL2CacheSize = 38, cudaDevAttrGlobalMemoryBusWidth = 37,
                      cudaDevAttrMemoryClockRate = 36, cudaDevAttrMultiProcessorCount = 16 };
constexpr unsigned int cudaStreamNonBlocking = 1;
constexpr unsigned int cudaEventDisableTiming = 2;

struct cudaDeviceProp {
    char name[256];
    int major;
    int minor;
};

// ---- runtime API (declarations with real signatures; bodies are stubs) -------------------------
// QLOTH_LAUNCH under the shim: a functor that forwards to the kernel function (type-check only).
namespace qloth_shim {
template <class Kernel>
struct LaunchStub {
    Kernel kernel;
    template <class... Args>
    void operator()(Args&&... args) const {
        kernel(static_cast<Args&&>(args)...);
    }
};
template <class Kernel>
LaunchStub<Kernel> launch(dim3, dim3, std::size_t, cudaStream_t, Kernel kernel) {
    return LaunchStub<Kernel>{kernel};
}
}  // namespace qloth_shim

inline const char* cudaGetErrorString(cudaError_t) { return "shim"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* device) { *device = 0; return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int) { prop->name[0] = '\0'; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr, int) { *value = 0; return cudaSuccess; }

inline cudaError_t cudaStreamCreate(cudaStream_t* stream) { *stream = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int) { *stream = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int = 0) { return cudaSuccess; }
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) { return cudaSuccess; }
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t* graph) { *graph = nullptr; return cudaSuccess; }

inline cudaError_t cudaEventCreate(cudaEvent_t* event) { *event = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int) { *event = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.0f; return cudaSuccess; }

inline cudaError_t cudaMalloc(void** ptr, std::size_t) { *ptr = nullptr; return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }
inline cudaError_t cudaMallocHost(void** ptr, std::size_t) { *ptr = nullptr; return cudaSuccess; }
inline cudaError_t cudaFreeHost(void*) { return cudaSuccess; }
inline cudaError_t cudaMemcpy(void*, const void*, std::size_t, cudaMemcpyKind) { return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t = nullptr) { return cudaSuccess; }
inline cudaError_t cudaMemset(void*, int, std::size_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, std::size_t, cudaStream_t = nullptr) { return cudaSuccess; }

inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t, unsigned long long = 0) { *exec = nullptr; return cudaSuccess; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t) { return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return cudaSuccess; }
