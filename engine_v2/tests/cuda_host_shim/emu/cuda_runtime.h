// CPU emulation of the CUDA execution model for validation only (not part of any build target).
#pragma once
// CPU emulation of the CUDA execution model: one std::thread per CUDA thread, real barriers.
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>
#include <tuple>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__ __restrict
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)

struct uint2 { unsigned int x, y; };
struct uint4 { unsigned int x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
inline uint2 make_uint2(unsigned int x, unsigned int y) { return {x, y}; }
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
struct dim3 { unsigned x, y, z; constexpr dim3(unsigned vx = 1, unsigned vy = 1, unsigned vz = 1) : x(vx), y(vy), z(vz) {} };
inline dim3 blockDim, gridDim;
inline thread_local dim3 threadIdx, blockIdx;

namespace emu {
struct BlockState {
    std::barrier<> block;
    std::vector<std::unique_ptr<std::barrier<>>> warps;
    uint32_t exchange[1024];
    explicit BlockState(int n) : block(n) { for (int w = 0; w < (n + 31) / 32; ++w) warps.push_back(std::make_unique<std::barrier<>>(std::min(32, n - 32 * w))); }
};
inline thread_local BlockState* current = nullptr;
template <class T> T shfl_xor(T v, int delta) {
    BlockState& b = *current; const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint32_t bits; std::memcpy(&bits, &v, 4); b.exchange[tid] = bits;
    b.warps[warp]->arrive_and_wait();
    uint32_t other = b.exchange[warp * 32 + (lane ^ delta)];
    b.warps[warp]->arrive_and_wait();
    T r; std::memcpy(&r, &other, 4); return r;
}
inline std::vector<std::function<void()>>* capture_list = nullptr;
}  // namespace emu
inline void __syncthreads() { emu::current->block.arrive_and_wait(); }
inline float __shfl_xor_sync(unsigned, float v, int d) { return emu::shfl_xor(v, d); }
inline int __shfl_xor_sync(unsigned, int v, int d) { return emu::shfl_xor(v, d); }
inline uint2 __ldcs(const uint2* p) { return *p; }  // cache-streaming load (plain load on the host)
inline uint4 __ldcs(const uint4* p) { return *p; }
inline float __int_as_float(int v) { float f; std::memcpy(&f, &v, 4); return f; }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }

enum cudaError { cudaSuccess = 0 };
typedef cudaError cudaError_t;
typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;
typedef struct CUgraph_st* cudaGraph_t;
typedef struct CUgraphExec_st* cudaGraphExec_t;
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice, cudaMemcpyDefault };
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal, cudaStreamCaptureModeThreadLocal, cudaStreamCaptureModeRelaxed };
enum cudaDeviceAttr { cudaDevAttrL2CacheSize = 38, cudaDevAttrGlobalMemoryBusWidth = 37, cudaDevAttrMemoryClockRate = 36, cudaDevAttrMultiProcessorCount = 16 };
constexpr unsigned cudaStreamNonBlocking = 1, cudaEventDisableTiming = 2;
struct cudaDeviceProp { char name[256]; int major; int minor; };

namespace qloth_shim {
template <class Kernel> struct Launch {
    dim3 grid, block; Kernel kernel;
    template <class... Args> void operator()(Args... args) const {
        auto run = [g = grid, b = block, k = kernel, tup = std::make_tuple(args...)]() {
            blockDim = b; gridDim = g;
            const int n = b.x * b.y * b.z;
            for (unsigned bz = 0; bz < g.z; ++bz) for (unsigned by = 0; by < g.y; ++by) for (unsigned bx = 0; bx < g.x; ++bx) {
                emu::BlockState state(n);
                std::vector<std::thread> threads;
                threads.reserve(n);
                for (int t = 0; t < n; ++t) threads.emplace_back([&, t]() {
                    threadIdx = dim3(t, 0, 0); blockIdx = dim3(bx, by, bz); emu::current = &state;
                    std::apply(k, tup);
                });
                for (auto& th : threads) th.join();
            }
        };
        if (emu::capture_list) emu::capture_list->push_back(run); else run();
    }
};
template <class Kernel> Launch<Kernel> launch(dim3 g, dim3 b, std::size_t, cudaStream_t, Kernel k) { return {g, b, k}; }
}  // namespace qloth_shim

inline const char* cudaGetErrorString(cudaError_t) { return "emu"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) { std::strcpy(p->name, "cpu-emulator"); return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) {
    *v = a == cudaDevAttrL2CacheSize ? (4 << 20) : a == cudaDevAttrGlobalMemoryBusWidth ? 128 : a == cudaDevAttrMemoryClockRate ? 1000000 : 8; return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = reinterpret_cast<cudaStream_t>(1); return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { *s = reinterpret_cast<cudaStream_t>(1); return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned = 0) { return cudaSuccess; }
inline std::vector<std::function<void()>> g_capture_storage;
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) { g_capture_storage.clear(); emu::capture_list = &g_capture_storage; return cudaSuccess; }
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t* g) {
    emu::capture_list = nullptr;
    *g = reinterpret_cast<cudaGraph_t>(new std::vector<std::function<void()>>(std::move(g_capture_storage))); g_capture_storage.clear(); return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = reinterpret_cast<cudaEvent_t>(1); return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { *e = reinterpret_cast<cudaEvent_t>(1); return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 1.0f; return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, std::size_t n) { *p = std::aligned_alloc(256, (n + 255) / 256 * 256); return *p ? cudaSuccess : (cudaError_t)2; }
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMallocHost(void** p, std::size_t n) { return cudaMalloc(p, n); }
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d, const void* s, std::size_t n, cudaMemcpyKind) { std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, std::size_t n, cudaMemcpyKind, cudaStream_t = nullptr) {
    if (emu::capture_list) std::abort();  // capture-illegal in this project
    std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemset(void* d, int v, std::size_t n) { std::memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* d, int v, std::size_t n, cudaStream_t = nullptr) { if (emu::capture_list) std::abort(); std::memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long = 0) { *e = reinterpret_cast<cudaGraphExec_t>(g); return cudaSuccess; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t) { for (auto& f : *reinterpret_cast<std::vector<std::function<void()>>*>(e)) f(); return cudaSuccess; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t) { return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t e) { delete reinterpret_cast<std::vector<std::function<void()>>*>(e); return cudaSuccess; }
