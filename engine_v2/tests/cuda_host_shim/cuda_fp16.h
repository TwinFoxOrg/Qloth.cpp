#pragma once
// Fake cuda_fp16.h: __half is a distinct struct with NO implicit float conversions, so any
// accidental `half = float` / `float = half` that nvcc would reject fails here too.
#include "cuda_runtime.h"

struct __half {
    unsigned short bits;
};

inline float __half2float(__half value) { return static_cast<float>(value.bits); }
inline __half __float2half_rn(float value) { return __half{static_cast<unsigned short>(value)}; }
inline __half __ushort_as_half(unsigned short bits) { return __half{bits}; }
inline unsigned short __half_as_ushort(__half value) { return value.bits; }
