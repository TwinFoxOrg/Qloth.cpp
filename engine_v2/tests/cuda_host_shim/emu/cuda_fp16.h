#pragma once
#include "cuda_runtime.h"
#include <cstring>
struct __half { unsigned short bits; };
inline float __half2float(__half h) {
    unsigned int sign = (h.bits & 0x8000u) << 16, e = (h.bits >> 10) & 31u, m = h.bits & 1023u, u;
    if (!e) { if (!m) u = sign; else { int exp = -14; while (!(m & 1024u)) { m <<= 1; --exp; } u = sign | ((unsigned)(exp + 127) << 23) | ((m & 1023u) << 13); } }
    else if (e == 31) u = sign | 0x7f800000u | (m << 13);
    else u = sign | ((e + 112u) << 23) | (m << 13);
    float f; std::memcpy(&f, &u, 4); return f;
}
inline __half __float2half_rn(float x) {
    unsigned int u; std::memcpy(&u, &x, 4);
    unsigned int sign = (u >> 16) & 0x8000u, e = (u >> 23) & 255u, m = u & 0x7fffffu;
    if (e == 255) return __half{(unsigned short)(sign | 0x7c00u | (m ? ((m >> 13) | 0x200u) : 0))};
    int exp = (int)e - 127 + 15;
    if (exp >= 31) return __half{(unsigned short)(sign | 0x7c00u)};
    if (exp <= 0) {
        if (exp < -10) return __half{(unsigned short)sign};
        m |= 0x800000u; unsigned shift = (unsigned)(14 - exp);
        unsigned q = m >> shift, rem = m & ((1u << shift) - 1);
        if (rem > (1u << (shift - 1)) || (rem == (1u << (shift - 1)) && (q & 1))) ++q;
        return __half{(unsigned short)(sign | q)};
    }
    unsigned q = m >> 13, rem = m & 8191u;
    if (rem > 4096u || (rem == 4096u && (q & 1))) { if (++q == 1024) { q = 0; if (++exp == 31) return __half{(unsigned short)(sign | 0x7c00u)}; } }
    return __half{(unsigned short)(sign | ((unsigned)exp << 10) | q)};
}
inline __half __ushort_as_half(unsigned short b) { return __half{b}; }
inline unsigned short __half_as_ushort(__half h) { return h.bits; }
