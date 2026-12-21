// Decode-only Q4 cache. One bank per layer, one CUDA stream per session.
// Plane pointers refer to four contiguous expert-major arrays (gate/up and down,
// packed weights and scales). Host storage must stay pinned until stream sync.
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <array>

extern "C" int cuMemcpyHtoDAsync_v2(std::uint64_t, const void *, std::size_t, void *);

namespace {
struct Entry {
    int expert = -1;
    std::uint64_t last = 0;
};
struct Bank {
    std::array<Entry, 128> slots{};
    std::uint64_t clock = 0;
};
}

extern "C" void *qloth_bank_create() { return new Bank; }
extern "C" void qloth_bank_destroy(void *p) { delete static_cast<Bank *>(p); }

// Return copied rows, or a negative error. Do not evict hits needed later
// in this same top-k vector. Output order is the original router order.
extern "C" int qloth_bank_route(void *p, int capacity, int experts, int k,
                                std::int64_t *ids, const std::uintptr_t *src,
                                const std::uintptr_t *dst, const std::size_t *bytes,
                                void *stream) {
    if (!p || !ids || !src || !dst || !bytes || k < 1 || k > capacity ||
        capacity > experts || experts > 128) return -1;
    auto &bank = *static_cast<Bank *>(p);
    std::array<bool, 128> wanted{};
    for (int i = 0; i < k; ++i) {
        if (ids[i] < 0 || ids[i] >= experts) return -2;
        wanted[ids[i]] = true;
    }
    const auto now = ++bank.clock;
    auto *first = bank.slots.data(), *end = first + capacity;
    for (auto *s = first; s != end; ++s)
        if (s->expert >= 0 && wanted[s->expert]) s->last = now;
    int copies = 0;
    for (int i = 0; i < k; ++i) {
        const auto e = static_cast<int>(ids[i]);
        auto *s = std::find_if(first, end, [e](Entry x){ return x.expert == e; });
        if (s == end) {
            s = std::min_element(first, end, [](Entry a, Entry b){ return a.last < b.last; });
            if (s->last == now) return -3;
            *s = Entry{};
            for (int j = 0; j < 4; ++j) {
                auto ptr = reinterpret_cast<const void *>(src[j] + bytes[j] * e);
                int rc = cuMemcpyHtoDAsync_v2(dst[j] + bytes[j] * (s-first), ptr, bytes[j], stream);
                if (rc) return -1000-rc;
            }
            *s = {e, now};
            ++copies;
        }
        ids[i] = s-first;
    }
    return copies;
}
