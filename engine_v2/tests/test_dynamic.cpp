#include <cassert>
#include <cstring>
#include "../cuda/qloth_dynamic.cpp"

extern "C" int cuMemcpyHtoDAsync_v2(std::uint64_t to, const void *from, std::size_t n, void *) {
    std::memcpy(reinterpret_cast<void *>(to), from, n);
    return 0;
}

int main() {
    auto *p = qloth_bank_create();
    std::uintptr_t src[4], dst[4];
    std::size_t sizes[] = {1,2,3,4};
    unsigned char x[4][16]{}, y[4][8]{};
    for (int i = 0; i < 4; ++i) {
        src[i] = reinterpret_cast<std::uintptr_t>(x[i]);
        dst[i] = reinterpret_cast<std::uintptr_t>(y[i]);
        for (int j = 0; j < 16; ++j) x[i][j] = 1 + j + i;
    }
    auto check = [&](int a, int b, int expected) {
        std::int64_t ids[] = {a, b};
        int rc = qloth_bank_route(p, 2, 4, 2, ids, src, dst, sizes, nullptr);
        assert(rc == expected);
        if (rc < 0) return;
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 2; ++i)
                assert(!std::memcmp(x[j]+sizes[j]*(i?b:a), y[j]+sizes[j]*ids[i], sizes[j]));
    };
    check(1, 3, 2); check(2, 1, 1); check(1, 2, 0); check(3, 3, 1); check(4, 0, -2);
    qloth_bank_destroy(p);
}
