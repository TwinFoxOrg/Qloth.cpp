// Minimal header-only test registry for the Qloth-Engine v2 CPU test suite (no GPU, no deps).
#pragma once

#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace qloth::test {

struct Case {
    const char * name;
    std::function<void()> fn;
};

inline std::vector<Case> & registry() {
    static std::vector<Case> r;
    return r;
}

struct Registrar {
    Registrar(const char * name, std::function<void()> fn) { registry().push_back({name, std::move(fn)}); }
};

struct Failure : std::exception {
    std::string msg;
    explicit Failure(std::string m) : msg(std::move(m)) {}
    const char * what() const noexcept override { return msg.c_str(); }
};

// Directory holding this header (engine_v2/tests), resolved at compile time so the binary runs from any cwd.
inline std::filesystem::path tests_dir() { return std::filesystem::path(__FILE__).parent_path(); }

inline int run_all() {
    int failed = 0;
    for (const auto & c : registry()) {
        try {
            c.fn();
            std::printf("[PASS] %s\n", c.name);
        } catch (const std::exception & e) {
            ++failed;
            std::printf("[FAIL] %s: %s\n", c.name, e.what());
        }
    }
    std::printf("%zu tests, %d failed\n", registry().size(), failed);
    return failed == 0 ? 0 : 1;
}

} // namespace qloth::test

#define QLOTH_CAT2(a, b) a##b
#define QLOTH_CAT(a, b) QLOTH_CAT2(a, b)

#define QTEST(name)                                                                          \
    static void QLOTH_CAT(qtest_fn_, name)();                                                \
    static const ::qloth::test::Registrar QLOTH_CAT(qtest_reg_, name)(#name, QLOTH_CAT(qtest_fn_, name)); \
    static void QLOTH_CAT(qtest_fn_, name)()

#define QCHECK(cond)                                                                                    \
    do {                                                                                                \
        if (!(cond)) throw ::qloth::test::Failure(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " #cond); \
    } while (0)

#define QCHECK_MSG(cond, msg)                                                                           \
    do {                                                                                                \
        if (!(cond)) throw ::qloth::test::Failure(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " #cond " — " + std::string(msg)); \
    } while (0)

#define QCHECK_NEAR(a, b, tol)                                                                          \
    do {                                                                                                \
        const double qa_ = static_cast<double>(a), qb_ = static_cast<double>(b);                        \
        if (!(std::fabs(qa_ - qb_) <= static_cast<double>(tol)))                                        \
            throw ::qloth::test::Failure(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": |" #a " - " #b "| = " + std::to_string(std::fabs(qa_ - qb_)) + " > " #tol); \
    } while (0)

// Passes iff `expr` throws an exception derived from `exc_type`.
#define QCHECK_THROWS(expr, exc_type)                                                                   \
    do {                                                                                                \
        bool qthrown_ = false;                                                                          \
        try { (void)(expr); } catch (const exc_type &) { qthrown_ = true; }                             \
        if (!qthrown_) throw ::qloth::test::Failure(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": expected " #exc_type " from " #expr); \
    } while (0)
