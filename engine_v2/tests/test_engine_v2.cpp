// Qloth-Engine v2 CPU test suite (C++20, zero GPU). Build:
//   g++ -std=c++20 -O2 -Wall -Wextra -Iinclude tests/test_engine_v2.cpp -o test_engine_v2
#include "qloth_test.hpp"

#include "test_format.hpp"
#include "test_spec_tree.hpp"
#include "test_expert_cache.hpp"
#include "test_tiered_kv.hpp"

int main() { return qloth::test::run_all(); }
