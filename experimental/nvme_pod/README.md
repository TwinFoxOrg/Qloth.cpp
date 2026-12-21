# Experimental PoC: NVMe N-gram & Qloth-Pod C++ Headers

This directory preserves early experimental C++ prototypes (`qloth_ngram_nvme.hpp`, `qloth_pod_runtime.hpp`, `test_qloth_cpp.cpp`) exploring `O_DIRECT` NVMe N-gram offloading and CoW sub-agent containers (`Qloth-Pod`).

These are **not** part of the production `Qloth-Engine v1` patch stack (`patches/`), which prioritizes zero-modification GGUF compatibility on Gemma 4 MoE.
