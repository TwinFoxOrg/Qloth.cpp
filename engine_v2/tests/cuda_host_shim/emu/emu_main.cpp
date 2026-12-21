// Entry point of the CPU "execute the CUDA code" emulation (see run_emulation.sh).
// Includes the real bench translation unit and forwards to its main().
#define main bench_main
#include "qloth_v2_cuda_bench.cu"
#undef main
int main(int argc, char** argv) { return bench_main(argc, argv); }
