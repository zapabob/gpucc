#pragma once
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(CUresult result, int line) {
    if (result == CUDA_SUCCESS) return;
    const char* reason = nullptr;
    cuGetErrorString(result, &reason);
    std::fprintf(stderr, "driver error at line %d: %s\n", line, reason ? reason : "unknown");
    std::exit(1);
}
#define DRIVER(expr) check((expr), __LINE__)

static void run(CUmodule module, const char* name, unsigned gx, unsigned gy,
                unsigned bx, unsigned by, void** args) {
    CUfunction kernel;
    DRIVER(cuModuleGetFunction(&kernel, module, name));
    DRIVER(cuLaunchKernel(kernel, gx, gy, 1, bx, by, 1, 0, nullptr, args, nullptr));
    DRIVER(cuCtxSynchronize());
}

template<class T>
static void verify(CUdeviceptr dst, const std::vector<T>& expected, const char* name) {
    std::vector<T> actual(expected.size());
    DRIVER(cuMemcpyDtoH(actual.data(), dst, actual.size()*sizeof(T)));
    for (size_t i=0; i<actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            std::fprintf(stderr, "%s[%zu]: expected %g, got %g\n",name,i,
                         double(expected[i]),double(actual[i]));
            std::exit(1);
        }
    }
    std::printf("%s: %zu/%zu values matched\n",name,actual.size(),actual.size());
}
