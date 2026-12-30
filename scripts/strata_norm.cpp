#include "strata/kernels/native_gr_norm.hpp"
#include "gpucc_norm_modules.hpp"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace {
void checked(CUresult status) {
    if (status==CUDA_SUCCESS) return;
    const char* reason=nullptr;
    cuGetErrorString(status,&reason);
    throw std::runtime_error(reason?reason:"RMSNorm driver error");
}

// The library lives for the process lifetime. A context-specific function
// must be resolved on the calling thread, including after a device change.
struct Kernels {
    CUkernel small, large;
    explicit Kernels(const char* ptx) {
        CUlibrary lib;
        checked(cuLibraryLoadData(&lib,ptx,nullptr,nullptr,0,nullptr,nullptr,0));
        try {
            checked(cuLibraryGetKernel(&small,lib,"weighted_rms_norm$256"));
            checked(cuLibraryGetKernel(&large,lib,"weighted_rms_norm$1024"));
        } catch (...) {
            cuLibraryUnload(lib);
            throw;
        }
    }
};

const Kernels& normKernels() {
    CUdevice dev;
    checked(cuCtxGetDevice(&dev));
    int major, minor;
    checked(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev));
    checked(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,dev));
    if (major==8 && minor==6) {
        static const Kernels sm86(native_gr_norm_86);
        return sm86;
    }
    if (major==12 && minor==0) {
        static const Kernels sm120(native_gr_norm_120);
        return sm120;
    }
    throw std::runtime_error("gpucc RMSNorm requires SM 86 or 120");
}

bool aligned(const float* p) {
    return p && reinterpret_cast<std::uintptr_t>(p)%alignof(float)==0;
}
}

namespace strata::kernels {
void native_gr_rms_norm_weighted_multi(const float* x, const float* gamma, float* y,
                                       int cols, int rows, int tokens, float epsilon, void* stream) {
    if (!aligned(x) || !aligned(gamma) || !aligned(y) || cols<=0 || rows<=0 || tokens<=0 ||
        !std::isfinite(epsilon) || epsilon<0)
        throw std::invalid_argument("invalid RMSNorm buffers, shape or epsilon");
    // Use the runtime's current device and preserve the caller's stream.
    int device;
    auto status=cudaGetDevice(&device);
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    CUcontext ctx;
    checked(cuCtxGetCurrent(&ctx));
    if (!ctx) {
        status=cudaSetDevice(device);
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    const auto& funcs=normKernels();
    CUfunction fn;
    checked(cuKernelGetFunction(&fn,cols<1024?funcs.small:funcs.large));
    void* args[]={&x,&gamma,&y,&cols,&epsilon};
    checked(cuLaunchKernel(fn,rows,tokens,1,cols<1024?256:1024,1,1,0,
                           static_cast<CUstream>(stream),args,nullptr));
}

void native_gr_rms_norm_weighted(const float* x, const float* gamma, float* y,
                                 int cols, int rows, float epsilon, void* stream) {
    native_gr_rms_norm_weighted_multi(x,gamma,y,cols,rows,1,epsilon,stream);
}
}
