// Synchronous Strata API bridge for gpucc PTX. Keep modules local to the
// current context so a reset or a device change never reuses a stale handle.
#include "strata/kernels/dequant_s2.hpp"
#include "strata/kernels/s2_gemv.hpp"
#include "gpucc_s2_modules.hpp"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <climits>

namespace {
void check(CUresult status, const char* name) {
    if (status==CUDA_SUCCESS) return;
    const char* reason=nullptr;
    cuGetErrorString(status,&reason);
    std::fprintf(stderr,"%s: %s\n",name,reason?reason:"CUDA driver error");
    std::exit(1);
}

void launch(const char* name, const char* sm86, const char* sm120,
            int64_t count, unsigned threads, void** args) {
    auto init=cudaFree(nullptr);
    if (init!=cudaSuccess) {
        std::fprintf(stderr,"%s: %s\n",name,cudaGetErrorString(init));
        std::exit(1);
    }
    CUdevice device;
    check(cuCtxGetDevice(&device),name);
    int major, minor;
    check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device),name);
    check(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device),name);
    const int sm=major*10+minor;
    const auto blocks=(count-1)/threads+1;
    if ((sm!=86 && sm!=120) || blocks>INT_MAX) {
        std::fprintf(stderr,"%s: unsupported sm_%d or grid size\n",name,sm);
        std::exit(1);
    }
    CUmodule module;
    CUfunction kernel;
    check(cuModuleLoadData(&module,sm==86?sm86:sm120),name);
    check(cuModuleGetFunction(&kernel,module,name),name);
    check(cuLaunchKernel(kernel,unsigned(blocks),1,1,threads,1,1,0,nullptr,args,nullptr),name);
    check(cuCtxSynchronize(),name);
    check(cuModuleUnload(module),name);
}
}

namespace strata::kernels {
void dequant_s2(const uint8_t* codes, const float* scales, float* out, int64_t count) {
    if (count<=0) return;
    void* args[]={&codes,&scales,&out,&count};
    launch("dequant_s2_kernel",dequant_s2_86,dequant_s2_120,count,256,args);
}

void s2_gemv(const uint16_t* x, const uint8_t* codes, const float* scales, float* y,
             int64_t columns, int64_t rows) {
    if (columns<=0 || rows<=0) return;
    if (columns%64) {
        std::fprintf(stderr,"s2_gemv: input width must be divisible by 64\n");
        std::exit(1);
    }
    void* args[]={&x,&codes,&scales,&y,&columns,&rows};
    launch("s2_gemv_kernel",s2_gemv_86,s2_gemv_120,rows,128,args);
}
}
