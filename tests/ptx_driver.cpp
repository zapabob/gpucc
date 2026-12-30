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

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    DRIVER(cuInit(0));
    int count=0, target=std::atoi(argv[2]);
    DRIVER(cuDeviceGetCount(&count));
    CUdevice device=-1;
    for (int i=0; i<count; ++i) {
        CUdevice candidate;
        int major, minor;
        DRIVER(cuDeviceGet(&candidate,i));
        DRIVER(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,candidate));
        DRIVER(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,candidate));
        if (10*major+minor==target) { device=candidate; break; }
    }
    if (device<0) { std::printf("sm_%d is unavailable\n",target); return 77; }
    CUcontext context;
    DRIVER(cuDevicePrimaryCtxRetain(&context,device));
    DRIVER(cuCtxSetCurrent(context));
    CUmodule module;
    DRIVER(cuModuleLoad(&module,argv[1]));
    constexpr int size=256;
    CUdeviceptr x,y,out;
    DRIVER(cuMemAlloc(&x,size*4));
    DRIVER(cuMemAlloc(&y,size*4));
    DRIVER(cuMemAlloc(&out,size*4));

    std::vector<float> a(size), b(size), expected(size,-99.0f);
    int n=239;
    float gain=2.5f;
    for (int i=0; i<size; ++i) { a[i]=float(i-32); b[i]=float(2*i); }
    DRIVER(cuMemcpyHtoD(x,a.data(),size*4));
    DRIVER(cuMemcpyHtoD(y,b.data(),size*4));
    DRIVER(cuMemcpyHtoD(out,expected.data(),size*4));
    for (int i=0; i<n; ++i) expected[i]=a[i]*gain+b[i];
    void* saxpy[]={&x,&y,&out,&gain,&n};
    run(module,"saxpy",4,1,64,1,saxpy);
    verify(out,expected,"saxpy including untouched tail");

    for (int i=0; i<n; ++i) expected[i]=a[i]<0 ? -a[i] : a[i]+1.5f;
    void* stride[]={&out,&x,&n};
    run(module,"stride",2,1,32,1,stride);
    verify(out,expected,"grid-stride loop");

    std::vector<int> input(size), reversed(size);
    for (int i=0; i<size; ++i) input[i]=i*7-150;
    for (int i=0; i<size; ++i) reversed[i]=input[(i/64)*64+63-i%64];
    DRIVER(cuMemcpyHtoD(x,input.data(),size*4));
    void* reverse[]={&x,&out};
    run(module,"reverse_blocks",4,1,64,1,reverse);
    verify(out,reversed,"shared reversal");

    std::vector<unsigned> xy(size);
    for (int i=0; i<size; ++i) xy[i]=(i/16)*100+i%16+target*10;
    void* coords[]={&out};
    run(module,"coordinates",2,4,8,4,coords);
    verify(out,xy,"2D coordinates");
    DRIVER(cuMemFree(out));
    DRIVER(cuMemFree(y));
    DRIVER(cuMemFree(x));
    DRIVER(cuModuleUnload(module));
    DRIVER(cuCtxSetCurrent(nullptr));
    DRIVER(cuDevicePrimaryCtxRelease(device));
    return 0;
}
