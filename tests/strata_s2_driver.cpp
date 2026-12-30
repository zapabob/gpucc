#include "ptx_check.hpp"
#include <cstdint>

template<class T>
static CUdeviceptr upload(const std::vector<T>& values) {
    CUdeviceptr ptr;
    DRIVER(cuMemAlloc(&ptr,values.size()*sizeof(T)));
    DRIVER(cuMemcpyHtoD(ptr,values.data(),values.size()*sizeof(T)));
    return ptr;
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    DRIVER(cuInit(0));
    int count=0, target=std::atoi(argv[3]);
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
    CUmodule dequant, gemv;
    DRIVER(cuModuleLoad(&dequant,argv[1]));
    DRIVER(cuModuleLoad(&gemv,argv[2]));

    // Three groups per row, all packed byte values and extra launch lanes.
    // Dyadic inputs keep the independent CPU reference exact.
    long long rows=257, columns=192, groups=rows*columns/64;
    constexpr int guard=256;
    std::vector<uint8_t> codes(groups*16);
    std::vector<float> scales(groups), weights(groups*64+guard*64,-999.f);
    std::vector<uint16_t> activations(columns);
    std::vector<float> result(rows+guard,-999.f);
    const uint16_t half[]={0x3c00,0xb800,0x4000,0x0000,0xc200};
    const float values[]={1.f,-0.5f,2.f,0.f,-3.f};
    for (size_t i=0;i<codes.size();++i) codes[i]=uint8_t(i*73+i/17);
    for (int i=0;i<groups;++i) scales[i]=float(i%13-6)*0.125f;
    for (int i=0;i<columns;++i) activations[i]=half[i%5];
    auto x=upload(activations), c=upload(codes), s=upload(scales);
    auto w=upload(weights), y=upload(result);
    for (int row=0;row<rows;++row) {
        float sum=0;
        for (int j=0;j<columns;++j) {
            size_t i=row*columns+j;
            int digit=(codes[i/4]>>(2*(i%4)))&3;
            weights[i]=(digit-1)*scales[i/64];
            sum+=weights[i]*values[j%5];
        }
        result[row]=sum;
    }
    void* unpackArgs[]={&c,&s,&w,&groups};
    run(dequant,"dequant_s2_kernel",unsigned((groups+255)/256),1,256,1,unpackArgs);
    verify(w,weights,"S2 weights and guard");
    void* matrixArgs[]={&x,&c,&s,&y,&columns,&rows};
    run(gemv,"s2_gemv_kernel",unsigned((rows+127)/128),1,128,1,matrixArgs);
    verify(y,result,"S2 GEMV and guard");
    for (auto ptr : {x,c,s,w,y}) DRIVER(cuMemFree(ptr));
    DRIVER(cuModuleUnload(dequant));
    DRIVER(cuModuleUnload(gemv));
    DRIVER(cuCtxSetCurrent(nullptr));
    DRIVER(cuDevicePrimaryCtxRelease(device));
    return 0;
}
