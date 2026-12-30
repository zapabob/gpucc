#include "strata/kernels/native_gr_norm.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

static void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

static void run(int cols, int tokens, cudaStream_t stream) {
    constexpr int rows=5;
    const int width=cols*rows, n=width*tokens;
    std::vector<float> input(n), output(n), gain(width);
    for (int i=0;i<n;++i) input[i]=float(i%41-20)/16.f;
    for (int i=0;i<width;++i) gain[i]=float(i%29-14)/8.f;
    float *x, *g, *y;
    check(cudaMalloc(&x,n*sizeof(float)));
    check(cudaMalloc(&g,width*sizeof(float)));
    check(cudaMalloc(&y,n*sizeof(float)));
    check(cudaMemcpyAsync(x,input.data(),n*sizeof(float),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(g,gain.data(),width*sizeof(float),cudaMemcpyHostToDevice,stream));
    constexpr float epsilon=1e-5f;
    using namespace strata::kernels;
    if (tokens==1) native_gr_rms_norm_weighted(x,g,y,cols,rows,epsilon,stream);
    else native_gr_rms_norm_weighted_multi(x,g,y,cols,rows,tokens,epsilon,stream);
    check(cudaMemcpyAsync(output.data(),y,n*sizeof(float),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    double worst=0;
    for (int base=0;base<n;base+=cols) {
        double sq=0;
        for (int j=0;j<cols;++j) sq+=double(input[base+j])*input[base+j];
        double scale=1/std::sqrt(sq/cols+epsilon);
        for (int j=0;j<cols;++j) {
            int i=base+j;
            double error=std::abs(output[i]-input[i]*scale*gain[i%width]);
            if (!(error<=2e-5)) throw std::runtime_error("RMSNorm mismatch");
            worst=std::fmax(worst,error);
        }
    }
    std::printf("cols=%d tokens=%d checked=%d max_abs=%g\n",cols,tokens,n,worst);
    check(cudaFree(x));
    check(cudaFree(g));
    check(cudaFree(y));
}

int main() {
    int count;
    check(cudaGetDeviceCount(&count));
    if (!count) return 1;
    for (int i=0;i<count;++i) {
        check(cudaSetDevice(i));
        std::printf("device %d\n",i);
        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        run(257,1,nullptr);
        for (int cols : {1,257,1023,1024,2051}) run(cols,3,stream);
        check(cudaStreamDestroy(stream));
    }
}
