#include "cpp_api.hpp"
#include "gpu_cpp_lower.cuh"
#include <chrono>

bool gpu_lower_cpp(TokenStreamSoA& ts, TuDesc* tu, CompileProfile& profile) {
    using namespace gpucc_cpp;
    auto start=std::chrono::steady_clock::now();
    Parser* parser=nullptr;
    CUDA_CHECK(cudaMalloc(&parser,sizeof(Parser)));
    CUDA_CHECK(cudaMemset(parser,0,sizeof(Parser)));
    lower<<<1,1>>>(ts,parser);
    CUDA_CHECK(cudaGetLastError());
    Result result{};
    CUDA_CHECK(cudaMemcpy(&result,&parser->result,sizeof(result),cudaMemcpyDeviceToHost));
    if (result.error[0]) {
        fprintf(stderr,"gpucc: C++ token %u: %s\n",result.at+1,result.error);
        CUDA_CHECK(cudaFree(parser));
        return false;
    }
    if (ts.src_cap<result.size+64) {
        CUDA_CHECK(cudaFree(ts.d_src));
        ts.src_cap=result.size+64;
        CUDA_CHECK(cudaMalloc(&ts.d_src,ts.src_cap));
    }
    ts.src_size=result.size;
    CUDA_CHECK(cudaMemcpy(ts.d_src,parser->out,result.size,cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaFree(parser));
    TuDesc desc{};
    CUDA_CHECK(cudaMemcpy(&desc,tu,sizeof(desc),cudaMemcpyDeviceToHost));
    desc.pp_len=result.size;
    desc.pp_off=desc.tok_start=desc.tok_count=0;
    CUDA_CHECK(cudaMemcpy(tu,&desc,sizeof(desc),cudaMemcpyHostToDevice));
    profile.gpu_decl_pass_ms+=std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-start).count();
    gpu_reindex_cpp(ts,tu,profile);
    return true;
}
