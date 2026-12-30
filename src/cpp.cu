#include "cpp_api.hpp"
#include "gpu_cpp_lower.cuh"
#include <chrono>

bool gpu_lower_cpp(TokenStreamSoA& ts, TuDesc* tu, unsigned count, CompileProfile& profile) {
    using namespace gpucc_cpp;
    auto start=std::chrono::steady_clock::now();
    Parser* parser=nullptr;
    Result* results=nullptr;
    unsigned* masks=nullptr;
    FunctionRanges* split=nullptr;
    unsigned pieces=0;
    if (count==1 && ts.total_tokens>=64) {
        CUDA_CHECK(cudaMalloc(&split,sizeof(FunctionRanges)));
        CUDA_CHECK(cudaMemset(split,0,sizeof(FunctionRanges)));
    }
    CUDA_CHECK(cudaMalloc(&masks,sizeof(unsigned)*((ts.total_tokens+31)/32)*(split?2:1)));
    index_template_ids<<<(ts.total_tokens+255)/256,256>>>(ts,masks,split);
    CUDA_CHECK(cudaGetLastError());
    if (split) {
        split_functions<<<1,1>>>(ts,masks,split);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(&pieces,&split->count,sizeof(pieces),cudaMemcpyDeviceToHost));
    }
    unsigned workers=pieces?pieces:count;
    CUDA_CHECK(cudaMalloc(&parser,sizeof(Parser)*workers));
    CUDA_CHECK(cudaMalloc(&results,sizeof(Result)*workers));
    std::vector<Result> host(workers);
    for (;;) {
        CUDA_CHECK(cudaMemset(parser,0,sizeof(Parser)*workers));
        lower<<<workers,1>>>(ts,pieces?split->ranges:tu,parser,results,masks);
        CUDA_CHECK(cudaGetLastError());
        if (pieces) {
            validate_split<<<workers,128>>>(parser,split);
            CUDA_CHECK(cudaGetLastError());
            unsigned invalid=0;
            CUDA_CHECK(cudaMemcpy(&invalid,&split->invalid,sizeof(invalid),cudaMemcpyDeviceToHost));
            if (invalid) {
                pieces=0;
                workers=count;
                continue;
            }
        }
        CUDA_CHECK(cudaMemcpy(host.data(),results,sizeof(Result)*workers,cudaMemcpyDeviceToHost));
        break;
    }
    if (getenv("GPUCC_TRACE")) fprintf(stderr,"[TRACE] C++ GPU parser blocks=%u TUs=%u\n",workers,count);
    if (split) CUDA_CHECK(cudaFree(split));
    CUDA_CHECK(cudaFree(results));
    CUDA_CHECK(cudaFree(masks));
    unsigned total=0, largest=0;
    for (unsigned i=0;i<workers;++i) {
        const auto& result=host[i];
        if (result.error[0]) {
            if (count>1) fprintf(stderr,"wave TU %u: ",i+1);
            fprintf(stderr,"gpucc: C++ token %u: %s\n",result.at+1,result.error);
            CUDA_CHECK(cudaFree(parser));
            return false;
        }
        total+=result.size-unsigned(pieces && i+1<workers);
        if (largest<result.size) largest=result.size;
    }
    if (ts.src_cap<total+64) {
        CUDA_CHECK(cudaFree(ts.d_src));
        ts.src_cap=total+64;
        CUDA_CHECK(cudaMalloc(&ts.d_src,ts.src_cap));
    }
    ts.src_size=total;
    pack_cpp<<<dim3((largest+255)/256,workers),256>>>(parser,tu,ts.d_src,pieces!=0,total);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFree(parser));
    profile.gpu_decl_pass_ms+=std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-start).count();
    gpu_reindex_cpp(ts,tu,count,profile);
    return true;
}
