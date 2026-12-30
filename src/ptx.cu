#include "ptx_api.hpp"
#include "gpu_ptx_emit.cuh"
#include <chrono>

namespace gpucc_ptx {
template<typename T>
struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t count) {
        CUDA_CHECK(cudaMalloc(&data,sizeof(T)*count));
    }
    ~Buffer() { CUDA_CHECK(cudaFree(data)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

static bool diagnose(const Error& error) {
    if (!error.why[0]) return false;
    fprintf(stderr,"gpucc: CUDA token %u: %s\n",error.at+1,error.why);
    return true;
}
}

bool gpu_emit_ptx(const TokenStreamSoA& ts, int sm, bool emitHost, CompiledObjResult& output, CompileProfile& profile) {
    using namespace gpucc_ptx;
    using Clock = std::chrono::steady_clock;
    auto start=Clock::now();
    Buffer<Module> module(1);
    CUDA_CHECK(cudaMemset(module.data,0,sizeof(Module)));
    index_functions<<<1,1>>>(ts,module.data);
    CUDA_CHECK(cudaGetLastError());
    Module host{};
    CUDA_CHECK(cudaMemcpy(&host,module.data,sizeof(host),cudaMemcpyDeviceToHost));
    if (diagnose(host.error)) return false;
    Buffer<Slice> slices(host.count);
    Buffer<char> text(host.count*SliceBytes);
    CUDA_CHECK(cudaMemset(slices.data,0,host.count*sizeof(Slice)));
    emit_functions<<<(host.count+31)/32,32>>>(ts,module.data,slices.data,text.data,emitHost);
    CUDA_CHECK(cudaGetLastError());
    std::vector<Slice> info(host.count);
    CUDA_CHECK(cudaMemcpy(info.data(),slices.data,host.count*sizeof(Slice),cudaMemcpyDeviceToHost));
    for (const auto& slice : info) if (diagnose(slice.error)) return false;
    auto transfer=Clock::now();
    std::string header=".version 8.7\n.target sm_"+std::to_string(sm)+"\n.address_size 64\n\n";
    std::string wrappers;
    for (unsigned i=0;i<host.count;++i) {
        if (host.functions[i].dynamic) {
            header+=".extern .shared .align 4 .b8 $gpucc_dynamic[];\n";
            break;
        }
    }
    std::vector<char> chunk(SliceBytes);
    for (unsigned i=0;i<host.count;++i) {
        const Slice& slice=info[i];
        CUDA_CHECK(cudaMemcpy(chunk.data(),text.data+i*SliceBytes,slice.size,cudaMemcpyDeviceToHost));
        header.append(chunk.data(),slice.ptxBytes);
        wrappers.append(chunk.data()+slice.ptxBytes,slice.size-slice.ptxBytes);
    }
    if (emitHost) {
        // Numeric bytes avoid compiler limits on concatenated string literals.
        std::string cpp="#pragma once\n#include <cuda.h>\nnamespace gpucc_generated {\n"
                        "inline constexpr unsigned char ptx[] = {\n";
        unsigned col=0;
        for (unsigned char c : header) {
            cpp+=std::to_string(c);
            cpp+=',';
            if (++col==24) { cpp+='\n'; col=0; }
        }
        cpp+="0};\ninline CUresult load(CUmodule* module) { return cuModuleLoadData(module,ptx); }\n";
        cpp+=R"host(
struct Shape {
    long long x,y,z;
    constexpr Shape(long long x_, long long y_=1, long long z_=1) : x(x_),y(y_),z(z_) {}
};

inline CUresult dispatch(CUfunction kernel, Shape grid, Shape block, long long bytes,
                         CUstream stream, void** args) {
    if (grid.x<1 || grid.x>2147483647LL || grid.y<1 || grid.y>65535 ||
        grid.z<1 || grid.z>65535 || block.x<1 || block.x>1024 ||
        block.y<1 || block.y>1024 || block.z<1 || block.z>64 ||
        block.x*block.y*block.z>1024 || bytes<0 || bytes>2147483647LL)
        return CUDA_ERROR_INVALID_VALUE;
    if (bytes) {
        int current;
        CUresult status=cuFuncGetAttribute(&current,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,kernel);
        if (status!=CUDA_SUCCESS) return status;
        if (bytes>current) {
            CUdevice device;
            status=cuCtxGetDevice(&device);
            if (status!=CUDA_SUCCESS) return status;
            int limit, fixed;
            status=cuDeviceGetAttribute(&limit,CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,device);
            if (status!=CUDA_SUCCESS) return status;
            status=cuFuncGetAttribute(&fixed,CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,kernel);
            if (status!=CUDA_SUCCESS) return status;
            if (bytes>limit-fixed) return CUDA_ERROR_INVALID_VALUE;
            // Choose the same ceiling for concurrent callers. The launch itself
            // reserves only the requested byte count.
            status=cuFuncSetAttribute(kernel,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,limit-fixed);
            if (status!=CUDA_SUCCESS) return status;
        }
    }
    return cuLaunchKernel(kernel,unsigned(grid.x),unsigned(grid.y),unsigned(grid.z),
                          unsigned(block.x),unsigned(block.y),unsigned(block.z),
                          unsigned(bytes),stream,args,nullptr);
}
)host";
        header=cpp+wrappers+"} // namespace gpucc_generated\n";
    }
    auto& bytes=output.elf_buf;
    bytes.assign(header.begin(),header.end());
    output.total_bytes=uint32_t(bytes.size());
    output.tu_size={output.total_bytes};
    output.tu_text_size=output.tu_size;
    output.tu_off={0};
    profile.total_funcs=host.kernels;
    profile.total_code_bytes=output.total_bytes;
    profile.gpu_func_parse_ir_ms=std::chrono::duration<double,std::milli>(transfer-start).count();
    profile.d2h_ms=std::chrono::duration<double,std::milli>(Clock::now()-transfer).count();
    return true;
}
