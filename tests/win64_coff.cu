#include "../src/gpu_coff.cuh"
#include <vector>

// Exercise section-relative ADDR64 fixups at both sides of the overflow boundary.
static bool check_count(unsigned n) {
    TuEnv e{};
    e.data_size = n*8;
    e.bss_size = 16;
    e.num_data_relocs = n;
    std::vector<RelocRec> records(n);
    for (unsigned i=0; i<n; ++i)
        records[i] = {i*8, 8, -1, R_X86_64_64, REL_BSS, 0, 0};
    CUDA_CHECK(cudaMalloc(&e.data,e.data_size));
    CUDA_CHECK(cudaMemset(e.data,0,e.data_size));
    CUDA_CHECK(cudaMalloc(&e.data_relocs,n*sizeof(RelocRec)));
    CUDA_CHECK(cudaMemcpy(e.data_relocs,records.data(),n*sizeof(RelocRec),cudaMemcpyHostToDevice));
    TuEnv* env;
    TuDesc* tu;
    CoffOutputDesc* desc;
    uint32_t* sizes;
    CUDA_CHECK(cudaMalloc(&env,sizeof(e)));
    CUDA_CHECK(cudaMemcpy(env,&e,sizeof(e),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&tu,sizeof(TuDesc)));
    CUDA_CHECK(cudaMemset(tu,0,sizeof(TuDesc)));
    CUDA_CHECK(cudaMalloc(&desc,sizeof(CoffOutputDesc)));
    CUDA_CHECK(cudaMalloc(&sizes,3*sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(sizes,0,3*sizeof(uint32_t)));
    k_coff_layout_tus<<<1,256>>>(tu,1,env,nullptr,0,nullptr,desc,sizes,nullptr,sizes+2,1);
    uint32_t bytes;
    CUDA_CHECK(cudaMemcpy(&bytes,sizes,4,cudaMemcpyDeviceToHost));
    uint8_t* buf;
    CUDA_CHECK(cudaMalloc(&buf,bytes));
    CUDA_CHECK(cudaMemset(buf,0,bytes));
    k_coff_emit_tus<<<1,256>>>(env,nullptr,desc,sizes+1,buf,sizes+2,1);
    std::vector<uint8_t> obj(bytes);
    CUDA_CHECK(cudaMemcpy(obj.data(),buf,bytes,cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(buf));
    CUDA_CHECK(cudaFree(sizes));
    CUDA_CHECK(cudaFree(desc));
    CUDA_CHECK(cudaFree(tu));
    CUDA_CHECK(cudaFree(env));
    CUDA_CHECK(cudaFree(e.data_relocs));
    CUDA_CHECK(cudaFree(e.data));
    CoffSection data{};
    memcpy(&data,obj.data()+sizeof(CoffFile)+2*sizeof(CoffSection),sizeof(data));
    const bool overflow = n >= 65535;
    if (data.count != (overflow ? 65535 : n) || bool(data.flags & 0x01000000) != overflow) return false;
    if (data.reloc + (n+overflow)*sizeof(CoffReloc) > bytes || data.raw + n*8 > bytes) return false;
    CoffReloc marker{};
    memcpy(&marker,obj.data()+data.reloc,sizeof(marker));
    if (overflow && (marker.offset != n+1 || marker.symbol || marker.type)) return false;
    for (unsigned i=0; i<n; ++i) {
        CoffReloc entry{};
        uint64_t value;
        memcpy(&entry,obj.data()+data.reloc+(i+overflow)*sizeof(entry),sizeof(entry));
        memcpy(&value,obj.data()+data.raw+i*8,8);
        if (entry.offset != i*8 || entry.symbol != 6 || entry.type != 1 || value != 7) return false;
    }
    printf("%u COFF relocations verified\n",n);
    return true;
}

int main() {
    return check_count(65534) && check_count(65535) && check_count(65536) ? 0 : 1;
}
