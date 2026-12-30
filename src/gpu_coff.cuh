#pragma once
#include "gpu_elf.cuh"

// Stage 1 shares the function prefix scan, alias resolution and symbol counts
// with ELF. Reserve two entries per section instead of ELF's null + 4 symbols.
using CoffOutputDesc = ElfOutputDesc;
GPUCC_PACKED_BEGIN
struct CoffFile {
    uint16_t machine, sections;
    uint32_t timestamp, symbols, count;
    uint16_t optional, flags;
};
struct CoffSection {
    char name[8];
    uint32_t virtualSize, address, size, raw, reloc, lines;
    uint16_t count, lineCount;
    uint32_t flags;
};
struct CoffSymbol {
    char name[8];
    uint32_t value;
    int16_t section;
    uint16_t type;
    uint8_t storage, aux;
};
struct CoffReloc { uint32_t offset, symbol; uint16_t type; };
GPUCC_PACKED_END
static_assert(sizeof(CoffFile)==20 && sizeof(CoffSection)==40 &&
              sizeof(CoffSymbol)==18 && sizeof(CoffReloc)==10);

__device__ inline uint32_t coff_align(uint32_t n) { return (n+15u)&~15u; }
__device__ inline uint32_t coff_count(uint32_t n) { return n + (n >= 65535); }
struct CoffLayout {
    uint32_t text, ro, data, tr, dr, syms, strings, end;
    __device__ CoffLayout(const CoffOutputDesc& o, const TuEnv& e) {
        text = coff_align(sizeof(CoffFile)+4*sizeof(CoffSection));
        ro = coff_align(text+o.text_size);
        data = coff_align(ro+e.rodata_size);
        tr = data+e.data_size;
        dr = tr+10*coff_count(o.text_reloc_count);
        syms = dr+10*coff_count(o.data_reloc_count);
        strings = syms+18*(o.sym_total_cnt+3);
        end = coff_align(strings+3+o.strtab_size);
    }
};

static __global__ void k_coff_layout_tus(
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    uint32_t num_jobs,
    const char* __restrict__ d_src,
    ElfOutputDesc* __restrict__ d_out,
    uint32_t* __restrict__ sizes, const RelocRec* relocs, uint32_t* maps, uint32_t stride)
{
    gpucc_layout_tus(d_tus, num_tus, d_envs, d_jobs, num_jobs, d_src, d_out, sizes);
    __syncthreads();
    unsigned tu = blockIdx.x, t = threadIdx.x;
    if (tu >= num_tus || !d_out[tu].out_size) return;
    const auto& e = d_envs[tu];
    const auto& td = d_tus[tu];
    auto& o = d_out[tu];
    auto refs = maps + size_t(tu)*stride;
    // LINK requires every undefined external, even unreferenced prototypes.
    // Reuse this wave's symbol map until the emission pass assigns indices.
    for (unsigned i=t; i<e.num_syms; i+=256) refs[i] = 0;
    __syncthreads();
    for (unsigned i=t; i<td.func_count; i+=256) {
        const auto& f = d_jobs[td.func_start+i];
        if (f.func_flags & (16u|64u)) continue;
        for (unsigned j=0; j<f.reloc_count; ++j) {
            const auto& r = relocs[f.reloc_off+j];
            if (r.target_kind == REL_SYM && r.target_id < e.num_syms)
                atomicExch(refs+r.target_id, 1u);
        }
    }
    for (unsigned i=t; i<e.num_data_relocs; i+=256) {
        const auto& r = e.data_relocs[i];
        if (r.target_kind == REL_SYM && r.target_id < e.num_syms)
            atomicExch(refs+r.target_id, 1u);
    }
    __syncthreads();
    unsigned count=0, bytes=0;
    for (unsigned i=t; i<e.num_syms; i+=256) {
        const auto& s = e.syms[i];
        if ((s.kind != SYM_VAR && s.kind != SYM_FUNC) || s.linkage == LINK_LOCAL ||
            (!s.is_defined && !refs[i])) continue;
        ++count;
        unsigned n = s.asm_name_len ? s.asm_name_len : s.name_len;
        if (n>8) bytes += n+1;
    }
    __shared__ uint32_t scratch[8];
    unsigned total, strings;
    elf_block_exc_sum_256(count,scratch,total);
    __syncthreads();
    elf_block_exc_sum_256(bytes,scratch,strings);
    if (!t) {
        o.sym_total_cnt = total+5;
        o.strtab_size = strings+1;
        sizes[tu] = o.out_size = CoffLayout(o,e).end;
    }
}

__device__ inline void coff_patch(uint8_t* raw, CoffReloc* rel, uint32_t idx,
    const RelocRec& r, uint32_t base, const uint32_t* map, uint32_t size, uint32_t symbolCount, uint32_t* error) {
    uint32_t sym = 0;
    int64_t add = r.addend;
    if (r.target_kind == REL_SYM) sym = r.target_id < symbolCount ? map[r.target_id] : 0;
    else {
        sym = r.target_kind == REL_RODATA ? 2 : r.target_kind == REL_DATA ? 4 :
              r.target_kind == REL_BSS ? 6 : 0;
        add += r.target_id;
    }
    uint16_t type = 0;
    if (r.type == R_X86_64_64) type = 1;
    if (r.type == R_X86_64_32 || r.type == R_X86_64_32S) type = 2;
    if (r.type == R_X86_64_PC32 || r.type == R_X86_64_PLT32) { type = 4; add += 4; }
    unsigned width = type == 1 ? 8 : 4;
    if (!type || !sym || r.offset > size || size-r.offset < width) {
        atomicOr(error, !type ? 4u : !sym ? 8u : 16u);
        return;
    }
    rel[idx] = {base+r.offset, sym, type};
    // x86 immediates can start at any byte.
    for (unsigned j=0; j<width; ++j) raw[base+r.offset+j] = uint8_t(uint64_t(add) >> (8*j));
}

static __global__ void k_coff_emit_tus(const TuEnv* envs, const char* src,
    CoffOutputDesc* desc, const uint32_t* offsets, uint8_t* buf, uint32_t* maps, uint32_t stride) {
    unsigned tu=blockIdx.x, t=threadIdx.x;
    auto& o=desc[tu];
    const auto& e=envs[tu];
    if (e.has_real_asm || e.num_custom_secs || !o.out_size) {
        if (!t) o.pad=e.has_real_asm ? 1u : 2u;
        return;
    }
    CoffLayout l(o,e);
    auto out=buf+offsets[tu];
    auto map=maps+tu*size_t(stride);
    auto syms=reinterpret_cast<CoffSymbol*>(out+l.syms);
    if (!t) {
        o.out_off=offsets[tu];
        o.text_off=l.text;
        o.relat_off=l.tr+10*(o.text_reloc_count>=65535);
        CoffFile file{0x8664,4,0,l.syms,o.sym_total_cnt+3,0,0};
        memcpy(out,&file,sizeof(file));
        uint32_t len=o.strtab_size+3;
        memcpy(out+l.strings,&len,4);
        CoffSection sec[4]={
            {".text",0,0,o.text_size,l.text,l.tr,0,0,0,0x60500020u},
            {".rdata",0,0,e.rodata_size,l.ro,0,0,0,0,0x40500040u},
            {".data",0,0,e.data_size,l.data,l.dr,0,0,0,0xc0500040u},
            {".bss",0,0,e.bss_size,0,0,0,0,0,0xc0500080u}
        };
        for (int i=0;i<4;++i) {
            auto& s=sec[i];
            uint32_t n=i==0 ? o.text_reloc_count : i==2 ? o.data_reloc_count : 0;
            if (!s.size) s.raw=0;
            if (!n) s.reloc=0;
            if (n>=65535) {
                s.flags |= 0x01000000;
                // The overflow marker counts itself (as in LLVM WinCOFFObjectWriter).
                uint32_t total=n+1;
                memcpy(out+s.reloc,&total,4);
            }
            s.count=uint16_t(n>=65535 ? 65535 : n);
            auto& sym=syms[2*i];
            memcpy(sym.name,s.name,8);
            sym.section=int16_t(i+1);
            sym.storage=3;
            sym.aux=1;
            memcpy(&syms[2*i+1],&s.size,4);
            memcpy(syms[2*i+1].name+4,&s.count,2);
        }
        memcpy(out+sizeof(file),sec,sizeof(sec));
    }
    __shared__ uint32_t scratch[8];
    uint32_t next=8, str=4;
    for (unsigned b=0;b<e.num_syms;b+=256) {
        unsigned i=b+t, n=0, off=0;
        bool keep=false;
        if (i<e.num_syms) {
            const auto& s=e.syms[i];
            keep=(s.kind==SYM_VAR || s.kind==SYM_FUNC) && s.linkage!=LINK_LOCAL && (s.is_defined || map[i]);
            n=s.asm_name_len ? s.asm_name_len : s.name_len;
            off=s.asm_name_len ? s.asm_name_off : s.name_off;
            map[i]=0;
        }
        uint32_t ns,bytes;
        unsigned idx=next+elf_block_exc_sum_256(keep,scratch,ns);
        __syncthreads();
        unsigned pos=str+elf_block_exc_sum_256(keep && n>8 ? n+1 : 0,scratch,bytes);
        __syncthreads();
        if (keep) {
            const auto& s=e.syms[i];
            auto& sym=syms[idx];
            map[i]=idx;
            const char* name=tu_str_ptr(e,src,off);
            if (n>8) memcpy(sym.name+4,&pos,4);
            char* dest=n>8 ? (char*)out+l.strings+pos : sym.name;
            for (unsigned j=0;j<n;++j) dest[j]=name[j];
            sym.section=s.is_defined ? s.section : 0;
            sym.value=s.is_defined ? uint32_t(s.val) : 0;
            sym.type=s.kind==SYM_FUNC ? 0x20 : 0;
            sym.storage=s.linkage==LINK_STATIC && s.is_defined ? 3 : 2;
        }
        next+=ns;
        str+=bytes;
    }
    elf_copy_block(out+l.ro,e.rodata,e.rodata_size);
    elf_copy_block(out+l.data,e.data,e.data_size);
    __syncthreads();
    auto rel=(CoffReloc*)(out+l.dr)+(o.data_reloc_count>=65535);
    for (unsigned k=t;k<e.num_data_relocs;k+=256)
        coff_patch(out+l.data,rel,k,e.data_relocs[k],0,map,e.data_size,e.num_syms,&o.pad);
}

static __global__ void k_coff_emit_funcs(const TuEnv* envs, const FuncJob* jobs, uint32_t count,
    const uint8_t* code, const RelocRec* rels, CoffOutputDesc* desc,
    uint8_t* buf, const uint32_t* maps, uint32_t stride) {
    unsigned lane=threadIdx.x&31;
    for (unsigned j=blockIdx.x*4+(threadIdx.x>>5);j<count;j+=gridDim.x*4) {
        const auto& f=jobs[j];
        auto& o=desc[f.tu_id];
        if ((f.func_flags & (16u|64u)) || !o.text_off) continue;
        auto out=buf+o.out_off;
        auto raw=out+o.text_off;
        elf_copy_warp(raw+f.text_sec_off,code+f.code_off,f.code_len,lane);
        __syncwarp();
        for (unsigned k=lane;k<f.reloc_count;k+=32)
            coff_patch(raw,(CoffReloc*)(out+o.relat_off),uint32_t(f.error_code)+k,
                       rels[f.reloc_off+k],f.text_sec_off,maps+size_t(f.tu_id)*stride,f.code_len,envs[f.tu_id].num_syms,&o.pad);
    }
}
