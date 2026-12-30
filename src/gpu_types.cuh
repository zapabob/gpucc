#pragma once
#include "common.cuh"

// ============================================================
// C99 Type System, Struct/Union/Bitfield & SysV AMD64 ABI Layout
// ============================================================

enum TypeKind : uint8_t {
    TY_VOID = 0,
    TY_BOOL,
    TY_I8,
    TY_U8,
    TY_I16,
    TY_U16,
    TY_I32,
    TY_U32,
    TY_I64,
    TY_U64,
    TY_F32,
    TY_F64,
    TY_F80,     // long double (16-byte LP64 storage, computed via double)
    TY_PTR,
    TY_ARRAY,
    TY_FUNC,
    TY_STRUCT,
    TY_UNION,
    TY_ENUM,
    TY_VA_LIST, // __builtin_va_list (24-byte SysV struct[1] array!)
    TY_I128,    // __int128 (16-byte SysV SYSV_INT+SYSV_INT)
    TY_U128     // unsigned __int128 / __uint128_t (16-byte SysV SYSV_INT+SYSV_INT)
};

// Builtin fixed type IDs (always present at indices 0..17 of every TU's type pool!)
enum BuiltinTypeId : uint32_t {
    TID_VOID    = 0,
    TID_BOOL    = 1,
    TID_I8      = 2,
    TID_U8      = 3,
    TID_I16     = 4,
    TID_U16     = 5,
    TID_I32     = 6,
    TID_U32     = 7,
    TID_I64     = 8,
    TID_U64     = 9,
    TID_F32     = 10,
    TID_F64     = 11,
    TID_F80     = 12,
    TID_VOIDPTR = 13,
    TID_CHARPTR = 14,
    TID_VA_LIST = 15,
    TID_I128    = 16,
    TID_U128    = 17,
    TID_FIRST_CUSTOM = 18
};

struct TypeRec {
    uint8_t  kind;
    uint8_t  is_unsigned;
    uint8_t  is_variadic;    // for TY_FUNC
    uint8_t  is_complete;    // for TY_STRUCT / TY_UNION / TY_ARRAY
    uint8_t  is_packed;      // __attribute__((packed))
    uint8_t  is_vla : 4;     // C99 VLA
    uint8_t  addr_space : 4; // 0=normal, 1=__seg_gs, 2=__seg_fs
    uint16_t align;
    uint32_t size;
    uint32_t base;           // pointee / element / return type
    uint32_t array_len;      // for TY_ARRAY
    uint32_t members_start;  // start in FieldRec[] (structs/unions) or ParamRec[] (funcs)
    uint32_t members_count;
    uint32_t ptr_tid;        // cached pointer-to-this type ID (UINT32_MAX if none) for O(1) tu_make_ptr dedup!
};

struct FieldRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
    uint32_t offset;         // byte offset in struct/union
    uint8_t  bit_offset;     // bit offset within storage unit (0..63)
    uint8_t  bit_width;      // 0 = normal field, >0 = bitfield width in bits
    uint8_t  is_anon;
    uint8_t  pad;
};

struct FuncParamRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
};

// Symbol kinds in TU's top-level symbol table
enum SymKind : uint8_t {
    SYM_VAR     = 0,
    SYM_FUNC    = 1,
    SYM_TYPEDEF = 2,
    SYM_ENUMVAL = 3,
    SYM_TAG     = 4   // struct/union/enum tag
};

enum SymLinkage : uint8_t {
    LINK_EXTERN = 0, // external declaration (not yet defined in this TU)
    LINK_GLOBAL = 1, // defined with global linkage
    LINK_STATIC = 2, // defined with internal (static) linkage
    LINK_LOCAL  = 3  // function-local variable
};

enum SymSection : uint8_t {
    SEC_UNDEF  = 0,
    SEC_TEXT   = 1,
    SEC_RODATA = 2,
    SEC_DATA   = 3,
    SEC_BSS    = 4,
    SEC_FIRST_CUSTOM = 5, // 5..68 map to env.custom_secs[sec - 5]
    SEC_REGVAR = 255      // global register variable (`register T x asm("rsp")`), no storage!
};

static constexpr uint32_t MAX_CUSTOM_SECS_TU = 64;
static constexpr uint32_t MAX_CDATA_ITEMS_TU = 512;

struct CustomSecRec {
    uint64_t name_hash;
    uint32_t name_off;   // byte offset in d_src (unquoted)
    uint32_t name_len;
    uint8_t  is_exec;    // SHF_ALLOC | SHF_EXECINSTR
    uint8_t  is_write;   // SHF_WRITE (0 => read-only SHF_ALLOC)
    uint8_t  is_nobits;  // SHT_NOBITS (.bss*)
    uint8_t  pad;
    uint32_t align;      // max alignment of items in this section
    uint32_t size;       // computed in k_elf_layout_tus
    uint32_t reloc_cnt;  // computed in k_elf_layout_tus
};

struct CustomDataItem {
    uint32_t sym_id;     // symbol index in env.syms
    uint32_t data_off;   // source offset in env.data (UINT32_MAX if nobits/zero)
    uint32_t size;
    uint32_t align;
    uint32_t sec_off;    // packed offset inside custom section (computed in k_elf_layout_tus)
    uint8_t  sec_idx;    // custom section index (0..MAX_CUSTOM_SECS_TU-1)
    uint8_t  pad[3];
};

struct SymRec {
    uint64_t name_hash;
    uint32_t name_off;      // byte offset in d_src (or sym_name_buf if synthetic)
    uint32_t name_len;
    uint32_t type_id;
    uint8_t  kind;          // SymKind
    uint8_t  linkage;       // SymLinkage
    uint8_t  section;       // SymSection (0..4 standard, >=5 custom)
    uint8_t  is_defined;
    uint8_t  is_referenced; // set if referenced in global initializer (keeps static inline alive!)
    uint8_t  is_weak;       // __attribute__((weak)) -> STB_WEAK
    uint8_t  is_alias;      // __attribute__((alias("...")))
    uint8_t  is_inline_asm; // small `static inline` function containing `asm` (inlined at call sites!)
    int64_t  val;           // enum value, or byte offset in section, or stack offset
    int32_t  next_hash;     // hash chain link (-1 if end)
    uint32_t asm_name_off;  // optional __asm__("...") override in d_src (0 if none)
    uint32_t asm_name_len;
    uint32_t alias_off;     // optional __attribute__((alias("..."))) target in d_src
    uint32_t alias_len;
    uint32_t body_start;    // token range for small `static inline` asm helpers
    uint32_t body_end;
};

// ============================================================
// Per-TU Environment (Types, Fields, Params, Top-Level Symbols, Data/Rodata/BSS)
// ============================================================
static constexpr uint32_t TU_SYM_HASH_CAP = 16384; // power of 2 (2x fewer collisions on Linux!)

// Compact ~8.6 KB SMEM hot-cache for Decl pass typedef/tag/sym lookups + ConstEval stack (7 blocks/SM + 64KB L1D!)
static constexpr uint32_t DHC_SYM_CAP = 256; // power of 2
static constexpr uint32_t DHC_TAG_CAP = 128; // power of 2

struct DeclHotCache {
    uint64_t sym_h[DHC_SYM_CAP];
    uint32_t sym_meta[DHC_SYM_CAP]; // (len << 8) | kind (0 if empty; kind=0xFF if negative/not-found)
    int32_t  sym_id[DHC_SYM_CAP];
    uint32_t sym_tid[DHC_SYM_CAP];  // cached type_id (for SYM_TYPEDEF / SYM_VAR / SYM_FUNC)

    uint64_t tag_h[DHC_TAG_CAP];
    uint32_t tag_len[DHC_TAG_CAP];  // 0 if empty
    int32_t  tag_id[DHC_TAG_CAP];
    uint32_t tag_tid[DHC_TAG_CAP];  // cached type_id of struct/union/enum tag

    int64_t  ce_vals[64];
    uint8_t  ce_ops[64];
    uint8_t  ce_vct[64];
};

struct TuEnv {
    TypeRec*      types;
    uint32_t      num_types;
    uint32_t      max_types;

    FieldRec*     fields;
    uint32_t      num_fields;
    uint32_t      max_fields;

    FuncParamRec* params;
    uint32_t      num_params;
    uint32_t      max_params;

    SymRec*       syms;
    uint32_t      num_syms;
    uint32_t      max_syms;
    int32_t*      sym_hash;     // [TU_SYM_HASH_CAP] for identifiers (vars/funcs/typedefs/enums)
    int32_t*      tag_hash;     // [TU_SYM_HASH_CAP] for struct/union/enum tags

    // TU static data sections (populated in decl pass AND atomically by function threads for strings/static locals!)
    uint8_t*      rodata;
    uint32_t      rodata_size;
    uint32_t      rodata_cap;

    uint8_t*      data;
    uint32_t      data_size;
    uint32_t      data_cap;

    uint32_t      bss_size;

    RelocRec*     data_relocs;
    uint32_t      num_data_relocs;
    uint32_t      max_data_relocs;

    // Synthetic name buffer (for static locals inside functions: "fn$L$N")
    char*         synth_names;
    uint32_t      synth_used;
    uint32_t      synth_cap;

    // 1 during single-threaded per-TU Decl pass (zero atomics/threadfence/volatile!), 0 during parallel codegen
    uint32_t      single_threaded;
    uint32_t      sym_hash_ro;    // 1 during parallel Phase 3B (sym_hash is immutable -> L1D-cached non-volatile reads!)
    uint32_t      compile_flags;

    // Arbitrary ELF custom sections (__attribute__((section("..."))))
    CustomSecRec*   custom_secs;
    uint32_t        num_custom_secs;
    uint32_t        max_custom_secs;
    CustomDataItem* cdata_items;
    uint32_t        num_cdata_items;
    uint32_t        max_cdata_items;

    // GPU-instantiated inline & file-scope GAS assembly pool (used only when has_real_asm != 0)
    char*           asm_text;
    uint32_t        asm_text_used;
    uint32_t        asm_text_cap;
    uint32_t        top_asm_offs[64];
    uint32_t        top_asm_lens[64];
    uint32_t        num_top_asms;
    uint32_t        has_real_asm;
    DeclHotCache*   hot_cache;      // optional SMEM hot-cache active only during k_arch_d_decl_pass!
    const char*     wave_src;       // always points to current wave's ts.d_src!
    const char*     pch_src;        // points to shared Multi-PCH pch_ts.d_src (for 0x40000000u offsets!)
    uint8_t         pack_align;     // active #pragma pack(N) alignment cap (0 = natural)
    uint8_t         pack_sp;        // #pragma pack(push/pop) stack depth
    uint8_t         pack_stk[8];
};

// ============================================================
// Type Pool & C99 Type Rule Helpers (__device__)
// ============================================================
__device__ inline bool wide_long(const TuEnv& env, unsigned count) {
    return count >= ((env.compile_flags & CF_TARGET_WIN64) ? 2u : 1u);
}

__device__ inline bool wide_integer_suffix(const TuEnv& env, uint16_t flags) {
    return (flags & TF_LLONG) || ((flags & TF_LONG) && !(env.compile_flags & CF_TARGET_WIN64));
}

__device__ inline void tu_init_builtin_types(TuEnv& env) {
    auto set = [&](uint32_t id, uint8_t k, uint8_t u, uint32_t sz, uint16_t al, uint32_t base = 0) {
        TypeRec& t = env.types[id];
        t.kind = k; t.is_unsigned = u; t.is_variadic = 0; t.is_complete = (k != TY_VOID);
        t.is_packed = 0; t.is_vla = 0; t.addr_space = 0; t.align = al; t.size = sz; t.base = base;
        t.array_len = 0; t.members_start = 0; t.members_count = 0; t.ptr_tid = UINT32_MAX;
    };
    set(TID_VOID,    TY_VOID,  0, 0,  1);
    set(TID_BOOL,    TY_BOOL,  1, 1,  1);
    set(TID_I8,      TY_I8,    0, 1,  1);
    set(TID_U8,      TY_U8,    1, 1,  1);
    set(TID_I16,     TY_I16,   0, 2,  2);
    set(TID_U16,     TY_U16,   1, 2,  2);
    set(TID_I32,     TY_I32,   0, 4,  4);
    set(TID_U32,     TY_U32,   1, 4,  4);
    set(TID_I64,     TY_I64,   0, 8,  8);
    set(TID_U64,     TY_U64,   1, 8,  8);
    set(TID_F32,     TY_F32,   0, 4,  4);
    set(TID_F64,     TY_F64,   0, 8,  8);
    set(TID_F80,     TY_F80,   0, 16, 16);
    set(TID_VOIDPTR, TY_PTR,   1, 8,  8, TID_VOID);
    set(TID_CHARPTR, TY_PTR,   1, 8,  8, TID_I8);
    set(TID_VA_LIST, TY_VA_LIST, 0, 24, 8); // SysV __va_list_tag[1] = 24 bytes!
    set(TID_I128,    TY_I128,    0, 16, 16);
    set(TID_U128,    TY_U128,    1, 16, 16);
    env.types[TID_VOID].ptr_tid = TID_VOIDPTR;
    env.types[TID_I8].ptr_tid   = TID_CHARPTR;
    env.num_types = TID_FIRST_CUSTOM;
}

__device__ __forceinline__ uint32_t tu_alloc_type(TuEnv& env, TypeRec tr) {
    tr.ptr_tid = UINT32_MAX;
    uint32_t id = env.single_threaded ? (env.num_types++) : atomicAdd(&env.num_types, 1u);
    if (id < env.max_types) {
        env.types[id] = tr;
        return id;
    }
    return TID_I32;
}

__device__ __forceinline__ uint32_t tu_make_ptr(TuEnv& env, uint32_t base) {
    if (base == TID_VOID) return TID_VOIDPTR;
    if (base == TID_I8)   return TID_CHARPTR;
    if (base < env.max_types) {
        uint32_t cached = env.single_threaded ? env.types[base].ptr_tid
                                              : *((const volatile uint32_t*)&env.types[base].ptr_tid);
        if (cached != UINT32_MAX && cached < env.max_types) return cached;
    }
    TypeRec t{};
    t.kind = TY_PTR; t.is_unsigned = 1; t.is_complete = 1; t.size = 8; t.align = 8; t.base = base;
    uint32_t id = tu_alloc_type(env, t);
    if (base < env.max_types && id != TID_I32) {
        if (env.single_threaded) {
            env.types[base].ptr_tid = id;
        } else {
            __threadfence();
            uint32_t prev = atomicCAS(&env.types[base].ptr_tid, UINT32_MAX, id);
            if (prev != UINT32_MAX && prev < env.max_types) return prev;
        }
    }
    return id;
}

__device__ __forceinline__ uint32_t tu_make_addr_space(TuEnv& env, uint32_t tid, uint8_t as) {
    if (as == 0 || tid >= env.max_types) return tid;
    if (env.types[tid].addr_space == as) return tid;
    TypeRec tr = env.types[tid];
    tr.addr_space = as;
    tr.ptr_tid = UINT32_MAX;
    return tu_alloc_type(env, tr);
}

__device__ __forceinline__ uint32_t tu_make_array(TuEnv& env, uint32_t elem, uint32_t len, bool complete) {
    const TypeRec& et = env.types[elem];
    TypeRec t{};
    t.kind = TY_ARRAY; t.is_complete = complete ? 1 : 0;
    t.align = et.align ? et.align : 1;
    t.size  = complete ? (et.size * len) : 0;
    t.base  = elem;
    t.array_len = len;
    return tu_alloc_type(env, t);
}

__device__ __forceinline__ bool ty_is_int(const TypeRec& t) {
    return (t.kind >= TY_BOOL && t.kind <= TY_U64) || t.kind == TY_ENUM;
}
__device__ __forceinline__ bool ty_is_float(const TypeRec& t) {
    return t.kind == TY_F32 || t.kind == TY_F64 || t.kind == TY_F80;
}
__device__ __forceinline__ bool ty_is_arith(const TypeRec& t) {
    return ty_is_int(t) || ty_is_float(t);
}
__device__ __forceinline__ bool ty_is_ptr(const TypeRec& t) {
    return t.kind == TY_PTR;
}
__device__ __forceinline__ bool ty_is_scalar(const TypeRec& t) {
    return ty_is_arith(t) || t.kind == TY_PTR;
}
__device__ __forceinline__ bool ty_is_agg(const TypeRec& t) {
    return t.kind == TY_STRUCT || t.kind == TY_UNION || t.kind == TY_I128 || t.kind == TY_U128;
}

// C99 Integer Promotion
__device__ __forceinline__ uint32_t ty_int_promote(const TuEnv& env, uint32_t tid) {
    uint8_t k = env.types[tid].kind;
    if (k == TY_BOOL || k == TY_I8 || k == TY_U8 || k == TY_I16 || k == TY_U16) return TID_I32;
    if (k == TY_ENUM) return env.types[tid].is_unsigned ? TID_U32 : TID_I32;
    return tid;
}

// C99 Usual Arithmetic Conversions
__device__ __forceinline__ uint32_t ty_usual_arith(const TuEnv& env, uint32_t t1, uint32_t t2) {
    uint8_t k1 = env.types[t1].kind, k2 = env.types[t2].kind;
    if (k1 == TY_F80 || k2 == TY_F80) return TID_F80;
    if (k1 == TY_F64 || k2 == TY_F64) return TID_F64;
    if (k1 == TY_F32 || k2 == TY_F32) return TID_F32;
    t1 = ty_int_promote(env, t1);
    t2 = ty_int_promote(env, t2);
    k1 = env.types[t1].kind; k2 = env.types[t2].kind;
    if (k1 == TY_U64 || k2 == TY_U64) return TID_U64;
    if (k1 == TY_I64 || k2 == TY_I64) return TID_I64;
    if (k1 == TY_U32 || k2 == TY_U32) return TID_U32;
    return TID_I32;
}

// Array/Function decay to pointer
__device__ __forceinline__ uint32_t ty_decay(TuEnv& env, uint32_t tid) {
    uint8_t k = env.types[tid].kind;
    if (k == TY_ARRAY) return tu_make_ptr(env, env.types[tid].base);
    if (k == TY_FUNC)  return tu_make_ptr(env, tid);
    if (k == TY_VA_LIST) return TID_VOIDPTR;
    return tid;
}

// ============================================================
// SysV AMD64 ABI Struct Passing/Return Classifier
// ============================================================
enum SysvEightbyte : uint8_t {
    SYSV_NO_CLASS = 0,
    SYSV_INT      = 1,
    SYSV_SSE      = 2,
    SYSV_MEM      = 3
};

struct SysvClass {
    uint8_t lo; // bytes [0..7]
    uint8_t hi; // bytes [8..15]
    uint8_t n_eightbytes; // 0 if MEM, 1 if <=8B, 2 if 9..16B
};

__device__ inline void sysv_merge_field(const TuEnv& env, uint32_t tid, uint32_t base_off, uint8_t cls[2], int depth = 0) {
    if (depth > 8 || tid >= env.max_types) return;
    const TypeRec& t = env.types[tid];
    if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
        for (uint32_t i = 0; i < t.members_count && t.members_start + i < env.max_fields; i++) {
            const FieldRec& f = env.fields[t.members_start + i];
            sysv_merge_field(env, f.type_id, base_off + f.offset, cls, depth + 1);
        }
        return;
    }
    if (t.kind == TY_ARRAY) {
        const TypeRec& et = env.types[t.base];
        for (uint32_t i = 0; i < t.array_len && i < 16; i++) {
            sysv_merge_field(env, t.base, base_off + i * et.size, cls, depth + 1);
        }
        return;
    }
    uint8_t c = (t.kind == TY_F32 || t.kind == TY_F64) ? SYSV_SSE : SYSV_INT;
    if (t.kind == TY_F80) c = SYSV_MEM;
    uint32_t eb = base_off / 8;
    if (eb < 2) {
        if (cls[eb] == SYSV_NO_CLASS) cls[eb] = c;
        else if (cls[eb] != c) {
            if (cls[eb] == SYSV_MEM || c == SYSV_MEM) cls[eb] = SYSV_MEM;
            else cls[eb] = SYSV_INT;
        }
    }
}

__device__ inline SysvClass classify_sysv_agg(const TuEnv& env, uint32_t tid) {
    const TypeRec& t = env.types[tid];
    if (t.size == 0) return {SYSV_NO_CLASS, SYSV_NO_CLASS, 0};
    if (env.compile_flags & CF_TARGET_WIN64) {
        if (t.size == 1 || t.size == 2 || t.size == 4 || t.size == 8)
            return {SYSV_INT, SYSV_NO_CLASS, 1};
        return {SYSV_MEM, SYSV_MEM, 0};
    }
    if (t.size > 16) return {SYSV_MEM, SYSV_MEM, 0};
    uint8_t cls[2] = {SYSV_NO_CLASS, SYSV_NO_CLASS};
    sysv_merge_field(env, tid, 0, cls);
    if (cls[0] == SYSV_MEM || cls[1] == SYSV_MEM) return {SYSV_MEM, SYSV_MEM, 0};
    if (cls[0] == SYSV_NO_CLASS) cls[0] = SYSV_INT;
    uint8_t n = (t.size > 8) ? 2 : 1;
    if (n == 2 && cls[1] == SYSV_NO_CLASS) cls[1] = SYSV_INT;
    return {cls[0], cls[1], n};
}

// ============================================================
// Struct / Union Field Lookup (including recursive anonymous structs/unions!)
// ============================================================
__device__ __forceinline__ const char* tu_str_ptr(const TuEnv& env, const char* d_src, uint32_t off) {
    if (off & 0x80000000u) return env.synth_names + (off & 0x3FFFFFFFu);
    if (off & 0x40000000u) return env.pch_src + (off & 0x3FFFFFFFu);
    return (env.wave_src ? env.wave_src : d_src) + off;
}

__device__ inline bool tu_find_field(
    const TuEnv& env, const char* src, uint32_t agg_tid,
    uint64_t name_hash, const char* name, uint32_t name_len,
    FieldRec& out_field, uint32_t& out_extra_offset, int depth = 0)
{
    if (depth > 8 || agg_tid >= env.max_types) return false;
    const TypeRec& t = env.types[agg_tid];
    if (t.kind != TY_STRUCT && t.kind != TY_UNION) return false;
    for (uint32_t i = 0; i < t.members_count && t.members_start + i < env.max_fields; i++) {
        const FieldRec& f = env.fields[t.members_start + i];
        if (!f.is_anon && f.name_hash == name_hash && f.name_len == name_len &&
            dev_streq(tu_str_ptr(env, src, f.name_off), f.name_len, name, name_len)) {
            out_field = f;
            out_extra_offset = 0;
            return true;
        }
        if (f.is_anon) {
            FieldRec sub{};
            uint32_t sub_off = 0;
            if (tu_find_field(env, src, f.type_id, name_hash, name, name_len, sub, sub_off, depth + 1)) {
                out_field = sub;
                out_extra_offset = f.offset + sub_off;
                return true;
            }
        }
    }
    return false;
}

// ============================================================
// Top-Level Symbol Table Lookup & Insert
// ============================================================
// Read-only / single-threaded fast lookup (full L1D caching, zero volatile!)
__device__ __forceinline__ int32_t tu_find_sym_ro(
    const TuEnv& env, const char* src, const int32_t* htab,
    uint64_t h, const char* name, uint32_t len)
{
    int32_t idx = htab[(uint32_t)(h & (TU_SYM_HASH_CAP - 1))];
    int steps = 0;
    while (idx >= 0 && (uint32_t)idx < env.max_syms && steps++ < 4096) {
        const SymRec& s = env.syms[idx];
        if (s.name_hash == h && s.name_len == len &&
            dev_streq(tu_str_ptr(env, src, s.name_off), s.name_len, name, len)) {
            return idx;
        }
        idx = s.next_hash;
    }
    return -1;
}

__device__ __forceinline__ void tu_hot_update_sym(
    TuEnv& env, uint64_t h, uint32_t len, int32_t sid, uint8_t kind, uint32_t tid)
{
    DeclHotCache* hc = env.hot_cache;
    if (env.single_threaded && hc && len > 0) {
        uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
        hc->sym_h[cs]    = h;
        hc->sym_meta[cs] = (len << 8) | (uint32_t)kind;
        hc->sym_id[cs]   = sid;
        hc->sym_tid[cs]  = tid;
    }
}

__device__ inline int32_t tu_find_sym(
    const TuEnv& env, const char* src, const int32_t* htab,
    uint64_t h, const char* name, uint32_t len)
{
    if (env.single_threaded) {
        DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0) {
            if (htab == env.sym_hash) {
                uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
                uint32_t meta = hc->sym_meta[cs];
                if (hc->sym_h[cs] == h && (meta >> 8) == len) return hc->sym_id[cs];
                int32_t res = tu_find_sym_ro(env, src, htab, h, name, len);
                hc->sym_h[cs]    = h;
                hc->sym_meta[cs] = (len << 8) | (res >= 0 ? (uint32_t)env.syms[res].kind : 0xFFu);
                hc->sym_id[cs]   = res;
                hc->sym_tid[cs]  = (res >= 0) ? env.syms[res].type_id : 0u;
                return res;
            } else if (htab == env.tag_hash) {
                uint32_t cs = (uint32_t)(h & (DHC_TAG_CAP - 1u));
                if (hc->tag_h[cs] == h && hc->tag_len[cs] == len) return hc->tag_id[cs];
                int32_t res = tu_find_sym_ro(env, src, htab, h, name, len);
                hc->tag_h[cs]   = h;
                hc->tag_len[cs] = len;
                hc->tag_id[cs]  = res;
                hc->tag_tid[cs] = (res >= 0) ? env.syms[res].type_id : 0u;
                return res;
            }
        }
        return tu_find_sym_ro(env, src, htab, h, name, len);
    }
    if (env.sym_hash_ro && htab == env.sym_hash) {
        return tu_find_sym_ro(env, src, htab, h, name, len);
    }
    // Fast L1-cached lookup first: symbols inserted in Decl pass are immutable and never deleted!
    // Only fall back to volatile (L1-bypass) if not found (rare implicit extern added concurrently during ParseIR).
    int32_t ro_hit = tu_find_sym_ro(env, src, htab, h, name, len);
    if (ro_hit >= 0) return ro_hit;
    int32_t idx = *((const volatile int32_t*)&htab[(uint32_t)(h & (TU_SYM_HASH_CAP - 1))]);
    int steps = 0;
    while (idx >= 0 && (uint32_t)idx < env.max_syms && steps++ < 4096) {
        const SymRec& s = env.syms[idx];
        if (s.name_hash == h && s.name_len == len &&
            dev_streq(tu_str_ptr(env, src, s.name_off), s.name_len, name, len)) {
            return idx;
        }
        idx = *((const volatile int32_t*)&s.next_hash);
    }
    return -1;
}

// Zero-GDDR6-load typedef lookup on SMEM hot-cache hit!
__device__ __forceinline__ bool tu_lookup_typedef_tid(
    const TuEnv& env, const char* src, uint64_t h, const char* name, uint32_t len, uint32_t& out_tid)
{
    if (env.single_threaded) {
        DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0) {
            uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
            uint32_t meta = hc->sym_meta[cs];
            if (hc->sym_h[cs] == h && (meta >> 8) == len) {
                if ((meta & 0xFFu) == SYM_TYPEDEF) {
                    out_tid = hc->sym_tid[cs];
                    return true;
                }
                return false;
            }
            int32_t res = tu_find_sym_ro(env, src, env.sym_hash, h, name, len);
            uint32_t kd = (res >= 0) ? (uint32_t)env.syms[res].kind : 0xFFu;
            uint32_t td = (res >= 0) ? env.syms[res].type_id : 0u;
            hc->sym_h[cs]    = h;
            hc->sym_meta[cs] = (len << 8) | kd;
            hc->sym_id[cs]   = res;
            hc->sym_tid[cs]  = td;
            if (kd == SYM_TYPEDEF) { out_tid = td; return true; }
            return false;
        }
    }
    int32_t sid = tu_find_sym(env, src, env.sym_hash, h, name, len);
    if (sid >= 0 && env.syms[sid].kind == SYM_TYPEDEF) {
        out_tid = env.syms[sid].type_id;
        return true;
    }
    return false;
}

// Zero-GDDR6-load struct/union/enum tag lookup on SMEM hot-cache hit!
__device__ __forceinline__ bool tu_lookup_tag_tid(
    const TuEnv& env, const char* src, uint64_t h, const char* name, uint32_t len, uint32_t& out_tid)
{
    if (env.single_threaded) {
        DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0) {
            uint32_t cs = (uint32_t)(h & (DHC_TAG_CAP - 1u));
            if (hc->tag_h[cs] == h && hc->tag_len[cs] == len) {
                if (hc->tag_id[cs] >= 0) {
                    out_tid = hc->tag_tid[cs];
                    return true;
                }
                return false;
            }
            int32_t res = tu_find_sym_ro(env, src, env.tag_hash, h, name, len);
            uint32_t td = (res >= 0) ? env.syms[res].type_id : 0u;
            hc->tag_h[cs]   = h;
            hc->tag_len[cs] = len;
            hc->tag_id[cs]  = res;
            hc->tag_tid[cs] = td;
            if (res >= 0) { out_tid = td; return true; }
            return false;
        }
    }
    int32_t sid = tu_find_sym(env, src, env.tag_hash, h, name, len);
    if (sid >= 0) {
        out_tid = env.syms[sid].type_id;
        return true;
    }
    return false;
}

__device__ inline int32_t tu_add_sym(
    TuEnv& env, int32_t* htab, const SymRec& rec)
{
    if (env.single_threaded) {
        uint32_t idx = env.num_syms++;
        if (idx >= env.max_syms) return -1;
        uint32_t slot = (uint32_t)(rec.name_hash & (TU_SYM_HASH_CAP - 1));
        env.syms[idx] = rec;
        env.syms[idx].next_hash = htab[slot];
        htab[slot] = (int32_t)idx;
        DeclHotCache* hc = env.hot_cache;
        if (hc && rec.name_len > 0) {
            if (htab == env.sym_hash) {
                uint32_t cs = (uint32_t)(rec.name_hash & (DHC_SYM_CAP - 1u));
                hc->sym_h[cs]    = rec.name_hash;
                hc->sym_meta[cs] = (rec.name_len << 8) | (uint32_t)rec.kind;
                hc->sym_id[cs]   = (int32_t)idx;
                hc->sym_tid[cs]  = rec.type_id;
            } else if (htab == env.tag_hash) {
                uint32_t cs = (uint32_t)(rec.name_hash & (DHC_TAG_CAP - 1u));
                hc->tag_h[cs]   = rec.name_hash;
                hc->tag_len[cs] = rec.name_len;
                hc->tag_id[cs]  = (int32_t)idx;
                hc->tag_tid[cs] = rec.type_id;
            }
        }
        return (int32_t)idx;
    }
    uint32_t idx = atomicAdd(&env.num_syms, 1u);
    if (idx >= env.max_syms) return -1;
    env.syms[idx] = rec;
    env.syms[idx].next_hash = -1;
    uint32_t slot = (uint32_t)(rec.name_hash & (TU_SYM_HASH_CAP - 1));
    // Proper lock-free CAS prepend with threadfence so readers NEVER see uninitialized next_hash!
    int32_t old = *((volatile int32_t*)&htab[slot]);
    for (int tries = 0; tries < 64; tries++) {
        env.syms[idx].next_hash = old;
        __threadfence();
        int32_t prev = atomicCAS(&htab[slot], old, (int32_t)idx);
        if (prev == old) break;
        old = prev;
    }
    return (int32_t)idx;
}

// Allocate aligned bytes in TU's .rodata / .data / .bss (aligns BOTH start offset AND size!)
__device__ inline uint32_t tu_alloc_aligned(uint32_t* size_ptr, uint32_t cap, uint32_t bytes, uint32_t align, bool single_threaded) {
    if (align == 0) align = 1u;
    uint32_t padded = (bytes + align - 1u) & ~(align - 1u);
    if (padded == 0) padded = align;
    if (single_threaded) {
        uint32_t off = (*size_ptr + align - 1u) & ~(align - 1u);
        if (off + padded > cap) return 0;
        *size_ptr = off + padded;
        return off;
    }
    if (align <= 1u) {
        uint32_t off = atomicAdd(size_ptr, padded);
        return (off + padded <= cap) ? off : 0;
    }
    uint32_t old = *size_ptr;
    while (true) {
        uint32_t off = (old + align - 1u) & ~(align - 1u);
        uint32_t nxt = off + padded;
        if (nxt > cap) return 0;
        uint32_t prev = atomicCAS(size_ptr, old, nxt);
        if (prev == old) return off;
        old = prev;
    }
}

__device__ inline uint32_t tu_alloc_rodata(TuEnv& env, uint32_t bytes, uint32_t align) {
    return tu_alloc_aligned(&env.rodata_size, env.rodata_cap, bytes, align, env.single_threaded != 0);
}

__device__ inline uint32_t tu_alloc_data(TuEnv& env, uint32_t bytes, uint32_t align) {
    return tu_alloc_aligned(&env.data_size, env.data_cap, bytes, align, env.single_threaded != 0);
}

__device__ inline uint32_t tu_alloc_bss(TuEnv& env, uint32_t bytes, uint32_t align) {
    return tu_alloc_aligned(&env.bss_size, 0x7FFFFFFFu, bytes, align, env.single_threaded != 0);
}

__device__ inline uint32_t tu_alloc_asm_text(TuEnv& env, uint32_t bytes) {
    if (!env.asm_text || bytes == 0) return UINT32_MAX;
    uint32_t off = env.single_threaded ? (env.asm_text_used += bytes, env.asm_text_used - bytes)
                                       : atomicAdd(&env.asm_text_used, bytes);
    if (off + bytes > env.asm_text_cap) return UINT32_MAX;
    return off;
}

__device__ inline uint32_t tu_alloc_synth(TuEnv& env, uint32_t bytes) {
    if (!env.synth_names || bytes == 0) return UINT32_MAX;
    uint32_t off = env.single_threaded ? (env.synth_used += bytes, env.synth_used - bytes)
                                       : atomicAdd(&env.synth_used, bytes);
    if (off + bytes > env.synth_cap) return UINT32_MAX;
    return off;
}

// Register or find custom ELF section (__attribute__((section("...")))) -> returns SymSection (1..4 or >=5)
__device__ inline uint8_t tu_get_or_add_custom_sec(
    TuEnv& env, const char* src, uint32_t name_off, uint32_t name_len,
    bool is_exec, bool is_const, bool is_nobits, uint32_t align)
{
    if (name_len == 0) return is_exec ? SEC_TEXT : (is_nobits ? SEC_BSS : SEC_DATA);
    const char* nm = tu_str_ptr(env, src, name_off);
    if (name_len == 5 && dev_streq_cstr(nm, 5, ".text")) return SEC_TEXT;
    if (name_len == 7 && dev_streq_cstr(nm, 7, ".rodata")) return SEC_RODATA;
    if (name_len == 5 && dev_streq_cstr(nm, 5, ".data")) return SEC_DATA;
    if (name_len == 4 && dev_streq_cstr(nm, 4, ".bss")) return SEC_BSS;
    if (!env.custom_secs || env.max_custom_secs == 0) return is_exec ? SEC_TEXT : SEC_DATA;

    uint64_t h = fnv1a_hash(nm, name_len);
    // Determine write flag: writable unless exec or const-without-.data-prefix
    bool force_write = (name_len >= 5 && dev_streq_cstr(nm, 5, ".data")) ||
                       (name_len >= 4 && dev_streq_cstr(nm, 4, ".bss")) ||
                       (name_len >= 10 && dev_streq_cstr(nm, 10, ".init.data")) ||
                       (name_len >= 11 && dev_streq_cstr(nm, 11, ".init.setup")) ||
                       (name_len >= 8 && dev_streq_cstr(nm, 8, ".discard"));
    bool force_nobits = is_nobits && (name_len >= 4 && dev_streq_cstr(nm, 4, ".bss"));
    bool want_write = !is_exec && (force_write || !is_const);

    uint32_t cur_n = env.single_threaded ? env.num_custom_secs : *((volatile uint32_t*)&env.num_custom_secs);
    for (uint32_t i = 0; i < cur_n && i < env.max_custom_secs; i++) {
        CustomSecRec& cs = env.custom_secs[i];
        const char* cnm = tu_str_ptr(env, src, cs.name_off);
        if (cs.name_hash == h && cs.name_len == name_len && dev_streq(cnm, cs.name_len, nm, name_len)) {
            if (is_exec) cs.is_exec = 1;
            if (want_write) cs.is_write = 1;
            if (!force_nobits) cs.is_nobits = 0;
            if (align > cs.align) cs.align = align;
            return (uint8_t)(SEC_FIRST_CUSTOM + i);
        }
    }
    uint32_t idx = env.single_threaded ? (env.num_custom_secs++) : atomicAdd(&env.num_custom_secs, 1u);
    if (idx >= env.max_custom_secs) return is_exec ? SEC_TEXT : SEC_DATA;
    CustomSecRec& cs = env.custom_secs[idx];
    cs.name_hash = h;
    cs.name_off  = name_off;
    cs.name_len  = name_len;
    cs.is_exec   = is_exec ? 1 : 0;
    cs.is_write  = want_write ? 1 : 0;
    cs.is_nobits = force_nobits ? 1 : 0;
    cs.pad       = 0;
    cs.align     = align ? align : 1;
    cs.size      = 0;
    cs.reloc_cnt = 0;
    return (uint8_t)(SEC_FIRST_CUSTOM + idx);
}

// Structural type compatibility check (for C11 _Generic and __builtin_types_compatible_p)
__device__ inline bool ty_are_compatible(const TuEnv& env, uint32_t t1, uint32_t t2, int depth = 0) {
    if (t1 == t2) return true;
    if (depth > 8 || t1 >= env.max_types || t2 >= env.max_types) return false;
    const TypeRec& a = env.types[t1];
    const TypeRec& b = env.types[t2];
    if (a.kind == TY_ENUM && b.kind == (a.is_unsigned ? TY_U32 : TY_I32)) return true;
    if (b.kind == TY_ENUM && a.kind == (b.is_unsigned ? TY_U32 : TY_I32)) return true;
    if (a.kind != b.kind) return false;
    if (a.kind == TY_PTR) return ty_are_compatible(env, a.base, b.base, depth + 1);
    if (a.kind == TY_ARRAY) {
        if (a.is_complete && b.is_complete && a.array_len != b.array_len) return false;
        return ty_are_compatible(env, a.base, b.base, depth + 1);
    }
    if (a.kind == TY_STRUCT || a.kind == TY_UNION) return t1 == t2;
    if (a.kind == TY_FUNC) return ty_are_compatible(env, a.base, b.base, depth + 1) && a.members_count == b.members_count;
    return a.size == b.size && a.is_unsigned == b.is_unsigned;
}
