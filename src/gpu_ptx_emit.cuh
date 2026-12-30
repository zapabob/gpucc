#pragma once
#include "common.cuh"

// CUDA subset. The first pass indexes complete definitions; the
// second pass gives each function an independent register file and text slice.
namespace gpucc_ptx {
constexpr unsigned MaxFunctions = 64, MaxArgs = 16, MaxVars = 64;
constexpr unsigned SliceBytes = 65536, MaxRegisters = 512;
enum Type : unsigned char { Void, Int, UInt, Float, Stream, Dim };
enum Space : unsigned char { Scalar, Global, Shared };
enum Role : unsigned char { Kernel, Helper, Launcher };

struct Decl {
    unsigned name;
    Type type;
    Space space;
    bool readonly;
};
struct Function {
    unsigned name, begin, end, argc;
    Role role;
    Type result;
    bool dynamic;
    Decl args[MaxArgs];
};
struct Error { unsigned at; char why[96]; };
struct Module {
    Function functions[MaxFunctions];
    unsigned count, kernels;
    Error error;
};
struct Slice { unsigned size, ptxBytes; Error error; };
struct Cursor {
    TokenStreamSoA ts;
    Error* error;
    unsigned pos, end;

    __device__ bool ok() const { return !error->why[0]; }
    __device__ void fail(const char* reason) {
        if (!ok()) return;
        error->at = pos;
        unsigned i = 0;
        for (; i+1 < sizeof(error->why) && reason[i]; ++i) error->why[i] = reason[i];
        error->why[i] = 0;
    }
    __device__ unsigned kind() const { return pos < end ? ts.d_kind[pos] : unsigned(TK_EOF); }
    __device__ bool take(unsigned k) {
        if (kind() != k) return false;
        ++pos;
        return true;
    }
    __device__ void require(unsigned k, const char* why) {
        if (!take(k)) fail(why);
    }
    __device__ bool word(unsigned i, const char* text) const {
        if (i >= ts.total_tokens) return false;
        unsigned n = ts.d_len[i];
        const char* p = ts.d_src + ts.d_off[i];
        for (unsigned j=0; j<n; ++j) if (!text[j] || p[j]!=text[j]) return false;
        return !text[n];
    }
    __device__ bool match(const char* text) {
        if (pos >= end || !word(pos,text)) return false;
        ++pos;
        return true;
    }
    __device__ bool same(unsigned a, unsigned b) const {
        if (ts.d_len[a]!=ts.d_len[b]) return false;
        for (unsigned j=0; j<ts.d_len[a]; ++j)
            if (ts.d_src[ts.d_off[a]+j]!=ts.d_src[ts.d_off[b]+j]) return false;
        return true;
    }
    __device__ unsigned identifier() {
        if (!take(TK_IDENT)) { fail("expected an identifier"); return 0; }
        return pos-1;
    }
    __device__ Type type() {
        if (take(TK_UNSIGNED)) { take(TK_INT_KW); return UInt; }
        if (take(TK_INT_KW)) return Int;
        if (take(TK_FLOAT_KW)) return Float;
        if (take(TK_VOID)) return Void;
        fail("expected int, unsigned, float or void");
        return Void;
    }
    __device__ Decl parameter() {
        Decl d{};
        d.readonly = take(TK_CONST);
        d.type = (match("cudaStream_t") || match("CUstream")) ? Stream : match("dim3") ? Dim : type();
        if (take(TK_CONST)) d.readonly = true;
        if (take(TK_STAR)) {
            d.space = Global;
            take(TK_RESTRICT);
        }
        d.name = identifier();
        if (d.type == Void) fail("void parameters are unsupported");
        return d;
    }
    __device__ void signature(Function& f) {
        if (take(TK_EXTERN) && !match("\"C\"")) fail("expected extern C linkage");
        take(TK_STATIC);
        if (match("__global__")) f.role = Kernel;
        else if (match("__device__")) f.role = Helper;
        else f.role = Launcher;
        if (!take(TK_INLINE)) match("__forceinline__");
        f.result = type();
        if ((f.role == Helper) == (f.result == Void))
            fail("kernels and host wrappers return void, device helpers return a scalar");
        f.name = identifier();
        require(TK_LPAREN,"expected parameter list");
        if (take(TK_VOID)) require(TK_RPAREN,"expected ')' after void");
        else if (!take(TK_RPAREN)) {
            do {
                if (f.argc == MaxArgs) { fail("too many parameters"); return; }
                Decl d = parameter();
                if (!ok()) return;
                if (d.type==Dim && (f.role!=Launcher || d.space!=Scalar)) fail("expected host dim3 parameter");
                if (d.type==Stream && (f.role!=Launcher || d.space!=Scalar)) fail("expected host stream handle");
                if (f.role == Helper && d.space != Scalar) fail("helper parameters must be scalars");
                for (unsigned i=0;i<f.argc;++i)
                    if (same(f.args[i].name,d.name)) fail("duplicate parameter");
                f.args[f.argc++] = d;
            } while (ok() && take(TK_COMMA));
            require(TK_RPAREN,"expected ')' after parameters");
        }
        if (!ok()) return;
        require(TK_LBRACE,"expected a function definition");
        if (!ok()) return;
        f.begin = pos;
        f.end = ts.d_match[pos-1];
        if (f.end < pos || f.end >= end) { fail("unmatched function brace"); return; }
        if (f.role==Kernel)
            for (unsigned i=f.begin;i<f.end;++i)
                if (ts.d_kind[i]==TK_EXTERN && word(i+1,"__shared__")) f.dynamic=true;
        pos = f.end + 1;
    }
};

static __global__ void index_functions(TokenStreamSoA ts, Module* m) {
    Cursor c{ts,&m->error,0,ts.total_tokens};
    while (c.ok() && c.kind()!=TK_EOF) {
        if (c.take(TK_SEMI)) continue;
        if (m->count == MaxFunctions) { c.fail("too many functions"); return; }
        Function& f = m->functions[m->count];
        c.signature(f);
        if (!c.ok()) return;
        for (unsigned i=0;i<m->count;++i)
            if (c.same(f.name,m->functions[i].name)) c.fail("duplicate function definition");
        ++m->count;
        if (f.role == Kernel) ++m->kernels;
    }
    if (!m->kernels) c.fail("expected at least one __global__ definition");
}

struct Value { Type type; unsigned reg; };
struct Variable { Decl decl; unsigned reg; };

struct Emitter : Cursor {
    const Module* module;
    const Function* fn;
    char* text;
    unsigned used, nextReg, nvars, label, sharedBytes;
    bool emitHost;
    Variable vars[MaxVars];

    __device__ void ch(char c) {
        if (used == SliceBytes) { fail("PTX function exceeds 64 KiB"); return; }
        text[used++] = c;
    }
    __device__ void write(const char* s) { for (; *s; ++s) ch(*s); }
    __device__ void name(unsigned tok) {
        for (unsigned j=0;j<ts.d_len[tok];++j) ch(ts.d_src[ts.d_off[tok]+j]);
    }
    __device__ void number(unsigned x) {
        char digits[10];
        unsigned i=0;
        do { digits[i++]=char('0'+x%10); x/=10; } while(x);
        while (i) ch(digits[--i]);
    }
    __device__ unsigned fresh() {
        if (nextReg >= MaxRegisters) { fail("PTX virtual register limit exceeded"); return 0; }
        return nextReg++;
    }
    __device__ void reg(unsigned r, char kind='r') { ch('%'); ch(kind); number(r); }
    __device__ void comma(unsigned r) { write(", "); reg(r); }
    __device__ void finish() { write(";\n"); }
    __device__ const char* suffix(Type type) {
        return type==Float ? ".f32" : type==UInt ? ".u32" : ".s32";
    }
    __device__ Variable* lookup(unsigned id) {
        for (unsigned i=nvars;i>0;--i) if (same(vars[i-1].decl.name,id)) return &vars[i-1];
        fail("unknown variable");
        return nullptr;
    }
    __device__ void bind(Decl d, unsigned r) {
        if (nvars == MaxVars) { fail("too many variables"); return; }
        for (unsigned i=0;i<nvars;++i)
            if (same(vars[i].decl.name,d.name)) { fail("duplicate or shadowed variable"); return; }
        vars[nvars++] = {d,r};
    }
    __device__ const Function* find(unsigned id, Role role) {
        for (unsigned i=0;i<module->count;++i) {
            const Function& other=module->functions[i];
            if (&other==fn) break;
            if (other.role==role && same(id,other.name)) return &other;
        }
        fail("callee must have an earlier definition with the correct qualifier");
        return nullptr;
    }
    __device__ Value convert(Value a, Type target) {
        if ((a.type==Float)==(target==Float)) return {target,a.reg};
        unsigned r=fresh();
        write(target==Float ? "cvt.rn" : "cvt.rzi");
        write(suffix(target)); write(suffix(a.type)); ch(' '); reg(r); comma(a.reg); finish();
        return {target,r};
    }
    // Launch expressions use widened arithmetic. Check each intermediate
    // before it can feed a product or a division in the generated wrapper.
    __device__ void temp(unsigned r) { ch('v'); number(r); }
    __device__ void hostLet(unsigned r) { write("    long long "); temp(r); write(" = "); }
    __device__ Value hostEnd(unsigned r) {
        write(";\n    if ("); temp(r); write(" < -2147483648LL || "); temp(r);
        write(" > 2147483647LL) return CUDA_ERROR_INVALID_VALUE;\n");
        return {Int,r};
    }
    __device__ Value literal() {
        unsigned token=pos++, r=fresh();
        uint64_t bits=ts.d_val[token];
        if (fn->role==Launcher) {
            if (ts.d_kind[token]!=TK_INT || bits>INT32_MAX || (ts.d_flags[token]&TF_LLONG))
                fail("expected 32-bit integer launch expression");
            hostLet(r); number(unsigned(bits)); return hostEnd(r);
        }
        if (ts.d_kind[token]==TK_FLOAT) {
            if (!(ts.d_flags[token]&TF_FLOAT32)) fail("use float literals with an f suffix");
            unsigned u=__float_as_uint(float(__longlong_as_double((long long)bits)));
            write("mov.b32 "); reg(r); write(", "); number(u); finish();
            return {Float,r};
        }
        if (bits>UINT32_MAX || (ts.d_flags[token]&TF_LLONG)) fail("integer outside 32-bit subset");
        write("mov.b32 "); reg(r); write(", "); number(unsigned(bits)); finish();
        return {(ts.d_flags[token]&TF_UNSIGNED) || bits>INT32_MAX ? UInt : Int,r};
    }
    __device__ Value special(unsigned id) {
        const char* prefix=word(id,"threadIdx") ? "%tid." : word(id,"blockIdx") ? "%ctaid." :
                           word(id,"blockDim") ? "%ntid." : word(id,"gridDim") ? "%nctaid." : nullptr;
        if (!prefix) { fail("unknown CUDA built-in"); return {}; }
        unsigned axis=identifier(), r=fresh();
        if (!(word(axis,"x") || word(axis,"y") || word(axis,"z"))) fail("expected x, y or z");
        write("mov.u32 "); reg(r); write(", "); write(prefix); name(axis); finish();
        return {UInt,r};
    }
    __device__ unsigned address(const Variable& v, unsigned depth) {
        require(TK_LBRACK,"expected a subscript");
        Value index=expression(0,depth+1);
        require(TK_RBRACK,"expected ']'");
        if (index.type==Float) fail("array index must be integral");
        unsigned r=fresh();
        write("mul.wide"); write(suffix(index.type)); ch(' '); reg(r,'d'); comma(index.reg); write(", 4;\n");
        write("add.u64 "); reg(r,'d'); write(", "); reg(r,'d'); write(", "); reg(v.reg,'d'); finish();
        return r;
    }
    __device__ Value call(unsigned id, unsigned depth) {
        if (word(id,"fmaxf") || word(id,"fminf") || word(id,"fmaf")) {
            Value a=convert(expression(0,depth+1),Float);
            require(TK_COMMA,"expected second math argument");
            Value b=convert(expression(0,depth+1),Float);
            bool fused=word(id,"fmaf");
            Value c{};
            if (fused) {
                require(TK_COMMA,"expected third fmaf argument");
                c=convert(expression(0,depth+1),Float);
            }
            require(TK_RPAREN,"expected end of math intrinsic");
            unsigned r=fresh();
            write(fused?"fma.rn.f32 ":word(id,"fmaxf")?"max.f32 ":"min.f32 ");
            reg(r); comma(a.reg); comma(b.reg); if (fused) comma(c.reg); finish();
            return {Float,r};
        }
        if (word(id,"__shfl_xor_sync")) {
            Value mask=expression(0,depth+1);
            require(TK_COMMA,"expected shuffle value");
            Value value=expression(0,depth+1);
            require(TK_COMMA,"expected shuffle lane mask");
            Value lane=expression(0,depth+1);
            if (mask.type==Float || lane.type==Float) fail("shuffle masks must be integral");
            unsigned width=32;
            if (take(TK_COMMA)) {
                if (kind()!=TK_INT || ts.d_val[pos]>32) { fail("invalid shuffle width"); return {}; }
                width=unsigned(ts.d_val[pos++]);
                if (!width || (width&(width-1))) { fail("invalid shuffle width"); return {}; }
            }
            require(TK_RPAREN,"expected end of shuffle");
            // PTX encodes the segment mask in bits 12:8 and the clamp in 4:0.
            unsigned r=fresh();
            write("shfl.sync.bfly.b32 "); reg(r); comma(value.reg); comma(lane.reg);
            write(", "); number(((32-width)<<8)|31); comma(mask.reg); finish();
            return {value.type,r};
        }
        const Function* f=find(id,Helper);
        if (!f) return {};
        unsigned args[MaxArgs];
        for (unsigned i=0;i<f->argc;++i) {
            if (i) require(TK_COMMA,"expected another argument");
            args[i]=convert(expression(0,depth+1),f->args[i].type).reg;
            if (!ok()) return {};
        }
        require(TK_RPAREN,"wrong device argument count");
        unsigned r=fresh();
        write("call.uni ("); reg(r); write("), "); name(id); write(", (");
        for (unsigned i=0;i<f->argc;++i) { if(i) write(", "); reg(args[i]); }
        write(");\n");
        return {f->result,r};
    }
    __device__ Value primary(unsigned depth) {
        if (take(TK_LPAREN)) {
            Value a=expression(0,depth+1);
            require(TK_RPAREN,"expected ')'");
            return a;
        }
        if (fn->role==Launcher && take(TK_SIZEOF)) {
            require(TK_LPAREN,"expected sizeof(type)");
            if (type()==Void) fail("invalid sizeof(void)");
            require(TK_RPAREN,"expected ')' after type");
            unsigned r=fresh();
            hostLet(r); number(4); return hostEnd(r);
        }
        if (take(TK_MINUS)) {
            Value a=expression(4,depth+1);
            unsigned r=fresh();
            if (fn->role==Launcher) {
                hostLet(r); ch('-'); temp(a.reg); return hostEnd(r);
            }
            write(a.type==Float ? "neg.f32 " : "neg.s32 "); reg(r); comma(a.reg); finish();
            return {a.type,r};
        }
        if (kind()==TK_FLOAT || kind()==TK_INT) return literal();
        unsigned id=identifier();
        if (!ok()) return {};
        if (fn->role==Launcher && take(TK_DOT)) {
            auto* v=lookup(id);
            if (!v || v->decl.type!=Dim) { fail("expected a dim3 value"); return {}; }
            unsigned axis=identifier(), r=fresh();
            if (!(word(axis,"x") || word(axis,"y") || word(axis,"z"))) {
                fail("expected dim3 component x, y or z");
                return {};
            }
            hostLet(r); ch('a'); number(v->reg); ch('.'); name(axis);
            return hostEnd(r);
        }
        if (fn->role==Launcher && (kind()==TK_LPAREN || kind()==TK_LBRACK)) {
            fail("expected scalar launch expression");
            return {};
        }
        if (take(TK_DOT)) return special(id);
        if (take(TK_LPAREN)) return call(id,depth);
        auto* v=lookup(id);
        if (!v) return {};
        if (fn->role==Launcher) {
            if (v->decl.space!=Scalar || (v->decl.type!=Int && v->decl.type!=UInt))
                fail("expected integral launch parameter");
            unsigned r=fresh();
            hostLet(r); ch('a'); number(v->reg); return hostEnd(r);
        }
        if (v->decl.space==Scalar) return {v->decl.type,v->reg};
        unsigned ptr=address(*v,depth), r=fresh();
        write(v->decl.space==Global ? "ld.global.b32 " : "ld.shared.b32 ");
        reg(r); write(", ["); reg(ptr,'d'); write("];\n");
        return {v->decl.type,r};
    }
    __device__ int precedence(unsigned op) {
        if (op==TK_STAR || op==TK_SLASH || op==TK_PERCENT) return 3;
        if (op==TK_PLUS || op==TK_MINUS) return 2;
        if (op>=TK_LT && op<=TK_GE) return 1;
        if (op==TK_EQ || op==TK_NE) return 0;
        return -1;
    }
    __device__ Value binary(unsigned op, Value a, Value b) {
        if (fn->role==Launcher) {
            unsigned r=fresh();
            if (op==TK_SLASH || op==TK_PERCENT) {
                write("    if (!"); temp(b.reg); write(") return CUDA_ERROR_INVALID_VALUE;\n");
            }
            hostLet(r); temp(a.reg);
            write(op==TK_PLUS ? "+" : op==TK_MINUS ? "-" : op==TK_STAR ? "*" :
                  op==TK_SLASH ? "/" : op==TK_PERCENT ? "%" : op==TK_LT ? "<" :
                  op==TK_LE ? "<=" : op==TK_GT ? ">" : op==TK_GE ? ">=" : op==TK_EQ ? "==" : "!=");
            temp(b.reg); return hostEnd(r);
        }
        Type t=a.type==Float || b.type==Float ? Float : a.type==UInt || b.type==UInt ? UInt : Int;
        a=convert(a,t); b=convert(b,t);
        unsigned r=fresh();
        bool compare=precedence(op)<=1;
        if (compare) {
            write("setp.");
            write(op==TK_LT ? "lt" : op==TK_LE ? "le" : op==TK_GT ? "gt" :
                  op==TK_GE ? "ge" : op==TK_EQ ? "eq" : t==Float ? "neu" : "ne");
        } else {
            if (op==TK_PERCENT && t==Float) fail("floating point remainder is unsupported");
            write(op==TK_PLUS ? "add" : op==TK_MINUS ? "sub" :
                  op==TK_STAR ? (t==Float ? "mul.rn" : "mul.lo") :
                  op==TK_SLASH ? (t==Float ? "div.rn" : "div") : "rem");
        }
        write(suffix(t)); ch(' '); reg(r,compare?'p':'r'); comma(a.reg); comma(b.reg); finish();
        if (compare) {
            write("selp.u32 "); reg(r); write(", 1, 0, "); reg(r,'p'); finish();
        }
        return {compare?Int:t,r};
    }
    __device__ __noinline__ Value expression(int minPrec, unsigned depth) {
        if (depth>16) fail("expression nesting exceeds 16");
        if (!ok()) return {};
        Value a=primary(depth);
        while (ok() && precedence(kind())>=minPrec) {
            unsigned op=kind(); ++pos;
            Value b=expression(precedence(op)+1,depth+1);
            if (ok()) a=binary(op,a,b);
        }
        return a;
    }
    __device__ void declaration(unsigned depth) {
        bool dynamic=take(TK_EXTERN);
        bool shared=match("__shared__");
        if (dynamic && (!shared || fn->role!=Kernel)) {
            fail("expected extern __shared__ in kernel");
            return;
        }
        bool readonly=take(TK_CONST);
        Type t=type();
        if (t==Void) fail("invalid void variable");
        unsigned id=identifier();
        if (!ok()) return;
        unsigned r=fresh();
        if (dynamic) {
            require(TK_LBRACK,"expected unsized dynamic shared array");
            require(TK_RBRACK,"expected unsized dynamic shared array");
            write("mov.u64 "); reg(r,'d'); write(", $gpucc_dynamic;\n");
        } else if (shared) {
            require(TK_LBRACK,"shared array needs a constant length");
            if (kind()!=TK_INT) { fail("expected literal shared array size"); return; }
            uint64_t n=ts.d_val[pos++];
            if (!n || n>(49152-sharedBytes)/4) { fail("invalid static shared memory size"); return; }
            sharedBytes+=unsigned(n*4);
            require(TK_RBRACK,"expected ']'");
            write(".shared .align 4 .b32 tile"); number(r); ch('['); number(unsigned(n)); write("];\n");
            write("mov.u64 "); reg(r,'d'); write(", tile"); number(r); finish();
        } else {
            require(TK_ASSIGN,"scalar declaration requires initialization");
            Value a=convert(expression(0,depth+1),t);
            write("mov.b32 "); reg(r); comma(a.reg); finish();
        }
        bind({id,t,shared?Shared:Scalar,readonly},r);
        require(TK_SEMI,"expected ';' after declaration");
    }
    __device__ void assignment(unsigned depth) {
        unsigned id=identifier();
        if (!ok()) return;
        if (word(id,"__syncthreads")) {
            if (depth) fail("barriers must be at function scope");
            require(TK_LPAREN,"expected '('"); require(TK_RPAREN,"expected ')'");
            require(TK_SEMI,"expected ';'"); write("bar.sync 0;\n");
            return;
        }
        auto* v=lookup(id);
        if (!v) return;
        if (v->decl.readonly) fail("assignment through a const-qualified name");
        unsigned ptr=v->decl.space==Scalar ? 0 : address(*v,depth);
        require(TK_ASSIGN,"expected '='");
        Value a=convert(expression(0,depth+1),v->decl.type);
        require(TK_SEMI,"expected ';' after assignment");
        if (v->decl.space==Scalar) {
            write("mov.b32 "); reg(v->reg);
        } else {
            write(v->decl.space==Global ? "st.global.b32 [" : "st.shared.b32 [");
            reg(ptr,'d'); ch(']');
        }
        comma(a.reg); finish();
    }
    __device__ void branch_if_zero(unsigned l) {
        Value test=expression(0,0);
        if (test.type==Float) fail("expected an integral condition");
        unsigned p=fresh();
        write("setp.eq.u32 "); reg(p,'p'); comma(test.reg); write(", 0;\n@");
        reg(p,'p'); write(" bra L"); number(l); finish();
    }
    __device__ void mark(unsigned l) { write("L"); number(l); write(":\n"); }
    __device__ void jump(unsigned l) { write("bra L"); number(l); finish(); }

    // Place the update before the body in PTX so parsing stays single-pass.
    // The initial branch bypasses the update on the first iteration.
    __device__ void for_loop(unsigned depth) {
        unsigned saved=nvars;
        require(TK_LPAREN,"expected '(' after for");
        if (kind()!=TK_INT_KW && kind()!=TK_UNSIGNED) {
            fail("for requires an initialized integer iterator");
            return;
        }
        declaration(0);
        if (!ok()) return;
        const Variable& iterator=vars[saved];
        unsigned test=label++, update=label++, done=label++;
        mark(test);
        branch_if_zero(done);
        require(TK_SEMI,"expected ';' after for condition");
        unsigned body=label++;
        jump(body);
        mark(update);
        bool prefix=take(TK_INC);
        unsigned id=identifier();
        if (!ok() || !same(iterator.decl.name,id)) {
            fail("for update must modify its iterator");
            return;
        }
        if (prefix || take(TK_INC)) {
            write("add.u32 "); reg(iterator.reg); comma(iterator.reg); write(", 1;\n");
        } else {
            require(TK_ADD_ASSIGN,"expected ++ or += in for update");
            Value stride=expression(0,0);
            if (stride.type==Float) fail("expected integral stride");
            write("add.u32 "); reg(iterator.reg); comma(iterator.reg); comma(stride.reg); finish();
        }
        require(TK_RPAREN,"expected ')' after for update");
        jump(test);
        mark(body);
        statement(depth+1);
        jump(update);
        mark(done);
        nvars=saved;
    }

    __device__ __noinline__ void statement(unsigned depth) {
        if (depth>8) fail("block nesting exceeds 8");
        if (!ok()) return;
        if (take(TK_SEMI)) return;
        if (take(TK_LBRACE)) {
            unsigned saved=nvars;
            while (pos<end && ok() && kind()!=TK_RBRACE) statement(depth+1);
            require(TK_RBRACE,"expected '}'");
            nvars=saved;
        } else if (take(TK_FOR)) {
            for_loop(depth);
        } else if (take(TK_IF)) {
            require(TK_LPAREN,"expected '('");
            unsigned l=label++, saved=nvars;
            branch_if_zero(l);
            require(TK_RPAREN,"expected ')'");
            statement(depth+1);
            nvars=saved;
            if (take(TK_ELSE)) {
                unsigned after=label++;
                jump(after);
                mark(l);
                statement(depth+1);
                nvars=saved;
                l=after;
            }
            mark(l);
        } else if (take(TK_RETURN)) {
            if (fn->role==Helper) {
                Value a=convert(expression(0,0),fn->result);
                write("mov.b32 retval"); comma(a.reg); finish();
            }
            require(TK_SEMI,"expected ';' after return");
            write("ret;\n");
        } else if (kind()==TK_CONST || kind()==TK_INT_KW || kind()==TK_FLOAT_KW ||
                   kind()==TK_EXTERN || kind()==TK_UNSIGNED || word(pos,"__shared__")) declaration(depth);
        else assignment(depth);
    }
    __device__ void hostSignature(bool kernel) {
        write("inline CUresult "); write(kernel ? "invoke_" : "launch_"); name(fn->name);
        write("(CUmodule module");
        if (kernel) write(", Shape grid, Shape block, long long bytes, CUstream stream");
        for (unsigned i=0;i<fn->argc;++i) {
            const Decl& d=fn->args[i];
            write(d.space==Global ? ", CUdeviceptr" : d.type==Float ? ", float" :
                  d.type==Dim ? ", Shape" : d.type==Stream ? ", CUstream" : d.type==UInt ? ", unsigned" : ", int");
            write(" a"); number(i);
        }
        write(") {\n");
    }
    __device__ void invoke() {
        hostSignature(true);
        write("  if (!module || bytes<"); number(fn->dynamic ? 4 : 0);
        write(") return CUDA_ERROR_INVALID_VALUE;\n"
              "  CUfunction kernel;\n  CUresult status=cuModuleGetFunction(&kernel,module,\"");
        name(fn->name); write("\");\n  if (status!=CUDA_SUCCESS) return status;\n");
        if (fn->argc) {
            write("  void* args[]={");
            for (unsigned i=0;i<fn->argc;++i) { if (i) ch(','); write("&a"); number(i); }
            write("};\n");
        }
        write("  return dispatch(kernel,grid,block,bytes,stream,");
        write(fn->argc ? "args" : "nullptr"); write(");\n}\n");
    }
    // Local shapes use the same numbered names as parameters. Reserve two
    // extra names in each launch scope for inline grid and block expressions.
    __device__ void shape(unsigned index, bool local=false) {
        bool ctor=local || match("dim3");
        if (ctor) require(TK_LPAREN,"expected '(' for dim3");
        if (!ctor && kind()==TK_IDENT) {
            auto* v=lookup(pos);
            if (!v) return;
            if (v->decl.type==Dim && (pos+1>=end || ts.d_kind[pos+1]!=TK_DOT)) {
                ++pos;
                write("    Shape a"); number(index); write(" = a"); number(v->reg); finish();
                return;
            }
        }
        unsigned axis[3], count=0;
        do {
            unsigned first=pos;
            axis[count]=expression(0,0).reg;
            if (!ok()) return;
            if (pos==first+1 && ts.d_kind[first]==TK_INT) {
                uint64_t n=ts.d_val[first];
                unsigned maxAxis=local ? INT32_MAX : index==MaxVars ?
                    (count ? 65535u : INT32_MAX) : (count==2 ? 64u : 1024u);
                if (!n || n>maxAxis) fail("invalid launch dimension");
            }
            ++count;
        } while (ctor && count<3 && take(TK_COMMA));
        if (ctor) require(TK_RPAREN,"expected one to three dim3 components");
        write("    Shape a"); number(index); ch('(');
        for (unsigned i=0;i<count;++i) { if (i) ch(','); temp(axis[i]); }
        write(");\n");
    }
    __device__ void localShape() {
        unsigned before=used;
        unsigned id=identifier();
        if (!ok()) return;
        shape(nvars,true);
        require(TK_SEMI,"expected ';' after dim3");
        bind({id,Dim,Scalar,true},nvars);
        if (!emitHost) used=before;
    }
    __device__ void launch() {
        unsigned start=pos, before=used;
        unsigned id=identifier();
        if (!ok()) return;
        const auto* kernel=find(id,Kernel);
        if (!kernel) return;
        require(TK_SHL,"expected '<<<'"); require(TK_LT,"expected '<<<'");
        unsigned outerReg=nextReg;
        nextReg=0;
        write("  {\n");
        unsigned byteReg=0, stream=MaxArgs;
        shape(MaxVars);
        require(TK_COMMA,"expected grid and block sizes");
        if (ok()) shape(MaxVars+1);
        bool bytes=take(TK_COMMA);
        if (bytes) {
            unsigned first=pos;
            byteReg=expression(0,0).reg;
            if (pos==first+1 && ts.d_kind[first]==TK_INT &&
                (ts.d_val[first]>INT32_MAX || (kernel->dynamic && ts.d_val[first]<4)))
                fail("invalid dynamic shared memory size");
            if (take(TK_COMMA)) {
                if (kind()==TK_INT && ts.d_val[pos]==0) ++pos;
                else if (!match("nullptr")) {
                    auto* v=lookup(identifier());
                    if (!v || v->decl.type!=Stream) fail("expected stream handle");
                    else stream=v->reg;
                }
            }
        } else if (kernel->dynamic) fail("missing dynamic shared memory size");
        require(TK_SHR,"expected '>>>'"); require(TK_GT,"expected '>>>'");
        require(TK_LPAREN,"expected launch arguments");
        write("    CUresult status=invoke_"); name(id); write("(module,");
        ch('a'); number(MaxVars); write(",a"); number(MaxVars+1); ch(',');
        if (bytes) temp(byteReg); else ch('0');
        if (stream==MaxArgs) write(",nullptr"); else { write(",a"); number(stream); }
        for (unsigned i=0;i<kernel->argc && ok();++i) {
            if (i) require(TK_COMMA,"missing kernel argument");
            auto* v=lookup(identifier());
            const Decl& d=kernel->args[i];
            if (!v || v->decl.space!=d.space || v->decl.type!=d.type ||
                (d.space==Global && !d.readonly && v->decl.readonly))
                fail("kernel argument type mismatch");
            else { write(",a"); number(v->reg); }
        }
        require(TK_RPAREN,"wrong kernel argument count");
        require(TK_SEMI,"expected ';' after launch");
        write(");\n    if (status!=CUDA_SUCCESS) return status;\n  }\n");
        nextReg=outerReg;
        if (!emitHost && ok()) {
            used=before;
            write("// host launch (metadata only): ");
            for (unsigned i=start;i<pos;++i) name(i);
            ch('\n');
        }
    }
    __device__ void emit() {
        pos=fn->begin; end=fn->end;
        if (fn->role==Launcher) {
            if (emitHost) hostSignature(false);
            for (unsigned i=0;i<fn->argc;++i) bind(fn->args[i],i);
            bool launched=false;
            while (pos<end && ok()) {
                bool qualified=take(TK_CONST);
                if (match("dim3")) localShape();
                else if (qualified) fail("expected const dim3");
                else { launch(); launched=true; }
            }
            if (!launched) fail("empty host wrapper");
            if (emitHost) write("  return CUDA_SUCCESS;\n}\n");
            return;
        }
        bool kernel=fn->role==Kernel;
        write(kernel ? ".visible .entry " : ".func (.reg .b32 retval) ");
        name(fn->name); ch('(');
        for (unsigned i=0;i<fn->argc;++i) {
            if (i) write(", ");
            bool pointer=fn->args[i].space!=Scalar;
            write(kernel ? (pointer ? ".param .u64 " : ".param .b32 ") : ".reg .b32 ");
            write("arg"); number(i);
        }
        write(")\n{\n.reg .b32 %r<"); number(MaxRegisters);
        write(">;\n.reg .b64 %d<"); number(MaxRegisters);
        write(">;\n.reg .pred %p<"); number(MaxRegisters); write(">;\n");
        for (unsigned i=0;i<fn->argc;++i) {
            bool pointer=fn->args[i].space!=Scalar;
            unsigned r=fresh();
            write(!kernel ? "mov.b32 " : pointer ? "ld.param.u64 " : "ld.param.b32 ");
            reg(r,pointer?'d':'r'); write(kernel ? ", [arg" : ", arg"); number(i);
            if (kernel) ch(']');
            finish();
            bind(fn->args[i],r);
        }
        bool returned=false;
        while (pos<end && ok()) {
            returned=kind()==TK_RETURN;
            statement(0);
        }
        if (!kernel && !returned) fail("device helper requires a final return");
        if (!returned) write("ret;\n");
        write("}\n\n");
    }
};

static __global__ void emit_functions(TokenStreamSoA ts, const Module* module, Slice* slices, char* out, bool emitHost) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=module->count) return;
    Emitter e{};
    e.ts=ts;
    e.error=&slices[i].error;
    e.module=module;
    e.fn=&module->functions[i];
    e.text=out+size_t(i)*SliceBytes;
    e.emitHost=emitHost;
    e.emit();
    slices[i].ptxBytes=emitHost && e.fn->role==Launcher ? 0 : e.used;
    if (emitHost && e.fn->role==Kernel && e.ok()) e.invoke();
    slices[i].size=e.used;
}
} // namespace gpucc_ptx
