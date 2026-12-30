#pragma once
#include "common.cuh"

// Device-only CUDA subset. The first pass indexes complete definitions; the
// second pass gives each function an independent register file and text slice.
namespace gpucc_ptx {
constexpr unsigned MaxFunctions = 64, MaxArgs = 16, MaxVars = 64;
constexpr unsigned SliceBytes = 65536, MaxRegisters = 512;
enum Type : unsigned char { Void, Int, UInt, Float };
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
    Decl args[MaxArgs];
};
struct Error { unsigned at; char why[96]; };
struct Module {
    Function functions[MaxFunctions];
    unsigned count, kernels;
    Error error;
};
struct Slice { unsigned size; Error error; };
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
        d.type = type();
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
        take(TK_INLINE);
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
    __device__ Value literal() {
        unsigned token=pos++, r=fresh();
        uint64_t bits=ts.d_val[token];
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
        if (take(TK_MINUS)) {
            Value a=expression(4,depth+1);
            unsigned r=fresh();
            write(a.type==Float ? "neg.f32 " : "neg.s32 "); reg(r); comma(a.reg); finish();
            return {a.type,r};
        }
        if (kind()==TK_FLOAT || kind()==TK_INT) return literal();
        unsigned id=identifier();
        if (!ok()) return {};
        if (fn->role==Launcher && (kind()==TK_DOT || kind()==TK_LPAREN || kind()==TK_LBRACK)) {
            fail("expected scalar launch expression");
            return {};
        }
        if (take(TK_DOT)) return special(id);
        if (take(TK_LPAREN)) return call(id,depth);
        auto* v=lookup(id);
        if (!v) return {};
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
        bool shared=match("__shared__");
        bool readonly=take(TK_CONST);
        Type t=type();
        if (t==Void) fail("invalid void variable");
        unsigned id=identifier();
        if (!ok()) return;
        unsigned r=fresh();
        if (shared) {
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
                   kind()==TK_UNSIGNED || word(pos,"__shared__")) declaration(depth);
        else assignment(depth);
    }
    // A PTX module cannot execute host code. Check the launch against its
    // earlier kernel signature and preserve the launch site in a PTX comment.
    __device__ void launch() {
        unsigned start=pos;
        unsigned id=identifier();
        if (!ok()) return;
        const auto* kernel=find(id,Kernel);
        if (!kernel) return;
        require(TK_SHL,"expected '<<<'"); require(TK_LT,"expected '<<<'");
        for (unsigned i=0;i<2 && ok();++i) {
            if (i) require(TK_COMMA,"expected grid and block sizes");
            // Type-check scalar host expressions without retaining device
            // instructions for them. Raw pointers cannot be launch sizes.
            unsigned before=used, savedReg=nextReg, first=pos;
            Value dim=expression(0,0);
            used=before;
            nextReg=savedReg;
            if (dim.type==Float) fail("expected integer launch dimension");
            if (pos==first+1 && ts.d_kind[first]==TK_INT) {
                uint64_t n=ts.d_val[first];
                if (!n || n>(i ? 1024u : 2147483647u)) fail("invalid launch dimension");
            }
        }
        require(TK_SHR,"expected '>>>'"); require(TK_GT,"expected '>>>'");
        require(TK_LPAREN,"expected launch arguments");
        for (unsigned i=0;i<kernel->argc && ok();++i) {
            if (i) require(TK_COMMA,"missing kernel argument");
            auto* v=lookup(identifier());
            const Decl& d=kernel->args[i];
            if (!v || v->decl.space!=d.space || v->decl.type!=d.type ||
                (d.space==Global && !d.readonly && v->decl.readonly))
                fail("kernel argument type mismatch");
        }
        require(TK_RPAREN,"wrong kernel argument count");
        require(TK_SEMI,"expected ';' after launch");
        write("// host launch (metadata only): ");
        for (unsigned i=start;i<pos;++i) name(i);
        ch('\n');
    }
    __device__ void emit() {
        pos=fn->begin; end=fn->end;
        if (fn->role==Launcher) {
            for (unsigned i=0;i<fn->argc;++i) bind(fn->args[i],0);
            if (pos==end) fail("empty host wrapper");
            while (pos<end && ok()) launch();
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

static __global__ void emit_functions(TokenStreamSoA ts, const Module* module, Slice* slices, char* out) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=module->count) return;
    Emitter e{};
    e.ts=ts;
    e.error=&slices[i].error;
    e.module=module;
    e.fn=&module->functions[i];
    e.text=out+size_t(i)*SliceBytes;
    e.emit();
    slices[i].size=e.used;
}
} // namespace gpucc_ptx
