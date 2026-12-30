#pragma once
#include "common.cuh"

// A single translation unit owns a bounded device arena. Declarations are
// visible in source order. The ordinary parallel C pipeline consumes the result.
namespace gpucc_cpp {
constexpr unsigned Args=8, Functions=128, Locals=64, Records=32, Fields=16;
constexpr unsigned Nodes=4096, MaxDepth=16;
enum : unsigned { Void, Int, UInt, Float, Double, Record };
struct Result { unsigned size, at; char error[112]; };
struct Var { unsigned name, type; bool ref, readonly; };
struct Aggregate { unsigned ns, name, count; Var fields[Fields]; };
struct Function {
    unsigned ns, owner, name, type, specialization, count, body;
    bool cLink, constant, readonly;
    Var params[Args];
};
struct Constant { unsigned ns,name,type; uint64_t value; };
enum Op { Literal, Local, Member, Call, Negate, Not, Binary, Conditional };
struct Node {
    Op op;
    unsigned type, left, right, args[Args];
    uint64_t value;
    bool lvalue, readonly;
};

struct Parser {
    Result result;
    TokenStreamSoA ts;
    unsigned pos, ns, owner, paramName, specialization;
    unsigned nfunc, nlocal, nrecord, nconstant, nnodes, budget;
    unsigned loops, switches, ncase, cases[128], scopeBase, breaks;
    bool integerOnly;
    Function funcs[Functions];
    Var locals[Locals];
    Aggregate records[Records];
    Constant constants[Locals];
    Node nodes[Nodes];
    char out[262144];

    __device__ bool ok() const { return !result.error[0]; }
    __device__ void fail(const char* msg) {
        if (!ok()) return;
        result.at=pos;
        for (unsigned j=0;j+1<sizeof(result.error) && msg[j];++j) result.error[j]=msg[j];
    }
    __device__ unsigned kind() const {
        return ok() && pos<ts.total_tokens ? ts.d_kind[pos] : unsigned(TK_EOF);
    }
    __device__ bool take(unsigned k) {
        if (kind()!=k) return false;
        ++pos;
        return true;
    }
    __device__ void need(unsigned k,const char* why) { if (!take(k)) fail(why); }
    // Names are token indices plus one, leaving zero for global scope.
    __device__ bool word(unsigned id,const char* s) const {
        if (!id || id>ts.total_tokens) return false;
        unsigned n=ts.d_len[id-1];
        const char* p=ts.d_src+ts.d_off[id-1];
        for (unsigned i=0;i<n;++i) if (!s[i] || s[i]!=p[i]) return false;
        return !s[n];
    }
    __device__ bool match(const char* s) {
        if (!ok() || !word(pos+1,s)) return false;
        ++pos;
        return true;
    }
    __device__ bool same(unsigned a,unsigned b) const {
        if (!a || !b) return a==b;
        if (ts.d_len[a-1]!=ts.d_len[b-1]) return false;
        for (unsigned i=0;i<ts.d_len[a-1];++i)
            if (ts.d_src[ts.d_off[a-1]+i]!=ts.d_src[ts.d_off[b-1]+i]) return false;
        return true;
    }
    __device__ unsigned ident() {
        if (!take(TK_IDENT)) { fail("expected identifier"); return 0; }
        if (ts.d_len[pos-1]>48) fail("identifier exceeds 48 bytes");
        return pos;
    }
    __device__ void ch(char c) {
        if (result.size>=sizeof(out)) { fail("lowered source exceeds 256 KiB"); return; }
        out[result.size++]=c;
    }
    __device__ void text(const char* s) { while (*s) ch(*s++); }
    __device__ void num(unsigned x) {
        char digits[10]; unsigned i=0;
        do { digits[i++]=char('0'+x%10); x/=10; } while(x);
        while (i) ch(digits[--i]);
    }
    __device__ void name(unsigned id,bool length=false) {
        if (!id || !ok()) return;
        if (length) num(ts.d_len[id-1]);
        for (unsigned i=0;i<ts.d_len[id-1];++i) ch(ts.d_src[ts.d_off[id-1]+i]);
    }
    __device__ void symbol(const Function& f) {
        if (f.cLink) { name(f.name); return; }
        text("gcpp_");
        if (f.ns) { ch('N'); name(f.ns,true); }
        if (f.owner) { ch('M'); name(records[f.owner-Record].name,true); }
        ch('F'); name(f.name,true); ch('_');
        if (f.specialization) { ch('T'); ch(typeCode(f.specialization)); }
        for (unsigned i=0;i<f.count;++i) {
            const Var& v=f.params[i];
            if (v.ref) ch(v.readonly?'K':'R');
            ch(typeCode(v.type));
        }
    }
    __device__ char typeCode(unsigned t) {
        return t==Int?'i':t==UInt?'j':t==Float?'f':'d';
    }
    __device__ bool numeric(unsigned t) { return t>Void && t<Record; }
    __device__ bool floating(unsigned t) { return t==Float || t==Double; }
    __device__ bool assignable(unsigned dst,unsigned src) {
        return dst==src || (floating(dst) && numeric(src));
    }
    // The extra floating specializations must not invalidate a previously
    // valid integer template just because its body needs integer operations.
    __device__ void requireInteger(const char* why) {
        if (floating(specialization)) integerOnly=true;
        else fail(why);
    }
    __device__ unsigned scalar() {
        if (take(TK_FLOAT_KW)) return Float;
        if (take(TK_DOUBLE)) return Double;
        if (take(TK_INT_KW)) return Int;
        if (take(TK_UNSIGNED)) { take(TK_INT_KW); return UInt; }
        if (paramName && kind()==TK_IDENT && same(pos+1,paramName)) { ++pos; return specialization; }
        return Void;
    }
    __device__ void typeText(unsigned t) {
        if (t>=Record) { text("struct rec"); num(t); ch(' '); }
        else text(t==Int?"int ":t==UInt?"unsigned ":t==Float?"float ":t==Double?"double ":"void ");
    }
    __device__ unsigned lookupRecord() {
        unsigned saved=pos, scope=ns;
        if (kind()!=TK_IDENT) return 0;
        unsigned id=ident();
        if (take(TK_COLON)) { need(TK_COLON,"expected ::"); scope=id; id=ident(); }
        for (unsigned i=0;i<nrecord;++i)
            if (same(records[i].ns,scope) && same(records[i].name,id)) return Record+i;
        pos=saved;
        return 0;
    }
    __device__ void bind(Var v) {
        if (nlocal==Locals) { fail("too many locals"); return; }
        for (unsigned i=scopeBase;i<nlocal;++i) if (same(locals[i].name,v.name)) fail("duplicate local");
        locals[nlocal++]=v;
    }
    __device__ unsigned node(Op op,unsigned t,uint64_t value=0,unsigned a=0,unsigned b=0) {
        if (nnodes+1>=Nodes || !ok()) { fail("expression arena exhausted"); return 0; }
        Node& n=nodes[++nnodes];
        n.op=op; n.type=t; n.value=value; n.left=a; n.right=b;
        return nnodes;
    }
    __device__ unsigned member(unsigned rec,unsigned id,unsigned object) {
        const Aggregate& r=records[rec-Record];
        for (unsigned i=0;i<r.count;++i) if (same(r.fields[i].name,id)) {
            unsigned x=node(Member,r.fields[i].type,i,object);
            nodes[x].lvalue=true;
            nodes[x].readonly=object ? nodes[object].readonly : funcs[nfunc].readonly;
            return x;
        }
        fail("unknown member");
        return 0;
    }
    __device__ unsigned call(unsigned scope,unsigned id,unsigned object,unsigned spec,unsigned depth) {
        unsigned x=node(Call,Void,0,object);
        Node& n=nodes[x];
        unsigned argc=0;
        if (!take(TK_RPAREN)) {
            do {
                if (argc==Args) { fail("too many arguments"); return 0; }
                n.args[argc++]=expression(0,depth+1);
            } while (take(TK_COMMA));
            need(TK_RPAREN,"expected ')' after arguments");
        }
        unsigned best=0;
        for (unsigned i=0;i<nfunc && ok();++i) {
            const Function& f=funcs[i];
            if (!same(scope,f.ns) || !same(id,f.name) || f.owner!=nodes[object].type ||
                f.count!=argc || (spec && f.specialization!=spec) ||
                (object && nodes[object].readonly && !f.readonly)) continue;
            bool exact=true;
            for (unsigned j=0;j<argc;++j) {
                const Node& a=nodes[n.args[j]];
                Var p=f.params[j];
                if (p.type!=a.type || (p.ref && (!a.lvalue || (!p.readonly && a.readonly)))) exact=false;
            }
            if (!exact) continue;
            unsigned rank=f.specialization?1:2;
            if (rank==best) fail("ambiguous overload");
            if (rank>best) { best=rank; n.value=i; n.type=f.type; }
        }
        if (!best) fail("no exact overload or invalid reference binding");
        return x;
    }
    __device__ unsigned primary(unsigned depth) {
        if (take(TK_LPAREN)) {
            unsigned x=expression(0,depth+1);
            need(TK_RPAREN,"expected ')'");
            return x;
        }
        if (take(TK_BANG)) {
            unsigned x=expression(6,depth+1);
            if (!numeric(nodes[x].type)) fail("expected scalar operand");
            return node(Not,Int,0,x);
        }
        if (take(TK_FLOAT)) {
            if (ts.d_flags[pos-1]&TF_LDOUBLE) fail("long double unsupported");
            unsigned t=ts.d_flags[pos-1]&TF_FLOAT32 ? Float : Double;
            return node(Literal,t,fpBits(t,__longlong_as_double(ts.d_val[pos-1])));
        }
        if (take(TK_MINUS)) {
            unsigned x=expression(6,depth+1);
            if (nodes[x].type!=Int && !floating(nodes[x].type)) fail("expected signed scalar");
            return node(Negate,nodes[x].type,0,x);
        }
        if (take(TK_INT)) {
            uint64_t val=ts.d_val[pos-1];
            bool u=ts.d_flags[pos-1]&TF_UNSIGNED;
            if (val>(u?UINT32_MAX:INT32_MAX) || (ts.d_flags[pos-1]&TF_LLONG)) fail("expected 32-bit literal");
            return node(Literal,u?UInt:Int,unsigned(val));
        }
        unsigned id=ident(), scope=ns;
        if (!ok()) return 0;
        bool qualified=kind()==TK_COLON && pos+1<ts.total_tokens && ts.d_kind[pos+1]==TK_COLON;
        if (qualified) { pos+=2; scope=id; id=ident(); }
        if (!qualified) for (unsigned j=nlocal;j>0;--j) if (same(id,locals[j-1].name)) {
            unsigned i=j-1;
            Var v=locals[i];
            unsigned x=node(Local,v.type,i);
            nodes[x].lvalue=true; nodes[x].readonly=v.readonly;
            if (!take(TK_DOT)) return x;
            if (v.type<Record) { fail("expected object"); return 0; }
            unsigned field=ident();
            if (take(TK_LPAREN)) return call(records[v.type-Record].ns,field,x,0,depth);
            return member(v.type,field,x);
        }
        for (unsigned i=nconstant;i>0;--i) {
            Constant k=constants[i-1];
            if (same(k.name,id) && same(k.ns,scope)) return node(Literal,k.type,k.value);
        }
        unsigned spec=0;
        if (kind()==TK_LT && pos+1<ts.total_tokens &&
            (ts.d_kind[pos+1]==TK_INT_KW || ts.d_kind[pos+1]==TK_UNSIGNED ||
             ts.d_kind[pos+1]==TK_FLOAT_KW || ts.d_kind[pos+1]==TK_DOUBLE)) {
            ++pos; spec=scalar(); need(TK_GT,"expected '>'");
        }
        if (take(TK_LPAREN)) return call(scope,id,0,spec,depth);
        if (owner && !qualified) return member(owner,id,0);
        fail("unknown name");
        return 0;
    }
    __device__ int precedence(unsigned op) {
        if (op==TK_STAR || op==TK_SLASH || op==TK_PERCENT) return 5;
        if (op==TK_PLUS || op==TK_MINUS) return 4;
        if (op>=TK_LT && op<=TK_GE) return 3;
        if (op==TK_EQ || op==TK_NE) return 2;
        if (op==TK_LAND) return 1;
        if (op==TK_LOR) return 0;
        return -1;
    }
    __device__ __noinline__ unsigned expression(int minPrec=0,unsigned depth=0) {
        if (depth>=MaxDepth || !ok()) { fail("expression nesting limit"); return 0; }
        unsigned x=primary(depth);
        while (ok() && precedence(kind())>=minPrec) {
            unsigned op=kind(), tok=++pos;
            unsigned y=expression(precedence(op)+1,depth+1);
            unsigned l=nodes[x].type, r=nodes[y].type;
            if (!numeric(l) || !numeric(r) || (l!=r && !floating(l) && !floating(r)))
                fail("expected compatible scalar operands");
            if (op==TK_PERCENT && (floating(l) || floating(r))) requireInteger("floating remainder unsupported");
            x=node(Binary,precedence(op)<4?Int:(l>r?l:r),tok,x,y);
        }
        if (minPrec==0 && take(TK_QUEST)) {
            unsigned yes=expression(0,depth+1);
            need(TK_COLON,"expected ':' in conditional");
            unsigned no=expression(0,depth+1);
            if (!nodes[x].type || nodes[x].type>=Record || !nodes[yes].type ||
                nodes[yes].type>=Record || nodes[yes].type!=nodes[no].type)
                fail("expected scalar condition and matching branches");
            x=node(Conditional,nodes[yes].type,x,yes,no);
        }
        return x;
    }
    // Normalize single precision at each operation. Hexadecimal output
    // preserves the computed significand through the second lexer pass.
    __device__ uint64_t fpBits(unsigned t,double v) {
        if (t==Float) v=double(float(v));
        if (!isfinite(v)) fail("non-finite floating constant");
        return __double_as_longlong(v);
    }
    __device__ double numberValue(unsigned type,uint64_t bits) {
        if (floating(type)) return __longlong_as_double(bits);
        return type==Int ? double(int(bits)) : double(unsigned(bits));
    }
    __device__ void fpLiteral(unsigned t,uint64_t bits) {
        if (bits>>63) text(t==Float ? "(-1.0f * " : "(-1.0 * ");
        int exp=int((bits>>52)&2047);
        text(exp?"0x1.":"0x0.");
        for (int shift=48;shift>=0;shift-=4) ch("0123456789abcdef"[(bits>>shift)&15]);
        ch('p');
        exp=exp?exp-1023:-1022;
        if (exp<0) { ch('-'); exp=-exp; }
        num(exp);
        if (t==Float) ch('f');
        if (bits>>63) ch(')');
    }
    __device__ __noinline__ void emit(unsigned x,unsigned depth=0) {
        if (!ok() || depth>=MaxDepth) { fail("expression tree too deep"); return; }
        const Node& n=nodes[x];
        switch (n.op) {
        case Literal:
            if (floating(n.type)) fpLiteral(n.type,n.value);
            else if (n.type==Int && n.value>INT32_MAX) {
                if (n.value==0x80000000u) text("(-2147483647-1)");
                else { text("(-"); num(0u-n.value); ch(')'); }
            } else { num(n.value); if (n.type==UInt) ch('u'); }
            break;
        case Local:
            if (locals[n.value].ref) text("(*");
            ch('v'); num(n.value);
            if (locals[n.value].ref) ch(')');
            break;
        case Member:
            if (n.left) { emit(n.left,depth+1); ch('.'); }
            else text("self->");
            ch('f'); num(n.value);
            break;
        case Call: {
            const Function& f=funcs[n.value];
            symbol(f); ch('(');
            if (n.left) { ch('&'); emit(n.left,depth+1); }
            for (unsigned i=0;i<f.count;++i) {
                if (i || n.left) ch(',');
                if (f.params[i].ref) ch('&');
                emit(n.args[i],depth+1);
            }
            ch(')');
            break;
        }
        case Not:
            text("(!"); emit(n.left,depth+1); ch(')');
            break;
        case Negate:
            // The C backend lowers unary minus as 0-x, losing negative zero.
            // Multiplication by -1 preserves the sign of a zero operand.
            text(n.type==Float?"(-1.0f * ":n.type==Double?"(-1.0 * ":"(- ");
            emit(n.left,depth+1); ch(')');
            break;
        case Conditional:
            ch('('); emit(n.value,depth+1); text(" ? "); emit(n.left,depth+1);
            text(" : "); emit(n.right,depth+1); ch(')');
            break;
        case Binary:
            ch('('); emit(n.left,depth+1); ch(' '); name(n.value); ch(' ');
            emit(n.right,depth+1); ch(')');
            break;
        }
    }

    // constexpr functions in this subset consist of one return expression.
    // Keep their trees so calls can be evaluated with a fresh parameter frame.
    __device__ __noinline__ uint64_t evaluate(unsigned x,const uint64_t* env=nullptr,unsigned depth=0) {
        if (!ok() || depth>=MaxDepth || ++budget>4096) { fail("constexpr evaluation limit"); return 0; }
        const Node& n=nodes[x];
        if (n.op==Literal) return n.value;
        if (n.op==Local && env && n.value<Args) return env[n.value];
        if (n.op==Call && funcs[n.value].constant) {
            const Function& f=funcs[n.value];
            uint64_t values[Args];
            for (unsigned i=0;i<f.count;++i) values[i]=evaluate(n.args[i],env,depth+1);
            return evaluate(f.body,values,depth+1);
        }
        if (n.op==Conditional) {
            unsigned branch=numberValue(nodes[n.value].type,evaluate(n.value,env,depth+1))!=0 ? n.left : n.right;
            return evaluate(branch,env,depth+1);
        }
        if (n.op!=Binary && n.op!=Negate && n.op!=Not) { fail("not a constant expression"); return 0; }
        uint64_t lhs=evaluate(n.left,env,depth+1);
        unsigned lt=nodes[n.left].type, rt=nodes[n.right].type;
        double left=numberValue(lt,lhs);
        if (n.op==Not) return left==0;
        if (n.op==Negate) {
            if (floating(lt)) return fpBits(lt,-left);
            if (lhs==0x80000000u) fail("constexpr overflow");
            return 0u-unsigned(lhs);
        }
        unsigned op=ts.d_kind[n.value-1];
        if (op==TK_LAND && left==0) return 0;
        if (op==TK_LOR && left!=0) return 1;
        uint64_t rhs=evaluate(n.right,env,depth+1);
        if (op==TK_LAND || op==TK_LOR) return numberValue(rt,rhs)!=0;
        if (floating(lt) || floating(rt)) {
            double right=numberValue(rt,rhs);
            if (lt!=Double && rt!=Double) { left=float(left); right=float(right); }
            if (op==TK_SLASH && right==0) { fail("invalid constexpr division"); return 0; }
            if (n.type==Int) return op==TK_LT?left<right:op==TK_LE?left<=right:op==TK_GT?left>right:
                op==TK_GE?left>=right:op==TK_EQ?left==right:left!=right;
            return fpBits(n.type,op==TK_PLUS?left+right:op==TK_MINUS?left-right:
                          op==TK_STAR?left*right:left/right);
        }
        unsigned l=unsigned(lhs), r=unsigned(rhs);
        bool u=lt==UInt;
        if ((op==TK_SLASH || op==TK_PERCENT) && (!r || (!u && l==0x80000000u && r==UINT32_MAX))) {
            fail("invalid constexpr division"); return 0;
        }
        if (u && op==TK_STAR) return l*r;
        long long a=u?(long long)l:int(l), b=u?(long long)r:int(r);
        long long v=op==TK_PLUS?a+b:op==TK_MINUS?a-b:op==TK_STAR?a*b:op==TK_SLASH?a/b:
            op==TK_PERCENT?a%b:op==TK_LT?a<b:op==TK_LE?a<=b:op==TK_GT?a>b:
            op==TK_GE?a>=b:op==TK_EQ?a==b:a!=b;
        if (!u && (v<INT32_MIN || v>INT32_MAX)) fail("constexpr overflow");
        return unsigned(v);
    }
    __device__ void constant(unsigned type,unsigned id) {
        if (nconstant==Locals || !type || type>=Record) { fail("invalid constexpr declaration"); return; }
        for (unsigned i=0;i<nlocal;++i)
            if (same(locals[i].name,id)) fail("duplicate local");
        for (unsigned i=0;i<nconstant;++i)
            if (same(constants[i].name,id) && same(constants[i].ns,ns)) fail("duplicate constant");
        need(TK_ASSIGN,"expected constexpr initializer");
        unsigned x=expression();
        need(TK_SEMI,"expected ';'");
        if (nodes[x].type!=type) fail("constexpr type mismatch");
        budget=0;
        uint64_t value=evaluate(x);
        constants[nconstant++]={ns,id,type,value};
    }
    __device__ void simple() {
        bool ce=match("constexpr"), ro=take(TK_CONST);
        unsigned t=scalar();
        if (!t) t=lookupRecord();
        if (t) {
            bool ref=take(TK_AMP);
            unsigned id=ident();
            if (ce && !ref) { constant(t,id); ch(';'); return; }
            if (ce || (ref && t>=Record)) { fail("unsupported reference type"); return; }
            typeText(t); if (ref) ch('*');
            ch('v'); num(nlocal);
            if (t>=Record) {
                take(TK_ASSIGN);
                need(TK_LBRACE,"expected aggregate initializer");
                text("={");
                const Aggregate& r=records[t-Record];
                for (unsigned i=0;i<r.count && ok();++i) {
                    if (i) { need(TK_COMMA,"missing field initializer"); ch(','); }
                    unsigned a=expression();
                    if (!assignable(r.fields[i].type,nodes[a].type)) fail("field type mismatch");
                    emit(a);
                }
                need(TK_RBRACE,"expected '}'"); ch('}');
            } else {
                need(TK_ASSIGN,"expected initializer");
                unsigned a=expression();
                if (!assignable(t,nodes[a].type) || (ref && nodes[a].type!=t)) fail("initializer type mismatch");
                if (ref && (!nodes[a].lvalue || (!ro && nodes[a].readonly))) fail("invalid reference binding");
                ch('='); if (ref) ch('&'); emit(a);
            }
            bind({id,t,ref,ro});
        } else {
            if (ce || ro) { fail("expected declaration"); return; }
            update();
        }
        need(TK_SEMI,"expected ';' after statement"); text(";\n");
    }
    __device__ void update() {
        unsigned prefix=0;
        if (kind()==TK_INC || kind()==TK_DEC) prefix=++pos;
        unsigned a=expression();
        const Node& lhs=nodes[a];
        unsigned op=kind();
        if (!prefix && lhs.op==Call && (op==TK_SEMI || op==TK_RPAREN)) { emit(a); return; }
        if (!lhs.lvalue || lhs.readonly || !numeric(lhs.type)) {
            fail("not a writable scalar"); return;
        }
        if (prefix) { name(prefix); emit(a); return; }
        emit(a);
        if (op==TK_INC || op==TK_DEC) { name(++pos); return; }
        if (op<TK_ASSIGN || op>TK_SUB_ASSIGN) { fail("expected assignment or update"); return; }
        name(++pos);
        unsigned b=expression();
        if (op==TK_MOD_ASSIGN && floating(lhs.type)) requireInteger("floating remainder unsupported");
        if (!assignable(lhs.type,nodes[b].type)) fail("assignment type mismatch");
        emit(b);
    }
    __device__ void condition() {
        unsigned x=expression();
        if (!numeric(nodes[x].type)) fail("expected scalar condition");
        emit(x);
    }
    __device__ void test() {
        need(TK_LPAREN,"expected '(' before condition");
        ch('('); condition(); ch(')');
        need(TK_RPAREN,"expected ')' after condition");
    }
    __device__ void returnValue() {
        Function& f=funcs[nfunc];
        text("return ");
        if (f.type) {
            f.body=expression();
            unsigned t=nodes[f.body].type;
            if (!assignable(f.type,t) || (f.constant && t!=f.type)) fail("return type mismatch");
            emit(f.body);
        }
        need(TK_SEMI,"expected ';' after return"); text(";\n");
    }
    // Give unbraced control bodies their own scope as well. Explicit braces
    // in the output also preserve the association of a dangling else.
    __device__ __noinline__ bool body(unsigned depth) {
        unsigned saved=nlocal, constantsBefore=nconstant, base=scopeBase;
        scopeBase=nlocal;
        text("{\n");
        bool returns=false;
        if (take(TK_LBRACE)) {
            while (ok() && kind()!=TK_RBRACE && kind()!=TK_EOF)
                returns=statement(depth+1) || returns;
            need(TK_RBRACE,"expected end of block");
        } else returns=statement(depth+1);
        text("}\n");
        nlocal=saved; nconstant=constantsBefore; scopeBase=base;
        return returns;
    }
    __device__ bool selection(unsigned depth) {
        need(TK_LPAREN,"expected '(' after switch");
        unsigned x=expression();
        if (nodes[x].type!=Int && nodes[x].type!=UInt) requireInteger("switch requires integer");
        text("switch("); emit(x); text("){\n");
        need(TK_RPAREN,"expected ')' after switch");
        need(TK_LBRACE,"expected switch body");
        unsigned start=ncase;
        bool fallback=false, label=false, returns=false;
        unsigned priorBreaks=breaks;
        ++switches;
        while (ok() && kind()!=TK_RBRACE && kind()!=TK_EOF) {
            if (take(TK_CASE)) {
                unsigned key=expression();
                if (nodes[key].type!=nodes[x].type && !integerOnly) fail("case type mismatch");
                budget=0;
                unsigned value=unsigned(evaluate(key));
                if (ncase>=128) { fail("case limit"); break; }
                for (unsigned i=start;i<ncase;++i) if (cases[i]==value) fail("duplicate case");
                cases[ncase++]=value;
                text("case "); emit(node(Literal,nodes[x].type,value)); text(":\n");
            } else if (take(TK_DEFAULT)) {
                if (fallback) fail("duplicate default");
                fallback=true; text("default:\n");
            } else {
                if (!label) { fail("expected case or default"); break; }
                unsigned saved=nlocal, before=nconstant;
                returns=statement(depth+1) || returns;
                if (saved!=nlocal || before!=nconstant) fail("use braces around case declarations");
                continue;
            }
            returns=false; label=true; need(TK_COLON,"expected ':' after label");
        }
        need(TK_RBRACE,"expected end of switch"); text("}\n");
        --switches; ncase=start;
        // Without a break, earlier labels either return or fall through.
        return fallback && returns && breaks==priorBreaks;
    }
    __device__ __noinline__ bool statement(unsigned depth) {
        if (!ok() || depth>=MaxDepth) { fail("statement nesting limit"); return false; }
        if (take(TK_SEMI)) { ch(';'); return false; }
        if (kind()==TK_LBRACE) return body(depth);
        if (take(TK_RETURN)) { returnValue(); return true; }
        if (take(TK_IF)) {
            text("if"); test();
            bool yes=body(depth);
            if (!take(TK_ELSE)) return false;
            text("else ");
            return body(depth) && yes;
        }
        if (take(TK_FOR)) {
            unsigned saved=nlocal, constantsBefore=nconstant, base=scopeBase;
            scopeBase=nlocal;
            need(TK_LPAREN,"expected '(' after for"); text("for(");
            if (take(TK_SEMI)) ch(';'); else simple();
            if (kind()!=TK_SEMI) condition();
            need(TK_SEMI,"expected ';' after for condition"); ch(';');
            if (kind()!=TK_RPAREN) update();
            need(TK_RPAREN,"expected ')' after for update"); ch(')');
            ++loops; body(depth); --loops;
            nlocal=saved; nconstant=constantsBefore; scopeBase=base;
        } else if (take(TK_WHILE)) {
            text("while"); test();
            ++loops; body(depth); --loops;
        } else if (take(TK_DO)) {
            text("do ");
            ++loops; body(depth); --loops;
            need(TK_WHILE,"expected while after do"); text("while"); test();
            need(TK_SEMI,"expected ';' after do-while"); text(";\n");
        } else if (take(TK_SWITCH)) return selection(depth);
        else if (kind()==TK_BREAK || kind()==TK_CONTINUE) {
            if (kind()==TK_BREAK) ++breaks;
            if (!loops && (kind()==TK_CONTINUE || !switches)) fail("invalid jump outside loop or switch");
            name(++pos); need(TK_SEMI,"expected ';' after jump"); text(";\n");
        } else simple();
        return false;
    }
    __device__ void function(unsigned type,unsigned id,bool ce,bool cLink) {
        if (nfunc>=Functions) { fail("too many definitions"); return; }
        Function& f=funcs[nfunc];
        f.ns=ns; f.owner=owner; f.type=type; f.name=id; f.constant=ce;
        f.specialization=specialization;
        bool mainFn=!ns && !owner && word(id,"main");
        f.cLink=cLink || mainFn;
        if ((ce && (!type || owner)) || (f.cLink && (owner || specialization))) fail("invalid function qualifiers");
        unsigned saved=nconstant;
        nlocal=0;
        if (take(TK_VOID)) need(TK_RPAREN,"expected ')'");
        else if (!take(TK_RPAREN)) {
            do {
                if (f.count==Args) { fail("too many parameters"); return; }
                bool ro=take(TK_CONST);
                unsigned t=scalar();
                bool ref=take(TK_AMP);
                if (!t || (ref && ce)) { fail("expected scalar parameter"); return; }
                Var v{ident(),t,ref,ro};
                f.params[f.count++]=v;
                bind(v);
            } while (take(TK_COMMA));
            need(TK_RPAREN,"expected ')' after parameters");
        }
        if (cLink && id && ts.d_len[id-1]>=5) {
            const char* p=ts.d_src+ts.d_off[id-1];
            if (p[0]=='g' && p[1]=='c' && p[2]=='p' && p[3]=='p' && p[4]=='_')
                fail("reserved C linkage prefix");
        }
        if (mainFn && (type!=Int || f.count)) fail("expected int main()");
        f.readonly=owner && take(TK_CONST);
        for (unsigned i=0;i<nfunc;++i) {
            const Function& g=funcs[i];
            if (!same(g.name,id)) continue;
            if (g.cLink && f.cLink) fail("duplicate C linkage name");
            if (!same(g.ns,ns) || g.owner!=owner || g.specialization!=specialization || f.count!=g.count) continue;
            bool duplicate=true;
            for (unsigned j=0;j<f.count;++j) {
                Var a=f.params[j], b=g.params[j];
                if (a.type!=b.type || a.ref!=b.ref || (a.ref && a.readonly!=b.readonly)) duplicate=false;
            }
            if (duplicate) fail("duplicate overload");
        }
        need(TK_LBRACE,"expected function body");
        typeText(type); symbol(f); ch('(');
        if (owner) { typeText(owner); text("*self"); }
        for (unsigned i=0;i<f.count;++i) {
            if (i || owner) ch(',');
            typeText(locals[i].type);
            if (locals[i].ref) ch('*');
            ch('v'); num(i);
        }
        if (!owner && !f.count) text("void");
        text("){\n");
        if (ce) {
            need(TK_RETURN,"constexpr function requires a single return");
            if (ok()) returnValue();
        } else {
            bool returns=false;
            while (ok() && kind()!=TK_RBRACE && kind()!=TK_EOF)
                returns=statement(0) || returns;
            if (type && !returns) fail("missing return on a control path");
        }
        need(TK_RBRACE,"expected end of function"); text("}\n");
        ++nfunc; nlocal=0; nconstant=saved;
    }
    __device__ void aggregate(bool isClass) {
        if (nrecord==Records) { fail("too many aggregate types"); return; }
        unsigned id=ident();
        for (unsigned i=0;i<nrecord;++i)
            if (same(ns,records[i].ns) && same(id,records[i].name)) fail("duplicate aggregate");
        owner=Record+nrecord;
        Aggregate& r=records[nrecord++];
        r.ns=ns; r.name=id;
        need(TK_LBRACE,"expected '{' after aggregate name");
        if (isClass && !word(pos+1,"public")) fail("only public aggregates are supported");
        typeText(owner); text("{\n");
        bool methods=false;
        while (ok() && !take(TK_RBRACE)) {
            if (match("public")) { need(TK_COLON,"expected public:"); continue; }
            bool isVoid=take(TK_VOID);
            unsigned t=isVoid?Void:scalar();
            if (!isVoid && !t) { fail("expected field or method"); return; }
            unsigned field=ident();
            if (take(TK_LPAREN)) {
                if (!methods) text("};\n");
                methods=true;
                function(t,field,false,false);
            } else {
                if (methods || !t || r.count==Fields) { fail("expected scalar fields before methods"); return; }
                for (unsigned i=0;i<r.count;++i)
                    if (same(r.fields[i].name,field)) fail("duplicate field");
                need(TK_SEMI,"expected ';' after field");
                typeText(t); ch('f'); num(r.count); text(";\n");
                r.fields[r.count++]={field,t,false,false};
            }
        }
        if (!r.count) fail("empty aggregates unsupported");
        if (!methods) text("};\n");
        need(TK_SEMI,"expected ';' after aggregate");
        owner=0;
    }
    __device__ void definition(bool cLink) {
        bool ce=match("constexpr");
        unsigned t=Void;
        if (!take(TK_VOID)) {
            t=scalar();
            if (!t) { fail("expected scalar or void definition"); return; }
        }
        unsigned id=ident();
        if (take(TK_LPAREN)) function(t,id,ce,cLink);
        else if (ce && !cLink && !specialization) constant(t,id);
        else fail("expected function definition");
    }
    __device__ void run() {
        while (ok() && kind()!=TK_EOF) {
            if (take(TK_SEMI)) continue;
            if (match("namespace")) {
                if (ns) { fail("nested namespace unsupported"); break; }
                ns=ident(); need(TK_LBRACE,"expected namespace body");
            } else if (ns && take(TK_RBRACE)) ns=0;
            else if (take(TK_STRUCT)) aggregate(false);
            else if (match("class")) aggregate(true);
            else if (match("template")) {
                need(TK_LT,"expected template parameter");
                if (!match("typename") && !match("class")) fail("expected type parameter");
                paramName=ident(); need(TK_GT,"expected single template type parameter");
                unsigned start=pos;
                // The scalar set is finite. Eager specialization
                // keeps generated definitions ahead of every use.
                for (unsigned t=Int;t<=Double && ok();++t) {
                    unsigned before=result.size, count=nfunc;
                    integerOnly=false;
                    pos=start; specialization=t; definition(false);
                    if (integerOnly && ok()) {
                        result.size=before;
                        nfunc=count;
                        funcs[count]=Function{};
                    }
                    integerOnly=false;
                }
                paramName=specialization=0;
            } else {
                bool cLink=take(TK_EXTERN);
                if (cLink && !match("\"C\"")) fail("expected extern C linkage");
                definition(cLink);
            }
        }
        if (ns) fail("unterminated namespace");
        if (!nfunc) fail("expected function definitions");
        ch('\0');
    }
};

static __global__ void lower(TokenStreamSoA ts,Parser* parser) {
    parser->ts=ts;
    parser->run();
}
} // namespace gpucc_cpp
