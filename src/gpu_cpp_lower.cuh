#pragma once
#include "common.cuh"

// A single translation unit owns a bounded device arena. Declarations are
// visible in source order. The ordinary parallel C pipeline consumes the result.
namespace gpucc_cpp {
constexpr unsigned Args=8, Functions=128, Locals=64, Records=32, Fields=16;
constexpr unsigned Nodes=4096, MaxDepth=16;
enum : unsigned { Void, Int, UInt, Record };
struct Result { unsigned size, at; char error[112]; };
struct Var { unsigned name, type; bool ref, readonly; };
struct Aggregate { unsigned ns, name, count; Var fields[Fields]; };
struct Function {
    unsigned ns, owner, name, type, specialization, count, body;
    bool cLink, constant, readonly;
    Var params[Args];
};
struct Constant { unsigned ns,name,type,value; };
enum Op { Literal, Local, Member, Call, Negate, Binary, Conditional };
struct Node {
    Op op;
    unsigned type, value, left, right, args[Args];
    bool lvalue, readonly;
};

struct Parser {
    Result result;
    TokenStreamSoA ts;
    unsigned pos, ns, owner, paramName, specialization;
    unsigned nfunc, nlocal, nrecord, nconstant, nnodes, budget;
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
        if (f.specialization) { ch('T'); ch(f.specialization==Int?'i':'j'); }
        for (unsigned i=0;i<f.count;++i) {
            const Var& v=f.params[i];
            if (v.ref) ch(v.readonly?'K':'R');
            ch(v.type==Int?'i':'j');
        }
    }
    __device__ unsigned scalar() {
        if (take(TK_INT_KW)) return Int;
        if (take(TK_UNSIGNED)) { take(TK_INT_KW); return UInt; }
        if (paramName && kind()==TK_IDENT && same(pos+1,paramName)) { ++pos; return specialization; }
        return Void;
    }
    __device__ void typeText(unsigned t) {
        if (t>=Record) { text("struct rec"); num(t); ch(' '); }
        else text(t==Int?"int ":t==UInt?"unsigned ":"void ");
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
        for (unsigned i=0;i<nlocal;++i) if (same(locals[i].name,v.name)) fail("duplicate local");
        locals[nlocal++]=v;
    }
    __device__ unsigned node(Op op,unsigned t,unsigned value=0,unsigned a=0,unsigned b=0) {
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
        if (take(TK_MINUS)) {
            unsigned x=expression(4,depth+1);
            if (nodes[x].type!=Int) fail("expected signed integer");
            return node(Negate,Int,0,x);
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
        if (!qualified) for (unsigned i=0;i<nlocal;++i) if (same(id,locals[i].name)) {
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
            (ts.d_kind[pos+1]==TK_INT_KW || ts.d_kind[pos+1]==TK_UNSIGNED)) {
            ++pos; spec=scalar(); need(TK_GT,"expected '>'");
        }
        if (take(TK_LPAREN)) return call(scope,id,0,spec,depth);
        if (owner && !qualified) return member(owner,id,0);
        fail("unknown name");
        return 0;
    }
    __device__ int precedence(unsigned op) {
        if (op==TK_STAR || op==TK_SLASH || op==TK_PERCENT) return 3;
        if (op==TK_PLUS || op==TK_MINUS) return 2;
        if (op>=TK_LT && op<=TK_GE) return 1;
        if (op==TK_EQ || op==TK_NE) return 0;
        return -1;
    }
    __device__ __noinline__ unsigned expression(int minPrec=0,unsigned depth=0) {
        if (depth>=MaxDepth || !ok()) { fail("expression nesting limit"); return 0; }
        unsigned x=primary(depth);
        while (ok() && precedence(kind())>=minPrec) {
            unsigned op=kind(), tok=++pos;
            unsigned y=expression(precedence(op)+1,depth+1);
            unsigned t=nodes[x].type;
            if (!t || t>=Record || t!=nodes[y].type) fail("expected matching integer operands");
            x=node(Binary,precedence(op)<2?Int:t,tok,x,y);
        }
        if (minPrec==0 && take(TK_QUEST)) {
            unsigned yes=expression(0,depth+1);
            need(TK_COLON,"expected ':' in conditional");
            unsigned no=expression(0,depth+1);
            if (!nodes[x].type || nodes[x].type>=Record || !nodes[yes].type ||
                nodes[yes].type>=Record || nodes[yes].type!=nodes[no].type)
                fail("expected integer condition and matching branches");
            x=node(Conditional,nodes[yes].type,x,yes,no);
        }
        return x;
    }
    __device__ __noinline__ void emit(unsigned x,unsigned depth=0) {
        if (!ok() || depth>=MaxDepth) { fail("expression tree too deep"); return; }
        const Node& n=nodes[x];
        switch (n.op) {
        case Literal:
            if (n.type==Int && n.value>INT32_MAX) {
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
        case Negate:
            text("(- "); emit(n.left,depth+1); ch(')');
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
    __device__ __noinline__ unsigned evaluate(unsigned x,const unsigned* env=nullptr,unsigned depth=0) {
        if (!ok() || depth>=MaxDepth || ++budget>4096) { fail("constexpr evaluation limit"); return 0; }
        const Node& n=nodes[x];
        if (n.op==Literal) return n.value;
        if (n.op==Local && env && n.value<Args) return env[n.value];
        if (n.op==Call && funcs[n.value].constant) {
            const Function& f=funcs[n.value];
            unsigned values[Args];
            for (unsigned i=0;i<f.count;++i) values[i]=evaluate(n.args[i],env,depth+1);
            return evaluate(f.body,values,depth+1);
        }
        if (n.op==Conditional) {
            unsigned branch=evaluate(n.value,env,depth+1) ? n.left : n.right;
            return evaluate(branch,env,depth+1);
        }
        if (n.op!=Binary && n.op!=Negate) { fail("not a constant expression"); return 0; }
        unsigned l=evaluate(n.left,env,depth+1);
        if (n.op==Negate) {
            if (l==0x80000000u) fail("constexpr overflow");
            return 0u-l;
        }
        unsigned r=evaluate(n.right,env,depth+1), op=ts.d_kind[n.value-1];
        bool u=nodes[n.left].type==UInt;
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
        unsigned value=evaluate(x);
        constants[nconstant++]={ns,id,type,value};
    }
    __device__ void statement() {
        bool ce=match("constexpr"), ro=take(TK_CONST);
        unsigned t=scalar();
        if (!t) t=lookupRecord();
        if (t) {
            bool ref=take(TK_AMP);
            unsigned id=ident();
            if (ce && !ref) { constant(t,id); return; }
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
                    if (nodes[a].type!=r.fields[i].type) fail("field type mismatch");
                    emit(a);
                }
                need(TK_RBRACE,"expected '}'"); ch('}');
            } else {
                need(TK_ASSIGN,"expected initializer");
                unsigned a=expression();
                if (nodes[a].type!=t) fail("initializer type mismatch");
                if (ref && (!nodes[a].lvalue || (!ro && nodes[a].readonly))) fail("invalid reference binding");
                ch('='); if (ref) ch('&'); emit(a);
            }
            bind({id,t,ref,ro});
        } else {
            if (ce || ro) { fail("expected declaration"); return; }
            unsigned a=expression();
            emit(a);
            if (kind()==TK_ASSIGN || kind()==TK_ADD_ASSIGN || kind()==TK_SUB_ASSIGN) {
                if (!nodes[a].lvalue || nodes[a].readonly || nodes[a].type>=Record) fail("not a writable scalar");
                name(++pos);
                unsigned b=expression();
                if (nodes[b].type!=nodes[a].type) fail("assignment type mismatch");
                emit(b);
            } else if (nodes[a].op!=Call) fail("expected assignment or call");
        }
        need(TK_SEMI,"expected ';' after statement"); text(";\n");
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
                if (!t || (ref && ce)) { fail("expected integer parameter"); return; }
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
        while (ok() && !ce && kind()!=TK_RETURN && kind()!=TK_RBRACE) statement();
        if (take(TK_RETURN)) {
            text("return ");
            if (type) {
                f.body=expression();
                if (nodes[f.body].type!=type) fail("return type mismatch");
                emit(f.body);
            }
            need(TK_SEMI,"expected ';' after return"); text(";\n");
        } else if (type) fail("expected final return");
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
                if (methods || !t || r.count==Fields) { fail("expected integer fields before methods"); return; }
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
            if (!t) { fail("expected int, unsigned or void definition"); return; }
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
                // Only two concrete scalar types exist. Eager specialization
                // keeps generated definitions ahead of every use.
                for (unsigned t=Int;t<=UInt && ok();++t) {
                    pos=start; specialization=t; definition(false);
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
