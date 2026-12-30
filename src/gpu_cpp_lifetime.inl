// Inline public special members and scalar exceptions for the bounded C++ pass.
    __device__ bool managed(unsigned t) {
        return record(t) && (records[t-Record].constructed || records[t-Record].destructor);
    }
    __device__ void initializers() {
        unsigned values[Fields]={};
        const Aggregate& r=records[owner-Record];
        do {
            unsigned id=ident(), i=0;
            while (i<r.count && !same(id,r.fields[i].name)) ++i;
            if (i==r.count || values[i]) { fail("unknown or duplicate initializer"); return; }
            bool brace=take(TK_LBRACE);
            if (!brace) need(TK_LPAREN,"expected member initializer");
            unsigned end=brace?TK_RBRACE:TK_RPAREN;
            unsigned t=r.fields[i].type;
            if (take(end)) values[i]=node(Literal,t,0);
            else {
                values[i]=convert(t,expression());
                need(end,"expected end of initializer");
            }
        } while (take(TK_COMMA));
        // C++ initializes members in declaration order.
        for (unsigned i=0;i<r.count;++i) if (values[i]) {
            text("self->f"); num(i); ch('='); emit(values[i]); text(";\n");
        }
    }
    __device__ void construct(unsigned t) {
        const Aggregate& r=records[t-Record];
        if (!r.constructed) {
            take(TK_ASSIGN);
            if (kind()==TK_LBRACE) { ch('='); aggregateInit(t,false); }
            return;
        }
        unsigned close=take(TK_LPAREN)?TK_RPAREN:take(TK_LBRACE)?TK_RBRACE:TK_SEMI;
        if (nlocal==Locals) { fail("too many locals"); return; }
        locals[nlocal]=Var{};
        unsigned obj=node(Local,t,nlocal);
        unsigned x=call(r.ns,r.name,obj,0,0,close);
        text(";\n"); if (!prepare(x,result.size)) emit(x);
    }

    // A handler owns a payload and a lexical clean-up boundary. A double
    // represents every supported 32-bit integer and floating scalar exactly.
    struct Handler { unsigned id, base; };
    Handler handler;
    unsigned caught, serial, checkedCall;
    bool exceptions;
    __device__ void payload(unsigned id) { text("gcpp_ex"); num(id); }
    __device__ void propagate(unsigned src) {
        if (handler.id) {
            if (handler.id!=src) {
                payload(handler.id); text(".tag="); payload(src); text(".tag;");
                payload(handler.id); text(".value="); payload(src); text(".value;");
            }
            cleanup(handler.base);
            text("goto gcpp_catch"); num(handler.id); text(";\n");
        } else {
            Function& f=funcs[nfunc];
            cleanup(0);
            if (f.cLink || f.dtor) { heap=true; text("abort();\n"); }
            else {
                f.escaping=true;
                text("gcpp_err->tag="); payload(src); text(".tag;");
                text("gcpp_err->value="); payload(src); text(".value;");
            }
            text(f.type?"return 0;\n":"return;\n");
        }
    }
    __device__ unsigned newPayload() {
        exceptions=true;
        unsigned id=++serial;
        text("struct gcpp_exception "); payload(id); text("={0};\n");
        return id;
    }
    __device__ void raiseException() {
        if (take(TK_SEMI)) {
            if (!caught) { fail("rethrow outside catch"); return; }
            propagate(caught); return;
        }
        unsigned x=expression(), t=nodes[x].type;
        if (!numeric(t)) { fail("expected scalar exception"); return; }
        need(TK_SEMI,"expected ';' after throw");
        unsigned id=handler.id?handler.id:newPayload();
        payload(id); text(".value=(double)("); emit(x); text(");");
        payload(id); text(".tag="); num(t); text(";\n");
        propagate(id);
    }
    __device__ __noinline__ bool tryBlock(unsigned depth) {
        Handler outer=handler;
        unsigned saved=caught;
        text("{\n");
        unsigned id=newPayload();
        handler={id,nlocal};
        if (kind()!=TK_LBRACE) { fail("expected try block"); return false; }
        bool returns=body(depth);
        handler=outer;
        text("goto gcpp_done"); num(id); text(";\ngcpp_catch"); num(id); text(":;\n");
        if (!word(pos+1,"catch")) { fail("expected catch"); return false; }
        bool all=false;
        unsigned seen=0;
        while (ok() && match("catch")) {
            if (all) { fail("catch-all must be last"); return false; }
            need(TK_LPAREN,"expected catch parameter");
            unsigned base=scopeBase, before=nlocal;
            scopeBase=nlocal;
            all=take(TK_ELLIPSIS);
            if (!all) {
                bool ro=take(TK_CONST);
                unsigned t=scalar();
                if (!numeric(t) || (seen&(1u<<t))) { fail("invalid or duplicate catch type"); return false; }
                seen|=1u<<t;
                if (take(TK_AMP) && !ro) { fail("only const catch references supported"); return false; }
                text("if("); payload(id); text(".tag=="); num(t); text("){\n");
                if (kind()==TK_IDENT) {
                    unsigned nameId=ident();
                    typeText(t); localName(nlocal); text("=("); typeText(t); ch(')');
                    payload(id); text(".value;\n"); bind({nameId,t,false,ro});
                }
            } else text("{\n");
            need(TK_RPAREN,"expected ')' after catch");
            if (kind()!=TK_LBRACE) { fail("expected catch block"); return false; }
            caught=id;
            returns=body(depth) && returns;
            caught=saved;
            nlocal=before; scopeBase=base;
            text("goto gcpp_done"); num(id); text(";}\n");
        }
        if (!all) propagate(id);
        text("gcpp_done"); num(id); text(":;}\n");
        return returns;
    }
    // Insert a private trailing error parameter only if an exception can
    // escape. Public C entry points keep their original calling convention.
    __device__ void errorParameter(unsigned at,bool hasArgs) {
        const char* p=hasArgs?",struct gcpp_exception* gcpp_err":"struct gcpp_exception* gcpp_err";
        unsigned n=0;
        while (p[n]) ++n;
        unsigned old=hasArgs?0:4;
        if (result.size+n>=sizeof(out)) { fail("exception signature overflow"); return; }
        for (unsigned i=result.size;i>at+old;--i) out[i-1+n-old]=out[i-1];
        for (unsigned i=0;i<n;++i) out[at+i]=p[i];
        result.size+=n-old;
    }

    __device__ void reverseOutput(unsigned a,unsigned b) {
        while (a<b) {
            char c=out[a]; out[a++]=out[--b]; out[b]=c;
        }
    }
    // Evaluate a throwing call before committing the initializer, assignment
    // or return. Restrict this to whole expressions to preserve short circuits.
    __device__ bool prepare(unsigned x,unsigned start) {
        while (nodes[x].op==Convert) x=nodes[x].left;
        Node& n=nodes[x];
        if (!ok() || n.op!=Call || !funcs[n.value].escaping) return false;
        if (start==~0u) { fail("throwing call in loop header"); return false; }
        unsigned middle=result.size, id=newPayload();
        if (n.type) { typeText(n.type); text("gcpp_ret"); num(id); ch('='); }
        checkedCall=x;
        emit(x);
        checkedCall=0;
        text(";\nif("); payload(id); text(".tag){\n");
        propagate(id);
        text("}\n");
        reverseOutput(start,middle);
        reverseOutput(middle,result.size);
        reverseOutput(start,result.size);
        n.op=Temporary; n.value=id;
        return true;
    }
