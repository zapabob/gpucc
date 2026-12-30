// Discover concrete type-ids in the token stream before emitting any callers.
// Keep specializations in source order so their layouts precede every use.
    __device__ unsigned argumentType() {
        unsigned t=scalar();
        if (t) return t;
        if (kind()==TK_IDENT) for (unsigned i=0;i<nrecord;++i) {
            const Aggregate& r=records[i];
            if (!r.arguments && same(r.name,pos+1) && (!r.ns || same(r.ns,ns))) {
                ++pos; return Record+i;
            }
        }
        return 0;
    }
    __device__ void classInstances(bool cls,unsigned start) {
        unsigned id=ident(), body=pos;
        while (ok() && kind()!=TK_LBRACE && kind()!=TK_EOF && kind()!=TK_SEMI) ++pos;
        need(TK_LBRACE,"expected class template body");
        unsigned depth=1;
        while (ok() && depth && kind()!=TK_EOF) {
            if (take(TK_LBRACE)) ++depth;
            else if (take(TK_RBRACE)) --depth;
            else ++pos;
        }
        if (depth || pos==body) { fail("unterminated class template"); return; }
        need(TK_SEMI,"expected ';' after class template");
        unsigned end=pos, initial=nrecord;
        for (unsigned i=end;i+3<ts.total_tokens && ok();++i) {
            if (ts.d_kind[i+1]!=TK_LT || !same(i+1,id)) continue;
            pos=i+2;
            specialization=0;
            unsigned a=argumentType(), b=0;
            if (!a) continue;
            if (take(TK_COMMA)) { b=argumentType(); if (!b) continue; }
            if (kind()!=TK_GT) continue;
            if (bool(paramSecond)!=bool(b)) { fail("class template arity mismatch"); return; }
            specialization=a|(b<<8);
            bool seen=false;
            for (unsigned j=initial;j<nrecord;++j) if (records[j].arguments==specialization) seen=true;
            if (!seen) { pos=start; aggregate(cls); }
        }
        pos=end;
    }
    __device__ void templateDefinition() {
        need(TK_LT,"expected template parameter");
        if (!match("typename") && !match("class")) { fail("expected type parameter"); return; }
        paramName=ident();
        if (take(TK_COMMA)) {
            if (!match("typename") && !match("class")) { fail("expected second type parameter"); return; }
            paramSecond=ident();
            if (same(paramName,paramSecond)) fail("duplicate template parameter");
        }
        need(TK_GT,"expected end of template parameters");
        bool structure=take(TK_STRUCT), cls=!structure && match("class");
        unsigned start=pos;
        if (structure || cls) classInstances(cls,start);
        else for (unsigned a=Int;a<=Double && ok();++a) {
            for (unsigned b=paramSecond?Int:0;b<=(paramSecond?Double:0) && ok();++b) {
                unsigned before=result.size, count=nfunc;
                integerOnly=false;
                pos=start; specialization=a|(b<<8);
                definition(false);
                if (integerOnly && ok()) {
                    result.size=before;
                    nfunc=count;
                    funcs[count]=Function{};
                }
                integerOnly=false;
            }
        }
        paramName=paramSecond=specialization=0;
    }
