// Record vectors are typed so that the ordinary C backend computes the
// element stride. New elements are constructed before moving the old range,
// which keeps arguments such as v.emplace_back(v.front()) valid.
    __device__ void vectorName(unsigned t) { text("struct gcpp_ov"); num(t); ch(' '); }
    __device__ void vectorTail(unsigned id) { text("gcpp_tail"); num(id); }
    __device__ void vectorLimit(unsigned id) { text("gcpp_limit"); num(id); }
    __device__ void shrinkVector(unsigned i,unsigned t,unsigned limit) {
        unsigned d=records[t-Record].destructor;
        text("while("); sizeExpr(i); ch('>');
        if (limit) vectorLimit(limit); else ch('0');
        text("){--"); sizeExpr(i); ch(';');
        if (d) {
            symbol(funcs[d-1]); ch('('); data(i); ch('+'); sizeExpr(i); text(");");
        }
        text("}\n");
    }
    __device__ void rollbackVector(const Var& v) {
        unsigned id=v.guard, i=v.extent, t=info(v.type).base;
        unsigned d=records[t-Record].destructor;
        if (v.lifetime==Relocating) destroyElements(t,id,false);
        if (d) {
            text("while("); vectorTail(id); ch('>'); sizeExpr(i); text("){--");
            vectorTail(id); ch(';'); symbol(funcs[d-1]); ch('(');
            tempName(id); ch('+'); vectorTail(id); text(");}\n");
        }
        text("if("); tempName(id); text("!="); data(i); text(")free("); tempName(id); text(");\n");
    }
    __device__ void relocate(unsigned t,unsigned i,unsigned id,bool copying=false) {
        const Aggregate& r=records[t-Record];
        unsigned move=r.moveCtor, copy=r.copyCtor;
        if (copying && move && !copy) { fail("cannot copy move-only vector"); return; }
        unsigned fn=!copying && move && (!copy || funcs[move-1].noThrow)?move:copy;
        if (fn) {
            unsigned dest=node(CurrentElement,t,id);
            unsigned x=node(Call,Void,fn-1,dest);
            unsigned src=libraryNode(Data,ptr(t,false),t,i);
            nodes[x].args[0]=indirect(src,node(LiveIndex,UInt,id));
            if (!prepare(x,result.size)) { emit(x); text(";\n"); }
        } else {
            // The subset has only scalar fields. Reject slicing stateful bases.
            if (r.base && managed(r.base)) { fail("expected derived copy or move constructor"); return; }
            tempName(id); ch('['); live(id); text("]="); data(i); ch('['); live(id); text("];\n");
        }
        text("++"); live(id); text(";\n");
    }
    __device__ void growVector(unsigned i,unsigned t,unsigned id,unsigned size,unsigned ctor,bool reserve) {
        if (nlocal==Locals || !ok()) { fail("too many locals"); return; }
        text("{long long "); vectorLimit(id); ch('=');
        if (size) emit(size); else { text("(long long)"); sizeExpr(i); text("+1"); }
        text(";if("); vectorLimit(id); text("<0 || "); vectorLimit(id); text(">2147483647)abort();\n");
        if (size && !reserve) shrinkVector(i,t,id);
        text("long long gcpp_cap="); localName(i); text(".capacity;");
        text("if("); vectorLimit(id); text(">gcpp_cap){");
        if (!size) text("if(gcpp_cap && gcpp_cap<=1073741823)gcpp_cap*=2;else ");
        text("gcpp_cap="); vectorLimit(id); text(";}\n");
        typeText(t); ch('*'); tempName(id); ch('='); data(i); ch(';');
        text("if(gcpp_cap>"); localName(i); text(".capacity)");
        tempName(id); text("=("); typeText(t); text("*)gcpp_alloc(gcpp_cap,sizeof(");
        typeText(t); text("),0,0);\nunsigned "); live(id); ch('='); sizeExpr(i);
        text(";unsigned "); vectorTail(id); ch('='); live(id); text(";\n");
        locals[nlocal++]={0,ptr(t,false),false,true,i,false,false,TailStorage,id};
        if (!reserve) {
            text("while("); live(id); ch('<'); vectorLimit(id); text("){\n");
            if (!ctor) {
                // Value-initialize a record with an implicit default constructor,
                // including when resize reuses a previously destroyed slot.
                text("memset("); tempName(id); ch('+'); live(id); text(",0,sizeof(");
                typeText(t); text("));\n");
            }
            constructElement(ctor,id);
            vectorTail(id); ch('='); live(id); text(";}\n");
        }
        text("if("); tempName(id); text("!="); data(i); text("){\n");
        locals[nlocal-1].lifetime=Relocating;
        live(id); text("=0;while("); live(id); ch('<'); sizeExpr(i); text("){\n");
        relocate(t,i,id);
        --nlocal;
        text("}\n");
        shrinkVector(i,t,0);
        text("free("); data(i); text(");"); data(i); ch('='); tempName(id); ch(';');
        localName(i); text(".capacity=(unsigned)gcpp_cap;}\n");
        sizeExpr(i); ch('='); vectorTail(id); text(";}\n");
    }
    __device__ void objectVector(unsigned t,unsigned nameId,bool ro) {
        heap=true;
        unsigned i=nlocal, size=0;
        unsigned saved=pos;
        bool assign=take(TK_ASSIGN), paren=!assign && take(TK_LPAREN);
        if (assign || paren) {
            bool move=stdPrefix() && match("move");
            if (move) need(TK_LPAREN,"expected move source");
            unsigned j=kind()==TK_IDENT?i:0;
            while (j && !same(locals[j-1].name,pos+1)) --j;
            if (j && locals[j-1].type==Vector+t) {
                --j; ident();
                if (move) need(TK_RPAREN,"expected end of std::move");
                if (paren) need(TK_RPAREN,"expected end of vector copy");
                need(TK_SEMI,"expected ';' after vector copy");
                vectorName(t); localName(i); text("={0};\n");
                bind({nameId,Vector+t,false,ro});
                if (move && !locals[j].readonly) {
                    data(i); ch('='); data(j); text(";\n");
                    sizeExpr(i); ch('='); sizeExpr(j); ch(';');
                    localName(i); text(".capacity="); localName(j); text(".capacity;\n");
                    data(j); text("=0;"); sizeExpr(j); text("=0;"); localName(j); text(".capacity=0;\n");
                } else {
                    unsigned id=++serial;
                    text("if("); sizeExpr(j); text("){\n");
                    typeText(t); ch('*'); tempName(id); text("=("); typeText(t);
                    text("*)gcpp_alloc("); sizeExpr(j); text(",sizeof("); typeText(t); text("),0,0);\n");
                    data(i); ch('='); tempName(id); text(";unsigned "); live(id); text("=0;\n");
                    localName(i); text(".capacity="); sizeExpr(j); text(";while(");
                    live(id); ch('<'); sizeExpr(j); text("){\n");
                    relocate(t,j,id,true);
                    sizeExpr(i); ch('='); live(id); text(";}}\n");
                }
                return;
            }
            if (assign || move) { fail("expected matching vector source"); return; }
        }
        pos=saved;
        if (take(TK_LPAREN)) {
            size=expression();
            if (!integral(nodes[size].type)) fail("expected vector size");
            need(TK_RPAREN,"expected ')' after size");
        } else if (take(TK_LBRACE)) need(TK_RBRACE,"expected empty vector");
        need(TK_SEMI,"expected ';' after object vector");
        vectorName(t); localName(i); text("={0};\n");
        bind({nameId,Vector+t,false,ro});
        if (size && ok()) {
            unsigned id=++serial;
            growVector(i,t,id,size,elementCtor(t,id,TK_SEMI),false);
        }
    }
    __device__ bool objectVectorStatement() {
        if (kind()!=TK_IDENT || pos+2>=ts.total_tokens || ts.d_kind[pos+1]!=TK_DOT) return false;
        unsigned i=nlocal;
        while (i && !same(locals[i-1].name,pos+1)) --i;
        if (!i) return false;
        unsigned t=locals[--i].type-Vector, method=pos+3;
        if (!record(t)) return false;
        bool reserve=word(method,"reserve"), resize=word(method,"resize");
        bool pop=word(method,"pop_back"), clear=word(method,"clear");
        bool push=word(method,"push_back");
        if (!reserve && !resize && !pop && !clear && !push && !word(method,"emplace_back")) return false;
        if (locals[i].readonly) { fail("cannot mutate const container"); return true; }
        pos+=3;
        need(TK_LPAREN,"expected vector operation");
        unsigned id=++serial, ctor=0, size=0;
        if (clear || pop) {
            need(TK_RPAREN,"unexpected vector argument");
            if (pop) {
                text("if(!"); sizeExpr(i); text(")abort();\nunsigned "); vectorLimit(id);
                ch('='); sizeExpr(i); text("-1;\n");
            }
            shrinkVector(i,t,pop?id:0);
        } else {
            if (reserve || resize) {
                size=expression();
                if (!integral(nodes[size].type)) fail("expected integral vector size");
                need(TK_RPAREN,"expected ')' after size");
                if (resize) ctor=elementCtor(t,id,TK_SEMI);
            } else if (push) {
                unsigned arg=expression();
                if (nodes[arg].type!=t) fail("expected matching vector element");
                need(TK_RPAREN,"expected ')' after push_back");
                const Aggregate& r=records[t-Record];
                ctor=call(r.ns,r.name,node(CurrentElement,t,id),0,0,TK_SEMI,arg);
            } else ctor=elementCtor(t,id,TK_RPAREN);
            growVector(i,t,id,size,ctor,reserve);
        }
        need(TK_SEMI,"expected ';' after vector operation");
        return true;
    }
