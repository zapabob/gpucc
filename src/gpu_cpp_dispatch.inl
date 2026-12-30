// Closed translation-unit dispatch. Each polymorphic subobject keeps the
// active constructor/destructor's type and the address of that complete object.
    __device__ void inspectVirtuals(Aggregate& r) {
        for (unsigned j=0;j<r.bases;++j) {
            const Aggregate& b=records[r.parent[j]-Record];
            r.poly|=b.poly;
            r.virtualDelete|=b.virtualDelete;
        }
        unsigned depth=0;
        for (unsigned i=pos;i<ts.total_tokens;++i) {
            if (ts.d_kind[i]==TK_RBRACE) { if (!depth) break; --depth; }
            else if (ts.d_kind[i]==TK_LBRACE) ++depth;
            else if (!depth && word(i+1,"virtual")) r.poly=true;
        }
        if (!r.poly) return;
        for (unsigned p=Record;p<owner;++p)
            if (records[p-Record].poly && r.route[p-Record]>Bases)
                fail("repeated nonvirtual polymorphic base unsupported");
        text("void *gcpp_top;unsigned gcpp_tag;unsigned gcpp_pad;\n");
    }
    __device__ void activate() {
        if (!records[owner-Record].poly) return;
        for (unsigned p=Record;p<=owner;++p) {
            if (!records[p-Record].poly || (p!=owner && !derives(owner,p))) continue;
            for (unsigned k=0;k<2;++k) {
                if (p==owner) text("self");
                else { upName(owner,p); text("(self)"); }
                if (k) { text("->gcpp_tag="); num(owner); text(";\n"); }
                else text("->gcpp_top=self;\n");
            }
        }
    }
    __device__ bool sameMethod(const Function& a,const Function& b) {
        if (!same(a.name,b.name) || a.readonly!=b.readonly || a.count!=b.count) return false;
        for (unsigned j=0;j<a.count;++j) {
            const Var& x=a.params[j]; const Var& y=b.params[j];
            if (x.type!=y.type || x.ref!=y.ref || x.rvalue!=y.rvalue ||
                (x.ref && x.readonly!=y.readonly)) return false;
        }
        return true;
    }
    __device__ void virtualMethod(Function& f,bool declared) {
        bool overrides=false;
        for (unsigned i=0;i<nfunc;++i) {
            const Function& parent=funcs[i];
            if (!parent.dynamic || !derives(owner,parent.owner) || !sameMethod(f,parent)) continue;
            if (parent.type!=f.type || (parent.noThrow && !f.noThrow)) fail("invalid virtual override");
            overrides=true;
        }
        if (match("override") && !overrides) fail("override has no matching virtual method");
        f.dynamic=declared || overrides;
        if (!f.dynamic) return;
        for (unsigned i=0;i<f.count;++i)
            if (pointer(f.params[i].type) && info(f.params[i].type).width) fail("virtual row parameter unsupported");
        if (take(TK_ASSIGN)) {
            if (!match("0")) fail("expected pure virtual declaration");
            need(TK_SEMI,"expected ';' after pure virtual method");
            f.pure=true;
        }
    }
    __device__ unsigned finalMethod(unsigned id,unsigned t) {
        const Function& base=funcs[id];
        unsigned best=id;
        for (unsigned i=nfunc;i-->id+1;) {
            const Function& f=funcs[i];
            if (!f.dynamic || !derives(f.owner,base.owner) || !sameMethod(f,base) ||
                (f.owner!=t && !derives(t,f.owner))) continue;
            if (best==id) best=i;
            else if (!derives(funcs[best].owner,f.owner)) fail("no unique final overrider");
        }
        return best;
    }
    __device__ void checkAbstract(Aggregate& r) {
        if (!r.poly) return;
        for (unsigned i=0;i<nfunc;++i) if (funcs[i].dynamic &&
                (funcs[i].owner==owner || derives(owner,funcs[i].owner)))
            r.abstractType|=funcs[finalMethod(i,owner)].pure;
        if (r.virtualDelete) {
            text("static void gcpp_delete"); num(owner); ch('('); typeText(owner); text("*p);\n");
        }
    }
    __device__ void dispatchName(unsigned i) { text("gcpp_dispatch"); num(i); }
    __device__ void dispatchSignature(unsigned i) {
        const Function& f=funcs[i];
        text("static "); typeText(f.type); dispatchName(i); ch('('); typeText(f.owner); text("*p");
        for (unsigned j=0;j<f.count;++j) {
            ch(','); typeText(f.params[j].type); if (f.params[j].ref) ch('*');
            ch('a'); num(j);
        }
        ch(')');
    }
    // Each cast evaluates its operand once. A cross-cast can reach a
    // sibling declared after the caller, so emit bodies after all layouts.
    __device__ unsigned dynamicCast(unsigned depth) {
        need(TK_LT,"expected '<' after dynamic_cast");
        bool ro=take(TK_CONST);
        bool isVoid=take(TK_VOID);
        unsigned target=isVoid?Void:lookupRecord();
        if (!target && !isVoid) { fail("expected class or void cast target"); return 0; }
        ro|=take(TK_CONST);
        need(TK_STAR,"dynamic_cast requires a pointer target");
        need(TK_GT,"expected '>' after dynamic_cast target");
        need(TK_LPAREN,"expected dynamic_cast operand");
        unsigned x=expression(0,depth+1);
        need(TK_RPAREN,"expected end of dynamic_cast");
        if (!ok() || !pointer(nodes[x].type)) { fail("expected class pointer operand"); return 0; }
        Pointer from=info(nodes[x].type);
        if (!record(from.base) || from.width) { fail("expected class pointer operand"); return 0; }
        if (from.readonly && !ro) { fail("dynamic_cast removes const"); return 0; }
        unsigned dst=ptr(target,ro);
        if (from.base==target || derives(from.base,target)) return convert(dst,x);
        Aggregate& r=records[from.base-Record];
        if (target && r.route[target-Record]>Bases) { fail("ambiguous dynamic_cast base"); return 0; }
        if (!r.poly) { fail("dynamic_cast requires polymorphic source"); return 0; }
        r.castUsed=true;
        if (target) r.castTargets|=1u<<(target-Record);
        return node(DynamicCast,dst,target,x);
    }
    __device__ unsigned typeIdentity(unsigned depth) {
        need(TK_LPAREN,"expected typeid operand");
        unsigned saved=pos;
        take(TK_CONST);
        unsigned t=lookupRecord();
        if (t && take(TK_RPAREN)) return node(Identity,TypeIdentity,t);
        pos=saved;
        unsigned x=expression(0,depth+1);
        need(TK_RPAREN,"expected end of typeid");
        t=nodes[x].type;
        if (!record(t)) { fail("expected class type or object in typeid"); return 0; }
        return node(Identity,TypeIdentity,t,records[t-Record].poly?x:0);
    }
    __device__ void castSignature(unsigned p) {
        text("static void* gcpp_cast"); num(p); ch('('); typeText(p); text("*p,unsigned target)");
    }
    __device__ void emitCasts() {
        for (unsigned p=Record;p<Record+nrecord && ok();++p) {
            const Aggregate& r=records[p-Record];
            if (!r.castUsed) continue;
            castSignature(p);
            text("{if(!p)return 0;if(!target)return p->gcpp_top;\n");
            for (unsigned t=p;t<Record+nrecord;++t) if (p==t || derives(t,p)) {
                text("if(p->gcpp_tag=="); num(t); text("){\n");
                for (unsigned b=Record;b<Record+nrecord;++b) {
                    if (!(r.castTargets&(1u<<(b-Record))) || (t!=b && !derives(t,b))) continue;
                    text("if(target=="); num(b); text(")return ");
                    if (t!=b) { upName(t,b); text("(("); typeText(t); text("*)p->gcpp_top)"); }
                    else text("p->gcpp_top");
                    text(";\n");
                }
                text("}\n");
            }
            text("return 0;}\n");
        }
    }
    __device__ void emitDispatch() {
        for (unsigned i=0;i<nfunc && ok();++i) if (funcs[i].dynamic) {
            const Function& f=funcs[i];
            dispatchSignature(i); text("{\n");
            for (unsigned t=f.owner;t<Record+nrecord;++t) {
                if (t!=f.owner && !derives(t,f.owner)) continue;
                const Function& impl=funcs[finalMethod(i,t)];
                if (impl.pure) continue;
                text("if(p->gcpp_tag=="); num(t); text("){");
                if (f.type) text("return ");
                symbol(impl); ch('(');
                if (impl.owner!=t) { upName(t,impl.owner); ch('('); }
                ch('('); typeText(t); text("*)p->gcpp_top");
                if (impl.owner!=t) ch(')');
                for (unsigned j=0;j<f.count;++j) { text(",a"); num(j); }
                text(");"); if (!f.type) text("return;"); text("}\n");
            }
            heap=true;
            text("abort();"); if (f.type) text("return 0;"); text("}\n");
        }
        for (unsigned p=Record;p<Record+nrecord;++p) if (records[p-Record].deleteUsed) {
            text("static void gcpp_delete"); num(p); ch('('); typeText(p);
            text("*p){if(!p)return;void* top=p->gcpp_top;\n");
            for (unsigned t=p;t<Record+nrecord;++t) if (p==t || derives(t,p)) {
                unsigned d=records[t-Record].destructor;
                if (!d) { fail("missing final destructor"); return; }
                text("if(p->gcpp_tag=="); num(t); text("){"); symbol(funcs[d-1]);
                text("(("); typeText(t); text("*)top);free(((unsigned long long*)top)-1);return;}\n");
            }
            text("abort();}\n");
        }
    }
