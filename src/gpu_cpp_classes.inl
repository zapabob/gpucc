// GPU record layout embeds a single public base as its first subobject.
// The class table is ordered by declaration, so base chains are acyclic.
    __device__ bool derives(unsigned t,unsigned parent) {
        if (!record(parent)) return false;
        while (record(t)) {
            unsigned next=records[t-Record].base;
            if (next>=t) return false;
            if (next==parent) return true;
            t=next;
        }
        return false;
    }
    __device__ unsigned recordAlignment(unsigned t) {
        unsigned align=1;
        while (record(t)) {
            const Aggregate& r=records[t-Record];
            for (unsigned i=0;i<r.count;++i) {
                unsigned f=r.fields[i].type;
                unsigned size=pointer(f) || callback(f) || f==Double ? 8 : f==Bool || f==Char ? 1 : 4;
                if (align<size) align=size;
            }
            t=r.base;
        }
        return align;
    }
    __device__ unsigned baseObject(unsigned t,unsigned object) {
        unsigned x=node(BaseObject,records[t-Record].base,0,object);
        nodes[x].lvalue=true;
        nodes[x].readonly=object?nodes[object].readonly:funcs[nfunc].readonly;
        nodes[x].moved=object && nodes[object].moved;
        return x;
    }
    __device__ unsigned baseCtor(unsigned close) {
        unsigned parent=records[owner-Record].base;
        const Aggregate& b=records[parent-Record];
        if (!b.constructed) {
            if (close!=TK_SEMI) need(close,"expected empty base initializer");
            return 0;
        }
        return call(b.ns,b.name,baseObject(owner,0),0,0,close);
    }
    __device__ void startBase(unsigned ctor) {
        if (ctor && !prepare(ctor,result.size)) { emit(ctor); text(";\n"); }
        baseReady=true;
    }
    __device__ void destroyBase() {
        unsigned parent=records[owner-Record].base;
        if (!parent) return;
        unsigned d=records[parent-Record].destructor;
        if (d) { symbol(funcs[d-1]); text("(&self->base);\n"); }
    }
    __device__ void inheritedSpecials(Aggregate& r) {
        const Aggregate& b=records[r.base-Record];
        for (unsigned d=0;d<2 && ok();++d) {
            if (d ? (r.destructor || !b.destructor) : (r.constructed || !b.constructed)) continue;
            if (nfunc==Functions) { fail("too many definitions"); return; }
            Function& f=funcs[nfunc];
            f.owner=owner; f.name=r.name; f.ns=ns; f.dtor=d; f.ctor=!d;
            text("void "); symbol(f); ch('('); typeText(owner); text("*self");
            unsigned at=result.size;
            text("){\n");
            if (d) { r.destructor=nfunc+1; destroyBase(); }
            else {
                r.constructed=true;
                startBase(baseCtor(TK_SEMI));
                baseReady=false;
            }
            text("}\n");
            if (ok() && f.escaping) errorParameter(at,true);
            ++nfunc;
        }
    }
