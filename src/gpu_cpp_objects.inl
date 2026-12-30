// A counter advances only after a constructor returns. The same cleanup
// path handles ordinary scope exit and partial construction on an exception.
    __device__ void tempName(unsigned id) { text("gcpp_ret"); num(id); }
    __device__ void live(unsigned id) { text("gcpp_live"); num(id); }
    __device__ unsigned ctorClose() {
        return take(TK_LPAREN)?TK_RPAREN:take(TK_LBRACE)?TK_RBRACE:TK_SEMI;
    }
    __device__ unsigned elementCtor(unsigned t,unsigned id,unsigned close) {
        const Aggregate& r=records[t-Record];
        if (r.abstractType) { fail("abstract class construction"); return 0; }
        if (!r.constructed) {
            if (close!=TK_SEMI) need(close,"expected empty object initializer");
            return 0;
        }
        return call(r.ns,r.name,node(CurrentElement,t,id),0,0,close);
    }
    __device__ void constructElement(unsigned ctor,unsigned id) {
        if (ctor && !prepare(ctor,result.size)) { emit(ctor); text(";\n"); }
        text("++"); live(id); text(";\n");
    }
    __device__ void destroyElements(unsigned t,unsigned id,bool release) {
        unsigned d=records[t-Record].destructor;
        if (d) {
            text("while("); live(id); text("){--"); live(id); ch(';');
            symbol(funcs[d-1]); ch('('); tempName(id); ch('+'); live(id); text(");}\n");
        }
        if (release) { text("free(((unsigned long long*)"); tempName(id); text(")-1);\n"); }
    }
    __device__ void objectArray(unsigned t,unsigned nameId,bool ro,unsigned count,bool fixed) {
        if (!ok() || nlocal==Locals) { fail("too many locals"); return; }
        unsigned i=nlocal, id=++serial;
        bool assign=take(TK_ASSIGN), list=take(TK_LBRACE);
        if (assign && !list) { fail("expected object array initializer"); return; }
        bool nested=fixed && list && kind()==TK_LBRACE && pos+1<ts.total_tokens && ts.d_kind[pos+1]==TK_LBRACE;
        if (nested) ++pos;
        ch('['); num(count); text("];\n");
        typeText(t); ch('*'); tempName(id); ch('='); localName(i); text(";\nunsigned ");
        live(id); text("=0;\n");
        bind({nameId,ptr(t,ro),false,ro,count,false,fixed,Elements,id});
        unsigned done=0;
        if (list) {
            while (ok() && kind()!=TK_RBRACE) {
                if (done==count) { fail("too many array elements"); return; }
                if (kind()!=TK_LBRACE) {
                    if (lookupRecord()!=t || (kind()!=TK_LPAREN && kind()!=TK_LBRACE)) {
                        fail("expected object initializer"); return;
                    }
                }
                constructElement(elementCtor(t,id,ctorClose()),id);
                ++done;
                if (!take(TK_COMMA)) break;
            }
            need(TK_RBRACE,"expected end of array initializer");
            if (nested) need(TK_RBRACE,"expected outer array brace");
        }
        if (done<count && ok()) {
            text("while("); live(id); ch('<'); num(count); text("){\n");
            constructElement(elementCtor(t,id,TK_SEMI),id);
            text("}\n");
        }
        need(TK_SEMI,"expected ';' after object array");
    }
    __device__ void heapObjects(Node& n) {
        if (nlocal==Locals) { fail("too many locals"); return; }
        unsigned id=n.args[3], t=n.right;
        objectHeap=true;
        typeText(n.type); tempName(id); text("=("); typeText(n.type);
        text(")gcpp_objects("); emit(n.args[0]); ch(','); num(byteSize(t));
        ch(','); num(n.args[1]); text(");\nif("); tempName(id); text("){unsigned ");
        live(id); text("=0;\n");
        locals[nlocal++]={0,n.type,false,true,0,false,false,HeapElements,id};
        text("while("); live(id); text("<((unsigned long long*)"); tempName(id); text(")[-1]){\n");
        constructElement(n.args[5],id);
        --nlocal;
        text("}}\n");
        n.op=Temporary; n.value=id;
    }
    __device__ void deleteObjects(unsigned x,unsigned t,bool array) {
        if (!array && records[t-Record].virtualDelete) {
            records[t-Record].deleteUsed=true;
            text("gcpp_delete"); num(t); ch('('); emit(x); text(");\n");
            return;
        }
        unsigned id=++serial;
        text("{"); typeText(t); ch('*'); tempName(id); ch('='); emit(x);
        text(";if("); tempName(id); text("){unsigned "); live(id); ch('=');
        if (array) { text("(unsigned)((unsigned long long*)"); tempName(id); text(")[-1]"); }
        else ch('1');
        text(";\n"); destroyElements(t,id,true); text("}}\n");
    }
