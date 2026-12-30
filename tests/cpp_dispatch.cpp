static int logbook[1]={0};
struct Face {
    virtual int eval(int x) const = 0;
    int via(int x) const { return eval(x)+1; }
    virtual ~Face() { logbook[0]=logbook[0]*10+3; }
};
struct Offset {
    int bias;
    Offset(int n):bias(n) {}
    virtual int scale() const { return bias; }
    virtual ~Offset() { logbook[0]=logbook[0]*10+4; }
};
struct Derived : Offset, Face {
    Derived(int n):Offset(n) {}
    int eval(int x) const override { return x+bias; }
    int scale() const override { return bias*2; }
    ~Derived() override { logbook[0]=logbook[0]*10+2; }
};
struct Leaf : Derived {
    Leaf(int n):Derived(n) {}
    int eval(int x) const override { return x-bias; }
    ~Leaf() override { logbook[0]=logbook[0]*10+1; }
};
int invoke(const Face& f,int n) { return f.eval(n)+f.via(n); }
struct Root {
    virtual int read() const = 0;
    virtual ~Root() = default;
};
struct A : virtual Root { int a; };
struct B : virtual Root { int b; };
struct Diamond final : A, B {
    Diamond(int n) { a=n; b=n+1; }
    int read() const override { return a+b; }
};
extern "C" int dispatch(int n) {
    Diamond d(n);
    B* side=&d;
    Root* root=side;
    if (root->read()!=2*n+1) return -1;
    logbook[0]=0;
    Leaf* obj=new Leaf(n);
    Face* f=obj;
    Offset* base=obj;
    int v=invoke(*f,7)+base->scale()+obj->Offset::scale();
    delete f;
    return logbook[0]*1000+v;
}
