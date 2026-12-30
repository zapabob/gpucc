static int trace[1]={0};

struct Root {
    int x;
    Root(int n):x(n) { trace[0]=trace[0]*10+1; }
    ~Root() { trace[0]=trace[0]*10+8; }
    int read() const { return x; }
};
struct Left : virtual public Root {
    int y;
    Left(int n):Root(100),y(n+1) { trace[0]=trace[0]*10+2; }
    ~Left() { trace[0]=trace[0]*10+7; }
};
struct Right : public virtual Root {
    int y;
    Right(int n):Root(200),y(n+2) {
        if (n<0) throw n;
        trace[0]=trace[0]*10+3;
    }
    ~Right() { trace[0]=trace[0]*10+6; }
    int twice() const { return 2*y; }
};
struct Both : public Left, public Right {
    Both(int n):Root(n),Left(n),Right(n) { trace[0]=trace[0]*10+4; }
    ~Both() { trace[0]=trace[0]*10+5; }
};
int second(const Right& p) { return p.y; }
extern "C" int diamond(int n) {
    trace[0]=0;
    int sum=0;
    try {
        Both b(n);
        Right* r=&b;
        Left* l=&b;
        Root* p=r;
        Root* q=l;
        Root* u=&b;
        if (p!=q || p!=u) return -1;
        r->x+=9;
        sum=b.read()+l->x+b.Left::y+b.Right::y+b.twice()+second(b);
        Both* empty=nullptr;
        Right* adjusted=empty;
        if (adjusted!=nullptr) return -2;
    } catch (int e) { sum=e; }
    return trace[0]+sum;
}
struct First { int a; };
struct Last { int z; int value() const { return z; } };
struct Multi : First, Last {
    Multi(int n) { a=n; z=n+7; }
};
extern "C" int secondary(int n) {
    try { throw Multi(n); }
    catch (const Last& p) { return p.value(); }
}

struct A { int a; };
struct B { int b; };
struct Plain : A, B { int c; };
struct Shared { int value; Shared():value(9) {} };
struct L : virtual Shared {};
struct R : virtual Shared {};
struct Joint : L,R {};
extern "C" int generated(int n) {
    Plain p{{n},{n+1},n+2};
    Joint j;
    R* r=&j;
    L* l=&j;
    r->value+=p.b;
    return p.a+p.c+l->value;
}
