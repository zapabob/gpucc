#include <utility>
#include <vector>

struct Base {
    int x;
    int* log;
    Base(int n, int* p) : x(n), log(p) { *log = *log * 10 + 1; }
    ~Base() { *log = *log * 10 + 4; }
    int read() const { return x; }
};
struct Derived : public Base {
    int y;
    Derived(int n, int* p) : Base(n,p), y(n+2) {
        if (n < 0) throw n;
        *log = *log * 10 + 2;
    }
    ~Derived() { *log = *log * 10 + 3; }
    int sum() const { return x+y; }
};

int by_base(const Base& b) { return b.read(); }

extern "C" int inheritance(int n) {
    int log = 0;
    int sum = 0;
    try {
        Derived a(n,&log);
        a.x += 3;
        Base* p = &a;
        sum = p->read() + a.read() + a.sum() + by_base(a);
    } catch (int code) { sum = code; }
    return log * 1000 + sum;
}

struct Box {
    int value;
    Box(int n) : value(n) {}
    Box(const Box& other) : value(other.value+1) {}
    Box(Box&& other) noexcept : value(other.value+2) { other.value = 0; }
};

extern "C" int transfer(int n) {
    Box a(n);
    Box b = a;
    Box c(std::move(a));
    Box d = std::move(b);
    const Box& ref = c;
    return a.value + b.value*10 + ref.value*100 + d.value*1000;
}

static int counts[3]={0,0,0};
struct Resource {
    int* p;
    Resource() : p(new int(0)) { ++counts[0]; }
    Resource(int x) : p(new int(x)) { ++counts[0]; }
    Resource(const Resource& other) : p(new int(*other.p)) { ++counts[0]; ++counts[1]; }
    Resource(Resource&& other) noexcept : p(other.p) {
        other.p = nullptr;
        ++counts[0];
        ++counts[2];
    }
    ~Resource() { delete p; --counts[0]; }
    int read() const { return *p; }
};

extern "C" int objects(int n) {
    counts[0]=0;
    counts[1]=0;
    counts[2]=0;
    int sum=0;
    {
        Resource r(3);
        std::vector<Resource> v;
        v.reserve(1);
        v.push_back(r);
        v.push_back(v.front());
        v.push_back(std::move(r));
        for (int i=0;i<n;++i) v.emplace_back(i);
        for (const auto& e : v) sum += e.read();
        v.pop_back();
        v.resize(4);
        sum += v.front().read() + v.back().read();
        v.clear();
        if (counts[0]!=1 || !v.empty() || counts[1]!=2 || counts[2]<1) return -1;
    }
    if (counts[0]!=0) return -2;
    return sum;
}

struct Fragile {
    int x;
    Fragile(int n) : x(n) { ++counts[0]; }
    Fragile(const Fragile& other) : x(other.x) {
        if (x == counts[1]) throw 7;
        ++counts[0];
    }
    ~Fragile() { --counts[0]; }
};

extern "C" int rollback(int n) {
    counts[0]=0;
    counts[1]=n;
    int result=0;
    {
        std::vector<Fragile> v;
        v.reserve(3);
        v.emplace_back(0);
        v.emplace_back(1);
        v.emplace_back(2);
        try {
            v.emplace_back(3);
        } catch (int e) {
            result=e;
        }
        result += counts[0]*10 + static_cast<int>(v.size())*100 + v.back().x;
    }
    if (counts[0]) return -1;
    return result;
}

struct Plain { int x; };
struct Number {
    int x;
    Number(int n) : x(n) {}
};

extern "C" int vectors(int n) {
    counts[0]=0;
    int result = 0;
    {
        std::vector<Plain> raw(2);
        raw[1].x = 15;
        raw.pop_back();
        raw.resize(2);
        if (raw[0].x || raw[1].x) return -3;
        std::vector<Resource> a(2);
        *a[0].p = n;
        std::vector<Resource> b = a;
        *b[0].p += 3;
        std::vector<Resource> c(std::move(b));
        result = a[0].read()*10 + c[0].read();
        Number item(n);
        Number other = item;
        std::vector<Number> nums;
        nums.push_back(item);
        nums.push_back(other);
        result += nums.front().x + nums.back().x;
    }
    if (counts[0]) return -1;
    return result;
}

extern "C" int exceptional(int n) {
    counts[0]=0;
    int ret=0;
    try {
        Resource error(n);
        throw error;
    } catch (Resource e) {
        ret = e.read();
    }
    try {
        throw Derived(n,&ret);
    } catch (const Base& e) {
        ret += e.read();
    }
    if (counts[0]) return -1;
    return ret;
}
