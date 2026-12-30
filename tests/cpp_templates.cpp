#include <optional>
#include <functional>
#include <memory>
#include <utility>

template<class T, typename U>
U combine(T a,U b) { return static_cast<U>(a)+b; }

template<typename T>
struct Scale {
    T factor;
    Scale(T value):factor(value) {}
    T operator()(T x) const { return x*factor; }
};

struct Number { int x; };
template<class T, class U>
struct Reader {
    const T* obj;
    Reader(const T* p):obj(p) {}
    U read() const { return static_cast<U>(obj->x); }
};

template<int Width>
int block(int x) { return x / Width; }
template<bool Shift>
int adjust(int x) { return Shift ? x+1 : x; }

extern "C" int templates(int n) {
    std::unique_ptr<int> p(new int(n));
    std::unique_ptr<int> q(std::move(p));
    if (p.get()!=nullptr || *q.get()!=n) return -10;
    q.reset(new int(4));
    int* owned=q.release();
    if (*owned!=4 || q.get()!=nullptr) return -11;
    delete owned;
    q.reset();
    if (block<32>(n)!=n/32 || block<8>(n)!=n/8 || block<32>(n)!=n/32) return -12;
    if (adjust<true>(n)!=n+1 || adjust<false>(n)!=n) return -13;
    Number num{n};
    Reader<Number,double> reader(&num);
    if (reader.read()!=n) return -3;
    std::optional<int> value;
    int result=value.value_or(13);
    value.emplace(n);
    if (!value.has_value()) return -1;
    std::plus<int> plus;
    std::less<int> less;
    Scale<double> scale(2.0);
    result=plus(result,value.value_or(0));
    value.reset();
    if (value.has_value()) return -2;
    result+=static_cast<int>(combine(n,scale(3.0)));
    result+=combine<double,int>(7.0,n);
    if (less(n,0)) ++result;
    return result;
}
