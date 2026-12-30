#include <optional>
#include <functional>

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

extern "C" int templates(int n) {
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
