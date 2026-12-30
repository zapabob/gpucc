#define BASE 3
namespace calc {
constexpr int square(int x) { return x * x; }
constexpr int safe_div(int n) { return n == 0 ? 1 : 10 / n; }
constexpr int bias = square(BASE) + safe_div(0);
int pick(int x) { return x + bias; }
unsigned pick(unsigned x) { return x + 20u; }

template<typename T>
T twice(T x) { return x + x; }

template<class T>
T larger(T a, T b) { return a > b ? a : b; }

class Counter {
public:
    int value;
    int scale;
    void add(int amount) { value += amount * scale; }
    int read() const { return value; }
};
void bump(int& x, const int& step) { x += step; }
}

extern "C" int exercise(int& x) {
    constexpr int step = calc::square(2);
    int& alias = x;
    int delta = step;
    calc::bump(alias, delta);
    calc::Counter counter{x, 2};
    counter.add(calc::twice<int>(delta));
    return calc::pick(counter.read());
}

extern "C" unsigned exercise_unsigned(unsigned x) {
    return calc::pick(calc::twice(x));
}

extern "C" int choose(int a, int b) {
    return calc::larger(a, b);
}
