namespace math {
constexpr float half(float x) { return x * 0.5f; }
constexpr float step = half(1.5f);
constexpr double bias = 0.125 + 0.25;
template<class T>
T product(T a, T b) { return a * b; }
template<class T>
T remainder_of(T a, T b) { return a % b; }
float adjust(float x) { return x + step; }
double adjust(double x) { return x - bias; }

struct Sum {
    double total;
    void add(double x) { total += x; }
};

int touch(int& counter) {
    ++counter;
    return 1;
}
}

extern "C" float sum_float(float x, int n) {
    if (n < 0) return -x;
    float result = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (i % 3 == 1) continue;
        if (i > 16) break;
        float contribution = math::product<float>(math::adjust(x), 0.5f);
        result += contribution;
    }
    return result;
}

extern "C" double sum_double(double x, float delta, int n, double& last) {
    math::Sum s{0.0};
    int i = n;
    while (i > 0) {
        --i;
        double value = math::adjust(x) + delta * i;
        if (value < 0.0) s.add(-value);
        else s.add(math::product(value, 0.5));
    }
    do {
        s.total += 0.25;
        ++i;
    } while (i < 2);
    last = s.total;
    s.total /= 2.0;
    return s.total;
}

extern "C" int classify(int n, int& hits) {
    hits = 0;
    if (n < 0 || (n == 0 && math::touch(hits))) return -1;
    if (!n) return 0;
    int total = 0;
    for (int i=0; i<n; i++) {
        switch (math::remainder_of(i, 4)) {
            case 0: total += 2; break;
            case 1: continue;
            case 2: { int gain = 5; total += gain; } break;
            default: total -= 1;
        }
        for (int j=2; j>0; j--) total += j;
    }
    if (total > 20 && math::touch(hits)) return total;
    else return total + 3;
}
