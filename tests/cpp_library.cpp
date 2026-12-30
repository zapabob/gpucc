#include <algorithm>
#include <array>
#include <cstdlib>
#include <new>
#include <numeric>
#include <utility>
#include <vector>
#include <string>

using Transform = int (*)(int);
typedef double (*Binary)(double, double);
int adjust(int a) { return a * 3 + 1; }
double adjust(double a) { return a + 0.5; }
double combine(double x, double y) { return x * 2.0 + y; }

extern "C" int apply_callback(int (*fn)(int), int x) {
    Transform selected = &adjust;
    if (fn != nullptr) selected = fn;
    return (*selected)(x);
}

extern "C" double apply_binary(Binary fn, double x) {
    if (!fn) fn = combine;
    return fn(x, 0.25);
}

extern "C" int allocation(int n) {
    int* seed = new int(n + 3);
    int* values = new int[n]();
    int sum = *seed;
    for (int i=0; i<n; ++i) { values[i] += i + 1; sum += values[i]; }
    delete[] values;
    delete seed;
    int* temp = new (std::nothrow) int[3];
    if (!temp) return -1;
    temp[2] = sum;
    int* copy = static_cast<int*>(std::calloc(2, sizeof(int)));
    if (!copy) { delete[] temp; return -2; }
    copy[0] = temp[2];
    sum = copy[0] + copy[1];
    std::free(copy);
    delete[] temp;
    return sum;
}

extern "C" int containers(int n, Transform fn, int* output) {
    std::vector<int> v;
    v.reserve(3);
    for (int i=0; i<n; ++i) v.push_back(fn(i) % 31);
    if (v.empty()) return 0;
    std::sort(v.begin(),v.end());
    std::reverse(v.begin(),v.end());
    std::copy(v.begin(),v.end(),output);
    int score = std::accumulate(v.begin(),v.end(),0);
    score += v.front() + v.back() + v.at(0);
    if (std::find(v.begin(),v.end(),7) != v.end()) score += 100;
    v.pop_back();
    v.resize(5, 11);
    v[1] += 2;
    score += std::accumulate(v.begin(),v.end(),0);
    v.clear();
    if (!v.empty()) return -1;
    return score;
}

extern "C" double fixed_array(int n) {
    std::array<double, 5> a = {1.0, 2.0, 3.0, 4.0, 5.0};
    std::iota(a.begin(),a.end(),0.5);
    std::fill(a.begin(),a.begin()+2,1.25);
    std::swap(a.front(),a.back());
    std::vector<double> v(3, 0.5);
    v.push_back(a[0]);
    v[1] += n;
    return std::accumulate(v.begin(),v.end(),0.0) + std::min(a[0],a[1]) + std::max(a[3],a[4]);
}

bool larger(int a, int b) { return a>b; }
int increment(int a) { return a+1; }
extern "C" int ranges(int n) {
    std::array<int,5> a{};
    a.fill(n);
    std::vector<int> v = {1, 5, 2, 3, 4};
    auto fn = &increment;
    std::transform(v.begin(),v.end(),v.begin(),fn);
    std::sort(v.begin(),v.end(),larger);
    int result = v[0] * 10 + v.back();
    for (auto& x : a) x += n;
    for (const auto& x : v) {
        std::vector<int> temp(4, x);
        if (x == 5) continue;
        if (x == 3) break;
        if (n == 3) return temp.front();
        result += temp[1];
    }
    for (int x : a) result += x;
    return result;
}

extern "C" int strings(int n) {
    std::string s = "gpu";
    s += "cc";
    s.push_back('!');
    s.append(s.c_str());
    s.pop_back();
    int total = n;
    for (char c : s) total += c;
    return total + s.at(0) + s.back() + s.c_str()[s.size()];
}
