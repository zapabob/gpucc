#include <algorithm>
#include <array>
#include <numeric>
#include <vector>
#include <exception>
#include <stdexcept>
#include <string>

struct Failure {
    int code;
    int* drops;
    Failure(int n, int* p) : code(n), drops(p) {}
    ~Failure() { ++*drops; }
    int value() const { return code; }
};

struct Element {
    int* log;
    int digit;
    Element(int* p, int n, int fail) : log(p), digit(n) {
        if (n == fail) throw n;
        *log = *log * 10 + digit;
    }
    ~Element() { *log = *log * 10 + digit; }
};

int build(int fail, int* log) {
    Element a[3] = {{log,1,fail}, {log,2,fail}, {log,3,fail}};
    int sum = 0;
    for (const auto& e : a) sum += e.digit;
    return sum;
}

extern "C" int partial(int n) {
    int trace = 0;
    int score = 0;
    try {
        score = build(n, &trace);
    } catch (int code) {
        score = code + 10;
    }
    return trace * 100 + score;
}

struct Counter {
    int value;
    Counter() : value(7) {}
    ~Counter() { value = 0; }
};

extern "C" int arrays(int n) {
    std::array<Counter, 3> local{};
    local.front().value += n;
    Counter* a = new Counter[n]();
    int sum = local.front().value + local.back().value;
    for (int i=0;i<n;++i) sum += a[i].value;
    delete[] a;
    return sum;
}

void fail_with(int n, int* count) {
    if (n == 0) throw Failure(7,count);
    if (n == 1) throw std::out_of_range("range");
    if (n == 2) {
        std::string s = "bad input";
        throw std::runtime_error(s.c_str());
    }
    if (n == 3) throw std::invalid_argument("empty");
}

extern "C" int exceptions(int n) {
    int drops = 0;
    int ret = 0;
    try {
        try {
            fail_with(n, &drops);
        } catch (Failure& e) {
            e.code += 10;
            throw;
        } catch (const std::out_of_range& e) {
            ret = e.what()[0];
        }
    } catch (const Failure& e) {
        ret = e.value();
    } catch (const std::logic_error& e) {
        ret = e.what()[1];
    } catch (const std::exception& e) {
        ret = e.what()[2];
    }
    return ret + drops*100;
}

bool even(int n) { return n % 2 == 0; }
bool nonnegative(int n) { return n >= 0; }

extern "C" int algorithms(int n) {
    std::vector<int> v;
    for (int i=0;i<n;++i) v.push_back((i/2)%9);
    int score = static_cast<int>(std::count_if(v.cbegin(),v.cend(),even));
    if (std::all_of(v.begin(),v.end(),nonnegative)) score += 10;
    if (std::any_of(v.begin(),v.end(),even)) score += 20;
    if (std::none_of(v.begin(),v.end(),even)) score += 40;
    auto it = std::find_if(v.begin(),v.end(),even);
    if (it != v.end()) score += *it + 1;
    v.erase(std::unique(v.begin(),v.end()),v.end());
    v.insert(v.begin(),13);
    v.insert(v.end(),15);
    v.erase(v.begin()+1);
    v.erase(std::remove(v.begin(),v.end(),3),v.end());
    v.erase(std::remove_if(v.begin(),v.end(),even),v.end());
    return std::accumulate(v.begin(),v.end(),score);
}

struct Broken {
    int state;
    Broken() : state(0) { throw std::length_error("construction failed"); }
    ~Broken() { state = 1; }
};

extern "C" int failed_new(int n) {
    try {
        Broken* data = new Broken[n];
        delete[] data;
        return 0;
    } catch (const std::logic_error& e) {
        return e.what()[0];
    }
}

struct Status { int code; int index; };

extern "C" int checked_access(int n) {
    Status errors[2] = {{3, 5}, {7, 11}};
    int i = 0;
    int total = 0;
    try {
        throw errors[i++];
    } catch (Status s) {
        total = i * 100 + s.code + s.index;
    }
    std::vector<int> v = {1, 2, 3};
    try {
        int k = n;
        v.at(k++) = 5;
        int x = v.at(n);
        total += x + k;
    } catch (const std::out_of_range&) {
        total += 17;
    }
    return total;
}

// The first three slots hold the next ID, failure point and destruction log.
static int history[3] = {0, 0, 0};
struct Tracked {
    int id;
    Tracked() : id(++history[0]) {
        if (id == history[1]) throw std::range_error("stop");
    }
    ~Tracked() { history[2] = history[2] * 10 + id; }
};

extern "C" int heap_trace(int n) {
    history[0] = 0;
    history[1] = n;
    history[2] = 0;
    try {
        Tracked* data = new Tracked[4];
        delete[] data;
        Tracked* single = new Tracked();
        delete single;
    } catch (const std::runtime_error&) {
        return -history[2];
    }
    return history[2];
}
