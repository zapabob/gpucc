#include <algorithm>
#include <vector>
#include <utility>

struct Guard {
    int* log;
    int digit;
    Guard(int* p, int d) : log(p), digit(d) { *log = *log * 10 + digit; }
    ~Guard() { *log = *log * 10 + digit; }
    int get() const { return digit; }
};

struct Value {
    int x;
    Value() : x(8) {}
    Value(int n) : x{n} { if (n < 0) throw n; }
};

int checked(int n, int* p) {
    Guard guard(p, 2);
    std::vector<int> values(5, n);
    if (n < 0) throw n;
    if (n == 0) throw 2.5;
    return values.front() + guard.get();
}

extern "C" int lifetime(int n) {
    int trace = 0;
    int result = 0;
    try {
        Guard first{&trace, 1};
        try {
            int value = checked(n, &trace);
            result = value;
        } catch (const int& code) {
            result = code;
            throw;
        }
        Value v;
        result += v.x;
    } catch (int code) {
        result += code;
    } catch (double d) {
        result = static_cast<int>(d * 4);
    } catch (...) {
        result = -99;
    }
    return trace * 100 + result;
}

extern "C" int constructing(int n) {
    int trace = 0;
    try {
        Guard first(&trace, 1);
        Value v(n);
        for (int i=0; i<3; ++i) {
            Guard step(&trace, 2);
            if (i == 0) continue;
            if (i == 1) break;
        }
        return trace + v.x;
    } catch (...) {
        return trace;
    }
}

extern "C" int searches(int n) {
    std::vector<int> v = {-4, -1, 2, 2, 2, 7, 11};
    int total = static_cast<int>(std::count(v.cbegin(), v.cend(), n));
    if (std::binary_search(v.begin(), v.end(), n)) total += 100;
    auto lo = std::lower_bound(v.begin(), v.end(), n);
    auto hi = std::upper_bound(v.begin(), v.end(), n);
    total += static_cast<int>(hi - lo) * 10;
    total += *std::min_element(v.begin(), v.end());
    total += *std::max_element(v.begin(), v.end());
    std::pair<int, double> limits{n, 1.25};
    auto found = std::make_pair(total, n);
    found.first += limits.first;
    return found.first + static_cast<int>(limits.second) + found.second;
}

struct Probe {
    int* state;
    Probe(int* p, int n) : state(p) {
        *state += 1;
        if (n < 0) throw n;
    }
    ~Probe() { *state += 10; }
};

void signal_error() { throw 42u; }

int pass_through(int n) {
    if (n == 0) signal_error();
    return n;
}

extern "C" int unwind(int n) {
    int state = 0;
    int result = 5;
    try {
        Probe probe(&state, n);
        result = pass_through(n);
    } catch (int) {
        result += 2;
    } catch (unsigned code) {
        result += static_cast<int>(code);
    }
    return state * 100 + result;
}
