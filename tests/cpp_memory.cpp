namespace sample {
constexpr int width = 3;
static const int weights[] = {1, 2, 4, 8};
int visits[4] = {};
constexpr int offset = 2.75;

int select(double x) { return 10 + x; }
int select(int x) { return 20 + x; }
double read(const double& x) { return x; }
int kind(const int* p) { return p ? 1 : 0; }
int kind(int* p) { return p ? 2 : 0; }

template<class T>
T total(const T* values, int count) {
    T result = 0;
    for (int i = 0; i < count; ++i) result += values[i];
    return result;
}

int matrix(const int a[][3], int i) {
    return a[i][0] + a[i][1] + a[i][2];
}

struct Pair {
    int first;
    int second;
    int sum() const { return first + second; }
};
}

extern "C" int buffers(const float input[], double* output, int n) {
    if (input == nullptr || !output) return -1;
    double* p = output;
    for (int i = 0; i < n; ++i) {
        *p++ = *input++ * 0.5 + i;
    }
    return p - output;
}

extern "C" int local_arrays(int seed) {
    int a[] = {seed, 2, 3, 4};
    int grid[2][sample::width] = {{seed, 1, 2}, {3, 4, 5}};
    int* p = &a[1];
    int** pp = &p;
    **pp += seed;
    p += 1;
    *p = *(p - 1) + sample::offset;
    const int* q = a;
    int count = sizeof(a) / sizeof(a[0]);
    return sample::total(a, count) + sample::matrix(grid, 0) + sample::matrix(grid, 1)
         + sample::kind(q) + sample::kind(p);
}

extern "C" int conversions(float x, unsigned u) {
    int i = x;
    bool negative = i < 0;
    double y = negative ? -x : u;
    const double& converted = i;
    int truncated = y + sample::read(i) - converted;
    return sample::select(x) + sample::select(negative) + truncated + (i < u ? 50 : 0);
}

extern "C" int members(int x) {
    sample::Pair value{x, 3};
    sample::Pair* p = &value;
    p->second += 2;
    return p->sum();
}

extern "C" int* advance(int* p, int n) {
    return p ? p + n : nullptr;
}

extern "C" int storage(int i) {
    sample::Pair entries[2] = {{i, 2}, {3, i}};
    int partial[4] = {1, i};
    int index = i % 4;
    sample::visits[index] += sample::weights[index];
    return sample::visits[index] + entries[0].sum() + entries[1].first
         + partial[2] + partial[3];
}
