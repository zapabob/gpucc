#include <cstdio>
#include <cstring>
#include <crtdbg.h>

using Transform = int (*)(int);
using Binary = double (*)(double, double);
extern "C" {
    int apply_callback(Transform, int);
    int ref_callback(Transform, int);
    double apply_binary(Binary, double);
    double ref_binary(Binary, double);
    int allocation(int);
    int ref_allocation(int);
    int containers(int, Transform, int*);
    int ref_containers(int, Transform, int*);
    double fixed_array(int);
    double ref_array(int);
    int ranges(int);
    int ref_ranges(int);
    int strings(int);
    int ref_strings(int);
}

static int map_value(int i) { return (i*17+7)%53-3; }
static double calc(double x, double y) { return y-x; }

int main() {
    for (int n=0; n<=128; ++n) {
        int a[130]={}, b[130]={};
        Transform f = n%2 ? map_value : nullptr;
        Binary g = n%2 ? nullptr : calc;
        if (apply_callback(f,n)!=ref_callback(f,n) || apply_binary(g,n)!=ref_binary(g,n)
            || allocation(n)!=ref_allocation(n) || containers(n,map_value,a)!=ref_containers(n,map_value,b)
            || std::memcmp(a,b,sizeof a) || fixed_array(n)!=ref_array(n)
            || ranges(n)!=ref_ranges(n) || strings(n)!=ref_strings(n)) {
            std::fprintf(stderr,"library mismatch at n=%d\n",n);
            return 1;
        }
    }
    std::puts("129 callback, heap, vector, array and string cases matched MSVC");
    _CrtMemState before{}, after{}, delta{};
    _CrtMemCheckpoint(&before);
    for (int n=0; n<1024; ++n) {
        int buffer[130]={};
        containers(n%129,map_value,buffer);
        allocation(n%129);
        fixed_array(n);
        ranges(n%129);
        strings(n);
    }
    _CrtMemCheckpoint(&after);
    if (_CrtMemDifference(&delta,&before,&after) || !_CrtCheckMemory()) return 5;
    std::puts("1024 iterations: debug CRT heap intact, no net allocations");
}
