#include "win64_abi.h"
int host_mix(int a, double b, int c, float d, int e, int f, int g, int h) {
    return a == 8 && b == 2.25 && c == 3 && d == 4.5f &&
           e == 5 && f == 6 && g == 7 && h == 1;
}
struct S32 host_big(struct S32 s, int n) { s.w += n; return s; }
int host1(int a) { return 1*a; }
int host2(int a, int b) { return 1*a + 2*b; }
int host3(int a, int b, int c) { return 1*a + 2*b + 3*c; }
int host4(int a, int b, int c, int d) { return 1*a + 2*b + 3*c + 4*d; }
int host5(int a, int b, int c, int d, int e) { return 1*a + 2*b + 3*c + 4*d + 5*e; }
int host6(int a, int b, int c, int d, int e, int f) { return 1*a + 2*b + 3*c + 4*d + 5*e + 6*f; }
int host7(int a, int b, int c, int d, int e, int f, int g) { return 1*a + 2*b + 3*c + 4*d + 5*e + 6*f + 7*g; }
int host8(int a, int b, int c, int d, int e, int f, int g, int h) { return 1*a + 2*b + 3*c + 4*d + 5*e + 6*f + 7*g + 8*h; }
int main(void) {
    struct S4 a = {1};
    struct S8 b = {1.25};
    struct S16 c = {2, 4};
    struct S32 d = {1, 2, 3, 4};
    if (!gpu_sizes()) return 1;
    if (!gpu_mix(1, 2.25, 3, 4.5f, 5, 6, 7, 8)) return 2;
    if (gpu_four(a).x != 2) return 3;
    if (gpu_eight(b).x != 1.75) return 4;
    if (gpu_pair(c).y != 6) return 5;
    struct S32 result = gpu_big(d, 10);
    if (result.x != 1 || result.y != 12 || result.z != 3 || result.w != 14) return 6;
    if (d.y != 2 || d.w != 4) return 7;
    if (gpu_probe(8191) != 42) return 8;
    if (gpu1(1) != 1) return 11;
    if (gpu2(1, 2) != 5) return 12;
    if (gpu3(1, 2, 3) != 14) return 13;
    if (gpu4(1, 2, 3, 4) != 30) return 14;
    if (gpu5(1, 2, 3, 4, 5) != 55) return 15;
    if (gpu6(1, 2, 3, 4, 5, 6) != 91) return 16;
    if (gpu7(1, 2, 3, 4, 5, 6, 7) != 140) return 17;
    if (gpu8(1, 2, 3, 4, 5, 6, 7, 8) != 204) return 18;
    if (*gpu_data_ptr != 5) return 20;
    return 0;
}
