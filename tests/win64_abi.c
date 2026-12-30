#include "win64_abi.h"
#include <stddef.h>
#include <stdint.h>
#include <stdarg.h>

int gpu_sizes(void) {
    unsigned long narrow = 0xffffffffUL;
    long negative = 0x7fffffffL;
    return sizeof(1L) == 4 && sizeof(1LL) == 8 && narrow + 1 == 0 &&
           negative == 2147483647 && sizeof(long) == 4 && sizeof(unsigned long) == 4 &&
           sizeof(long long) == 8 && sizeof(void*) == 8 &&
           sizeof(size_t) == 8 && sizeof(int64_t) == 8 && sizeof(va_list) == 8;
}
int gpu_mix(int a, double b, int c, float d, int e, int f, int g, int h) {
    return host_mix(h, b, c, d, e, f, g, a);
}
struct S4 gpu_four(struct S4 s) { s.x += 1; return s; }
struct S8 gpu_eight(struct S8 s) { s.x += 0.5; return s; }
struct S16 gpu_pair(struct S16 s) { s.y += s.x; return s; }
struct S32 gpu_big(struct S32 s, int n) { s.y += n; return host_big(s, n); }
int gpu_probe(int i) {
    volatile unsigned char buffer[8192];
    buffer[i] = 42;
    return buffer[i];
}

static int gpu_data[3] = {3, 5, 7};
int* gpu_data_ptr = &gpu_data[1];
int gpu1(int a) { return host1(a); }
int gpu2(int a, int b) { return host2(a, b); }
int gpu3(int a, int b, int c) { return host3(a, b, c); }
int gpu4(int a, int b, int c, int d) { return host4(a, b, c, d); }
int gpu5(int a, int b, int c, int d, int e) { return host5(a, b, c, d, e); }
int gpu6(int a, int b, int c, int d, int e, int f) { return host6(a, b, c, d, e, f); }
int gpu7(int a, int b, int c, int d, int e, int f, int g) { return host7(a, b, c, d, e, f, g); }
int gpu8(int a, int b, int c, int d, int e, int f, int g, int h) { return host8(a, b, c, d, e, f, g, h); }
