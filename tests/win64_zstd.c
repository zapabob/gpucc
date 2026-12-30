#include <stdio.h>
#include <string.h>
#include <windows.h>

extern const char* ERR_getErrorString(int);
extern const char* reference_string(int);

static double measure(const char* (*fn)(int)) {
    LARGE_INTEGER start, end, freq;
    volatile unsigned checksum = 0;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&start);
    for (int j = 0; j < 1000000; ++j) {
        checksum += (unsigned char)fn(j & 127)[0];
    }
    QueryPerformanceCounter(&end);
    return (end.QuadPart - start.QuadPart) * 1000.0 / freq.QuadPart;
}

int main(void) {
    for (int i = 0; i < 128; ++i) {
        const char* a = ERR_getErrorString(i);
        const char* b = reference_string(i);
        if (!a || !b || strcmp(a, b)) {
            fprintf(stderr, "zstd mismatch %d: %s / %s\n", i, a ? a : "(null)", b ? b : "(null)");
            return 1;
        }
    }
    double gpu = measure(ERR_getErrorString);
    double cpu = measure(reference_string);
    printf("zstd 128/128 identical, 1M calls gpucc %.3f ms, cl %.3f ms\n", gpu, cpu);
    return 0;
}
