#ifndef _GPUCC_WIN64_MATH_H
#define _GPUCC_WIN64_MATH_H
#include <stddef.h>
double sqrt(double);
double fabs(double);
double pow(double, double);
double floor(double);
double ceil(double);
// The sign bit distinguishes negative zero as required by C99.
static inline int gpucc_signbit(double x) {
    union { double d; unsigned long long bits; } u;
    u.d = x;
    return (int)(u.bits >> 63);
}
#define signbit(x) gpucc_signbit(x)
#endif
