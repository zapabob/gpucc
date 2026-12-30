#ifndef _GPUCC_WIN64_STDIO_H
#define _GPUCC_WIN64_STDIO_H
#include <stddef.h>
#include <stdarg.h>
int printf(const char*, ...);
int puts(const char*);
int snprintf(char*, size_t, const char*, ...);
int vsnprintf(char*, size_t, const char*, va_list);
#endif
