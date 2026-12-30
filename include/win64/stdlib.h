#ifndef _GPUCC_WIN64_STDLIB_H
#define _GPUCC_WIN64_STDLIB_H
#include <stddef.h>
void* malloc(size_t);
void* calloc(size_t, size_t);
void* realloc(void*, size_t);
void free(void*);
void abort(void);
void exit(int);
int abs(int);
char* getenv(const char*);
#endif
