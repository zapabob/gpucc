#ifndef _GPUCC_STDARG_H
#define _GPUCC_STDARG_H

#ifdef _WIN64
typedef char* va_list;
typedef char* __gnuc_va_list;
#define va_start(ap, last) __builtin_va_start(&(ap), last)
#define va_arg(ap, type) __builtin_va_arg(&(ap), type)
#define va_end(ap) ((void)0)
#define va_copy(dst, src) ((dst) = (src))
#define __va_copy(dst, src) va_copy(dst, src)
#else
#ifndef __GNUC_VA_LIST
#define __GNUC_VA_LIST
typedef __builtin_va_list __gnuc_va_list;
#endif

typedef __builtin_va_list va_list;

#define va_start(ap, last) __builtin_va_start(ap, last)
#define va_arg(ap, type)   __builtin_va_arg(ap, type)
#define va_end(ap)         __builtin_va_end(ap)
#define va_copy(dst, src)  __builtin_va_copy(dst, src)
#define __va_copy(dst, src) __builtin_va_copy(dst, src)

#endif
#endif
