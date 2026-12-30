#pragma once
#include <windows.h>
#include <io.h>
#include <process.h>
#include <intrin.h>
#include <sys/stat.h>
#include <string>

using ssize_t = intptr_t;
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#define __builtin_expect(x, expected) (x)

// Windows always uses full paths. Directory descriptor optimizations stay disabled.
inline int openat(int, const char*, int, int = 0) { errno = ENOTSUP; return -1; }
struct iovec { void* iov_base; size_t iov_len; };
inline ssize_t writev(int fd, const iovec* v, int count) {
    for (int i = 0; i < count; ++i)
        if (v[i].iov_len) return _write(fd, v[i].iov_base, (unsigned)(v[i].iov_len > INT_MAX ? INT_MAX : v[i].iov_len));
    return 0;
}
inline int setenv(const char* key, const char* value, int overwrite) {
    return !overwrite && getenv(key) ? 0 : _putenv_s(key, value);
}
inline int unsetenv(const char* key) { return _putenv_s(key, ""); }

#include <direct.h>
inline int64_t gpucc_mtime_sec(const struct _stat64& s) { return s.st_mtime; }
inline long gpucc_mtime_nsec(const struct _stat64&) { return 0; }
inline void munmap(void* p, size_t) { VirtualFree(p, 0, MEM_RELEASE); }
