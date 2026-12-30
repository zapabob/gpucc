#include <cstdio>
#include <crtdbg.h>

extern "C" {
    int algorithms(int);
    int ref_algorithms(int);
    int failed_new(int);
    int ref_failed_new(int);
    int checked_access(int);
    int ref_checked_access(int);
    int heap_trace(int);
    int ref_heap_trace(int);
    int partial(int);
    int ref_partial(int);
    int arrays(int);
    int ref_arrays(int);
    int exceptions(int);
    int ref_exceptions(int);
}

int main() {
    for (int n=0; n<=64; ++n) {
        if (algorithms(n)!=ref_algorithms(n) || failed_new(n)!=ref_failed_new(n)) {
            std::fprintf(stderr,"case %d algorithms %d/%d failed_new %d/%d\n",n,
                algorithms(n),ref_algorithms(n),failed_new(n),ref_failed_new(n));
            return 3;
        }
        if (checked_access(n)!=ref_checked_access(n)) return 4;
        if (heap_trace(n)!=ref_heap_trace(n)) {
            std::fprintf(stderr,"heap_trace %d: %d/%d\n",n,heap_trace(n),ref_heap_trace(n));
            return 5;
        }
        int a=partial(n), b=arrays(n), c=exceptions(n);
        if (a!=ref_partial(n) || b!=ref_arrays(n) || c!=ref_exceptions(n)) {
            std::fprintf(stderr,"case %d partial %d/%d arrays %d/%d exceptions %d/%d\n",
                n,a,ref_partial(n),b,ref_arrays(n),c,ref_exceptions(n));
            return 1;
        }
    }
    _CrtMemState before{}, after{}, delta{};
    _CrtMemCheckpoint(&before);
    for (int i=0;i<1024;++i) {
        heap_trace(i%7);
        checked_access(i%65);
        algorithms(i%65);
        failed_new(i%65);
        partial(i%5);
        arrays(i%65);
        exceptions(i%5);
    }
    _CrtMemCheckpoint(&after);
    if (_CrtMemDifference(&delta,&before,&after) || !_CrtCheckMemory()) return 2;
    std::puts("65 object and exception cases matched MSVC, 1024 iterations passed debug CRT heap checks");
}
