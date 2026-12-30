#include <cstdio>
#include <crtdbg.h>

extern "C" {
    int unwind(int);
    int ref_unwind(int);
    int lifetime(int);
    int ref_lifetime(int);
    int constructing(int);
    int ref_constructing(int);
    int searches(int);
    int ref_searches(int);
}

int main() {
    for (int i=-32; i<=32; ++i) {
        if (unwind(i)!=ref_unwind(i)) {
            std::fprintf(stderr,"unwind %d: %d/%d\n", i,unwind(i),ref_unwind(i));
            return 3;
        }
        int x=lifetime(i), y=constructing(i), z=searches(i);
        if (x!=ref_lifetime(i) || y!=ref_constructing(i) || z!=ref_searches(i)) {
            std::fprintf(stderr, "n=%d lifetime %d/%d constructing %d/%d searches %d/%d\n",
                         i,x,ref_lifetime(i),y,ref_constructing(i),z,ref_searches(i));
            return 1;
        }
    }
    _CrtMemState before{}, after{}, delta{};
    _CrtMemCheckpoint(&before);
    for (int i=-512; i<512; ++i) {
        unwind(i);
        lifetime(i);
        constructing(i);
        searches(i);
    }
    _CrtMemCheckpoint(&after);
    if (_CrtMemDifference(&delta,&before,&after) || !_CrtCheckMemory()) return 2;
    std::puts("65 lifetime, exception and search cases matched MSVC, 1024 iterations passed debug CRT heap checks");
}
