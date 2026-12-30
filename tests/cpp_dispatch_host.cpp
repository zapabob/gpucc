#include <cstdio>
extern "C" int dispatch(int);
extern "C" int ref_dispatch(int);
int main() {
    for (int n=-128;n<=128;++n) {
        int got=dispatch(n), expected=ref_dispatch(n);
        if (got!=expected || got!=1234015+n) {
            std::fprintf(stderr,"dispatch(%d) = %d expected %d\n",n,got,expected);
            return 1;
        }
    }
    std::puts("GPU virtual dispatch PASS (257 cases)");
}
