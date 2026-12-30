#include <cstdio>
extern "C" int diamond(int);
extern "C" int ref_diamond(int);
extern "C" int secondary(int);
extern "C" int ref_secondary(int);
extern "C" int generated(int);
extern "C" int ref_generated(int);
int main() {
    for (int i=-32;i<=64;++i) {
        if (generated(i)!=ref_generated(i) || generated(i)!=3*i+12) return 2;
        int x=diamond(i), y=ref_diamond(i), a=secondary(i), b=ref_secondary(i);
        if (x!=y || a!=b || a!=i+7) {
            std::fprintf(stderr,"input %d diamond %d/%d secondary %d/%d\n",i,x,y,a,b);
            return 1;
        }
    }
    std::puts("GPU diamond and secondary base PASS (97 cases)");
}
