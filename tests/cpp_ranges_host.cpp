#include <cstdio>
extern "C" int ranges(int);
extern "C" int ref_ranges(int);
extern "C" unsigned bits(unsigned,int);
extern "C" unsigned ref_bits(unsigned,int);
int main() {
    const unsigned values[]={0,1,2,3,7,8,9,0xffff,0x80000000u,0x7fffffffu,0xffffffffu,0xabcdef01u};
    for (unsigned x:values) for (int s=-65;s<=65;++s) {
        unsigned actual=bits(x,s), expected=ref_bits(x,s);
        if (actual!=expected) {
            std::fprintf(stderr,"bits %x %d = %x/%x\n",x,s,actual,expected);
            return 1;
        }
    }
    std::puts("GPU bit operations PASS (1572 cases)");
    for (int i=-64;i<=64;++i) {
        int result=ranges(i), reference=ref_ranges(i);
        if (result!=reference || result!=i*i+31) {
            std::fprintf(stderr,"input %d ranges %d/%d\n",i,result,reference);
            return 1;
        }
    }
    std::puts("GPU header templates PASS (129 cases)");
}
