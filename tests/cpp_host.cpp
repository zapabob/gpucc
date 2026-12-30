#include <cstdio>
extern "C" int exercise(int&);
extern "C" unsigned exercise_unsigned(unsigned);
extern "C" int reference(int&);
extern "C" unsigned reference_unsigned(unsigned);

extern "C" int choose(int, int);

int main() {
    for (int i=-128;i<=128;++i) {
        int a=i, b=i;
        int actual=exercise(a), expected=reference(b);
        unsigned u=static_cast<unsigned>(i);
        if (choose(i,-i)!=(i<0 ? -i : i) || actual!=expected || actual!=i+4+2*4*2+10 || a!=b || a!=i+4 ||
            exercise_unsigned(u)!=reference_unsigned(u) || exercise_unsigned(u)!=2*u+20u) {
            std::fprintf(stderr,"C++ mismatch at %d, result %d, reference %d, ref arg %d\n",i,actual,expected,a);
            return 1;
        }
    }
    std::puts("257/257 C++ cases matched MSVC and expected values");
}
