#include <cstdio>
#include <cstring>
extern "C" float sum_float(float, int);
extern "C" float ref_float(float, int);
extern "C" double sum_double(double, float, int, double&);
extern "C" double ref_double(double, float, int, double&);
extern "C" int classify(int, int&);
extern "C" int ref_classify(int, int&);

template<class T>
static bool same(T a, T b) { return std::memcmp(&a,&b,sizeof(T))==0; }

int main() {
    for (int n=-3;n<=32;++n) {
        int h=-2, r=-2;
        int a=classify(n,h), b=ref_classify(n,r);
        if (a!=b || h!=r) {
            std::fprintf(stderr,"control n=%d got %d/%d expected %d/%d\n",n,a,h,b,r);
            return 1;
        }
        for (int k=-8;k<=8;++k) {
            float x=k*0.125f;
            float f=sum_float(x,n), g=ref_float(x,n);
            double u=0,v=0;
            double d=sum_double(x,0.0625f,n,u), e=ref_double(x,0.0625f,n,v);
            if (!same(f,g) || !same(d,e) || !same(u,v)) {
                std::fprintf(stderr,"n=%d x=%g got %g/%g/%g expected %g/%g/%g\n",n,x,f,d,u,g,e,v);
                return 1;
            }
        }
    }
    std::puts("612 floating cases matched bitwise, 36 control cases matched");
}
