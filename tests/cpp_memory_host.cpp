#include <cstdio>
#include <cstring>
extern "C" int buffers(const float*,double*,int);
extern "C" int ref_buffers(const float*,double*,int);
extern "C" int local_arrays(int);
extern "C" int ref_arrays(int);
extern "C" int conversions(float,unsigned);
extern "C" int ref_conversions(float,unsigned);
extern "C" int members(int);
extern "C" int ref_members(int);
extern "C" int* advance(int*,int);

extern "C" int storage(int);
extern "C" int ref_storage(int);

int main() {
    float input[64];
    for (int i=0;i<64;++i) input[i]=(i-32)*0.125f;
    double a[65]={}, b[65]={};
    int data[65]={};
    if (buffers(nullptr,a,1)!=-1 || buffers(input,nullptr,1)!=-1 || advance(nullptr,0)) return 1;
    for (int n=0;n<=64;++n) {
        int value=storage(n), expected=ref_storage(n);
        if (value!=expected) {
            std::fprintf(stderr,"storage n=%d got %d expected %d\\n",n,value,expected);
            return 1;
        }
        if (buffers(input,a,n)!=ref_buffers(input,b,n) || std::memcmp(a,b,sizeof a) ||
            advance(data,n)!=data+n) {
            std::fprintf(stderr,"buffer or pointer return at n=%d\n",n);
            return 1;
        }
    }
    for (int i=-32;i<=32;++i) {
        int x=local_arrays(i), y=ref_arrays(i);
        if (x!=y || members(i)!=ref_members(i)) {
            std::fprintf(stderr,"locals %d got %d/%d expected %d/%d\n",i,x,members(i),y,ref_members(i));
            return 1;
        }
        for (unsigned u=0;u<=16;++u) {
            float f=i*0.375f;
            int c=conversions(f,u), d=ref_conversions(f,u);
            if (c!=d) {
                std::fprintf(stderr,"conversion %g %u got %d expected %d\n",f,u,c,d);
                return 1;
            }
        }
    }
    std::puts("65 buffer lengths, 65 local arrays and objects, 1105 conversions matched");
}
