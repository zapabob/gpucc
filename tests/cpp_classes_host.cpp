#include <cstdio>
#include <crtdbg.h>
extern "C" {
    int inheritance(int);
    int ref_inheritance(int);
    int vectors(int);
    int ref_vectors(int);
    int exceptional(int);
    int ref_exceptional(int);
    int objects(int);
    int ref_objects(int);
    int rollback(int);
    int ref_rollback(int);
    int transfer(int);
    int ref_transfer(int);
}

int main() {
    for (int i=-32;i<=64;++i) {
        int a=inheritance(i), b=transfer(i);
        if (a!=ref_inheritance(i) || b!=ref_transfer(i)) {
            std::fprintf(stderr,"case %d inheritance %d/%d transfer %d/%d\n",i,a,ref_inheritance(i),b,ref_transfer(i));
            return 1;
        }
    }
    for (int i=0;i<=64;++i) {
        if (vectors(i)!=ref_vectors(i) || exceptional(i)!=ref_exceptional(i)) {
            std::fprintf(stderr,"case %d vectors %d/%d exceptional %d/%d\n",i,vectors(i),ref_vectors(i),exceptional(i),ref_exceptional(i));
            return 4;
        }
        int x=objects(i), y=rollback(i);
        if (x!=ref_objects(i) || y!=ref_rollback(i) || x<0 || y<0) {
            std::fprintf(stderr,"case %d objects %d/%d rollback %d/%d\n",i,x,ref_objects(i),y,ref_rollback(i));
            return 2;
        }
    }
    _CrtMemState before{},after{},delta{};
    _CrtMemCheckpoint(&before);
    for (int n=0;n<1024;++n) {
        vectors(n%65);
        exceptional(n%65);
        objects(n%65);
        rollback(n%4);
    }
    _CrtMemCheckpoint(&after);
    if (_CrtMemDifference(&delta,&before,&after) || !_CrtCheckMemory()) return 3;
    std::puts("65 vector and rollback cases matched MSVC, 1024 iterations passed heap checks");
    std::puts("97 inheritance and copy/move cases matched MSVC");
}
