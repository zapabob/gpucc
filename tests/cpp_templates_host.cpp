#include <cstdio>
extern "C" int templates(int);
extern "C" int ref_templates(int);
int main() {
    for (int i=-128;i<=128;++i) {
        int got=templates(i), expected=ref_templates(i);
        if (got!=expected || got!=26+3*i+(i<0)) {
            std::fprintf(stderr,"templates(%d) = %d expected %d\n",i,got,expected);
            return 1;
        }
    }
    std::puts("GPU class and function templates PASS (257 cases)");
}
