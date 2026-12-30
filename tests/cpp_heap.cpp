#include <cstdlib>
#include <new>
#include <string>
struct Item { int i; double v; };
int main() {
    int n = -1;
    int* q = new (std::nothrow) int[n];
    if (q != nullptr) return 1;
    Item* a = new Item[2]();
    a[1].i = 5;
    int result = a[0].i + a[1].i;
    delete[] a;
    int* b = static_cast<int*>(std::malloc(sizeof(int)));
    if (!b) return 2;
    b[0] = result;
    int* c = static_cast<int*>(std::realloc(b, 4 * sizeof(int)));
    if (!c) { std::free(b); return 3; }
    result = c[0];
    std::free(c);
    std::string s;
    s.resize(4, 'a');
    s.clear();
    s += 'b';
    if (s.length()!=1 || s[0]!='b' || s.c_str()[1]!=0) return 4;
    return result + 37;
}
