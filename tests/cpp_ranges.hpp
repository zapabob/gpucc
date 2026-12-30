#ifndef GPUCC_TEST_RANGES_HPP
#define GPUCC_TEST_RANGES_HPP
#include <numeric>
#include <iterator>
namespace ranges_test {
template<class T> T dot(const T* first, const T* last) {
    return std::inner_product(first,last,first,static_cast<T>(0));
}
}
#endif
