// Requires the actual C++20 library and native ABI.
#include <algorithm>
#include <cassert>
#include <concepts>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

struct Root {
    virtual ~Root() = default;
    virtual int value() const = 0;
};
struct Left : virtual Root { int l = 1; };
struct Right : virtual Root { int r = 2; };
struct Item final : Left, Right {
    std::unique_ptr<int> p;
    explicit Item(int n) : p(std::make_unique<int>(n)) {}
    Item(const Item& x) : Item(*x.p) {}
    Item(Item&&) noexcept = default;
    int value() const override { return *p + l + r; }
};
static_assert(std::derived_from<Item, Root>);

extern "C" int vendor_test() {
    std::vector<Item> v;
    Item original(4);
    v.push_back(original);
    v.push_back(std::move(original));
    for (int i=0; i<100; ++i) v.emplace_back(i);
    if (original.p || v.front().p == v[1].p) return 1;
    Root& ref = v.back();
    if (!dynamic_cast<Right*>(&ref) || ref.value()!=102) return 2;
    std::span<Item> view(v);
    std::map<std::string, std::variant<int,std::string>> m;
    for (int k : view | std::views::transform(&Item::value) | std::views::take(2))
        m[std::to_string(k)] = k;
    std::optional<int> x = std::get<int>(m.at("7"));
    try { (void)v.at(999); } catch (const std::out_of_range&) { return *x + 35; }
    return 3;
}
#ifndef OBJECT_ONLY
int main() { return vendor_test(); }
#endif
