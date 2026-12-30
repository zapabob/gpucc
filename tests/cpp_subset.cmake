function(run expected)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE rc OUTPUT_VARIABLE output
                  ERROR_VARIABLE error TIMEOUT 90)
  if(NOT "${rc}" STREQUAL "${expected}")
    message(FATAL_ERROR "${ARGN} returned ${rc}\n${output}\n${error}")
  endif()
  set(log "${output}${error}" PARENT_SCOPE)
endfunction()

set(src "${CMAKE_CURRENT_LIST_DIR}")
run(0 "${compiler}" -c "${src}/cpp_subset.cpp" -o subset.obj)
run(0 dumpbin /symbols subset.obj)
foreach(symbol IN ITEMS gcpp_N4calcF4pick_i gcpp_N4calcF4pick_j gcpp_N4calcF5twice_Tii
                        gcpp_N4calcF5twice_Tjj gcpp_N4calcM7CounterF3add_i exercise_unsigned)
  if(NOT log MATCHES "External +[|] ${symbol}")
    message(FATAL_ERROR "Missing ${symbol} in ${log}")
  endif()
endforeach()
run(0 cl /nologo /W4 /WX /O2 /std:c++17 /c /Dchoose=reference_choose /Dexercise=reference
    /Dexercise_unsigned=reference_unsigned /Foreference.obj "${src}/cpp_subset.cpp")
run(0 cl /nologo /W4 /WX /O2 /std:c++17 "${src}/cpp_host.cpp" reference.obj subset.obj)
run(0 ./cpp_host.exe)
message(STATUS "${log}")

run(0 "${compiler}" -c "${src}/cpp_flow.cpp" -o flow.obj)
run(0 dumpbin /symbols flow.obj)
foreach(symbol IN ITEMS gcpp_N4mathF6adjust_f gcpp_N4mathF6adjust_d
                        gcpp_N4mathF7product_Tfff gcpp_N4mathF7product_Tddd)
  if(NOT log MATCHES "External +[|] ${symbol}")
    message(FATAL_ERROR "Missing ${symbol} in ${log}")
  endif()
endforeach()
run(0 cl /nologo /W4 /WX /std:c++17 /O2 /fp:strict /c /Dsum_float=ref_float
    /Dsum_double=ref_double /Dclassify=ref_classify /Foref_flow.obj "${src}/cpp_flow.cpp")
run(0 cl /nologo /W4 /WX /std:c++17 /O2 "${src}/cpp_flow_host.cpp" ref_flow.obj flow.obj)
run(0 ./cpp_flow_host.exe)
message(STATUS "${log}")

file(WRITE cpp_main.cc "namespace n { constexpr int x = 21; } int main(){switch(n::x){case 21: return n::x * 2; default: return 1;}}")
run(0 "${compiler}" cpp_main.cc -o cpp_main.exe)
run(42 ./cpp_main.exe)

function(reject source reason)
  file(WRITE invalid.cxx "${source}")
  file(WRITE invalid_cpp.obj "preserve")
  run(1 "${compiler}" -c invalid.cxx -o invalid_cpp.obj)
  file(READ invalid_cpp.obj contents)
  if(NOT contents STREQUAL "preserve" OR NOT log MATCHES "${reason}")
    message(FATAL_ERROR "Invalid rejection for ${source} (${log})")
  endif()
endfunction()
reject("int f(int x){return x;} int f(int y){return y;}" "duplicate overload")
reject("int f(int& x){return x;} int main(){return f(2);}" "reference binding")
reject("int f(const int& x){x=3;return x;}" "writable scalar")
reject("int f(int x){constexpr int y=x;return y;}" "not a constant expression")
reject("constexpr int bad=1/0; int main(){return bad;}" "constexpr division")
reject("constexpr int bad=2147483647+1; int main(){return bad;}" "constexpr overflow")
reject("template<class T> T id(T x){return x;} int main(){return id<unsigned>(1);}" "no exact overload")
reject("class X { int x; };" "public aggregates")
reject("namespace n { int f(){return 0;}" "unterminated namespace")
reject("int main(){return unknown();}" "no exact overload")
reject("int main(){return 1 ? 2;}" "in conditional")
reject("int f(int x){constexpr int x=3;return x;}" "duplicate local")
string(REPEAT "(" 20 opens)
string(REPEAT ")" 20 closes)
reject("int main(){return ${opens}1${closes};}" "nesting limit")
reject("float f(float x){return x%1.0f;}" "floating remainder")
reject("double f(){return 1.0L;}" "long double")
reject("constexpr double x=1.0/0.0; int main(){return 0;}" "constexpr division")
reject("int f(){break;return 1;}" "invalid jump")
reject("int f(){switch(1){case 1: continue;} return 1;}" "invalid jump")
reject("int f(){for(int i=0;i<3;++i){} return i;}" "unknown name")
reject("int f(int i){if(i)return 1;}" "missing return")
reject("int f(int i){switch(i){case 1: break;case 1:break;}return 2;}" "duplicate case")
reject("int f(float x){switch(x){}return 0;}" "switch requires integer")
reject("int f(){do {} return 0;}" "expected while")
reject("int f(){for(const int i=0;i<1;i++){}return 0;}" "writable scalar")
string(REPEAT "if (1) {" 19 blocks)
string(REPEAT "}" 19 ends)
reject("int main(){${blocks}return 1;${ends}return 0;}" "statement nesting limit")
file(WRITE flow_scope.cpp [=[
constexpr double twice(double x) { return x + x; }
constexpr double scale = twice(0.125);
int main() {
    int x = 40;
    { int x = 1; x += 10; }
    for (;;) {
        x += 2;
        break;
    }
    double d = 1.0;
    while (d > 0.0) d -= scale;
    if (d != 0.0) return 1;
    return x;
}
 ]=])
run(0 "${compiler}" flow_scope.cpp -o flow_scope.exe)
run(42 ./flow_scope.exe)
