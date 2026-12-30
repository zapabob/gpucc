# Phase 3 numeric conversions, pointers and arrays | Codex

## Baseline and scope

Published the preceding control-flow milestone with `git push origin 5c798f1:refs/heads/master`.
`git ls-remote origin refs/heads/master` returned `5c798f157ba3fd607f139020f066f3b26298aa08`.
This follow-up completes the requested features within the experimental single-unit
Arch D subset. The canonical pre-implementation prompt remained absent. Followed
the stricter engineering, start gate, research, skill selection, security, application
and C/C++ guidance per handoff. The self-review skill was unavailable. Performed
manual review without changing PC-wide rules or adding dependencies.

## Changes and traceability

- CONV-01. `src/gpu_cpp_lower.cuh` adds bool and typed conversion nodes for
  arithmetic, conditional expressions, calls, initialization, assignment, return
  and constexpr evaluation. Compare each argument rank and require a unique
  dominating overload. Template deduction still requires a matching type while
  an explicit specialization permits ordinary conversions. Mutable references
  require writable exact lvalues. Converted scalar const references use compound
  literals with block storage. See [conversion ranking](https://eel.is/c++draft/over.ics.rank)
  and [arithmetic conversions](https://eel.is/c++draft/expr.arith.conv).
- PTR-01. Intern pointer types with per-level qualification and row width.
  Check addresses, nullptr, dereference, offsets, differences, updates, member
  access and overload mangling. Parse postfix before unary operators so
  `*p++` advances the pointer. Keep storage and code generation on the GPU.
- ARR-01. Fixed local and internal file-scope arrays, inferred outer extents,
  partial initializers, aggregate elements, two-dimensional rows, subscript
  lvalues and sizeof. Preserve extents for sizeof and decay for calls following
  [array conversion](https://eel.is/c++draft/conv.array). Enforce integral constant
  bounds and a 65536-element ceiling.
- QA-01. `tests/cpp_memory.cpp`, `tests/cpp_memory_host.cpp` and
  `tests/cpp_subset.cmake` add symbol checks, MSVC comparison and failures.
  `README.md` documents the grammar, limits and tested standalone example.

## Commands and evidence

Windows x64, VS 2022 x64 shell, CUDA 13.5, Ninja Release. Raw logs under ignored `build-win/`.

```powershell
cmake --build build-win -j1
ctest --test-dir build-win -R cpp_subset -V
ctest --test-dir build-win -V
dumpbin /symbols build-win/memory.obj
.\build-win\gpucc.exe build-win\ptr_demo.cpp -o build-win\ptr_demo.exe
.\build-win\ptr_demo.exe
# Separate shell for device-specific verification
$env:GPUCC_CLEAN_EXIT='1'
foreach ($i in 0,1) {
    $env:CUDA_VISIBLE_DEVICES="$i"
    compute-sanitizer --tool memcheck --error-exitcode 9 .\build-win\gpucc.exe -c tests\cpp_memory.cpp -o "build-win\ptr_smoke_$i.obj"
}
Get-FileHash build-win/ptr_smoke*.obj,build-win/memory.obj
git diff --cached --check
```

- `ptr-full.txt` recorded 16/16 passed in 86.21 s, including all 45 C++
  diagnostic cases, 257 integer comparisons, 612 floating-point and 36 flow
  comparisons, PTX on SM 86 and 120, COFF overflow, C99 39/39, zstd 128/128
  and both SQLite results 50005000. Staged whitespace check passed.
- The new C++ fixture matched MSVC for 65 buffer lengths with untouched tails,
  65 local array/object cases and 1105 conversion cases. It also exercised null
  inputs, address returns and persistent global storage. The reference source
  deliberately triggers MSVC C4244 and C4018. Only that invocation disables those
  two warnings. The host checker retains /W4 /WX. The standalone program exited 42.
- `ptr-mem-0.txt` and `ptr-mem-1.txt` show zero memcheck errors and exit 0.
  RTX 3080, RTX 5060 Ti and the ordinary build produced identical COFF objects
  with SHA-256 `E71D235CEB069E75128A4C9351548BA0E8EE4A3F90E9A4C98FC24B954714E90D`.
- Review triggers included a duplicate storage symbol when extending the manual
  oracle build. Renamed the MSVC reference entry consistently in the CTest recipe.
  Replaced the obsolete rejection of `id<unsigned>(42)` with a linked execution
  returning 42 and a distinct rejection for a mismatched mutable reference.
  Negative checks validate both the diagnostic and preservation of prior output.

## Limits and next verification

This is a bounded subset. Sizes use unsigned 32-bit values and pointer differences
use signed 32-bit values. Fixed arrays support up to two dimensions. Four explicit
stars per declarator, 128 interned pointer types and internal file-scope arrays.
No arbitrary nested declarators, function pointers, dynamic allocation, general
C++ library or full standard conversion sequence support. The caller remains
responsible for pointer lifetime and bounds. ptxas still warns about static stack
estimation for the recursive parser. Linux execution remains unverified. Next
verify Linux and extend native-width size and difference types.
