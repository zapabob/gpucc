# Phase 3 initial GPU C++ subset | Codex

## Baseline and requirements

Published the previous multidimensional CUDA and shared memory change with
`git push origin d599d42:refs/heads/master` and checked `git ls-remote origin refs/heads/master`
against `d599d42957d0d5211c617ef75050b58538e19672`. This separate milestone starts
the subset outlined in the Phase 1 design. The pre-implementation prompt remained
absent. Applied the stricter engineering, implementation gate, skill selection,
security, application, C and C++ guidance as directed. No new dependencies.
Manual completion review was used because the self-review skill was unavailable.

## Decisions and changes

- CPP-01. `src/main.cu`, `src/cpp_api.hpp`, `src/cpp.cu`, `src/frontend.cu`,
  `CMakeLists.txt` and `Makefile` select one .cpp/.cc/.cxx input on Arch D. A
  device arena holds the parser state and generated C text. Only status and
  descriptors return to the host for this pass. Re-lex and index on device
  without rerunning macros. Reuse the C IR and object writers. Existing C and
  CUDA inputs bypass lowering. No external compiler is used for translation.
- CPP-02. `src/gpu_cpp_lower.cuh` resolves one namespace level, typed exact
  overloads, public aggregate fields and methods, const checking, scalar lvalue
  references and local aliases. Methods take a hidden object pointer. Generated
  names encode scope, owner, specialization and scalar signature. C linkage
  and main retain their original names. No claim of MSVC C++ ABI equivalence.
- CPP-03. Retain expression trees for bounded constexpr evaluation including
  selected-only conditional branches, checked signed arithmetic and unsigned
  wrapping. Eagerly instantiate one-type function templates for int and unsigned.
  This avoids a deferred code-generation queue at the cost of extra symbols.
- CPP-04. `tests/cpp_subset.cpp`, `tests/cpp_host.cpp`, `tests/cpp_subset.cmake`
  and `README.md` cover usage, comparison with MSVC and failure semantics.

## Reproduction and verification

Windows x64, CUDA 13.5, VS 2022 x64 environment. Local logs in ignored `build-win/`.

```powershell
cmake --build build-win -j1
ctest --test-dir build-win -V
dumpbin /symbols build-win/subset.obj
# In a separate shell for the device-specific runs
$env:GPUCC_CLEAN_EXIT='1'
foreach ($i in 0,1) {
    $env:CUDA_VISIBLE_DEVICES="$i"
    compute-sanitizer --tool memcheck --error-exitcode 9 .\build-win\gpucc.exe -c tests\cpp_subset.cpp -o "build-win\cpp_smoke_$i.obj"
}
Get-FileHash build-win/cpp_smoke*.obj
git diff --cached --check
```

- `cpp-full.txt` recorded 16/16 pass in 103.64 seconds including PTX on
  SM 86 and 120, COFF overflow, C99 39/39, zstd 128/128 and SQLite 50005000
  for both compilers. `cpp-final-build.txt` recorded the successful build.
- CPP-01/02. The cpp_subset CTest compiled the same source with cl and gpucc,
  checked COFF symbols and linked both objects to an MSVC caller. 257/257 signed,
  unsigned and reference-update cases matched. The comparison also checks the
  conditional template against absolute values. The .cc program and README .cpp
  example both linked and exited 42.
- CPP-03/04. 13 negative .cxx cases checked diagnostics, exit 1 and existing
  output preservation. Cases include invalid reference writes, overloads,
  constexpr errors, qualifier mismatches and nesting limits.
- `cpp-mem-0.txt` and `cpp-mem-1.txt` recorded zero errors on RTX 3080 and
  RTX 5060 Ti. Both object files and the regular CTest object had SHA-256
  `FAF8107E3F087E91BB480E099A9BE71F6619DD442185208F4188FC902A9C54FC`.
- Review trigger was a first-run test mismatch. Both compilers returned -98 at
  input -128. The handwritten expectation omitted the field multiplier. The
  corrected independent expression is `i + 4 + 2*4*2 + 10`. Retained both reference
  checks instead of removing the arithmetic assertion. No PC-wide changes.

## Limitations and next steps

The initial semantic pass uses one GPU thread per input and bounded storage.
No throughput claim. ptxas cannot statically determine the recursive parser stack.
Only source-order definitions, exact integer types, simple statements and
constructor-free aggregates are supported. No standard library, exception handling,
general class templates, separate C++ linkage ABI, or language conformance claim.
Linux Makefile execution remains unverified on this Windows machine. Next test
Linux and extend scoped control flow, type conversions and lazy instantiation.
