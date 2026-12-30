# Phase 3 callbacks, dynamic storage and library subset | Codex

## Scope and decisions

Baseline master 3187e0c. Extend the existing single-translation-unit GPU C++
lowering pass for host programs. Preserve the C and CUDA/PTX paths. No external
dependency or vendor ABI added. Followed the handoff fallback because the
canonical CLAUDE-FABLE-5.md was unavailable. Applied the engineering baseline,
start gate, skill selection, security, application and C/C++ guidance.
The self-review skill was unavailable, so review was manual.

## Requirements, changes and tests

- CPP-CB. src/gpu_cpp_lower.cuh and src/gpu_cpp_library.inl intern signatures,
  resolve free function addresses against expected types and check indirect
  calls. The test passes int and double callbacks across the MSVC boundary
  and covers aliases, null fallback, overload selection and indirect invocation.
- CPP-HEAP. src/gpu_cpp_runtime.inl emits CRT allocation helpers with checked
  counts. new/delete and array forms support numeric and plain aggregate
  storage. Normal failures abort, nothrow returns null. tests/cpp_heap.cpp
  exercises negative counts, aggregate array zeroing, malloc/realloc/free
  and string terminators. The caller owns raw allocations.
- CPP-LIB. src/main.cu selects include/cpp markers for C++ inputs.
  Device lowering handles local numeric array/vector and narrow string
  storage, range loops, cleanup at block and jump exits, and selected numeric
  algorithms including heapsort. src/cpp.cu places the chosen runtime before
  the body using device copies. Makefile tracks both inline files. README.md
  lists supported operations and restrictions.
- tests/cpp_library.cpp and tests/cpp_library_host.cpp compare generated
  code to a renamed MSVC build of the same source. tests/cpp_subset.cmake
  also checks executable linking, eight invalid programs and preservation
  of prior output on rejection.

## Commands and evidence

VS 2022 x64 developer environment, CUDA 13.5, Release build. Local logs are
under the ignored build-win directory.

- cmake --build build-win -j1 (lib-resume.txt) linked gpucc.exe. ptxas
  warned that the lowering kernel stack size cannot be determined statically.
- ctest --test-dir build-win -V (lib-full.txt) took 102.25 s. 14 passed,
  zero failed, two sm_86 execution tests skipped. Both targets assembled,
  sm_120 executed. C99 39/39, zstd 128/128 and both SQLite sums 50005000.
  C++ matched MSVC for 129 library inputs including full output buffers.
  Debug CRT heap checks after 1024 iterations found no corruption or net
  allocations. The standalone library executable returned 42.
- With GPUCC_CLEAN_EXIT=1 and CUDA_VISIBLE_DEVICES=0, compute-sanitizer
  --tool memcheck --error-exitcode 9 build-win/gpucc.exe -c tests/cpp_library.cpp
  -o build-win/lib_smoke_0.obj reported zero errors (lib-mem-0.txt).
  Device 1 failed before instrumentation with CUDA error 100 (lib-mem-1.txt).
  nvidia-smi -L listed only an RTX 5060 Ti.
- An additional standalone heap program returned 42. Added it to CTest.
  ctest --test-dir build-win -R cpp_subset -V passed in 45.23 s
  (lib-final.txt). All 20 changed files were nonempty UTF-8 without NUL.

## Self-review and remaining risks

Interruption triggered an integrity check. Three untracked files were entirely
NUL bytes. Checked running processes and build timestamps before reconstructing
the string header and two library tests. Rebuilt and executed the tests rather
than trusting cached binaries. Kept the additional heap fixture in the suite.
No changes to shared policy or tool settings.

This is a bounded library subset. No general STL header parsing, container
copying, nested containers, member function pointers, exceptions or custom
destructors. Invalid raw pointer use and mismatched delete remain caller errors.
No physical out-of-memory injection, Linux run or sm_86 execution in this pass.
Repeat the two skipped tests and sanitizer on an sm_86 machine. Extend ownership
semantics before adding nontrivial element types.
