# Phase 3 exception classes, object arrays and STL extensions | Codex

## Request, constraints and baseline

Publish the previous milestone and extend the existing single-unit C++ subset.
Pushed 21a2d93 to master and verified remote HEAD
21a2d93fc3c655e3f6bee08d821a41e211a035a8 with git ls-remote.
The canonical prompt remained unavailable. Applied the handoff fallback using
the engineering baseline, implementation gate, skill selection, security,
application, C and C++ guidance. No new external dependency or ABI.

## Requirements and changes

- EH-2. src/gpu_cpp_lifetime.inl, src/gpu_cpp_lower.cuh and
  src/gpu_cpp_runtime.inl transfer ownership of an exception payload through
  the existing private error parameter. User-defined objects are constructed
  in stable heap storage. Memberwise copies support named throws and value
  handlers. Reference catches alias the payload. Cleanup destroys and frees
  it on handler exit unless ownership moved via rethrow. The include/cpp
  exception and stdexcept headers expose built-in standard exception names,
  base matching and what() on owned message copies.
- LIFE-2. src/gpu_cpp_objects.inl, src/gpu_cpp_library.inl and Makefile
  add one-dimensional fixed arrays, std::array and dynamic object storage.
  A live count advances after each successful constructor. Cleanup reverses
  only the completed prefix and also frees failed heap allocations.
  The dynamic count prefix preserves alignment up to eight bytes.
- STL-2. Numeric vector insert/erase, predicate algorithms, remove, unique,
  direct at() bounds exceptions and reference loops over object arrays.
  README.md describes supported syntax and limits.
- QA-2. tests/cpp_objects.cpp, tests/cpp_objects_host.cpp and
  tests/cpp_subset.cmake compare seven entry points against /EHsc MSVC
  over 65 inputs. Exercised first, middle and last constructor failure,
  zero-sized new[], scalar new/delete, reverse destruction, typed catches,
  message lifetime, mutation through rethrow, side-effecting indices,
  erase/remove and empty ranges. Debug CRT checkpoints surround 1024
  iterations. Nine added rejection cases verify diagnostics and preservation
  of existing output. Updated the old blanket rejection of object arrays
  to cover the unsupported multidimensional case.

## Self-review and limitations

Manual review on completion and after a failed mutable front() test because
the self-review skill was unavailable. The original object-array binding
marked every fixed container readonly. Preserving the declared qualifier
fixed writes and the negative const test guards against regression.
Review found that copying an indexed exception field-by-field could evaluate
the subscript repeatedly. Materializing one source address fixed this and
throw errors[i++] now has an MSVC comparison. Rejected raw byte copies of
nontrivial containers and blanket acceptance of multidimensional objects.

The target is the bounded gpucc subset. No general inheritance, user-defined
copy/move constructors, nested nontrivial members, object vectors or native
C++ exception ABI. Object std::array does not support at/fill. Use a separate
initializer for checked at() access in complex expressions or loop headers,
where the inline helper otherwise aborts. Heap allocation failure still uses
the existing abort/nothrow behavior. Linux and real memory exhaustion were
not tested. Next extend expression-level propagation and nontrivial element
moves before supporting owning vectors.

## Reproduction and evidence

Local build-win logs are ignored. VS 2022 x64, CUDA 13.5, Release.
- cmake --build build-win -j1 linked gpucc.exe (objects-bounds.txt).
  The ptxas warning about statically unknown kernel stack size remains.
- With GPUCC_CLEAN_EXIT=1 and CUDA_VISIBLE_DEVICES set to each GPU UUID,
  compute-sanitizer --tool memcheck --error-exitcode 9 build-win/gpucc.exe
  -c tests/cpp_objects.cpp -o build-win/objects_smXX.obj returned zero
  errors for RTX 3080 and RTX 5060 Ti (objects-mem-86.txt and
  objects-mem-120.txt). Get-FileHash reported identical SHA-256
  8DB983F38B34F31D99CB5AAA6009D435A273C381618379C3C70CCF62D6831173.
  fc.exe /b also confirmed no byte differences.
- ctest --test-dir build-win -V (objects-final.txt) passed 16/16 with no
  skips in 112.08 s, including sm_86 and sm_120 execution, the new C++
  equivalence and heap tests, C99 39/39, zstd 128/128 and equal SQLite
  sums of 50005000. Checked all 13 changed files for NULs and UTF-8.
