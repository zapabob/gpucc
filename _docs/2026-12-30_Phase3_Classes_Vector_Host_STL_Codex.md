# Phase 3 classes, relocation and vendor STL | Codex

## Scope and decision

Baseline a2d244f. Extend the GPU C++ path for public inheritance, copy and
move construction and nontrivial vectors. Provide general inheritance and
unrestricted vendor header lookup using a separately selected native compiler.
The canonical prompt was absent. Applied the handoff fallback and existing
engineering, start gate, skill selection, security, application and C/C++ SOPs.
No downloads, dependency installation, system changes or edits in other repos.

Two explicit modes preserve the existing GPU-only compilation contract for
default invocations. A full vendor STL depends on a matching implementation
of templates, intrinsics, runtime and ABI. Running the installed toolchain for
the whole translation unit avoids mixing class layouts or exception models.
No automatic CPU fallback on GPU diagnostics. No claim of full GPU STL support.

## Implementation and coverage

- CPP-BASE. src/gpu_cpp_classes.inl and src/gpu_cpp_lower.cuh model one
  public base as the first subobject. Member lookup walks declared bases.
  Pointer and reference upcasts preserve qualifiers. Base initialization
  precedes members and base destruction follows derived cleanup, including
  failed constructors. Inline const-reference copy and rvalue-reference
  move overloads are distinct. std::move selects an rvalue binding.
- CPP-EH. src/gpu_cpp_lifetime.inl extends initializer lists, class catches,
  reference binding and exception payload construction. The private GPU ABI
  stays separate from vendor C++ exceptions.
- CPP-VEC. src/gpu_cpp_vector.inl, src/gpu_cpp_library.inl and
  src/gpu_cpp_runtime.inl implement local vectors of records, including
  owning elements. Growth constructs the tail while aliasing inputs are
  still valid. It relocates the prefix using a nonthrowing move when
  declared, otherwise a copy when available. Separate counts let rollback
  free only completed elements. Vector moves transfer storage. Reused slots
  are value-initialized for records with implicit default construction.
- CPP-HOST. src/main.cu and src/host_cpp.hpp implement --cxx-backend=host.
  One translation unit is compiled by cl.exe or c++ via argument vectors.
  No GPU headers or __cplusplus replacement. Same-filesystem staging keeps
  prior outputs intact on compilation and linking errors. Makefile tracks
  header dependencies and README.md documents both modes.
- QA. tests/cpp_classes.cpp and tests/cpp_classes_host.cpp compare the GPU
  object against renamed /EHsc MSVC code. tests/cpp_vendor.cpp tests a
  virtual diamond, RTTI, ranges, owning vectors, exceptions and associative
  containers. tests/cpp_headers.cpp includes 103 headers. CMakeLists.txt,
  tests/cpp_subset.cmake, tests/cpp_test_common.cmake and cpp_vendor.cmake
  exercise both routes, link inputs, output preservation and diagnostics.

## Self-review and limitations

The separate review skill was unavailable. Manual review covered completion
and failed builds/tests. A Windows helper collided with std::quoted during
argument-dependent lookup. Renamed it quote_crt_arg. The first negative
insert test expected the wrong diagnostic. Kept the rejection assertion and
matched the actual unsupported member error. An integration test showed
that /TP also treated a .obj as source. Scoped /Tp to the source pathname.
A relative /FI path was resolved from the source folder. Existing forced
include paths are now absolute, with a spaced-path regression test.
Checked reuse of popped vector storage and added a zero-initialization test.

The GPU path has no virtual/multiple inheritance, access-control system,
general template parsing, custom assignment operators or allocator model.
Choose the host path for those features. A throwing move with no copy can
leave earlier elements moved from. Windows host mode requires an initialized
MSVC x64 developer environment. Linux execution could not be checked here
because there is no installed WSL distribution. Next run the host driver
and default GPU suite on Linux. No formal standards conformance claim.

## Verification

- VS 2022 x64 developer shell, CUDA 13.5, cmake --build build-win -j1
  succeeded (classes-publish.txt). The ptxas warning about a statically
  unknown lowering stack size remains.
- With GPUCC_CLEAN_EXIT=1 and CUDA_VISIBLE_DEVICES set to each GPU UUID,
  compute-sanitizer --tool memcheck --error-exitcode 9 build-win/gpucc.exe
  -c tests/cpp_classes.cpp -o build-win/class_final_smXX.obj reported zero
  errors on RTX 3080 and RTX 5060 Ti (class-final-mem-86.txt and
  class-final-mem-120.txt). Get-FileHash returned SHA-256
  FD03FF3544D50B58A04965177B004ECF1FFEFE5247797F379FBF02260B4758BC
  for both objects and fc.exe /b found no differences.
- ctest --test-dir build-win -V -j2 passed all 17 tests with no skips in
  103.62 s (classes-verified.txt). GPU tests matched MSVC for 97 inheritance
  and copy/move cases and 65 vector/rollback cases. Debug CRT checkpoints
  passed after 1024 iterations. The vendor test compiled 103 headers,
  linked both a standalone executable and a separate object with spaces in
  its name, and checked the expected exit code 42. Verified -I/-D/-include
  with no visible CUDA device, bad options, missing headers and failed
  links preserving existing output. C99, zstd, SQLite, COFF and sm_86/
  sm_120 regression tests passed. Logs are local to the ignored build tree.
