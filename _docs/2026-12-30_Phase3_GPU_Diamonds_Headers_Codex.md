# GPU C++ inheritance and header definitions | Codex

## Objective and constraints

Publish baseline 67ec12e, then extend GPU-native inheritance and header
compilation toward general C, C++ and CUDA support. The prior commit was
pushed to origin/master and its full SHA verified before editing. Work here
is an incremental subset. The canonical CLAUDE-FABLE-5.md was absent. The
handoff fallback uses the MILSPEC engineering baseline, implementation gate,
skill selection, security, application and C/C++ SOPs. No driver changes,
dependencies or changes to other repositories.

## Changes and trace

- CPP-MI. src/gpu_cpp_classes.inl and src/gpu_cpp_lower.cuh build ordered
  base tables on the device. Embedded paths are counted separately from
  shared virtual subtrees. A conversion helper adjusts each pointer once
  and preserves null. Qualified member access can select a particular side.
  Aggregate initialization accepts nested nonvirtual base lists.
- CPP-VB. src/gpu_cpp_lifetime.inl, src/gpu_cpp_classes.inl and
  src/gpu_cpp_vector.inl distinguish complete and base construction,
  bind virtual slots before initialization, unwind completed subobjects
  in reverse and adjust catches according to exception type. Reject
  implicit relocation of derived vector elements to prevent stale links.
- CPP-HDR. src/gpu_cpp_lower.cuh and src/gpu_cpp_library.inl resolve
  source-defined standard functions before built-ins. Pointer reference
  parameters, inline definitions, bitwise operators, shift precedence
  and constant evaluation support include/cpp/{algorithm,numeric,iterator,bit}.
  README.md documents APIs and limits.
- tests/cpp_subset.cmake, tests/cpp_diamond.cpp and cpp_diamond_host.cpp
  exercise ordinary and virtual bases, synthetic members, initialization,
  failed second-base construction, address identity, cleanup, secondary
  catch adjustment and negative diagnostics. tests/cpp_ranges.cpp,
  cpp_ranges.hpp and cpp_ranges_host.cpp cover nested includes, duplicate
  includes, iterator mutation, in-place differences, templates and bit
  operations. Invalid cases verify that an existing output survives.

## Commands and evidence

Windows x64 MSVC developer shell, configured build-win with sm_86 and sm_120.
Local build logs are generated artifacts.

~~~text
cmake --build build-win -j1
ctest --test-dir build-win -V -j2
build-win\gpucc.exe --cxx-backend=gpu -c tests\cpp_diamond.cpp -o build-win\diamond.obj
build-win\gpucc.exe --cxx-backend=gpu -c tests\cpp_ranges.cpp -o build-win\ranges.obj
~~~

For each GPU UUID selected by CUDA_VISIBLE_DEVICES with GPUCC_CLEAN_EXIT=1,
prefix each compile with compute-sanitizer --tool memcheck --error-exitcode 9
and suffix each object name with _sm86 or _sm120. All four runs returned
zero with zero errors in build-win/{diamond,ranges}-mem-{86,120}.txt.
fc.exe /b matched both pairs. SHA-256 values were

- diamond 8AA981037C00CE7A5897C74156728B4FB758A5C57C9ED3D50262BA3B14C42DF8
- ranges 39E6D6C025AB401EBBD03A1C4AC796124BD5EA305253626ACE54FEE8E2B14055

Final CTest run passed 17/17 in 141.53 seconds (build-win/diamond-final.txt),
including 39/39 C99 cases, zstd 128/128, SQLite sum 50005000, and PTX
assembly and execution on both target devices.

MSVC compiled independent reference functions and linked the harnesses.
97 inheritance inputs, 129 range inputs and 1572 bit inputs matched.
The separate cpp_vendor regression exercises the opt-in host backend.

## Review, remaining risks and next steps

Manual review on milestone completion and failed gates. The self-review
skill was unavailable in both local skill roots. An early build exposed
an incorrect handler member rename, restored to handler.base. The first
iterator test exposed rejection of pointer references. Positive advance
and invalid temporary tests now exercise this boundary. No policy changes.

Direct vendor header probe from build-win with verified MSVC include path
failed with exit 1 and C++ token 3, expected return type, recorded in
vendor-gpu-probe.txt. Reproduce in a developer shell with

~~~text
gpucc.exe --cxx-backend=gpu -I"%VCToolsInstallDir%include" -c ..\tests\cpp_headers.cpp -o vendor_gpu_probe.obj
~~~

No automatic host fallback or placeholder vendor headers. Next isolate
the vendor preprocessing and declaration failure, implement general
template parsing, instantiation and overload rules, and test headers
individually against the installed implementation. The GPU parser is
bounded and source ordered. Public bases only, eight combined base slots,
private layout with unused intermediate virtual backing storage, 1 MiB
record cap, no virtual method dispatch or vendor class ABI. Full C, C++,
CUDA and STL conformance remains open. Linux was not run. The build emits
the existing ptxas indeterminate stack warning for the lowering kernel.
