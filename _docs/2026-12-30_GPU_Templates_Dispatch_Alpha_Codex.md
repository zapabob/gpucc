# GPU templates, dispatch and Windows alpha | Codex

## Request and baseline

Start from 512b177 on zapabob/gpucc master. Expand the GPU compiler toward
general templates, virtual calls and standard headers. Rewrite the README
and publish a tagged release. No earlier tags or releases were present.
Use v0.1.0-alpha.1 as a prerelease because the vendor header probe fails
and C, C++ and CUDA coverage is incomplete. No automatic backend changes.

The PC canonical prompt was missing. Applied the handoff fallback with the
engineering baseline, implementation gate, skill selection, security,
application and C/C++ SOPs. No new dependencies or system changes.

## Implementation

- TPL. src/gpu_cpp_templates.inl scans for concrete class template uses and
  specializes up to two type arguments. Free functions instantiate over
  four numeric types per parameter. src/gpu_cpp_lower.cuh handles type
  identities, specialization names, overload checks, callable objects and
  a 256-function table. include/cpp/functional and include/cpp/optional
  contain definitions compiled by this path.
- VIRT. src/gpu_cpp_dispatch.inl resolves final overriders inside one input.
  The generated C dispatch functions use a type tag and complete-object
  pointer. src/gpu_cpp_classes.inl, gpu_cpp_objects.inl, gpu_cpp_lifetime.inl
  and gpu_cpp_vector.inl handle active types, adjusted delete, abstract
  construction checks and restrictions on raw copies of polymorphic values.
  The private layout adds 16 bytes to each polymorphic subobject.
- QA. tests/cpp_subset.cmake exercises tests/cpp_dispatch.cpp,
  cpp_templates.cpp and their _host.cpp MSVC oracles. Negative tests cover
  abstract construction, override mismatches, final classes, conflicting
  overriders and invalid template arguments. The compiler must preserve
  existing output files on rejection.
- DOC. README.md covers installation, backends and first commands.
  docs/cpp.md, docs/cuda.md and docs/linux-workflow.md retain detailed
  examples and limitations.

## Verification

From an x64 VS 2022 developer shell, using the configured CUDA 13.5 build
for SM 86 and SM 120, run

~~~text
cmake --build build-win -j1
ctest --test-dir build-win -V -j2
build-win\gpucc.exe --cxx-backend=gpu -c tests\cpp_dispatch.cpp -o build-win\dispatch.obj
build-win\gpucc.exe --cxx-backend=gpu -c tests\cpp_templates.cpp -o build-win\templates.obj
~~~

Local logs build-win/classes-instances.txt and build-win/alpha-suite.txt.
17/17 passed in 124.24 seconds. Both new programs matched MSVC and an
independent formula on 257 inputs each. The suite includes C99 39/39,
Win64 interop, SQLite, zstd and both PTX targets. cpp_vendor is a separate
host-only test. The standalone Shape test returned 25 for a heap-allocated
square accessed and deleted via an abstract base.

For each device UUID, set CUDA_VISIBLE_DEVICES and GPUCC_CLEAN_EXIT=1,
then prefix both compile commands with compute-sanitizer --tool memcheck
--error-exitcode 9. Four runs returned 0 with zero errors. Local evidence
build-win/{dispatch,templates}-mem-{86,120}.txt. fc.exe /b matched the
corresponding COFF files with the following SHA-256 values.

- dispatch 1436F627B2E6291171B581C3D141E657BFE9F2E01B1BD7AE329CDCDBAA8250DB
- templates 26FCFC9F215B3568CF129133B814355E2311C1DF0D3056A6201FEEF017A4255C

## Self-review and remaining work

Milestone and failed coverage gate triggered a manual review. The local
self-review skill was unavailable. Avoided consuming all record slots for
unused header definitions by scanning concrete class uses before emission.
Added the virtual diamond and record-pointer template cases to verify this
change. No changes to PC policy. Avoided claiming compliance based on host
tests. In build-win, the following command exited 1 with C++ token 3,
expected return type (alpha-vendor.txt).

~~~text
gpucc.exe --cxx-backend=gpu -I"%VCToolsInstallDir%include" -c ..\tests\cpp_headers.cpp -o alpha_vendor.obj
~~~

Next isolate unsupported vendor declarations and preprocessing, then add
dependent lookup, nested template instantiation, standard-library runtime
support and conformance tests. No general vendor ABI, RTTI, throwing
virtual methods or unrestricted STL support. Unused class template bodies
only receive a structural scan. The compiler assumes valid source in
many paths. Linux was not retested here. ptxas still warns that the
lowering kernel stack size cannot be statically determined.
