# 2026-12-30 GPUCC Phase 2 follow-up | Codex

## Scope and baseline

Published the requested Phase 2 PTX baseline with `git push origin 346872d:refs/heads/master`.
`git ls-remote origin refs/heads/master` returned `346872d06d217e1eeb88ce46137445feae069ef3`.
The follow-up is a separate local change for automatic host launches and dynamic shared storage.
Applied the implementation start gate, deep research, MILSPEC engineering, skill selection,
security, application and C/C++ guidance. The canonical CLAUDE-FABLE-5.md was absent.
Continued under the stricter SOP as directed. The self-review skill was unavailable,
so the review below was performed manually. No PC-wide settings were changed.

## Decisions and implementation

- HOST-01. `src/main.cu`, `src/ptx_api.hpp` and `src/ptx.cu` add an opt-in
  `--emit-host` single C++17 header containing null-terminated PTX bytes and typed
  CUDA Driver API entry points. This keeps the existing output writer and avoids
  partial PTX/header pairs. Ordinary `--ptx` keeps its launch comments.
- HOST-02. `src/gpu_ptx_emit.cuh` emits one direct invocation per kernel and one
  ordered function per source wrapper. Checked expression temporaries, indexed parameters,
  CUstream forwarding and CUresult propagation avoid copying arbitrary expressions into C++.
  Explicit caller ownership of context, module and synchronization avoids hidden stream waits.
- SMEM-01. Unsized extern shared arrays alias a single aligned PTX symbol.
  The third launch argument specifies per-block bytes. The direct entry checks a
  conservative 48 KiB total after accounting for static allocations.
- QA-01. `tests/ptx_kernels.cu`, `tests/ptx_driver.cpp`, `tests/ptx_invalid.cmake`
  and `CMakeLists.txt` cover generated and plain outputs. `README.md` documents usage.

NVIDIA references used for the implementation
[CUDA kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html),
[PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html),
[module management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html)
and [execution control](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html).

## Verification on Windows x64

VS 2022 x64 environment, CUDA 13.5, Ninja Release, SM 86 and SM 120 hardware.
Local raw logs are under ignored `build-win/`. The commands and results below are durable evidence.

```powershell
cmake --build build-win -j1
ctest --test-dir build-win -V
ctest --test-dir build-win -R ptx_ -V
ctest --test-dir build-win -R ptx_host_86_execute -V
foreach ($sm in 86,120) {
    foreach ($tool in 'memcheck','synccheck','racecheck') {
        compute-sanitizer --tool $tool --error-exitcode 9 ".\build-win\ptx_host_${sm}.exe" embedded $sm
    }
}
git diff --check
```

- HOST-01/02, SMEM-01. `hosttests.txt` recorded 15/15 pass in 67.87 s.
  Both PTX targets assembled with ptxas and executed. MSVC compiled both generated
  headers. Each generated driver matched 256/256 values for each of eight comparisons,
  including SAXPY with untouched tail, dynamic reversal at widths 32 and 128 on a
  non-default stream, and both the intermediate and final values of two ordered launches.
  Zero divisor, overflow and invalid shared budgets returned CUDA_ERROR_INVALID_VALUE.
- QA-01. C99 39/39, COFF relocation counts 65534/65535/65536, zstd 128/128 identical
  and both SQLite sums 50005000. `host-<sm>-<tool>.txt` recorded exit 0 on all six runs,
  no memcheck or synccheck errors and no racecheck hazards.
- Completion review. `ninja -C build-win -t deps CMakeFiles/ptx_host_86.dir/tests/ptx_driver.cpp.obj`
  reported zero dependencies with localized MSVC output. A stale executable could hide
  regressions. Explicit header-dependent harness copies replace reliance on include scanning
  without cleaning unrelated targets. After this test-only fix and adding default header
  coverage, `host-repeat.txt` recorded 13/13 PTX tests passed, including malformed inputs
  with preserved output. `host-rebuild.txt` recorded the repeated generation, compilation,
  link and execution of SM 86, 3/3 passed. Whitespace check passed.

## Limits and next work

One generated module per program, one-dimensional launch expressions, signed 32-bit
checked arithmetic, named arguments and a 64 KiB per-definition output slice.
The caller must size storage for actual indices and synchronize asynchronous work.
No automatic bounds proof, dynamic allocation opt-in above 48 KiB or general CUDA runtime
translation. ptxas still warns that the recursive emitter stack size cannot be determined
statically. Linux was not exercised on this Windows machine. Next add per-module namespacing,
multidimensional launch configurations and Linux integration runs.
