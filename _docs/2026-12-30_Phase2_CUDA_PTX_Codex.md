# Phase 2 CUDA to PTX, first device subset

## Objective and baseline

The request was to publish Phase 1 and proceed with device code generation. Phase 1 was committed as 895098bbb5d1860617e31bdc2f084c4990213531 and verified on zapabob/gpucc master with git ls-remote. Git had no local author identity. The authenticated account and its GitHub noreply address were supplied per command without editing configuration.

The missing pre-implementation file was still absent. The handoff's stricter gate remained in effect. Skills applied were deepresearch-defense-standard and milspec-codex-standard. SOPs were Common, Implementation Start Gate, Skill Selection, DeepResearch, Security, Application Development, C and CPP. No project AGENTS was present. The self-review skill remained unavailable in both user skill roots. Manual review covered requirements, failures, evidence and limitations. No standards or skills were modified.

## Implementation and traceability

* P2-01. src/main.cu, src/ptx_api.hpp, CMakeLists.txt, Makefile. Single .cu files use the GPU frontend and skip native object emission and linking. Target macros follow the requested SM. Native C remains on its previous backend.
* P2-02. src/gpu_ptx_emit.cuh, src/ptx.cu. A GPU pass indexes signatures and validates function boundaries. A second pass emits one function per thread to bounded slices. The host joins completed slices in source order, adding version, target and address size. PTX uses 64-bit addresses, scalar helpers, parameter loads, typed arithmetic, conditional branches, integer loops, global and static shared memory and barriers. Invalid slices stop the output writer. ptxas is an independent verifier.
* P2-03. Host launch expressions are checked against earlier kernels. Grid, block and named argument tokens are retained in PTX comments. No generated host launch code. tests/ptx_driver.cpp uses the CUDA Driver API to JIT and launch each sample independently.
* P2-04. tests/ptx_kernels.cu exercises four kernels with 256 values per kernel per device. tests/ptx_bad.cu, tests/ptx_bad_store.cu and tests/ptx_invalid.cmake cover rejection, default output, wrong targets, const writes, argument count and preservation of existing inputs/outputs. README.md documents the supported syntax and limits.

## Commands

~~~powershell
git diff --cached --check
git push origin HEAD:master
git ls-remote origin refs/heads/master
cmake --build build-win -j1
ctest --test-dir build-win -R ptx_ -V
ctest --test-dir build-win -V
$env:CUDA_VISIBLE_DEVICES='1'
compute-sanitizer --error-exitcode 9 build-win/gpucc.exe --gpu-architecture=sm_120 tests/ptx_kernels.cu -o build-win/checked.ptx
compute-sanitizer --error-exitcode 9 build-win/ptx_driver.exe build-win/checked.ptx 120
~~~

The existing build-win preset cache includes the optional Phase 1 zstd and SQLite sources. The test harness also assembles both generated PTX modules with ptxas before the independent driver checks. Only one Ninja worker was used while other builds were active.

## References

- https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
- https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html
- https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html

## Residual risks and next steps

Bounded scalar subset, no general C++, file-scope device variables, templates, dynamic shared memory or executable host wrappers. Token positions are post-preprocessing. CUDA headers and arbitrary host statements are outside the supported input grammar. The first implementation prioritizes correctness tests over throughput. Recursive device parsing has an NVIDIA ptxas static stack-size warning despite explicit nesting guards. Windows CUDA 13.5 only was tested. The Linux Makefile path still needs Linux execution. Next validate larger kernels and add separate host-launch lowering with explicit module and stream ownership. No claim of full CUDA compatibility or formal conformance.

## Captured verification, 2026-12-30 JST

Final CTest log under build-win/phase2.txt. Tests 3 and 6 select compute capability 8.6 and 12.0 respectively. Both executed without a skip. Each compared 1024 outputs with CPU expectations including canaries. Compute Sanitizer memcheck on SM 120 covered the four-kernel emitter and driver before the final CLI/profile changes. The final suite reran those kernels on both devices. Timing includes competing builds and should not be used as a performance baseline.

~~~text
phase2.txt
1/9 Test #1: ptx_emit_86 ......................   Passed    2.57 sec
2/9 Test #2: ptx_assemble_86 ..................   Passed    0.06 sec
3: saxpy including untouched tail: 256/256 values matched
3: grid-stride loop: 256/256 values matched
3: shared reversal: 256/256 values matched
3: 2D coordinates: 256/256 values matched
3/9 Test #3: ptx_execute_86 ...................   Passed    0.28 sec
4/9 Test #4: ptx_emit_120 .....................   Passed    0.79 sec
5/9 Test #5: ptx_assemble_120 .................   Passed    0.07 sec
6: saxpy including untouched tail: 256/256 values matched
6: grid-stride loop: 256/256 values matched
6: shared reversal: 256/256 values matched
6: 2D coordinates: 256/256 values matched
6/9 Test #6: ptx_execute_120 ..................   Passed    0.32 sec
7/9 Test #7: ptx_invalid ......................   Passed    2.47 sec
8/9 Test #8: coff_overflow ....................   Passed    0.33 sec
9: -- C99 TORTURE SUITE: 39 PASSED, 0 FAILED
9: -- zstd 128/128 identical, 1M calls gpucc 19.147 ms, cl 7.290 ms
9: -- sqlgpu 100 x sum(1..10000) = 50005000, 1946.830 ms
9: -- sqlref 100 x sum(1..10000) = 50005000, 461.483 ms
9/9 Test #9: win64_abi ........................   Passed   48.19 sec
100% tests passed, 0 tests failed out of 9
ptx_memcheck.txt
========= ERROR SUMMARY: 0 errors
ptx_driver_memcheck.txt
========= ERROR SUMMARY: 0 errors
~~~

Review retained explicit target rejection and output-preservation tests. No external PTX generator or alternative compiler is used to produce the PTX. The Phase 2 changes form a separate local commit after the requested Phase 1 push.
