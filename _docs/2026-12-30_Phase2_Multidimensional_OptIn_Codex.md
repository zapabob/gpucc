# GPUCC multidimensional launches and dynamic shared memory opt-in

## Baseline and requirements

2026-12-30, Codex. Published the existing host generator and shared-array implementation
with `git push origin d3f5d8a:refs/heads/master`. `git ls-remote origin refs/heads/master`
matched `d3f5d8a0f6f05c1074758d1e56a8292235785637`. The following extension is separate.
The pre-implementation prompt remained absent. Applied the stricter MILSPEC engineering,
start gate, research, security, application and C/C++ guidance per handoff. Manual
completion review was used because the self-review skill file was absent.

## Implementation and rationale

- DIM-01. `src/gpu_ptx_emit.cuh` recognizes wrapper dim3 parameters, constructor
  declarations, inline constructors and component reads. Separate local and launch
  temporary scopes allow repeated launches. `src/ptx.cu` emits Shape and a common
  checked dispatcher for scalar and 2D/3D calls. Per-axis checks precede multiplication.
- MEM-02. Static storage keeps its 48 KiB cap. The generated Driver API code checks
  the current function limit before requesting opt-in. It subtracts JIT-reported
  static bytes from the current device limit. Setting a consistent maximum avoids
  reducing another caller's ceiling. Each launch still requests its own byte count.
  A fixed architecture table would ignore actual module and device limits.
  See [NVIDIA cuFuncSetAttribute and cuLaunchKernel](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXEC.html).
- `README.md` documents source syntax, ownership and limits. Tests are in
  `tests/ptx_kernels.cu`, `tests/ptx_driver.cpp` and `tests/ptx_invalid.cmake`.

## Verification

Windows x64, VS 2022, CUDA 13.5, Ninja Release. Local raw logs in ignored `build-win/`.

```powershell
cmake --build build-win -j1
ctest --test-dir build-win -V
ctest --test-dir build-win -R ptx_ -V
foreach ($sm in 86,120) {
    foreach ($tool in 'memcheck','synccheck','racecheck') {
        compute-sanitizer --tool $tool --error-exitcode 9 ".\build-win\ptx_host_${sm}.exe" embedded $sm
    }
}
git diff --check
```

- `dim-tests.txt` recorded 15/15 pass (71.52 s), C99 39/39, COFF overflow,
  zstd 128/128 and SQLite 50005000 in both runs. After adding const locals and axis
  reads, rebuilt and repeated PTX tests in `dim-repeat.txt`, 13/13 pass (23.79 s).
- DIM-01. Both SM 86 and SM 120 assembled PTX and executed generated C++ wrappers.
  2D and 3D coordinates each matched 256/256. Tests reject zero dimensions,
  extra components, invalid member names, floating axes, oversized grid z,
  block z and block products. Invalid compilation preserves the original output.
- MEM-02. On each device the opt-in limit was 101376 bytes with 256 static bytes.
  Each tail check matched 64/64 with 65536, 101120, 49152 and 4096 dynamic bytes.
  101121 bytes returned CUDA_ERROR_INVALID_VALUE. Static arrays above 48 KiB
  were rejected. `dim-<sm>-<tool>.txt` recorded six zero exits, no memory or
  synchronization errors and zero race hazards. Whitespace check passed.
- Completion review retained the existing one-dimensional API through conversion.
  No shared policy changes. ptxas still warns about the recursive emitter stack.

## Remaining scope

Generated C++ uses the current context and modifies the loaded function's attribute.
Plain PTX callers configure opt-in themselves. Dynamic indices and buffer sizes remain
the caller's responsibility. The parser supports constructor-style dim3 locals, not
general C++ initialization or reassignments. Linux and concurrent host launches were
not exercised. Next verify the generated header on Linux and test concurrent streams.
