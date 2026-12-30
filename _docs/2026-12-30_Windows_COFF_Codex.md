# Windows AMD64 COFF and C99 validation

## Objective and baseline

Implement Phase 1 of the Antigravity design on master. Preserve the Linux Makefile, SysV and ELF path. Phase 2 CUDA source parsing and Phase 3 C++ remain separate work. The original design file was untracked at intake and is unchanged.

The canonical CLAUDE-FABLE-5.md was absent at the requested location. Per the handoff, the stricter PC baseline applies. Home and Codex AGENTS were present. No project AGENTS was found. Applied deepresearch-defense-standard, milspec-codex-standard, Common, Implementation Start Gate, Skill Selection, DeepResearch, Security, Application Development, CPP and C SOPs. The requested agent-self-review-evolution skill was absent under both skill roots. Manual self-review covered the failed build and runtime gates. No policy or skill changes. No claim of formal conformance.

## Requirements, changes and decisions

* REQ-W1-01. CMakeLists.txt, CMakePresets.json, .gitignore, src/platform_win32.hpp, compiler_api.hpp, host_vfs.hpp, main.cu, host_asm_emit.hpp, host_mini_x86_asm.hpp and gpucc_client.c. Direct Arch D only on Windows. Binary CRT file descriptors, Win32 enumeration, VirtualAlloc and synchronous _spawnvp of link.exe in the VS environment. Directory descriptor caching stays POSIX-only. Windows paths use narrow strings. No additional dependency. Preset uses -Ofc=max to bound device build time under concurrent Strata builds. NVIDIA ptxas cannot infer all recursive kernel stack sizes. These warnings remain visible.
* REQ-W1-02. Makefile tracks the new header. src/common.cuh and gpu_elf.cuh isolate packing and share layout. src/gpu_struct_index.cuh explicitly aligns the shared int4 source. Compute Sanitizer identified an invalid 16-byte shared read at 0x4b4 in k_idx_fused_emit on the first run. src/gpu_preprocess.cuh uses context fields directly. Linux execution remains unverified because WSL has no installed distribution.
* REQ-W1-05. src/gpu_coff.cuh, arch_d.cu. Three device stages share function placement, resolve symbol references, compute aligned offsets and emit headers, four sections, auxiliary records, strings, inline addends and code. REL32 adds four. The overflow marker includes itself. The first zstd link exposed spurious undefined prototypes. Only actual relocation targets and definitions now enter the table. Unsupported relocations and sections stop output. No host ELF conversion.
* REQ-W1-03/04. src/gpu_types.cuh, gpu_decl_pass.cuh, gpu_func_codegen.cuh, gpu_ir.cuh, host_vfs.hpp, include/{limits,stdarg,stddef,stdint}.h and include/win64/*.h. Target-specific long widths, parameter homes, floating point duplication, stack slots, aggregate copies, hidden return pointer, saved RSI/RDI, pointer varargs and stack probes. Windows bypasses the optional SysV lean parser. CRLF normalization precedes VFS scanning because CR-to-space conversion broke line continuation and produced a false success with zero checks. The CTest gate now requires exactly 39 passes. The missing strchr prototype initially truncated pointers in sqlite3_str_vappendf. Added pointer-returning CRT prototypes and exercised the failing path again.
* REQ-W1-06. README.md and tests/win64* cover native linking, ABI calls, relocation boundaries, C99, zstd-dec and SQLite. Inputs from other projects were read only. Only generated build products live in ignored build directories.

## Sources and reproducibility

* https://learn.microsoft.com/en-us/windows/win32/debug/pe-format
* https://github.com/llvm/llvm-project/blob/main/llvm/lib/MC/WinCOFFObjectWriter.cpp
* https://learn.microsoft.com/en-us/cpp/build/x64-calling-convention?view=msvc-170
* https://learn.microsoft.com/en-us/cpp/build/prolog-and-epilog?view=msvc-170
* https://sqlite.org/2026/sqlite-amalgamation-3550000.zip from https://sqlite.org/download.html. SHA3-256 d1ae05ff834bde94ce8d795034d3727ea12fae09711b96703539ba580b824214 matched before extraction of sqlite3.c and sqlite3.h under build/.

Commands in an x64 VS Developer PowerShell

~~~powershell
cmake --preset win-cuda -DGPUCC_ZSTD_DIR=C:/Dev/u20/engine/third_party/zstd-dec -DGPUCC_SQLITE_DIR=C:/Dev/gpucc/build
cmake --build build-win -j1
$env:CUDA_VISIBLE_DEVICES='0'
ctest --test-dir build-win -V
$env:CUDA_VISIBLE_DEVICES='1'
ctest --test-dir build-win -V
git diff --check
~~~

The CTest script records the exact cl, dumpbin and link commands. Test results are meaningful only when the optional source directories are configured. The zstd benchmark covers ERR_getErrorString with 128 codes and one million calls. SQLite uses SQLITE_OS_OTHER, SQLITE_DISABLE_INTRINSIC, SQLITE_TEMP_STORE=3, SQLITE_THREADSAFE=0 and SQLITE_OMIT_LOAD_EXTENSION. It measures 100 recursive in-memory queries. The ordinary Windows SQLite configuration failed with a missing relocation symbol. The KV configuration also required POSIX functionality. This is not a full SQLite or zstd validation. Do not extrapolate these timings to compilation throughput or production workloads.

## Final verification on 2026-12-30 JST

Base 15c7fcf6ddff818b627531815f4acb3fce88c94c. MSVC 19.44.35230, CUDA 13.5.79. build-win/gpucc.exe SHA-256 01CFA887DA88A7F8A847E1B11E426B7B858BDF6F7CBA97E470324F207F90EE3D.

1A. Preset build linked and --help succeeded. The warning-free acceptance criterion remains open because of the ptxas stack diagnostics. clang-format and clang-tidy were unavailable on PATH.
1B. dumpbin /ALL found AMD64 machine 8664 and external main in section 1. Both direct link.exe and automatic linking with a spaced output filename returned 42 when executed. The device test verified all entries including addends across 65534, 65535 and 65536 records. Compute Sanitizer on the minimum input on device 1 reported zero errors.
1C. Host and GPU-generated objects linked with cl /W4 /WX /O2 and returned zero. Tests cover 1 through 8 integer parameters in both directions, mixed scalar arguments, 4/8/16/32-byte structures, hidden returns, an 8 KiB frame, data pointer initialization and LLP64. C99 39/39 on both devices.
1D. Both devices passed the optional external source comparisons. Time values below are single-run CPU execution measurements of the resulting binaries, with no claim of statistical significance. All 128 error strings matched, and all 100 queries returned the expected integer on each compiler.

### Captured evidence

~~~text
sm86.txt
1: 65534 COFF relocations verified
1: 65535 COFF relocations verified
1: 65536 COFF relocations verified
2: -- C99 TORTURE SUITE: 39 PASSED, 0 FAILED
2: -- zstd 128/128 identical, 1M calls gpucc 9.943 ms, cl 6.248 ms
2: -- sqlgpu 100 x sum(1..10000) = 50005000, 1073.077 ms
2: -- sqlref 100 x sum(1..10000) = 50005000, 222.988 ms
100% tests passed, 0 tests failed out of 2
sm120.txt
1: 65534 COFF relocations verified
1: 65535 COFF relocations verified
1: 65536 COFF relocations verified
2: -- C99 TORTURE SUITE: 39 PASSED, 0 FAILED
2: -- zstd 128/128 identical, 1M calls gpucc 10.095 ms, cl 6.206 ms
2: -- sqlgpu 100 x sum(1..10000) = 50005000, 1020.315 ms
2: -- sqlref 100 x sum(1..10000) = 50005000, 225.340 ms
100% tests passed, 0 tests failed out of 2
win64_min.dump
            8664 machine (x64)
008 00000000 SECT1  notype ()    External     | main
win64_abi.dump
 000002E3  REL32                      00000000         9  host_mix
 000005CA  REL32                      00000000        23  __chkstk
 00000010  ADDR64            00000000 00000004        22  gpu_data
memcheck.txt
========= ERROR SUMMARY: 0 errors
~~~

git diff --check passed. The test files are additional local sources. No commit, push or release. Self-review retained the explicit negative gates for zero tests and unresolved references. Suppressing ptxas diagnostics or linking dummy definitions would hide defects and was rejected. Recommended next checks are a native Linux make test run, Windows SDK header coverage for file-backed SQLite, unwind tables and broader stack and varargs validation.
