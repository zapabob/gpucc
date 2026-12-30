# Strata build integration and GPU compiler extensions | Codex

## Objective, scope and decisions

Baseline 06a1543. The request covers GPU-native C++ headers, templates,
RTTI, ABI, CUDA and making this PC able to build Strata with gpucc.
Use the local 0.20.0 engine and the Strata checkout in isolated Ninja
directories under build-win. No changes to the Strata source, installed
application, system toolchains, driver or prior release. No model downloads.
The pre-implementation prompt was absent as in the handoff. Applied the
engineering baseline, implementation gate, skill selection, security,
application and C/C++ SOPs. No new package dependencies.

## Implementation and trace

- S1. scripts/StrataGPUCC.cmake injects an opt-in, deferred CMake change
  into the requested engine build. Validate the Release Ninja configuration,
  expected target, ten C inputs and target definitions. Compile only these
  decoder sources with gpucc. Reuse the existing library and its consumers.
  The C++ reader still uses MSVC and the CUDA files use NVCC. No implicit
  fallback in the compiler. tests/strata_reader_check.cpp writes a synthetic
  file in the build tree and validates it with the actual reader.
  tests/win64.cmake and tests/win64_strata_zstd.c check all ten objects,
  two-block input, truncation and 8 KiB streaming chunks.
- C1. src/gpu_cpp_classes.inl, gpu_cpp_dispatch.inl and gpu_cpp_lower.cuh
  add per-source-type checked pointer conversion helpers and class identity
  comparisons. Tests in tests/cpp_dispatch.cpp cover null, failed, const,
  complete object, sibling and virtual-base conversions.
- C2. src/gpu_cpp_templates.inl and include/cpp/memory extend GPU parsing
  for literal integer and boolean template arguments and scalar unique_ptr.
  tests/cpp_templates.cpp covers explicit instantiation, ownership transfer,
  reset and release. tests/cpp_subset.cmake checks invalid inputs.
- C3. src/gpu_cpp_msvc.inl and gpu_cpp_lower.cuh lower explicitly linked
  Win64 C++ free functions through the COFF asm-name facility. Nested
  namespaces preserve scope across reopening. tests/cpp_msvc.cpp and
  cpp_msvc_host.cpp check ten externally linked symbols from MSVC, including
  an overloaded function with a repeated pointer type and a nested scope.
- PTX1. src/gpu_ptx_emit.cuh accepts the forceinline qualifier and emits
  fmaf, fminf, fmaxf and synchronized XOR shuffles. tests/ptx_kernels.cu,
  tests/ptx_driver.cpp and tests/ptx_invalid.cmake cover both GPU targets
  and invalid shuffle widths.
- README.md, docs/cpp.md, docs/cuda.md and docs/strata.md document the
  boundaries, build commands and check targets. Both PowerShell blocks
  in docs/strata.md passed PowerShell syntax parsing.

## Commands and evidence

VS 2022 x64 developer environment, CUDA 13.5, CMake 3.31.6 and Ninja.
See docs/strata.md for the full configuration arguments. Build logs below
are local files in build-win.

~~~text
cmake --build build-win -j1
ctest --test-dir build-win -V -j2
cmake --build build-win/strata-unified --target gpucc_strata_check -j1
cmake --build build-win/strata-hy4 --target strata-hy4 -j2
cmake --build build-win/strata-local --target gpucc_strata_check -j1
~~~

The source trees for unified and Hy4 were C:/Dev/u20/engine. The local
check used C:/Dev/Strata/engine/src/hy4flash/run. The unified configuration
used flash_next, portable and unified families with tests off. Both
86-real and 120-real were selected. The unified library and reader check
passed (unified-reader-final.log, exact 2112-byte JSON).

Independent development probe using the installed Git libzstd.dll as
compressor at levels 1, 3 and 9. Two sets of 36 frames included zeros,
repetitive text, random, low-alphabet and repeated random blocks up to
262144 bytes. All 72 matched the original bytes on one-shot and stream
decode and rejected one-byte truncation (zcheck.log, zcheck-entropy.log).
These probes supplement the checked-in deterministic tests.

## Final verification and self-review

- CTest 17/17 passed in 257.68 s on the final build (strata-final.txt).
  Includes C99 39/39, Win64 ABI, Zstd and SQLite. The MSVC export test
  linked and ran, and warp shuffle and fused clamp matched 256/256 for
  direct PTX and generated host launches on each card. The vendor mode
  regression uses the CPU and is excluded from GPU coverage claims.
- On the RTX 5060 Ti, compile cpp_dispatch.cpp, cpp_templates.cpp and
  cpp_msvc.cpp with GPUCC_CLEAN_EXIT=1 and compute-sanitizer --tool
  memcheck --error-exitcode 9 gpucc.exe --cxx-backend=gpu -c. Three
  runs returned zero with zero errors in strata-*-mem.txt.
- C:/Dev/Strata 0.14.1 matched 2112 bytes in local-reader.log. The
  0.20.0 unified target graph (ninja -t commands strata) includes ten
  gpucc invocations and the link consumes strata_zstd_dec.lib. The
  complete unified executable was not built. The standalone 0.20.0 Hy4
  executable linked (hybuild.log) and --version returned strata-hy4
  0.20.0 with exit code 0. The external build emitted C4819 encoding
  warnings and CUDA unused-declaration warnings. No model inference test.
- Both documented PowerShell blocks parsed, documentation links resolved
  and git diff --check passed. No release action for this change.

Manual review triggered by the milestone and failed probes. The local
agent-self-review-evolution skill was unavailable. The unified configure
first rejected language-specific options. Filtered only CXX and CUDA
expressions that do not affect C, retaining the other target option
checks. The rebuild and reader test passed. The hook assumes standard
Release flags and does not translate arbitrary MSVC per-file flags.
Use a fresh build tree without the hook to disable the integration.

The GPU reader probe initially stopped at token 3 on namespace syntax.
After nested namespace support the GPU path reached token 8 (expected
return type). The direct dequant_s2.cu probe stopped at CUDA token 1.
The installed MSVC header probe stopped at C++ token 3 (expected return
type, strata_vendor_headers.log). Reproduce from a VS developer shell
with the paths in docs/strata.md, using these inputs:

~~~text
gpucc.exe --cxx-backend=gpu -I<engine>/include -I<engine>/third_party/zstd-dec -c <engine>/src/artifact/strata_reader.cpp -o reader.obj
gpucc.exe --ptx -arch=sm_86 -I<engine>/include <engine>/src/kernels/cuda/dequant_s2.cu -o dequant.ptx
gpucc.exe --cxx-backend=gpu -I"%VCToolsInstallDir%include" -c tests/cpp_headers.cpp -o vendor.obj
~~~

Next implement the missing Windows size and integer types and declaration
grammar, then validate the reader headers individually. The current GPU
path lacks arbitrary STL headers, complete templates, reference RTTI casts,
vendor class ABI, full CUDA syntax and complete standards conformance.
Do not use the alpha ZIP as the compiler for these new tests.

## Final Hy4 relink and reproducibility review

With CUDA_VISIBLE_DEVICES=1, ran cmake --build build-win/strata-hy4
--target gpucc_strata_check strata-hy4 -j2 using the final compiler.
hy4-final.log shows all ten objects regenerated, the executable relinked
and the reader matched 2112 bytes. The executable again returned 0 for
--version and printed strata-hy4 0.20.0. All three final libraries passed
both 36-frame sets (zcheck-*.log).

Seven of ten Hy4 and unified decoder objects matched byte-for-byte.
entropy_common, huf_decompress and zstd_decompress_block had identical
.text bytes but different static data ordering, symbol positions and
relocation indices. Comparing relocation sites by target name and
symbol data excluding trailing zero padding matched. These builds are
not bit-reproducible. A deterministic static-data allocation pass and
repeatability tests remain open.
