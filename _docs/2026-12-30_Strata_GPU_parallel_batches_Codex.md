# Strata GPU compilation, kernel integration and throughput | Codex

## Request and baseline

Commit and push the prior work, improve GPU-native C/C++/CUDA support,
compile Strata, and increase CUDA-core parallelism. Baseline 88f1088 was
pushed to origin/master and checked against the remote ref. The canonical
pre-implementation prompt was absent. Applied the stricter engineering
baseline, implementation gate, skill selection, security, application,
C and C++ SOPs and the existing Windows design. No installed toolchain,
driver, Strata checkout or pre-existing release was changed.

## Implementation and decisions

- GPU-BATCH. src/main.cu, cpp.cu, cpp_api.hpp, frontend.cu and
  gpu_cpp_lower.cuh accept multiple GPU C++ sources with -c --outdir.
  Each TU has a private parser and a bounded token range. Warps index
  32 possible template IDs with a ballot, then independent blocks lower
  the TUs. Parallel output rotation places helpers ahead of their callers.
  src/gpu_cpp_templates.inl packs a type and int/bool value together.
  One parser thread still resolves sequential dependencies in each TU.
- GPU-PTX. src/ptx.cu, ptx_api.hpp and gpu_ptx_emit.cuh index TUs
  independently, schedule one recursive emitter per block and compact
  variable-size results with 256 threads per function before a single
  payload readback. Offsets retain declaration order across scheduling.
  C++ and CUDA waves are capped at 32 TUs to bound temporary allocations.
  The C-specific PCH path is disabled for those two input languages.
- CUDA-SUBSET. Explicit --device-only indexes device definitions from
  mixed .cu files. Supports literal namespace constants, narrow memory,
  signed/unsigned 64-bit indexing, pointer offsets, casts, half bits,
  shift/mask operations, rsqrtf and literal integer kernel template
  instantiation from later launch sites. This path skips host bodies.
- STRATA. scripts/StrataGPUCC.cmake batches ten Zstd inputs together,
  and the selected original CUDA files once per target. EmbedPTX.cmake
  checks target, entry and parameter widths. strata_s2.cpp and
  strata_norm.cpp are explicit MSVC-built API bridges. The S2 bridge
  loads per call and synchronizes. The asynchronous RMSNorm bridge
  keeps library handles for process lifetime and uses the caller's stream.
  The integration is opt-in. It replaces three NVCC inputs when both
  switches are enabled. No host backend is invoked inside gpucc.
- Tests and guides. CMakeLists.txt, tests/ptx_check.hpp, ptx_driver.cpp,
  ptx_invalid.cmake, cpp_subset.cmake, cpp_templates.cpp, strata_s2_driver.cpp,
  strata_norm_driver.cpp, README.md and docs/{cpp,cuda,strata}.md.

## Commands and evidence

Windows 11 x64, VS 2022 x64 environment, CUDA 13.5, RTX 3080 SM 86 and
RTX 5060 Ti SM 120. Run from gpucc. Local build logs are ignored by git.

```powershell
cmake --build build-win -j2
ctest --test-dir build-win -V -j1
# After configuring as in docs/strata.md with both GPUCC_STRATA options ON
cmake --build build-win/strata-check-native --target gpucc_strata_check gpucc_strata_s2_check gpucc_strata_s2_parity gpucc_strata_norm_check -j1
```

- build-win/simd-combined.txt. Reader matched 2112 manifest bytes.
  Original device sources for dequant_s2, s2_gemv and native_gr_norm
  produced PTX on both targets. Driver comparisons including unchanged
  guards matched 65,728 and 513 floats per GPU. Strata self-tests also
  ran separately with CUDA_VISIBLE_DEVICES=0 and 1 (s2-both.txt).
  Each reported 12,800,000 bit-exact dequantized values, 640 GEMV
  rows within 1e-5 and worst relative error zero. RMSNorm on both
  devices, default and nonblocking streams, 1 and 3 tokens, widths
  1, 257, 1023, 1024, 2051, max absolute error 4.10852e-7 versus
  double reference, tolerance 2e-5. Both PTX targets assembled with ptxas.
- Linked tests/win64_strata_zstd.c against the ten batched GPU objects
  with cl /O2 /MT. One-shot, truncated and streaming tests passed for
  the 262144-byte fixture. This supplements the single-file CTest path.
- Real-source diagnostic survey (build-win/strata-probe.txt). From
  ninja -t commands strata, tested 98 remaining CUDA and 108 C++ sources
  individually with the engine include directory. At survey time one CUDA
  file passed (native_gr_norm), 97 CUDA and 108 C++ sources failed.
  This preceded mixed C++ template support. Per-target defines and include
  paths were not replayed. This is a diagnostic sample, not a conformance
  count. The two S2 sources were already removed from NVCC in that graph.

## Performance measurements

RTX 5060 Ti only (CUDA_VISIBLE_DEVICES=1), same working directory and
input files, Release builds, process wall time via perf_counter, three
alternating runs of separate invocations and a single --outdir invocation.
Another Ninja build was active. These local numbers include CUDA startup
and filesystem overhead. No kernel occupancy or universal speedup is inferred.

| Input | Single process per file, seconds | Batched, seconds | Median ratio |
| --- | --- | --- | --- |
| Strata Zstd 10 C files, 411 functions, -DNDEBUG -DZSTD_DISABLE_ASM=1 | 8.549, 8.484, 8.252 | 1.078, 1.044, 1.112 | 7.87x |
| Three Strata CUDA files, --device-only -arch=sm_120 | 1.7294, 1.6207, 1.7341 | 0.5789, 0.5943, 0.5563 | 2.99x |
| cpp_templates, cpp_diamond, cpp_ranges, -c --cxx-backend=gpu | 2.438, 2.4843, 2.3413 | 1.0993, 0.932, 0.9533 | 2.56x |

C used the existing C batch engine in both measurements. C++ and CUDA
compared the local pre-parallel executable to the batch implementation
before the separate template ballot optimization. All three C++ objects
and three PTX modules were byte-identical. In the last C comparison,
entropy_common and huf_decompress differed in .data (56 bytes each),
while .text matched. The set of differing objects varied across runs.
Reproducible object bytes remain open.

Five alternating --profile runs with 64 kernels and variable expression
lengths gave median PTX backend time 68.71 to 59.76 ms and D2H 2.01 to
0.42 ms. Whole-process median 0.511 to 0.523 s showed no speed gain for
that single input. In a separate single C++ TU with 64 integer function
templates, 64 explicit calls and 256 increments, the ballot index changed
median Decl from 445.62 to 303.58 ms and total process time from 1.1406
to 0.9631 s over five alternating runs. Object bytes matched each time.

## Self-review, regressions and limits

The failed PTX suite caught the launch terminator parsed as right shift.
Restricted that operator to device expressions and reran the host fixtures.
A failed mixed class test identified exclusion of methods with value
arguments. Only free functions now require explicit value arguments.
Fixed host harness compilation errors involving typed cudaMalloc and a
namespace collision. Tests cover output preservation, duplicate names,
scope leakage, aggregate methods, nonliteral template rejection, invalid
argument kinds, repeated specializations, two-wave output routing and
MSVC comparison. The self-review skill was unavailable, so these checks
were performed directly. No policy or approval rules were edited.

General STL, arbitrary templates, full C++ ABI, CUDA language coverage,
Linux validation, end-to-end model inference and CUDA graph capture remain
open. The preview subset cannot yet build the whole engine on its own.
Next isolate real unsupported signatures and template forms with small
regression fixtures. Keep GPU-only and mixed build results separate.

## Additional milestone, single-TU C++ parallelism

The user requested more GPU work even for one input. Added a warp ballot
for independent function boundaries in src/gpu_cpp_lower.cuh and scheduling
in src/cpp.cu. For eligible flat inputs, one block per function lowers
into a separate parser arena, up to 256 functions. Blocks validate names and
the absence of shared state before reassembly. A dependent call or an
overload set forces ordered GPU parsing. Ordinary function nodes are now
reclaimed after emission while constexpr expressions stay available.
The original 96-function probe failed with expression arena exhaustion.
tests/cpp_subset.cmake now generates that input, checks the 96-block trace,
links all 96 functions and tests their values. A dependent call exercises
ordered GPU lookup and a duplicate C linkage definition must be rejected.
No CPU recompile is used in either case.

On SM 120, 64 independent extern-C functions of three integer updates each,
five alternating process runs with --profile and GPUCC_TRACE=1, declarations
(including C++ lowering) changed from 256.37 to 43.72 ms median, total wall
from 0.9817 to 0.7370 s. All five objects matched the pre-split executable
byte for byte. An earlier cold run was slower (2.60 vs 1.34 s). These
measurements do not imply all SMs or all lanes are occupied. Recursive
parsing within a function still executes on one lane. Speculative failure
can increase latency. The 96-function fixture also compiles in ordered mode
when a caller needs prior definitions.

Final cmake --build build-win -j1 and ctest --test-dir build-win -V -j1
passed 17/17 (build-win/ind-build.txt, build-win/ind-final.txt), including
both GPU targets, the expanded C++ fixtures, C99 torture 39/39, Zstd,
SQLite and COFF overflow. The longer mixed Strata executable build is
tracked separately from these compiler checks.
