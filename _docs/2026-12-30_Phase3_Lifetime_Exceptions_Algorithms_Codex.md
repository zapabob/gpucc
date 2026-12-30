# Phase 3 object lifetime, exceptions and STL extensions | Codex

## Request and baseline

Publish the previous callback/heap milestone, extend the single-unit C++
subset, and restore sm_86 testing without rebooting Windows.
Pushed a7a7ceb with git push origin a7a7ceb:refs/heads/master. Verified
a7a7ceb343072645ab904566258318a7bead47a3 via git ls-remote origin refs/heads/master.
The canonical pre-implementation prompt remained absent. Applied the handoff
fallback, MILSPEC baseline, implementation gate, skill selection, research,
security, application and C/C++ SOPs. No new compiler dependencies.

## Requirements and design

- LIFE-1. src/gpu_cpp_lower.cuh and src/gpu_cpp_lifetime.inl recognize inline
  public constructors and destructors. Reuse overload ranking, emit member
  initializers in declaration order and register an object after its constructor
  succeeds. src/gpu_cpp_library.inl destroys objects and containers in reverse
  order when leaving a scope, including jumps and returns.
- EH-1. Lower typed scalar throw, catch, catch-all and rethrow to lexical
  handler labels and per-call error storage. A tag preserves the exact type.
  A double payload carries the supported numeric values. Each propagation
  edge cleans up to the enclosing handler boundary. Throwing private calls
  stage results before assignment. No process-global state or dependency
  on the MSVC C++ exception ABI.
- STL-1. src/gpu_cpp_library.inl and src/gpu_cpp_runtime.inl implement
  numeric pair/make_pair, const iterators, count, min/max element, lower
  and upper bound and binary search. Runtime helpers are selected by type.
  Makefile tracks the new inline file. README.md documents the limits.
- TEST-1. tests/cpp_lifetime.cpp, tests/cpp_lifetime_host.cpp and
  tests/cpp_subset.cmake compare C linkage results with a separate /EHsc
  MSVC build and check heap state. Negative cases check diagnostics and
  preservation of output files.

## Scope and review

Manual review because the self-review skill was unavailable. The completion
review identified constructor failure and propagation through a zero-argument
function as separate paths. Added Probe and pass_through coverage rather
than relying on normal destruction alone. Rejected native unwinding for this
milestone because the existing backend lowers C++ into C and does not emit
MSVC C++ unwind metadata. There is no support for arbitrary exception objects,
throwing callbacks, nested throwing expressions, nontrivial heap/array objects
or general STL template headers. Uncaught errors at C entry points and
destructors terminate. Allocation and bounds failures retain prior behavior.
Linux was not exercised. Further work should include structured exception
objects and ownership for nontrivial array elements.

## Verification and recovery

- Windows display diagnostics showed Code 52, a Code Integrity failure and
  Authenticode HashMismatch on the old kernel driver. With user approval,
  installed the [NVIDIA 610.88 package](https://www.nvidia.com/en-us/geforce/drivers/details/274392/)
  after checking its valid NVIDIA Corporation signature. Used display-only
  installation with -s -n Display.Driver -noreboot. Exit code 0.
  [Microsoft Code 52 guidance](https://learn.microsoft.com/en-us/windows-hardware/drivers/install/cm-prob-unsigned-driver)
  and [NVIDIA Windows installation](https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/610/windows.html).
  No OS restart or signature-policy changes. Get-PnpDeviceProperty confirmed
  problem code 0 and the new INF on both boards. The active nvlddmkm.sys
  passed Get-AuthenticodeSignature. The older inactive package remains
  in the store and should not be selected for rollback. The original file
  damage cause was not established.
- cmake --build build-win -j1 succeeded (lifetime2-build.txt). The existing
  ptxas warning about statically unknown lowering-kernel stack size remains.
- With GPUCC_CLEAN_EXIT=1 and CUDA_VISIBLE_DEVICES set to each board UUID,
  compute-sanitizer --tool memcheck --error-exitcode 9 build-win/gpucc.exe
  -c tests/cpp_lifetime.cpp -o build-win/life_smXX.obj reported zero errors
  on both RTX 3080 and RTX 5060 Ti. Get-FileHash returned matching SHA-256
  24991A62C83964E5CF9CFEC2FEB8D947F2ADF91AC6120EF5C7CE475345D4112D.
  Local evidence in build-win/life-mem-86.txt and life-mem-120.txt.
- ctest --test-dir build-win -V (life-full.txt) overlapped the final display
  driver switch. sm_86 execution passed, sm_120 host execution was skipped.
  The extended suite matched 65 MSVC cases and passed 1024 iterations with
  CRT heap checks. Eleven new invalid programs were rejected.
  The full run had 15 passes, one skip and zero failures. C99 39/39,
  zstd 128/128 and SQLite sums 50005000 matched.
- After installer exit, ctest --test-dir build-win -I 1,12 -V passed all
  12 PTX tests without skips in 6.57 s (life-ptx-final.txt). Both targets
  executed kernels and host launches with 101376 bytes opt-in. Thus all
  16 distinct tests ran successfully across the two invocations.
