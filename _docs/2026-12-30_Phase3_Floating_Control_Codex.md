# Phase 3 floating-point and control flow | Codex

## Baseline and request

Published the initial C++ subset with `git push origin fabb8bc:refs/heads/master`
and verified `git ls-remote origin refs/heads/master` matched
`fabb8bc1ce09820f2dae95507aaff5e4cff5f27e`. This follow-up adds floating-point
types, loops and control statements. The canonical pre-implementation prompt
remained absent. Applied the stricter start gate, skill selection, engineering,
security, application and C/C++ guidance per handoff. The self-review skill was
unavailable, so review was performed manually. No dependencies or PC rules changed.

## Decisions and changes

- FP-01. `src/gpu_cpp_lower.cuh` extends signatures, overload resolution,
  references, aggregate fields, literal handling and template generation with float
  and double. Compile-time floating values use double bit storage with rounding for
  float operations and hexadecimal emission for re-lexing. Non-finite constants,
  floating remainder and long double literals are rejected. Integer-only template
  remainder keeps its integer specializations.
- CTRL-01. Scoped statements reuse the existing C backend for if/else, early
  returns, for, while, do/while, switch, break, continue, increments and arithmetic
  assignments. The parser checks mutable lvalues, label values, jumps, depth and
  conservative return coverage. Both runtime and constant expressions short-circuit.
- QA-01. `tests/cpp_flow.cpp`, `tests/cpp_flow_host.cpp` and `tests/cpp_subset.cmake`
  compare native object behavior with MSVC, including exact floating representations,
  mixed ABI positions, updates through references, side effects, nested loops and
  case-local variables. `README.md` describes the supported grammar and limits.

## Review and verification

Windows x64, VS 2022, CUDA 13.5. Raw logs are local to ignored `build-win/`.

```powershell
cmake --build build-win -j1
ctest --test-dir build-win -V
ctest --test-dir build-win -R cpp_subset -V
# Separate PowerShell session for each GPU compilation
$env:GPUCC_CLEAN_EXIT='1'
foreach ($i in 0,1) {
    $env:CUDA_VISIBLE_DEVICES="$i"
    compute-sanitizer --tool memcheck --error-exitcode 9 .\build-win\gpucc.exe -c tests\cpp_flow.cpp -o "build-win\flow_smoke_$i.obj"
}
Get-FileHash build-win/flow*.obj
git diff --cached --check
```

- First run failed to resolve a method because negation still returned type int.
  Propagating the operand type fixed it. Next, a bitwise mismatch for n=-3 and x=0
  exposed positive zero from subtracting x from zero (`dumpbin /disasm flow.obj`,
  subss). Floating negation now multiplies by typed minus one in C++ lowering.
  Kept strict bit comparison. No change to the shared C emitter.
- `flow-full.txt` recorded 16/16 passed in 87.68 s, including 257 existing C++
  comparisons, 612 bitwise floating cases, 36 control cases, PTX on both devices,
  COFF overflow, C99 39/39, zstd 128/128 and both SQLite results 50005000.
- `flow-mem-0.txt` and `flow-mem-1.txt` recorded exit 0 and zero memcheck errors.
  RTX 3080, RTX 5060 Ti and the CTest object shared SHA-256
  `8614E01E738D63665922ED5FDECA00190BFC8A42D15964091E7846A3BF8AE2E3`.

- After adding depth and shadowing coverage, `flow-repeat.txt` recorded a
  passing rerun in 21.55 s with 25 negative cases preserving prior output.
  The scope test with an unbounded for loop, break and floating constexpr
  condition exited 42. Staged whitespace check passed.

## Limits and next work

These finite sample results do not establish full IEEE conformance. Decimal parsing
still uses the existing lexer. NaN payloads, subnormals and non-default rounding
modes were not validated. Calls require exact scalar types. No range-for, long
double support, general C++ conversions, standard library or native C++ ABI.
The recursive parser still has a ptxas stack estimation warning. Linux was not
tested. Next cover additional numerical edge cases and Linux code generation.
