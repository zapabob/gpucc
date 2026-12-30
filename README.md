# gpucc

Compile C and a subset of C++ to x86-64 objects on an NVIDIA GPU, or compile
a CUDA kernel to PTX. This fork targets Windows x64 and Linux x86-64.

The **v0.1.0-alpha.1** binaries predate the Strata integration and RTTI changes on master. Use it to run the examples,
compare output with another compiler, and explore the GPU pipeline.
Language coverage, diagnostics and ABI support are incomplete.

| Input | GPU path | Output |
| --- | --- | --- |
| `.c` | C99 and selected GNU C extensions | Windows AMD64 COFF or Linux ELF64 |
| `.cpp`, `.cc`, `.cxx` | Device-side C++ lowering followed by the C pipeline | x86-64 object or host executable |
| `.cu` | Scalar device helpers and kernels, shared memory and barriers | PTX for SM 86 or SM 120, or a Driver API launch header |

The host reads files and drives CUDA. GPU C++ lowering runs independent
functions of a flat single input in parallel. Batches use separate GPU
parsers for each file. The C pipeline parallelizes preprocessing,
lexing, indexing and code generation. A host linker produces executables.
On Linux, complex inline assembly can require host processing.

## Try the Windows release

Download the [Windows x64 archive](https://github.com/zapabob/gpucc/releases/tag/v0.1.0-alpha.1)
and compare its SHA-256 with the published checksum. Extract it with
`bin` and `include` side by side. Use a machine with an NVIDIA driver,
an RTX 3080 or RTX 5060 Ti, and the x64 MSVC runtime. Open a Visual Studio
2022 x64 Developer PowerShell in the extracted directory for linking.

```powershell
.\bin\gpucc.exe --cxx-backend=gpu -c tests\cpp_dispatch.cpp -o dispatch.obj
.\bin\gpucc.exe --cxx-backend=gpu -c tests\cpp_templates.cpp -o templates.obj
.\bin\gpucc.exe --ptx -arch=sm_86 tests\ptx_kernels.cu -o kernels.ptx
.\bin\gpucc.exe tests\win64_min.c -o answer.exe
.\answer.exe
$LASTEXITCODE  # 42
```

Use `-arch=sm_120` for the 5060 Ti. The archive includes the compiler,
bundled headers, example sources and documentation. Building from source
also provides the test drivers.

## Batch compilation from source

Use one language and one set of flags per command. The GPU processes C++
translation units in parallel and schedules PTX generation independently
for each function across CUDA inputs. Run from the repository root.

```powershell
.\build-win\gpucc.exe -c --outdir build-win\cpp --profile tests\cpp_templates.cpp tests\cpp_ranges.cpp
.\build-win\gpucc.exe --device-only --outdir build-win\ptx --profile tests\ptx_kernels.cu
```

Pass more `.cu` files in the same invocation to share startup costs.
Use `--batch-size N` to limit memory use. CUDA and GPU C++ process at most
32 files per wave. A failed wave may leave outputs from earlier waves.
The native host C++ mode and `--emit-host` still take one source.

## Strata on Windows

Build gpucc from this checkout. The opt-in [Strata integration](docs/strata.md)
uses GPU-generated Win64 objects for the ten bundled Zstd decoder sources.
Set `GPUCC_STRATA_S2=ON` to also compile the original S2 dequantization
and GEMV kernels to PTX with gpucc. `GPUCC_STRATA_NORM=ON` enables the two
weighted RMSNorm specializations. The integration embeds both SM 86 and
SM 120 modules in `strata_kernels`. MSVC compiles the launch bridge and
host C++ code. NVCC compiles the remaining CUDA files. Separate checks
exercise the real reader and Strata's own S2 parity tests.
Use a fresh Ninja build directory to try it without changing another build.

## What the GPU C++ path accepts

- Public multiple and virtual inheritance, pure virtual methods, overrides,
  virtual destruction, pointer `dynamic_cast` and class `typeid` comparisons.
- Function templates with one or two numeric type parameters. Class templates
  support concrete type arguments, constructors and `operator()`. Free functions
  also accept a single explicit integer or boolean template value. Both
  functions and classes accept a type followed by an integer or boolean.
- Selected library operations, including `vector`, `array`, `string`,
  `optional`, `functional`, `algorithm`, `numeric`, `iterator` and `bit`.

The default GPU backend never switches to a host compiler on failure.
Arbitrary vendor STL headers, full RTTI, advanced templates and general C++ ABI
interoperability are open work. Win64 supports explicit `extern "C++"` free
functions with selected primitive signatures. Use `extern "C"` with scalar or pointer
arguments for interop. The explicit `--cxx-backend=host` option delegates
the entire C++ translation unit to the installed compiler and library.

[Read the C++ guide](docs/cpp.md) for examples, supported operations and
limits. The [CUDA guide](docs/cuda.md) covers 1D to 3D launches, dynamic
shared memory, opt-in allocations above 48 KiB and PTX validation.

## Build and test from source

### Windows x64

Use an x64 Visual Studio 2022 Developer PowerShell with CUDA 13.5, CMake 3.31 and Ninja on PATH. The preset builds the compiler for SM 86 and SM 120 with NVCC fast compilation. The generated C programs run on the CPU.

```powershell
cmake --preset win-cuda
cmake --build build-win -j1
ctest --test-dir build-win -V
.\build-win\gpucc.exe --target=win64 -c tests\win64_min.c -o build-win\answer.obj
.\build-win\gpucc.exe tests\win64_min.c -o build-win\answer.exe
.\build-win\answer.exe
$LASTEXITCODE  # 42
```

Windows defaults to direct Arch D compilation with LLP64, Microsoft x64 calling conventions and link.exe. Keep the bundled include directory alongside the build directory or set `GPUCC_INCLUDE_DIR` to its absolute path. The Windows headers cover a small C library subset. Daemon mode, GNU archives, GAS fallback, custom sections and SEH unwind metadata are unsupported.

Optional CTest inputs are `-DGPUCC_ZSTD_DIR=<zstd-dec root>` and `-DGPUCC_SQLITE_DIR=<directory containing sqlite3.c and sqlite3.h>`. The zstd test compares error strings. The SQLite test uses a memory-only VFS and checks a recursive aggregate against a fixed expected result with both compilers. Neither benchmark covers filesystem I/O.

### Linux x86-64

**Requirements**: Linux (`x86_64`), NVIDIA GPU, CUDA Toolkit (`nvcc`), and a host C compiler (`cc`/`gcc`) for linking.

```bash
# Build gpucc (auto-detects your GPU architecture via nvidia-smi)
make -j$(nproc)

# Run the C99, kernel-features, and inline-asm torture suites
make test

# Compile and link a C program directly
./build/gpucc tests/win64_min.c -o answer
./answer
echo $?  # 42

# Compile a multi-file project into .o files with per-stage GPU profiling
./build/gpucc --profile --outdir /tmp/objs -Iinclude tests/win64_min.c tests/c99_torture.c
```

For sub-second repeat builds (avoiding ~150 ms CUDA startup), see [Daemon Mode](docs/daemon.md).

## Verification and project notes

The Windows suite compares generated code against MSVC and independent
expected values. It covers the C ABI, object lifetimes, virtual dispatch,
template instantiation and PTX execution. Hardware tests can skip unavailable
devices. The `cpp_vendor` test uses the optional host backend. It does not
measure GPU support for vendor headers.

- [Compiler architecture](docs/architecture.md)
- [Linux kernel workflow](docs/linux-workflow.md) and [boot details](docs/linux-kernel.md)
- [Linux daemon](docs/daemon.md) and [historical benchmarks](docs/benchmarks.md)
- [Alpha release verification](_docs/2026-12-30_GPU_Templates_Dispatch_Alpha_Codex.md)
- [MIT license](LICENSE)
