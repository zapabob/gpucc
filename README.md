<p align="center">
  <img src="assets/banner.png" alt="gpucc — compiling C at shader speed" width="100%">
</p>

<p align="center">
  <strong>An experimental C99 / GNU-C compiler that runs its entire pipeline on an NVIDIA GPU.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
</p>

<p align="center">
  <a href="docs/architecture.md">Architecture</a> &middot;
  <a href="docs/benchmarks.md">Benchmarks</a> &middot;
  <a href="docs/linux-kernel.md">Linux Kernel Boot</a> &middot;
  <a href="docs/daemon.md">Daemon Mode</a>
</p>

---

**`gpucc`** is an end-to-end C compiler written in CUDA where **preprocessing, lexing, structural indexing, type/declaration analysis, parsing, IR optimization, register allocation, x86-64 code generation, and ELF64 `.o` or AMD64 COFF `.obj` emission** all execute directly on the GPU.

The host CPU does zero C parsing or codegen: it copies deduplicated source bytes to VRAM once, launches the CUDA compiler kernels, and writes the resulting objects to disk.

### What It Compiles

Measured on an **NVIDIA RTX 3090** (warm daemon via `gpucc-client`) vs. **31-vCPU AMD EPYC 7H12** (`-j32`):

| Codebase | Files | LOC | `gpucc` (RTX 3090) | `gcc -j32` (EPYC) | Speedup | Verification |
|---|---:|---:|---:|---:|---:|---|
| **SQLite 3.47** (amalgamation) | 2 | 294K | **~0.06 s** | ~3.8 s (`-O0`) | **~61×** | Bit-identical SQL output |
| **FFmpeg 7.1** (pure C99) | 1,891 | 905K | **~0.21 s** | ~7.5 s (`-O0`) | **~35×** | Bit-exact `libavutil` / `swscale` |
| **Linux 6.12.6 UP** (`x86_64`) | 695 | 614K | **~0.24 s** | ~11.6 s (`-O2`) | **~47×** | Boots live in QEMU |
| **Linux 6.12.6 SMP** (`x86_64`) | 1,648 | 1.46M | **~0.56 s** | ~27.6 s (`-O2`) | **~49×** | Boots live in QEMU (`-smp 2`) |

Also verified bit-identical against `gcc -O2` on **zlib**, **Lua 5.4**, **zstd**, and **mbedTLS**. See [docs/benchmarks.md](docs/benchmarks.md) for cold-start numbers, per-stage timings, and generated binary performance.

> [!WARNING]
> **`gpucc` is an experimental, very early-stage implementation.** It was built as a proof of concept to explore compiling real-world C codebases on a GPU. Expect rough edges, incomplete language coverage, and breaking changes. Do not use it for production builds (unless you're in a hurry and need to compile a bootable Linux kernel within a second for whatever reason; who am I to judge).

---

## Quickstart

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
./build/gpucc hello.c -o hello && ./hello

# Compile a multi-file project into .o files with per-stage GPU profiling
./build/gpucc --profile --outdir /tmp/objs -Iinclude src/*.c
```

For sub-second repeat builds (avoiding ~150 ms CUDA startup), see [Daemon Mode](docs/daemon.md).

---

## C++ compilation modes

Choose the backend explicitly when a program depends on vendor headers or a
native C++ ABI. The default GPU path and the optional host path both accept
one C++ source. Failure in one path never starts the other.

| Option | Translation | Typical use |
| --- | --- | --- |
| `--cxx-backend=gpu` (default) | GPU C++ subset and Arch D | Public multiple and virtual bases, scalar header templates, C linkage interop |
| `--cxx-backend=host` | MSVC `cl.exe` on Windows or `c++` on Linux | Full installed STL, virtual and multiple inheritance, native C++ exceptions and templates |

For the host backend, use an x64 MSVC developer shell on Windows or make
`c++` available on PATH on Linux. Headers come from the host toolchain and
your include paths. There is no header allowlist or GPU header substitution.
The selected compiler and its library version determine language and header
availability. This mode uses the CPU for the entire translation unit and
does not initialize CUDA. It defaults to C++20 and accepts `-std=c++17`,
`-std=c++20` and `-std=c++23` (MSVC `/std:c++latest` for C++23).
MSVC uses `/EHsc /MT /O2`. Match the runtime library when linking other
objects. Use `-I`, `-D`, `-include`, `-c`, `-o` and direct object/library
inputs. This mode does not pass arbitrary compiler switches through.
It stages outputs beside the destination and publishes them on success.

```powershell
.\build-win\gpucc.exe --cxx-backend=host -std=c++20 tests\cpp_vendor.cpp -o build-win\vendor.exe
.\build-win\vendor.exe
$LASTEXITCODE  # 42
.\build-win\gpucc.exe --cxx-backend=host -std=c++23 -c tests\cpp_headers.cpp -o build-win\headers.obj
```

The [native example](tests/cpp_vendor.cpp) uses a virtual diamond hierarchy,
RTTI, ranges, smart pointers and a vector of owning objects. The
[header smoke test](tests/cpp_headers.cpp) includes 103 standard headers.

### Experimental GPU C++ subset

Use a single `.cpp`, `.cc` or `.cxx` source with Arch D. The normal GPU
preprocessor and lexer run first. A bounded, single-thread GPU pass resolves
names and types and lowers definitions into the C subset in device memory.
The GPU re-lexes that buffer and runs the existing structural index, IR and
native object backend. No host C++ compiler is invoked to translate the input.

```powershell
.\build-win\gpucc.exe -c tests\cpp_subset.cpp -o build-win\subset.obj
dumpbin /symbols build-win\subset.obj
ctest --test-dir build-win -R cpp_subset -V
```

```cpp
namespace math {
    template<class T> T larger(T a, T b) { return a > b ? a : b; }
    constexpr int square(int n) { return n * n; }
}
int main() {
    constexpr int base = math::square(6);
    int result = base;
    int& alias = result;
    alias += math::larger(3, 6);
    return result;
}
```

- Define names before use. One namespace level, `bool`, `int`, `unsigned`,
  `float`, `double`, `void` results, initialized locals and overloads are
  supported. Numeric conversions apply to initialization, assignments, calls,
  arithmetic, conditional expressions and returns. Overload selection compares
  each argument, preferring exact matches, then promotions, then conversions.
  Ties with no unique best candidate are rejected. Mutable scalar references
  require an exact writable lvalue. A const reference can bind a converted value.
- Typed pointers support `&`, `*`, `[]`, `->`, `nullptr`, pointer offsets,
  differences, comparisons and prefix/postfix updates. Keep pointee qualifiers
  when passing addresses. Use `void*` to hold an object address without dereferencing
  it. Declarators allow up to four stars. For function pointers use
  `int (*fn)(int)` in a parameter or local declaration, or define a global
  `using` or `typedef` alias. Assign a matching free function, optionally
  with `&`, then call `fn(x)` or `(*fn)(x)`. An explicit signature selects
  an overload. Member pointers and arbitrary nested declarators are excluded.
- One- and two-dimensional fixed arrays work at file and block scope. The outer
  bound can be inferred from a brace list. Use nested lists for matrix rows.
  Arrays decay to pointers for calls. A matrix parameter such as `int a[][3]`
  requires matching column counts. `sizeof` retains the extent of an actual
  array. The initial subset represents sizes as 32-bit unsigned values and
  pointer differences as 32-bit signed values. Array dimensions must be
  constant with at most 65536 elements in total. The caller is responsible
  for bounds and pointer lifetime. File-scope arrays have internal linkage.
  See [the memory and conversion sample](tests/cpp_memory.cpp).
- Control flow includes scoped blocks, `if/else`, `for`, `while`, `do/while`,
  `switch` with integer constant cases, `break`, `continue` and early returns.
  Put case-local declarations in braces. Non-void functions need a return on
  all paths. Use a final return when the compiler cannot prove this for a loop
  or switch. Conditions support `!`, short-circuit `&&` and `||`, comparisons
  and `?:`. Compound arithmetic assignments work as statements or loop updates.
  See [the floating-point and loop sample](tests/cpp_flow.cpp).
- Use public `struct` or `class` aggregates with scalar or pointer fields before inline
  methods. Initialize all fields in order with braces. Methods receive an
  implicit object pointer. Const methods cannot modify fields.
- Scalar `constexpr` variables are evaluated on the GPU. Floating constants
  must be finite. A `constexpr` function takes value parameters and has one
  return expression. Single-type function templates are instantiated eagerly
  for int, unsigned, float and double. Floating specializations
  that need integer remainder are omitted. Calls can specify a type explicitly.
- `main` and `extern "C"` keep their link names. Other functions use private
  `gcpp_` spelling for namespace, owner, name, specialization and parameter
  types. Use C linkage for MSVC interop. Native C++ ABI compatibility,
  virtual method dispatch, native exception interoperability,
  `long double` and general C++ syntax are outside this subset.

#### Heap allocation and standard library subset

The GPU lowers supported C++ operations to C and emits the required helpers
for each translation unit. The resulting host program uses the CRT heap.
Use `new T(value)`, `new T[n]()`, `delete` and `delete[]` for numeric types
(`int`, `unsigned`, `float`, `double`). Plain aggregates support default or
empty initialization. Pair each allocation with the matching delete.
`new (std::nothrow)` returns null on allocation failure. Ordinary allocation
failure aborts the program. See the exception rules for `at()` below. Counts are limited to
2,147,483,647. `<cstdlib>` supports `std::malloc`, `calloc`, `realloc` and
`free` with explicit `static_cast<T*>` from `void*`.

The GPU frontend reads C++ definitions from included files using the same
grammar as the source file. In addition to built-ins, the bundled headers
provide the following functions as source code.

- `<iterator>` provides distance, next, prev and advance for scalar pointer
  iterators. The mutating advance takes a reference to a pointer.
- `<numeric>` provides inner_product, partial_sum and adjacent_difference.
- `<algorithm>` provides replace, reverse_copy, equal and is_sorted.
- `<bit>` provides 32-bit unsigned popcount, bit_width, bit_floor, bit_ceil,
  countl_zero, countl_one, countr_zero, countr_one, has_single_bit, rotl and
  rotr. Use representable results for bit_ceil. The last three also work
  in scalar constant expressions. Integral expressions support complement,
  AND, OR, XOR and shifts. Constant shift counts must be in [0, 31].

The range templates specialize for int, unsigned, float and double with
matching element types. They use raw pointers and the default operation.
The compiler does not implement arbitrary vendor headers, standard-library
ABI compatibility or general iterator concepts. See the [header composition
test](tests/cpp_ranges.cpp) and [callback example](tests/cpp_library.cpp).

- Local `std::vector<T>` and `std::array<T,N>` support the numeric types
  above, brace lists, subscripting, `at`, `size`, `empty`, `data`, `front`,
  `back`, `begin` and `end`. Arrays support `fill` and 1 through 65536
  elements. Vectors add size/value construction, `reserve`, `capacity`,
  `resize`, `push_back`, `pop_back` and `clear`.
- Local `std::string` supports narrow C strings, `c_str`, `length`,
  `append`, `+=` and vector-style access and mutation. C string inputs end
  at the first NUL. Character literals are limited to ASCII.
- Use range-based loops over named local containers or one-dimensional
  arrays. Vector and string storage is released on scope exit, including
  early returns and loop jumps. Nested containers and copying numeric containers or strings are unsupported.
- Use matching numeric pointer ranges with `std::sort` (optional binary
  bool comparator), `reverse`, `copy`, unary `transform`, `find`, `fill`,
  `iota` and `accumulate`. Search operations include `count`, `min_element`,
  `max_element`, `lower_bound`, `upper_bound` and `binary_search`. Pass a
  sorted range to the last three. Use `cbegin()` and `cend()` for read-only
  iterators. Scalar `min`, `max` and `swap` are also available.
- A local `std::pair<int, double> p{1, 2.5};` or
  `auto p = std::make_pair(1, 2.5);` exposes `first` and `second`.
  Both elements must be numeric.
- Numeric vectors support single-element `insert` and single or range
  `erase`. Save the returned iterator when a modification moves elements.
  Use `std::unique`, `remove` and `remove_if` with range erase to shrink
  a vector. Predicates for `all_of`, `any_of`, `none_of`, `find_if`,
  `count_if` and `remove_if` are non-throwing functions of type `bool(T)`.

#### Object lifetime and exceptions

Define public inline constructors and a parameterless destructor after the
fields. Constructors can be overloaded and use member initializer lists.
The compiler initializes fields in declaration order and destroys completed
local objects in reverse order on scope exit, loop jumps, return and exception
propagation. A failed constructor leaves its object unconstructed.

One-dimensional local arrays and `std::array<T, N>` can contain these
objects. Supply a constant extent and either a default constructor or
braced constructor arguments for each element. Use subscripts, references
in range loops, or the fixed container's front/back and pointer iterators.
Object arrays support `at` but not `fill`. Use `new T(args)` or
`new T[n]` with a default constructor for dynamic arrays. Keep the new
expression as a complete initializer, assignment RHS or return expression.
Use matching `delete` or `delete[]`. On construction failure the compiler
destroys the completed prefix in reverse order and releases dynamic storage.
Declare public bases before use. The GPU path supports multiple bases,
including virtual diamonds. The most-derived constructor initializes shared
virtual bases once before nonvirtual direct bases. Exception cleanup destroys
completed bases in reverse order. Pointers, references and catch parameters
adjust to the selected subobject. Use explicit qualification such as
`obj.Left::value` to distinguish names. See [the diamond test](tests/cpp_diamond.cpp).

The private layout reserves backing storage for virtual bases even in embedded
intermediate objects. Only the complete object's virtual storage is live.
The limit is eight nonvirtual direct plus distinct reachable virtual bases
combined, and 1 MiB per record. Mixed direct and virtual occurrences of the
same immediate base type are rejected. Avoid passing class layouts across
toolchain boundaries. Supply explicit copy and move constructors for managed
derived types. Use inline `T(const T&)` and `T(T&&) noexcept` for
copy and move construction. A named rvalue reference is an lvalue inside
its function. Use `std::move(x)` to select the move overload.

Local `std::vector<T>` also accepts records. Use default, size, copy or move
construction, `reserve`, `resize`, `push_back`, `emplace_back`, `pop_back` and
`clear`. Use these modifiers as standalone statements. Element access,
size, capacity, pointer iterators and reference loops are supported. During
growth, new elements are constructed before transferring the old range.
Relocation prefers a declared nonthrowing move or uses an available copy.
When a copy fails, completed elements in the new allocation are destroyed
and the old vector is preserved. A throwing move without a copy can leave
earlier elements moved from. See [GPU class tests](tests/cpp_classes.cpp).

Use the host backend for general access control, virtual dispatch, nested
nontrivial members, copy/move assignment operators, allocator customization,
multidimensional nontrivial arrays or other vendor STL operations.

Use `try`, `throw value;`, typed `catch`, `catch (...)` and `throw;`.
Numeric exceptions match by value or const reference. Public records support
handlers by value or reference, including public base references.
Named objects use the applicable copy or move constructor when declared. Prefer throwing a directly constructed exception and catching
by reference. Rethrowing preserves the exception object and its mutations.

The built-in `<exception>` and `<stdexcept>` subset accepts direct throws
of `std::exception`, `runtime_error`, `logic_error`, `invalid_argument`,
`out_of_range`, `domain_error`, `length_error`, `range_error`,
`overflow_error` and `underflow_error`. Message constructors copy a
narrow C string. Catch the matching type or its standard base by const
reference and use `what()`.
A direct `at()` used as a statement, initializer, assignment operand or
return value raises `std::out_of_range` on a bad index. For nested expressions
and loop headers, move the access into a local initializer first. The inline
bounds check in those contexts still aborts on failure.

A private function that propagates an exception receives an internal error
parameter. Call it in a standalone statement or as a complete initializer,
assignment RHS or return expression. Use a temporary before combining its
result with another expression. Such functions cannot be callbacks.
An exception leaving a destructor, `main` or an `extern "C"` entry point
aborts the process. There is no native MSVC exception unwinding.
See the [lifetime example](tests/cpp_lifetime.cpp) and
[object array, exception and algorithm tests](tests/cpp_objects.cpp).

- Per input limits include 128 function definitions after specialization,
  8 parameters per function, 64 local names, 32 aggregates of up to 16 fields,
  4095 expression nodes, 128 derived pointer types, 128 active case labels,
  depth 16 and 256 KiB of lowered text. Errors report
  preprocessed token positions. See [the interop sample](tests/cpp_subset.cpp).

For a complete example using mixed array types, an integer-to-double conversion
and pointer increments, save this as `ptr_demo.cpp` and build it with
`gpucc ptr_demo.cpp -o ptr_demo.exe` in the Windows developer shell. It exits with 42.

```cpp
double dot(const double* x, const int* y, int n) {
    double sum = 0;
    for (int i=0; i<n; ++i) sum += *x++ * *y++;
    return sum;
}
double plus_one(const double& x) { return x + 1; }
int main() {
    double x[] = {2.0, 3.0, 4.0};
    int y[3] = {1, 3, 6};
    const double& delta = 6;
    return dot(x, y, 3) + plus_one(2) + delta - 2;
}
```

## CUDA device code to PTX

A single `.cu` input selects the experimental PTX backend. The default output is a sibling `.ptx` targeting SM 86. Select SM 120 explicitly for Blackwell. The compiler GPU and the PTX target can differ.

```powershell
.\build-win\gpucc.exe --ptx -arch=sm_86 tests\ptx_kernels.cu -o build-win\demo.ptx
ptxas -arch=sm_86 build-win\demo.ptx -o build-win\demo.cubin
.\build-win\ptx_driver.exe build-win\demo.ptx 86
ctest --test-dir build-win -R ptx_ -V
```

The test driver loads the sample PTX through the CUDA Driver API. It checks all results against CPU calculations and verifies the untouched tail of a partial grid. Execution tests skip hardware targets absent from the visible device list. Assembly tests require a toolkit with both targets.

The GPU indexes definitions and emits PTX 8.7 for each function in parallel. `ptxas` is used for validation. See [the CUDA examples](tests/ptx_kernels.cu) for the supported syntax.

- Kernels use `__global__ void` with plain names, optionally `extern "C"`. Define scalar `__device__` helpers before their callers. Overloads and recursion are unsupported.
- Values use 32-bit `int`, `unsigned` or `float`. Use an `f` suffix on floating literals. Kernel pointers support one-dimensional subscripts. Static `__shared__` arrays use constant lengths and top-level `__syncthreads()` barriers.
- Expressions support arithmetic and comparisons. Statements include initialized locals, assignment, `if/else`, return and integer `for` loops with `++` or `+=` updates. Built-ins expose all three axes of threadIdx, blockIdx, blockDim and gridDim.
- Use `extern __shared__ int tile[];` for per-block dynamic storage. Unsized `int`, `unsigned` and `float` arrays share one 4-byte-aligned base. The caller must allocate enough bytes for **all** accessed indices.
- A void host wrapper can contain a sequence of `kernel<<<grid, block[, bytes[, stream]]>>>(args);` calls to earlier definitions. Pass named arguments. Grid and block sizes accept scalars, `dim3(x[, y[, z]])` expressions, named `dim3` parameters and local constructor declarations. Missing axes default to one. Read `.x`, `.y` and `.z` in launch arithmetic. Use `sizeof(int)`, `sizeof(unsigned)` or `sizeof(float)` to calculate byte counts. Use `cudaStream_t` or `CUstream` parameters for streams, or zero for the default stream. Plain PTX retains launches as comments.
- Limits per input are 64 definitions and 16 named parameters per definition. Each function has 64 live names, 512 virtual register indices and 64 KiB of generated text before embedding. Diagnostics refer to preprocessed token positions. CUDA runtime headers, general C++ and device-side launches are outside this subset.

### Generated Driver API launches

```powershell
.\build-win\gpucc.exe --emit-host -arch=sm_86 tests\ptx_kernels.cu -o build-win\kernels.hpp
```

Include `kernels.hpp` in a C++17 program linked with `CUDA::cuda_driver`. Without `-o`, the output is `<input>.launch.hpp`. Use one generated module per program because the header defines `gpucc_generated`. With a current CUDA context, load the embedded PTX once and reuse the module. For the sample, `input` and `output` are `CUdeviceptr` buffers of 256 integers each and `stream` is a `CUstream` in the same context.

```cpp
CUmodule module{};
CUresult status = gpucc_generated::load(&module);
if (status == CUDA_SUCCESS) {
    status = gpucc_generated::launch_reverse_async(module, output, input, 256, 64, stream);
    if (status == CUDA_SUCCESS) status = cuStreamSynchronize(stream);
    CUresult unload = cuModuleUnload(module);
    if (status == CUDA_SUCCESS) status = unload;
}
```

`launch_<wrapper>` takes the module and original parameters in order. `invoke_<kernel>(module, grid, block, bytes, stream, ...)` works even without a wrapper. Launches are asynchronous. Check `CUresult` and synchronize all submitted work before releasing resources, including earlier calls if a later launch fails.

For example, this wrapper launches the sample coordinate kernel over a 16 by 16 region.

```cuda
void plane(unsigned* output, int width) {
    const dim3 block(width, 4);
    dim3 grid((16 + block.x - 1) / block.x, 16 / block.y);
    coordinates<<<grid, block>>>(output);
}
```

Use a positive width that divides 16 for this unguarded kernel. In generated C++,
`gpucc_generated::Shape` represents a source `dim3`. For example,
`gpucc_generated::launch_cube(module, out, {2,2,2})` launches the sample 3D kernel.
Scalar dimensions still work. Launch arithmetic uses checked signed 32-bit values.
Division by zero, nonpositive axes, grid y/z over 65535, block z over 64 and blocks
over 1024 threads return `CUDA_ERROR_INVALID_VALUE`. The driver may impose tighter limits.

Static shared arrays remain limited to 48 KiB per block. Dynamic arrays require
an explicit byte count of at least four. When a request exceeds the function's
current dynamic limit, the generated launcher queries the current device's opt-in
limit and subtracts the function's actual static allocation. If the request fits,
it sets `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` to that ceiling for the
loaded function. This setting persists, while each launch reserves only its requested
bytes. Oversized requests fail without launching. Plain PTX users must configure
the attribute in their own driver code. See [the integration test](tests/ptx_driver.cpp)
for context setup and result checks.

## How It Works

```mermaid
flowchart LR
    VFS["Host VFS<br/>(1x H2D copy)"] --> PP["GPU Preprocessor<br/>+ Multi-PCH"]
    PP --> LEX["9-State DFA<br/>Monoid Lexer"]
    LEX --> IDX["Radix-Sort<br/>Brace Indexer"]
    IDX --> DECL["GPU Decl Pass<br/>+ Dead-Code BFS"]
    DECL --> CG["GPU Parse → IR<br/>→ RegAlloc → x86-64"]
    CG --> ELF["Parallel GPU<br/>ELF64 Emitter"]
```

- **9-State DFA Monoid Lexing**: C lexical states are packed into a 64-bit finite transformation monoid and resolved across raw source bytes via parallel prefix scan, followed by shared-memory coalesced tokenization.
- **Parallel Structural Indexing**: Brace nesting depth is computed via prefix sum and matched with a radix sort, giving every thread $O(1)$ `{` ↔ `}` jumps to skip function bodies during declaration analysis.
- **Automatic Multi-PCH in VRAM**: Common header closures (like Linux kernel headers) are preprocessed and declaration-parsed once and cloned across translation units on GPU.
- **Function- & Intra-Function Parallelism**: Live functions are work-stolen across SMs, and giant functions (such as SQLite's `sqlite3VdbeExec`) split `switch` arms across parallel GPU workers.

For the full pipeline breakdown and the four explored GPU architectures (`--arch=A|B|C|D`), see [docs/architecture.md](docs/architecture.md).

---

## Booting Linux 6.12.6 in QEMU

All **1,648 C files** of an expanded `x86_64` SMP Linux 6.12.6 kernel (SMP, PCI, ACPI, VirtIO, TCP/IP, ext4, overlayfs, cgroups, io_uring, 40 crypto drivers) compile on GPU and boot cleanly in QEMU (`-smp 2`):

```text
Linux (none) 6.12.6 #2 SMP x86_64 GNU/Linux
nproc: 2 | online: 0-1
PCI devices: 8 | VirtIO devices: 2
PING 127.0.0.1: 2 packets transmitted, 2 received, 0% packet loss
crypto drivers: 40
cgroups: cpu cpuacct blkio devices freezer pids
GPUCC_VM_BOOT_OK
```

Full kernel ABI details, inline-assembly handling, and object accounting are in [docs/linux-kernel.md](docs/linux-kernel.md).

---

## Current Limitations

- **Experimental research compiler**: Built to test how far full-GPU compilation can go, not a drop-in production replacement for GCC or Clang.
- **`-O0` / `-O1` codegen tier**: Optimizes for compile speed (peepholes + loop-weighted register allocation), not `-O2`/`-O3` runtime throughput. Generated code is competitive with `gcc -O0` (and up to 50% smaller on `zstd`), but trails `gcc -O2` by ~2–7× on compute-heavy loops.
- **Minimal diagnostics**: Targets valid C99 / GNU-C codebases and does not yet produce rich human-readable syntax error messages.
- **Inline assembly**: ~92% of kernel functions emit x86-64 machine code and ELF64 directly on the GPU; the ~8% with complex directive/label GNU inline `asm` are lowered to compact slices, assembled in-process on the host CPU (`host_mini_x86_asm.hpp`), and merged in memory with zero `/usr/bin/as` forks.
- **CUDA-only**: Requires an NVIDIA GPU (`sm_75`+ tested; auto-detected by `Makefile`).

---

## Roadmap

- [ ] **Full C99 compliance**. Close remaining edge cases in preprocessor, types, and ABI lowering
- [ ] **Broader C standards**. Fuller C11, C17, and C23 support
- [ ] **Optimization levels**. `-O1` / `-O2` GPU IR passes, broader inlining, and improved register allocation
- [ ] **GPU-native linking**. Move symbol resolution and ELF linking onto the GPU alongside compilation
- [ ] **Debug symbols**. DWARF (`-g`) emission for `gdb` / profiling
- [ ] **Better diagnostics**. Source-mapped error messages, warnings, and recovery
- [ ] **Wider GPU support & tuning**. Optimize across more NVIDIA architectures, and explore AMD GPU support (HIP / ROCm)
- [ ] **Expanded test suite**. Broader C conformance tests, fuzzing, and automated regression checks
- [x] **Initial C++ subset**. GPU lowering, aggregate methods, references, numeric conversions, pointers, arrays, constexpr, function templates and control flow

---

## Documentation

- [docs/architecture.md](docs/architecture.md) — GPU frontend/backend pipeline, Multi-PCH, and repository layout
- [docs/benchmarks.md](docs/benchmarks.md) — Detailed compile-time, per-stage, and generated-binary benchmarks
- [docs/linux-kernel.md](docs/linux-kernel.md) — Compiling and booting Linux 6.12.6 in QEMU
- [docs/daemon.md](docs/daemon.md) — Resident GPU daemon & zero-CUDA `gpucc-client`

## License

[MIT](LICENSE)
