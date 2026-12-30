# CUDA device code to PTX

A single `.cu` input selects the experimental PTX backend. The default output is a sibling `.ptx` targeting SM 86. Select SM 120 explicitly for Blackwell. The compiler GPU and the PTX target can differ.

```powershell
.\build-win\gpucc.exe --ptx -arch=sm_86 tests\ptx_kernels.cu -o build-win\demo.ptx
ptxas -arch=sm_86 build-win\demo.ptx -o build-win\demo.cubin
.\build-win\ptx_driver.exe build-win\demo.ptx 86
ctest --test-dir build-win -R ptx_ -V
```

The test driver loads the sample PTX through the CUDA Driver API. It checks all results against CPU calculations and verifies the untouched tail of a partial grid. Execution tests skip hardware targets absent from the visible device list. Assembly tests require a toolkit with both targets.

The GPU indexes definitions and emits PTX 8.7 for each function in parallel. `ptxas` is used for validation. See [the CUDA examples](../tests/ptx_kernels.cu) for the supported syntax.

- Kernels use `__global__ void` with plain names, optionally `extern "C"`. Define scalar `__device__` helpers before their callers. Overloads and recursion are unsupported.
- Device helpers accept `__forceinline__` as a hint. PTX calls can remain.
  The GPU path emits `fmaf`, `fminf`, `fmaxf` and `__shfl_xor_sync` for
  32-bit values. Use integral masks and an optional literal shuffle width
  of 1, 2, 4, 8, 16 or 32. All lanes named by the mask must participate.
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
the attribute in their own driver code. See [the integration test](../tests/ptx_driver.cpp)
for context setup and result checks.
