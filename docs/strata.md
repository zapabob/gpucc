# Building Strata on Windows with gpucc

The integration compiles the ten C sources of Strata's bundled Zstd
decoder to AMD64 COFF on the GPU. Strata still owns the static library,
its consumers and the final link. Two optional switches select S2 and
weighted RMSNorm kernels for GPU compilation.
The switch is per build directory. It never modifies the Strata checkout,
compiler registration or global environment.

## Build the decoder and check the real reader

Use VS 2022 x64 Developer PowerShell with CMake 3.31, Ninja and CUDA 13.5
on PATH. Start in the gpucc repository and build the current source first.
Set `$engine` to the engine directory of your local Strata checkout.
Use a fresh build directory for each source checkout and configuration.

```powershell
cmake --preset win-cuda
cmake --build build-win -j1
$engine = 'C:/Dev/u20/engine'
$compiler = (Resolve-Path build-win/gpucc.exe).Path.Replace('\','/')
$hook = (Resolve-Path scripts/StrataGPUCC.cmake).Path.Replace('\','/')
$flags = @('-G','Ninja','-DCMAKE_BUILD_TYPE=Release',
           '-DCMAKE_CUDA_ARCHITECTURES=86-real;120-real',
           "-DGPUCC_EXECUTABLE=$compiler")
cmake -S $engine -B build-win/strata-unified @flags `
  "-DCMAKE_PROJECT_strata_INCLUDE=$hook" `
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF `
  -DSTRATA_UNIFIED_FAMILIES=ON -DSTRATA_GEOMETRY=flash_next -DSTRATA_PORTABLE=ON
cmake --build build-win/strata-unified --target gpucc_strata_check -j1
```

The check links the checkout's `strata_reader.cpp` with `strata_zstd_dec.lib`.
It creates a small synthetic file in the build's `gpucc-zstd` directory,
opens it with `StrataFileReader` and checks every byte of the decoded JSON.
Expected output is `StrataFileReader manifest matched 2112 bytes`.
This checks the decoder and reader boundary. Model loading and inference
require separate validation. To build the unified executable, select
`--target strata` in the same build directory.

## Use gpucc S2 kernels in the unified engine

With the unified build configured above and both GPUs visible, run

```powershell
cmake -S "$engine" -B build-win/strata-unified -DGPUCC_STRATA_S2=ON
cmake --build build-win/strata-unified --target gpucc_strata_s2_check -j1
cmake --build build-win/strata-unified --target gpucc_strata_s2_parity -j1
cmake --build build-win/strata-unified --target strata -j2
```

The first check executes PTX on both architectures, compares against CPU
results and checks guard regions. Use `gpucc_strata_s2_sm86` or
`gpucc_strata_s2_sm120` for a single GPU. The parity target runs the
checkout's `dequant_s2_parity` and `s2_gemv_parity` self-tests on the
default visible GPU, linked against the same bridge used by the engine.

With the switch on, the hook removes `dequant_s2.cu` and `s2_gemv.cu` from
the NVCC source list of `strata_kernels`. It compiles their device code
with gpucc, embeds four PTX modules and links a small MSVC-compiled
[Driver API bridge](../scripts/strata_s2.cpp) for the two public functions.
The bridge requires SM 86 or SM 120, loads and unloads the selected module
per synchronous call and adds launch overhead. Recheck the signatures,
launch geometry and behavior when upgrading Strata. Other kernels,
including optimized S2 variants, retain their original toolchain.
Reconfigure with `-DGPUCC_STRATA_S2=OFF` to restore the original S2 path.

## Use gpucc weighted RMSNorm

Enable this option separately or alongside S2 in the unified build.

```powershell
cmake -S "$engine" -B build-win/strata-unified -DGPUCC_STRATA_NORM=ON
cmake --build build-win/strata-unified --target gpucc_strata_norm_check -j1
cmake --build build-win/strata-unified --target strata -j2
```

The hook replaces the NVCC object for `native_gr_norm.cu` with the
[gpucc launch bridge](../scripts/strata_norm.cpp) and embedded PTX.
The bridge selects 256 threads below 1024 columns and 1024 otherwise.
It caches CUDA library handles for process lifetime, resolves the function
in the current context and enqueues work on the supplied stream without
an explicit wait. First use includes PTX JIT overhead. The check exercises
both launch sizes on every visible GPU, including nonblocking streams and
multiple tokens. Only SM 86 and SM 120 are supported. The check uses a
double-precision CPU reference with absolute tolerance 0.00002.
It does not measure model quality, throughput or CUDA graph capture.

## Build standalone Hy4

Reuse the variables above. The standalone project name differs from the
unified engine project, so use the corresponding CMake hook name.

```powershell
cmake -S "$engine/src/hy4flash/run" -B build-win/strata-hy4 @flags `
  "-DCMAKE_PROJECT_strata_hy4_INCLUDE=$hook"
cmake --build build-win/strata-hy4 --target gpucc_strata_check -j1
cmake --build build-win/strata-hy4 --target strata-hy4 -j2
.\build-win\strata-hy4\strata-hy4.exe --version
```

## Boundaries

- Only use a Release Ninja configuration with the bundled decoder and
  `ZSTD_DISABLE_ASM=1`. The hook checks the source list and target options.
  It skips C++ and CUDA-only option expressions. Do not rely on custom
  per-source flags, global C flags or instrumentation being forwarded.
- One invocation processes the ten decoder files together. A separate
  batch per SM processes all selected CUDA files. A one-job Ninja pool
  limits concurrent gpucc processes. Changing one input rebuilds its
  batch. A gpucc failure fails the build.
- To return to the ordinary toolchain, configure a clean build directory
  without either project include flag.
- The bundled STL and PTX subsets cannot yet compile the entire Strata
  engine on the GPU. No native compiler fallback runs inside gpucc.
