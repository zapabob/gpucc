# Building Strata on Windows with gpucc

The integration compiles the ten C sources of Strata's bundled Zstd
decoder to AMD64 COFF on the GPU. Strata still owns the static library,
its consumers, the C++ and CUDA compilation steps and the final link.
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
- A one-job Ninja pool limits concurrent gpucc processes. Changing the
  compiler executable, a decoder input or a tracked header invalidates
  the corresponding output. A gpucc failure fails the build.
- To return to the ordinary toolchain, configure a clean build directory
  without either project include flag.
- The bundled STL and PTX subsets cannot yet compile the entire Strata
  engine on the GPU. No native compiler fallback runs inside gpucc.
