#pragma once
#include "compiler_api.hpp"

// One preprocessed CUDA translation unit, device code only.
bool gpu_emit_ptx(const TokenStreamSoA& ts, int sm, CompiledObjResult& output, CompileProfile& profile);
