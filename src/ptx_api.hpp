#pragma once
#include "compiler_api.hpp"

// One preprocessed CUDA translation unit, optional self-contained C++ launch header.
bool gpu_emit_ptx(const TokenStreamSoA& ts, int sm, bool emitHost, CompiledObjResult& output, CompileProfile& profile);
