#pragma once
#include "compiler_api.hpp"

// One wave of preprocessed CUDA translation units, optional self-contained C++ launch header.
bool gpu_emit_ptx(const TokenStreamSoA& ts, const TuDesc* tus, unsigned count, int sm, bool emitHost, bool deviceOnly, CompiledObjResult& output, CompileProfile& profile);
