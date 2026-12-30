#pragma once
#include "compiler_api.hpp"

bool gpu_lower_cpp(TokenStreamSoA& ts, TuDesc* tu, CompileProfile& profile);
void gpu_reindex_cpp(TokenStreamSoA& ts, TuDesc* tu, CompileProfile& profile);
