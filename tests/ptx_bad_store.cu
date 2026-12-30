__global__ void invalid(const float* dst) {
    dst[threadIdx.x] = 1.0f;
}
