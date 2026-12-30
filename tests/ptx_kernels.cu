#define WIDTH 64

__device__ float scale_add(float a, float b, float gain) {
    return a * gain + b;
}

extern "C" __global__ void saxpy(const float* x, const float* y, float* out, float gain, int n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = scale_add(x[i], y[i], gain);
}

__global__ void reverse_blocks(const int* input, int* output) {
    __shared__ int tile[WIDTH];
    unsigned lane = threadIdx.x;
    int i = blockIdx.x * WIDTH + lane;
    tile[lane] = input[i];
    __syncthreads();
    output[i] = tile[WIDTH - 1 - lane];
}

__global__ void coordinates(unsigned* output) {
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned width = gridDim.x * blockDim.x;
    output[y * width + x] = y * 100 + x + __CUDA_ARCH__;
}

__global__ void stride(float* out, const float* input, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        if (input[i] < 0.0f) out[i] = -input[i];
        else out[i] = input[i] + 1.5f;
    }
}

void launch(const float* x, const float* y, float* out, float gain, int n) {
    saxpy<<<(n + WIDTH - 1) / WIDTH, WIDTH>>>(x, y, out, gain, n);
}
