__global__ void copy_value(const int* src, int* dst) {
    dst[threadIdx.x] = src[threadIdx.x];
}
void invalid(int* dst) {
    copy_value<<<1, 32>>>(dst);
}
