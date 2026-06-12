// Phase G — toolchain 證明用 trivial kernel(向量加)。
// 目的:證 nvcc(-arch=sm_120 / Blackwell)+ Rust FFI + cudart 連結 + GPU 往返**全通**。
// 非 equity kernel;真正的 equity.cu 於 Phase 2+ 加。
#include <cuda_runtime.h>

__global__ void vec_add(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

// 粗界面:一次處理整個向量(host 指標進、host 指標出)。
// 回傳 0=成功;1=cudaMalloc 失敗;2=kernel/同步失敗。
extern "C" int slab_trivial_vector_add(const float* a, const float* b, float* out, int n) {
    if (n <= 0) return 0;
    size_t bytes = (size_t)n * sizeof(float);
    float *da = nullptr, *db = nullptr, *dout = nullptr;
    if (cudaMalloc((void**)&da, bytes) != cudaSuccess) { return 1; }
    if (cudaMalloc((void**)&db, bytes) != cudaSuccess) { cudaFree(da); return 1; }
    if (cudaMalloc((void**)&dout, bytes) != cudaSuccess) { cudaFree(da); cudaFree(db); return 1; }

    cudaMemcpy(da, a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(db, b, bytes, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    vec_add<<<blocks, threads>>>(da, db, dout, n);

    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) {
        err = cudaDeviceSynchronize();
    }
    cudaMemcpy(out, dout, bytes, cudaMemcpyDeviceToHost);

    cudaFree(da);
    cudaFree(db);
    cudaFree(dout);
    return err == cudaSuccess ? 0 : 2;
}

// 裝置記憶體查詢(study UI GPU 預估提示):free/total VRAM bytes。
// 回傳 0=成功;非 0 = cudaError_t(如無裝置)。
extern "C" int slab_cuda_mem_info(unsigned long long* free_b, unsigned long long* total_b) {
    size_t f = 0, t = 0;
    cudaError_t err = cudaMemGetInfo(&f, &t);
    if (err != cudaSuccess) return (int)err;
    *free_b = (unsigned long long)f;
    *total_b = (unsigned long long)t;
    return 0;
}
