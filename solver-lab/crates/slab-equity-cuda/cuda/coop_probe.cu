// M3 Phase 2 — P0:cooperative-groups `grid.sync()` 可行性探針。
//
// Phase 2 的「逐層(BFS wave)持久 kernel」靠**多 block grid-wide barrier** —— Phase 1 的單 block
// `__syncthreads` 不夠跨 block。grid.sync 需 `cudaLaunchCooperativeKernel` + 全 block 同時常駐,
// 且在 Windows WDDM 下未必可用。本探針驗:**裝置支援 + launch 成功 + grid.sync 真的同步了**
// (跨 block 依賴:phase 2 讀 phase 1 其他 block 寫的值;沒同步會讀到舊值/錯和)。
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdint>

namespace cg = cooperative_groups;

__global__ void slab_coop_probe_kernel(int* scratch, int* out, int num_blocks) {
    cg::grid_group grid = cg::this_grid();
    int bid = blockIdx.x;
    // phase 1:每 block 寫自己的格子。
    if (threadIdx.x == 0) scratch[bid] = bid + 1;
    grid.sync();                       // ← 跨 block barrier(本探針的核心)
    // phase 2:block 0 加總**所有** block 寫的值(無 grid.sync 會讀到未寫/舊值)。
    if (bid == 0 && threadIdx.x == 0) {
        long long s = 0;
        for (int i = 0; i < num_blocks; i++) s += scratch[i];
        out[0] = (int)s;               // 期望 = Σ_{i=0}^{nb-1}(i+1) = nb*(nb+1)/2
    }
}

// 回傳:0 = grid.sync 跑通且結果正確;1 = 不可行(裝置不支援 / cooperative launch 失敗 → Phase 2 走
//       逐層 launch fallback);2 = 結果錯;3 = 配置/查詢失敗。實際 sum 與採用的 grid 大小寫回診斷。
extern "C" int slab_coop_probe(int req_blocks, int block_threads, int* out_sum, int* out_blocks) {
    int dev = 0; cudaDeviceProp prop;
    if (cudaGetDevice(&dev)) return 3;
    if (cudaGetDeviceProperties(&prop, dev)) return 3;
    if (!prop.cooperativeLaunch) return 1;   // 裝置/平台不支援 cooperative launch

    // cooperative launch 要求所有 block 同時常駐 → 用占用率上限 cap grid。
    int max_bpsm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_bpsm, slab_coop_probe_kernel, block_threads, 0)) return 3;
    int max_grid = max_bpsm * prop.multiProcessorCount;
    int num_blocks = req_blocks;
    if (num_blocks > max_grid) num_blocks = max_grid;
    if (num_blocks < 1) num_blocks = 1;
    if (out_blocks) *out_blocks = num_blocks;

    int* d_scratch = nullptr; int* d_out = nullptr;
    if (cudaMalloc(&d_scratch, sizeof(int) * num_blocks)) return 3;
    if (cudaMalloc(&d_out, sizeof(int))) { cudaFree(d_scratch); return 3; }
    cudaMemset(d_out, 0, sizeof(int));

    void* args[] = { (void*)&d_scratch, (void*)&d_out, (void*)&num_blocks };
    cudaError_t e = cudaLaunchCooperativeKernel((void*)slab_coop_probe_kernel,
                                                dim3(num_blocks), dim3(block_threads), args, 0, 0);
    int rc;
    if (e) {
        rc = 1;                          // cooperative launch 不被支援/失敗 → fallback
    } else if (cudaDeviceSynchronize()) {
        rc = 1;
    } else {
        int h_out = 0;
        cudaMemcpy(&h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost);
        if (out_sum) *out_sum = h_out;
        long long expect = (long long)num_blocks * (num_blocks + 1) / 2;
        rc = (h_out == (int)expect) ? 0 : 2;
    }
    cudaFree(d_scratch); cudaFree(d_out);
    return rc;
}
