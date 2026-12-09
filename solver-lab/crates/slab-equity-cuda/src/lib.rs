//! `slab-equity-cuda` — CUDA C++ equity kernel + **粗界面 FFI** 綁定。
//!
//! 邊界形狀:`batch_equity(packed) -> Vec<Cfv>`,**一次呼叫處理一整批終端節點**
//! (非每節點一次)→ 規避高頻 FFI 損耗。`hand_strength` 表與 `bunching_arena` 權重理想為
//! 「一次載入 GPU 常駐」(**R6-H1:賽局樹遍歷完全在 CPU,GPU 不需也不應載入賽局樹拓樸**)。
//! 詳見 `Phase1-架構設計書.md` §5.2 / §5.3。
//!
//! ## 狀態(2026-06-06)
//! **Phase G — toolchain 證明**:`cuda/trivial.cu`(向量加)經 `nvcc -arch=sm_120` + `cc` build +
//! Rust FFI + cudart 連結,在本機 **RTX 5070 Ti(sm_120)+ CUDA 13.1** 跑通 GPU 往返。
//! 這只證 **build/FFI/執行鏈**;真正的 equity kernel(2-pass 掃描 / 矩陣形式)於後續 Phase 加。
//! 路線見 [GPU ROI 評估](../../docs/M3-GPU-ROI評估.md):全 CFR on GPU 採 grounding-gate 階梯
//! (G 工具鏈 → river 原型 go/no-go → turn/flop chance fanout → 整合)。
//!
//! **no-CUDA 機器**:`build.rs` 偵測不到 CUDA 時輸出 `cfg(no_cuda)`,FFI 改 stub →
//! `cargo build --workspace` 仍綠(M3.md G0-2 DoD)。

// Phase 1:river GPU CFR 的 FFI 邊界資料型別(純資料,no_cuda 下亦可用)。
pub mod gpu_types;
pub use gpu_types::{GpuNode, GpuStrengthItem, GpuUploadData};

/// Whether this crate was built with the opt-in static showdown bucket path.
pub const fn static_card_buckets_enabled() -> bool {
    cfg!(slab_gpu_static_card_buckets)
}

pub const fn card_bucket_prefix_enabled() -> bool {
    cfg!(slab_gpu_card_bucket_prefix)
}

pub const fn fused_card_prefix_enabled() -> bool {
    cfg!(slab_gpu_fused_card_prefix)
}

pub const FUSED_CARD_PREFIX_COMPILED: bool = cfg!(slab_gpu_fused_card_prefix);

/// Whether this crate was built with dynamic shared showdown scratch enabled.
pub const fn dynamic_shared_showdown_enabled() -> bool {
    cfg!(slab_gpu_dynamic_shared_showdown)
}

pub const DYNAMIC_SHARED_SHOWDOWN_COMPILED: bool = cfg!(slab_gpu_dynamic_shared_showdown);

pub const fn cache_bucket_off_enabled() -> bool {
    cfg!(slab_gpu_cache_bucket_off)
}

pub const CACHE_BUCKET_OFF_COMPILED: bool = cfg!(slab_gpu_cache_bucket_off);

pub const fn up_na2_fastpath_enabled() -> bool {
    cfg!(slab_gpu_up_na2_fastpath)
}

pub const UP_NA2_FASTPATH_COMPILED: bool = cfg!(slab_gpu_up_na2_fastpath);

pub const fn up_na3_fastpath_enabled() -> bool {
    cfg!(slab_gpu_up_na3_fastpath)
}

pub const UP_NA3_FASTPATH_COMPILED: bool = cfg!(slab_gpu_up_na3_fastpath);

/// Stage5 contract: global showdown dynamic shared layout is pref[sd_cap]
/// followed by cardCfr[2 * sd_cap], both f64.
pub const fn dynamic_shared_showdown_bytes(sd_cap: u32) -> Option<u32> {
    if sd_cap <= 256 {
        Some(0)
    } else {
        match sd_cap.checked_mul(24) {
            Some(bytes) if bytes < 48 * 1024 => Some(bytes),
            _ => None,
        }
    }
}

pub const fn static_hero_bounds_enabled() -> bool {
    cfg!(slab_gpu_static_hero_bounds)
}

pub const STATIC_HERO_BOUNDS_COMPILED: bool = cfg!(slab_gpu_static_hero_bounds);

// Phase 1:river 全-CFR-on-GPU 的 RAII 封裝 + FFI(S2 生命週期;S5/S6 加 kernel 驅動)。
pub mod river_cfr;
pub use river_cfr::{
    bench_dense_terminal, dense_terminal_eval, wave_occupancy, GpuRiverSolver, GpuWaveEventTiming,
    GpuWaveOccupancy, CUDA_EVENT_PROFILE_ERROR,
};

// ─────────────────────────────────────────────────────────────────────────────
// Phase G:trivial kernel FFI(toolchain 證明)
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(not(no_cuda))]
extern "C" {
    /// 對應 `cuda/trivial.cu::slab_trivial_vector_add`。
    /// 回傳 0=成功 / 1=cudaMalloc 失敗 / 2=kernel|同步失敗。
    fn slab_trivial_vector_add(a: *const f32, b: *const f32, out: *mut f32, n: i32) -> i32;
}

/// Phase G toolchain 證明:在 GPU 上算 `out = a + b`(逐元素)。
///
/// 證明 nvcc(sm_120)+ FFI + cudart + GPU 往返全通。**非 equity API**。
/// 回傳 `Err(rc)`:`rc<0` = 此 build 無 CUDA(no_cuda stub);`rc>0` = CUDA 呼叫失敗碼。
///
/// # Panics
/// `a.len() != b.len()`。
pub fn trivial_vector_add(a: &[f32], b: &[f32]) -> Result<Vec<f32>, i32> {
    assert_eq!(a.len(), b.len(), "trivial_vector_add: a/b 長度須相等");
    #[cfg(not(no_cuda))]
    {
        let n = a.len();
        let mut out = vec![0.0f32; n];
        // SAFETY:三個切片長度皆 n(out 剛配置),指標有效;C 端只在 [0,n) 範圍存取。
        let rc =
            unsafe { slab_trivial_vector_add(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), n as i32) };
        if rc == 0 {
            Ok(out)
        } else {
            Err(rc)
        }
    }
    #[cfg(no_cuda)]
    {
        let _ = (a, b);
        Err(-1) // 此 build 未啟用 CUDA
    }
}

/// 此 build 是否含 CUDA 後端(`false` = no_cuda stub)。
pub const fn cuda_available() -> bool {
    cfg!(not(no_cuda))
}

#[cfg(not(no_cuda))]
extern "C" {
    /// 對應 `cuda/trivial.cu::slab_cuda_mem_info`。回 0=成功 / 非 0=cudaError_t。
    fn slab_cuda_mem_info(free_b: *mut u64, total_b: *mut u64) -> i32;
}

/// 裝置 VRAM 查詢:`(free_bytes, total_bytes)`(study UI GPU 預估提示)。
/// 回 `Err(rc)`:`rc<0` = 此 build 無 CUDA;`rc>0` = cudaError_t。
pub fn cuda_mem_info() -> Result<(u64, u64), i32> {
    #[cfg(not(no_cuda))]
    {
        let (mut f, mut t) = (0u64, 0u64);
        // SAFETY:兩個出參皆為有效可寫指標;C 端僅寫入。
        let rc = unsafe { slab_cuda_mem_info(&mut f, &mut t) };
        if rc == 0 {
            Ok((f, t))
        } else {
            Err(rc)
        }
    }
    #[cfg(no_cuda)]
    {
        Err(-1)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Phase 2 P0:cooperative-groups grid.sync 可行性探針
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(not(no_cuda))]
extern "C" {
    /// 對應 `cuda/coop_probe.cu::slab_coop_probe`。
    fn slab_coop_probe(
        req_blocks: i32,
        block_threads: i32,
        out_sum: *mut i32,
        out_blocks: *mut i32,
    ) -> i32;
}

/// **P0 de-risk**:驗本機(WDDM/Blackwell)是否支援多 block `grid.sync()`(Phase 2 逐層持久 kernel 的前置)。
///
/// 回傳 `Ok((sum, grid_blocks))`:grid.sync 跑通且跨 block 結果正確(`sum == grid_blocks*(grid_blocks+1)/2`,
/// `grid_blocks` = 實際採用〔受占用率上限 cap〕的 block 數)。
/// `Err`:`1`=不可行(裝置不支援 / cooperative launch 失敗 → Phase 2 走逐層 launch fallback);
/// `2`=結果錯;`3`=配置/查詢失敗;`-1`=此 build 無 CUDA。
pub fn coop_grid_sync_probe(req_blocks: i32, block_threads: i32) -> Result<(i32, i32), i32> {
    #[cfg(no_cuda)]
    {
        let _ = (req_blocks, block_threads);
        Err(-1)
    }
    #[cfg(not(no_cuda))]
    {
        let mut sum = 0i32;
        let mut blocks = 0i32;
        // SAFETY:兩個 out 指標指向本地有效 i32;C 端只寫一次。
        let rc = unsafe { slab_coop_probe(req_blocks, block_threads, &mut sum, &mut blocks) };
        if rc == 0 {
            Ok((sum, blocks))
        } else {
            Err(rc)
        }
    }
}

#[cfg(all(test, not(no_cuda)))]
mod tests {
    use super::*;

    /// Phase G gate:GPU 向量加往返,結果須與 CPU 逐元素一致。
    #[test]
    fn gpu_trivial_vector_add_roundtrip() {
        let n = 4096;
        let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..n).map(|i| (i as f32) - 3.0).collect();
        let out = trivial_vector_add(&a, &b).expect("GPU vector add 應成功(本機有 CUDA)");
        assert_eq!(out.len(), n);
        for i in 0..n {
            let want = a[i] + b[i];
            assert!(
                (out[i] - want).abs() < 1e-4,
                "i={i} got {} want {want}",
                out[i]
            );
        }
    }

    /// Phase 2 P0:多 block `grid.sync()` 在本機跑通且跨 block 同步正確。
    /// 失敗(Err(1))= grid.sync 不可行 → Phase 2 持久 kernel 須走逐層 launch fallback。
    #[test]
    fn p0_grid_sync_probe() {
        match coop_grid_sync_probe(256, 128) {
            Ok((sum, blocks)) => {
                let expect = blocks * (blocks + 1) / 2;
                assert_eq!(sum, expect, "grid.sync 跨 block 和錯(blocks={blocks})");
                println!("P0 grid.sync OK:blocks={blocks}, sum={sum} (=expect {expect})");
            }
            Err(1) => panic!(
                "grid.sync 不可行(cooperativeLaunch 不支援或失敗)→ Phase 2 持久 kernel 須改逐層 launch fallback"
            ),
            Err(rc) => panic!("P0 grid.sync 探針 rc={rc}"),
        }
    }
}
