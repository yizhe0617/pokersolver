//! M3 Phase 1 — river-only 全-CFR-on-GPU 的 Rust 端 FFI 與 RAII 封裝。
//!
//! S2:`GpuRiverSolver`(裝置狀態的 RAII handle;Drop 釋放)+ `slab_river_init/free` FFI。
//! kernel 驅動(run_iterations / download / exploitability)於 S5/S6 加。
//! **no_cuda build**:`GpuRiverSolver::new` 回傳 `Err`,不連結任何 CUDA 符號。

use crate::gpu_types::{GpuNode, GpuStrengthItem, GpuUploadData};
use core::ffi::c_void;

const _: () = assert!(core::mem::size_of::<GpuStrengthItem>() == 4);

/// 一次性上傳描述(`#[repr(C)]`,mirror `cuda/river_cfr.cu::SlabRiverInit`)。
/// 指標借用 [`GpuUploadData`] 內的陣列;只需在 `slab_river_init` 呼叫期間有效(init 內 H2D 拷貝後即可釋放)。
#[repr(C)]
struct SlabRiverInit {
    nodes: *const GpuNode,
    num_nodes: u32,
    strat_total_len: u32,
    h_oop: u32,
    h_ip: u32,
    starting_pot: i32,
    num_combinations: f32,
    root_index: u32,
    private_cards: [*const u8; 2],
    private_cards_len: [u32; 2],
    initial_weights: [*const f32; 2],
    same_hand_index: [*const u16; 2],
    valid_indices: [*const u16; 2],
    valid_len: [u32; 2],
    strength: [*const GpuStrengthItem; 2],
    strength_len: [u32; 2],
    // P2b:per-board 終端表(欄位順序須與 .cu SlabRiverInit 一致;off 指標長皆 53)。
    term_valid_river: [*const u16; 2],
    term_valid_river_len: [u32; 2],
    term_valid_river_off: [*const u32; 2],
    term_strength_river: [*const GpuStrengthItem; 2],
    term_strength_river_len: [u32; 2],
    term_strength_river_off: [*const u32; 2],
    term_valid_turn: [*const u16; 2],
    term_valid_turn_len: [u32; 2],
    term_valid_turn_off: [*const u32; 2],
    // P3:flop-fold 終端表(單表;flop-initial 才非空)。
    term_valid_flop: [*const u16; 2],
    term_valid_flop_len: [u32; 2],
    // P2d:chance 花色同構表(欄位順序須與 .cu SlabRiverInit 末端一致;空 → 空指標)。
    iso_rep: *const u16,
    iso_rep_len: u32,
    iso_perm: *const u16,
    iso_perm_len: u32,
    iso_perm_stride: u32,
    // P4-B1:批次數(同時解的 spot 數;1 = 單-spot)。
    batch: u32,
    // M2:bunching dense 終端(transposed arena + by-hand strength,CSR by (turn,river) pair;off 長 1327)。
    //   **欄位順序須與 .cu SlabRiverInit 末端一致**。bunching off → enabled=0、指標空、len 0。
    // 寬範圍 Part 2:arena 改 int16(scale 見末端 bunch_arena_*_scale)。
    bunch_arena: [*const i16; 2],
    bunch_arena_len: [u32; 2],
    bunch_arena_off: [*const u32; 2],
    bunch_strength: [*const u16; 2],
    bunch_strength_len: [u32; 2],
    bunch_strength_off: [*const u32; 2],
    bunching_num_combinations: f64,
    bunching_enabled: i32,
    // M2 Step 3:turn-fold(CSR by turn card,off 53)/ flop-fold(單表)bunching arena。**順序須與 .cu 末端一致**。
    bunch_arena_turn: [*const i16; 2],
    bunch_arena_turn_len: [u32; 2],
    bunch_arena_turn_off: [*const u32; 2],
    bunch_arena_flop: [*const i16; 2],
    bunch_arena_flop_len: [u32; 2],
    // 寬範圍 Part 2:int16 反量化 scale(per-player;river/turn/flop)。**順序須與 .cu 末端一致**。
    bunch_arena_scale: [f32; 2],
    bunch_arena_turn_scale: [f32; 2],
    bunch_arena_flop_scale: [f32; 2],
    // 寬範圍 Part 3:fp16 暫態 buffer 旗標(1=on)。**末端 append-only;順序須與 .cu 末端一致**。
    fp16_scratch: u32,
    // Stage1:static showdown buckets,each pair has 52 starts plus one end.
    showdown_bucket_off: [*const u32; 2],
    showdown_bucket_off_len: [u32; 2],
    showdown_bucket_rank: [*const u16; 2],
    showdown_bucket_rank_len: [u32; 2],
    // Stage3: append-only per-player hero bounds, six u16 values per CSR item.
    hero_bounds: [*const u16; 2],
    hero_bounds_len: [u32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuWorkspaceStats {
    pub allocation_count: u64,
    pub grow_count: u64,
    pub reuse_count: u64,
    pub peak_bytes: u64,
    pub wave_count: u64,
    pub enabled: i32,
    pub showdown_scratch_enabled: i32,
}

pub const CUDA_EVENT_PROFILE_ERROR: i32 = 995;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuWaveEventTiming {
    pub alloc_h2d_host_ms: f64,
    pub kernel_event_ms: f32,
    pub theoretical_occupancy_pct: f32,
    pub grid_x: u32,
    pub block_x: u32,
    pub dynamic_shared_bytes: u32,
    pub static_shared_bytes: u32,
    pub total_shared_bytes: u32,
    pub registers_per_thread: u32,
    pub max_threads_per_block: u32,
    pub active_blocks_per_sm: u32,
    pub thread_block_limit: u32,
    pub register_block_limit: u32,
    pub shared_block_limit: u32,
    pub limiter_mask: u32,
    pub sd_cap: u32,
    pub launch_count: u32,
    pub showdown_global_scratch: i32,
    pub global_showdown_cycles: u64,
    pub global_showdown_total_cycles: u64,
    pub global_showdown_call_count: u64,
    pub global_showdown_block_count: u32,
    pub global_showdown_buffer_blocks: u32,
    pub global_showdown_ratio: f32,
    pub global_showdown_profile_enabled: i32,
    pub phase_block_count: u32,
    pub phase_buffer_blocks: u32,
    pub phase_mean_share: [f32; 4],
    pub phase_min_share: [f32; 4],
    pub phase_max_share: [f32; 4],
    pub phase_profile_enabled: i32,
}

const _: () = assert!(core::mem::size_of::<GpuWaveEventTiming>() == 184);

#[derive(Debug, Clone, Copy, Default)]
pub struct GpuWaveOccupancy {
    pub blocks_per_sm: i32,
    pub static_shared_bytes: i32,
    pub dynamic_shared_bytes: i32,
    pub total_shared_bytes: i32,
    pub registers_per_thread: i32,
    pub sm_count: i32,
    pub grid_x: i32,
    pub shared_block_limit: i32,
    pub limiter_mask: i32,
}

#[cfg(not(no_cuda))]
extern "C" {
    fn slab_river_init(init: *const SlabRiverInit, out: *mut *mut c_void) -> i32;
    fn slab_river_free(state: *mut c_void);
    fn slab_river_set_wave_workspace_reuse(state: *mut c_void, enabled: i32) -> i32;
    fn slab_river_workspace_stats(state: *const c_void, out: *mut GpuWorkspaceStats) -> i32;
    // S3:單一終端 reduce(合成 cfreach → per-hand CFV)。
    fn slab_river_reduce_terminal(
        state: *mut c_void,
        node_id: u32,
        player: i32,
        cfreach: *const f32,
        cfreach_len: u32,
        cfv: *mut f32,
        cfv_len: u32,
    ) -> i32;
    // S4:完整一迭代(player 0 then 1;down→terminal→up);α/β/γ 由 Rust 算好傳入。
    fn slab_river_run_iteration(state: *mut c_void, alpha: f32, beta: f32, gamma: f32) -> i32;
    // S4:下載累積策略 + 累積遺憾(flat,len = strat_total_len)。解庫 P0:slot 選批次第幾個 spot。
    fn slab_river_download(
        state: *mut c_void,
        strat_out: *mut f32,
        reg_out: *mut f32,
        len: u32,
        slot: u32,
    ) -> i32;
    // 寬範圍 Part 3 前置量測(唯讀 debug):下載 d_cfreach/d_cfv(slot 0,len=num_nodes*max_h)。
    fn slab_river_download_scratch(
        state: *mut c_void,
        cfreach_out: *mut f32,
        cfv_out: *mut f32,
        len: u32,
    ) -> i32;
    // S5:持久 kernel — n_iters 迭代於單次 launch;discount = [n_iters*3](α,β,γ/迭代)。
    fn slab_river_run_persistent(state: *mut c_void, discount: *const f32, n_iters: u32) -> i32;
    // P1:BFS-wave 多 block grid.sync 持久 kernel(可擴展大樹)。
    fn slab_river_run_persistent_wave(
        state: *mut c_void,
        discount: *const f32,
        n_iters: u32,
    ) -> i32;
    fn slab_river_run_persistent_wave_profiled(
        state: *mut c_void,
        discount: *const f32,
        n_iters: u32,
        out: *mut GpuWaveEventTiming,
    ) -> i32;
    // P4-B1 診斷:phase 遮罩計時(bit0=down/bit1=terminal/bit2=up 工作;grid.sync 永遠保留)。結果非正確解。
    fn slab_river_run_persistent_wave_phases(
        state: *mut c_void,
        discount: *const f32,
        n_iters: u32,
        phases: u32,
    ) -> i32;
    // 節點鎖定:上傳鎖定策略表(strategy 同佈局,len=strat_total_len;未鎖 (node,hand)=-1 哨兵)。
    //   locked=null → 清除。996=len 不符。
    fn slab_river_upload_locked(state: *mut c_void, locked: *const f32, len: u32) -> i32;
    // 解庫優化診斷:wave kernel 占用率(blocks/SM)+ smem/暫存器/SM 數。
    fn slab_river_wave_occupancy(
        sd_cap: u32,
        out_bpsm: *mut i32,
        out_static_smem_bytes: *mut i32,
        out_regs: *mut i32,
        out_sm_count: *mut i32,
        out_dynamic_smem_bytes: *mut i32,
        out_total_smem_bytes: *mut i32,
        out_grid_x: *mut i32,
        out_shared_block_limit: *mut i32,
        out_limiter_mask: *mut i32,
    ) -> i32;
    // 解庫 M0 PoC:dense 矩陣終端 microbench(合成 arena);回平均 ms/pass。
    fn slab_bench_dense_terminal(
        h: i32,
        v: i32,
        n_terminals: i32,
        n_boards: i32,
        arena_mb: i32,
        use_arena: i32,
        grouped: i32,
        f32acc: i32,
        mode: i32,
        reps: i32,
        out_ms: *mut f64,
    ) -> i32;
    // 解庫 M1b:dense 終端正確性 harness(單板 transposed arena → per-hero CFV);對 CPU evaluate_*_bunching 對拍。
    fn slab_dense_terminal_eval(
        h: i32,
        v: i32,
        is_fold: i32,
        f32acc: i32,
        arena_t: *const f32,
        reach: *const f32,
        opp_str: *const u16,
        hero_str: *const u16,
        payoff: f32,
        win: f32,
        lose: f32,
        cfv_out: *mut f32,
    ) -> i32;
}

/// river 全-CFR-on-GPU 的裝置狀態 RAII handle。`new` 配置+上傳;`Drop` 釋放(cudaFree)。
///
/// **不可跨執行緒**(CUDA context 在 Windows 為 thread-local)。
pub struct GpuRiverSolver {
    #[cfg(not(no_cuda))]
    handle: *mut c_void,
    // 持有上傳資料的擁有權,確保（即便未來改非阻塞上傳）緩衝壽命覆蓋使用期;
    // 同時保存手數等中繼資料供後續 kernel 驅動。
    upload: GpuUploadData,
    // 寬範圍 Part 3:cfreach/cfv 暫態 buffer 用 fp16(預設 false=f32,位元等同)。僅 run_persistent_wave 路徑支援;
    //   其餘入口(run_iteration/run_persistent/download_scratch)於 fp16 模式回 Err(990)。
    fp16_scratch: bool,
    // 批次 slot 數(=構造時的 batch);節點鎖定僅支援 B=1(C 端 locked 表 batch 共用、無 per-slot 偏移)。
    batch: u32,
}

impl GpuRiverSolver {
    /// 配置裝置緩衝並上傳 `upload`(單-spot)。回傳 `Err(rc)`:`rc<0`=此 build 無 CUDA;`rc>0`=cudaError_t。
    pub fn new(upload: &GpuUploadData) -> Result<Self, i32> {
        Self::new_batched(upload, 1)
    }

    /// **P4-B1**:批次吞吐 —— 配置 `batch` 份 strategy/regrets/cfreach/cfv 緩衝(tree/tables 共用),
    /// `run_persistent_wave` 會在**單次** cooperative launch 內同時解 `batch` 個 spot(共用 grid.sync
    /// barrier → 攤銷 barrier 開銷)。目前 batch 內各 spot 為**同一上傳資料的複本**(吞吐量測/建解庫
    /// 基建;不同 board 的 per-spot 表延後)。`batch=1` 等同 [`Self::new`](位元同單-spot 路徑)。
    /// 回傳 `Err(rc)` 同 [`Self::new`]。
    pub fn new_batched(upload: &GpuUploadData, batch: u32) -> Result<Self, i32> {
        Self::new_batched_opts(upload, batch, false)
    }

    /// **寬範圍 Part 3**:同 [`Self::new_batched`],但可開 `fp16_scratch`(cfreach/cfv 暫態 buffer 用 fp16 →
    /// VRAM 砍半,讓寬範圍〔SB vs BB〕完整樹 fit 16GB)。`fp16_scratch=false` 與 [`Self::new_batched`] 位元同。
    /// **fp16 模式僅支援 `run_persistent_wave`**;其餘入口(run_iteration/run_persistent/download_scratch)回 `Err(990)`。
    pub fn new_batched_opts(
        upload: &GpuUploadData,
        batch: u32,
        fp16_scratch: bool,
    ) -> Result<Self, i32> {
        let batch = batch.max(1);
        // 解庫 P0:initial_weights 改 per-slot(B×H 串接)。此處複製 batch 份 → 各 slot 同權重,
        //   與舊版同解(B=1 位元同);要解**不同** spot(per-slot 權重)用 [`Self::new_batched_spots`]。
        let iw0: Vec<f32> = (0..batch)
            .flat_map(|_| upload.initial_weights[0].iter().copied())
            .collect();
        let iw1: Vec<f32> = (0..batch)
            .flat_map(|_| upload.initial_weights[1].iter().copied())
            .collect();
        Self::init_with_weights(
            upload,
            &iw0,
            &iw1,
            batch,
            upload.clone(),
            fp16_scratch,
            false,
        )
    }

    /// **解庫 P0**:批次解**多個 spot**(`&[GpuUploadData]`,slot b = `spots[b]`)。**目前(P0)各 slot
    /// 須結構相同**(同樹/終端表/手數;僅 `initial_weights` per-slot 不同)—— 對應「同 board+手集、不同
    /// 到達權重分佈」的批次。不同 board/範圍(手集不同 → 樹/表不同)的**異質**批次延後 P3。
    /// 解後以 [`Self::download_strategy_regrets_slot`] 取各 slot 解。
    ///
    /// # Panics
    /// `spots` 為空,或任一 slot 的手數/節點數/`strat_total_len`/`root_index` 與 slot 0 不符(P0 不變量)。
    pub fn new_batched_spots(spots: &[GpuUploadData]) -> Result<Self, i32> {
        Self::new_batched_spots_with_workspace_reuse(spots, false)
    }

    pub fn new_batched_spots_with_workspace_reuse(
        spots: &[GpuUploadData],
        reuse_wave_workspace: bool,
    ) -> Result<Self, i32> {
        assert!(!spots.is_empty(), "new_batched_spots:spots 不可為空");
        let s0 = &spots[0];
        for (i, s) in spots.iter().enumerate() {
            assert_eq!(
                s.hand_counts, s0.hand_counts,
                "slot {i} 手數須與 slot 0 同(P0 僅權重 per-slot)"
            );
            assert_eq!(
                s.strat_total_len, s0.strat_total_len,
                "slot {i} strat_total_len 須一致"
            );
            assert_eq!(s.nodes.len(), s0.nodes.len(), "slot {i} 節點數須一致");
            assert_eq!(s.root_index, s0.root_index, "slot {i} root_index 須一致");
        }
        let batch = spots.len() as u32;
        let iw0: Vec<f32> = spots
            .iter()
            .flat_map(|s| s.initial_weights[0].iter().copied())
            .collect();
        let iw1: Vec<f32> = spots
            .iter()
            .flat_map(|s| s.initial_weights[1].iter().copied())
            .collect();
        Self::init_with_weights(
            s0,
            &iw0,
            &iw1,
            batch,
            s0.clone(),
            false,
            reuse_wave_workspace,
        )
    }

    /// 內部:以 `structure`(共用樹/終端表/iso/手集)+ per-slot 串接權重 `iw0`/`iw1`(各 `batch×H`)
    /// 配置裝置狀態。`own` = 存入 handle 的上傳資料(壽命覆蓋使用期)。
    #[cfg(not(no_cuda))]
    fn init_with_weights(
        structure: &GpuUploadData,
        iw0: &[f32],
        iw1: &[f32],
        batch: u32,
        own: GpuUploadData,
        fp16_scratch: bool,
        reuse_wave_workspace: bool,
    ) -> Result<Self, i32> {
        let upload = structure;
        let mut hero_bounds = [core::ptr::null(); 2];
        let mut hero_bounds_len = [0u32; 2];
        if crate::static_hero_bounds_enabled() {
            for p in 0..2 {
                let expected = upload.term_strength_river[p]
                    .len()
                    .checked_mul(6)
                    .ok_or(CUDA_EVENT_PROFILE_ERROR)?;
                if upload.hero_bounds[p].len() != expected || expected > u32::MAX as usize {
                    return Err(CUDA_EVENT_PROFILE_ERROR);
                }
                hero_bounds[p] = upload.hero_bounds[p].as_ptr();
                hero_bounds_len[p] = expected as u32;
            }
        } else if upload.hero_bounds.iter().any(|bounds| !bounds.is_empty()) {
            return Err(CUDA_EVENT_PROFILE_ERROR);
        }
        let init = SlabRiverInit {
            nodes: upload.nodes.as_ptr(),
            num_nodes: upload.nodes.len() as u32,
            strat_total_len: upload.strat_total_len,
            h_oop: upload.hand_counts[0],
            h_ip: upload.hand_counts[1],
            starting_pot: upload.starting_pot,
            num_combinations: upload.num_combinations,
            root_index: upload.root_index,
            private_cards: [
                upload.private_cards[0].as_ptr(),
                upload.private_cards[1].as_ptr(),
            ],
            private_cards_len: [
                upload.private_cards[0].len() as u32,
                upload.private_cards[1].len() as u32,
            ],
            // 解庫 P0:per-slot 串接權重(batch×H),取代單份 H。
            initial_weights: [iw0.as_ptr(), iw1.as_ptr()],
            same_hand_index: [
                upload.same_hand_index[0].as_ptr(),
                upload.same_hand_index[1].as_ptr(),
            ],
            valid_indices: [
                upload.valid_indices[0].as_ptr(),
                upload.valid_indices[1].as_ptr(),
            ],
            valid_len: [
                upload.valid_indices[0].len() as u32,
                upload.valid_indices[1].len() as u32,
            ],
            strength: [upload.strength[0].as_ptr(), upload.strength[1].as_ptr()],
            strength_len: [
                upload.strength[0].len() as u32,
                upload.strength[1].len() as u32,
            ],
            term_valid_river: [
                upload.term_valid_river[0].as_ptr(),
                upload.term_valid_river[1].as_ptr(),
            ],
            term_valid_river_len: [
                upload.term_valid_river[0].len() as u32,
                upload.term_valid_river[1].len() as u32,
            ],
            term_valid_river_off: [
                upload.term_valid_river_off[0].as_ptr(),
                upload.term_valid_river_off[1].as_ptr(),
            ],
            term_strength_river: [
                upload.term_strength_river[0].as_ptr(),
                upload.term_strength_river[1].as_ptr(),
            ],
            term_strength_river_len: [
                upload.term_strength_river[0].len() as u32,
                upload.term_strength_river[1].len() as u32,
            ],
            term_strength_river_off: [
                upload.term_strength_river_off[0].as_ptr(),
                upload.term_strength_river_off[1].as_ptr(),
            ],
            term_valid_turn: [
                upload.term_valid_turn[0].as_ptr(),
                upload.term_valid_turn[1].as_ptr(),
            ],
            term_valid_turn_len: [
                upload.term_valid_turn[0].len() as u32,
                upload.term_valid_turn[1].len() as u32,
            ],
            term_valid_turn_off: [
                upload.term_valid_turn_off[0].as_ptr(),
                upload.term_valid_turn_off[1].as_ptr(),
            ],
            term_valid_flop: [
                upload.term_valid_flop[0].as_ptr(),
                upload.term_valid_flop[1].as_ptr(),
            ],
            term_valid_flop_len: [
                upload.term_valid_flop[0].len() as u32,
                upload.term_valid_flop[1].len() as u32,
            ],
            showdown_bucket_off: [
                upload.showdown_bucket_off[0].as_ptr(),
                upload.showdown_bucket_off[1].as_ptr(),
            ],
            showdown_bucket_off_len: [
                upload.showdown_bucket_off[0].len() as u32,
                upload.showdown_bucket_off[1].len() as u32,
            ],
            showdown_bucket_rank: [
                upload.showdown_bucket_rank[0].as_ptr(),
                upload.showdown_bucket_rank[1].as_ptr(),
            ],
            showdown_bucket_rank_len: [
                upload.showdown_bucket_rank[0].len() as u32,
                upload.showdown_bucket_rank[1].len() as u32,
            ],
            hero_bounds,
            hero_bounds_len,
            iso_rep: upload.iso_rep.as_ptr(),
            iso_rep_len: upload.iso_rep.len() as u32,
            iso_perm: upload.iso_perm.as_ptr(),
            iso_perm_len: upload.iso_perm.len() as u32,
            iso_perm_stride: upload.iso_perm_stride,
            batch,
            // M2:bunching dense 終端(off 表 C 端僅在 enabled 時讀 → 停用時空 Vec 懸空指標不被解參考)。
            bunch_arena: [
                upload.bunch_arena[0].as_ptr(),
                upload.bunch_arena[1].as_ptr(),
            ],
            bunch_arena_len: [
                upload.bunch_arena[0].len() as u32,
                upload.bunch_arena[1].len() as u32,
            ],
            bunch_arena_off: [
                upload.bunch_arena_off[0].as_ptr(),
                upload.bunch_arena_off[1].as_ptr(),
            ],
            bunch_strength: [
                upload.bunch_strength[0].as_ptr(),
                upload.bunch_strength[1].as_ptr(),
            ],
            bunch_strength_len: [
                upload.bunch_strength[0].len() as u32,
                upload.bunch_strength[1].len() as u32,
            ],
            bunch_strength_off: [
                upload.bunch_strength_off[0].as_ptr(),
                upload.bunch_strength_off[1].as_ptr(),
            ],
            bunching_num_combinations: upload.bunching_num_combinations,
            bunching_enabled: i32::from(upload.bunching_enabled),
            // M2 Step 3:turn-fold / flop-fold arena(off C 端僅 enabled 時讀 → 停用時空 Vec 懸空指標不解參考)。
            bunch_arena_turn: [
                upload.bunch_arena_turn[0].as_ptr(),
                upload.bunch_arena_turn[1].as_ptr(),
            ],
            bunch_arena_turn_len: [
                upload.bunch_arena_turn[0].len() as u32,
                upload.bunch_arena_turn[1].len() as u32,
            ],
            bunch_arena_turn_off: [
                upload.bunch_arena_turn_off[0].as_ptr(),
                upload.bunch_arena_turn_off[1].as_ptr(),
            ],
            bunch_arena_flop: [
                upload.bunch_arena_flop[0].as_ptr(),
                upload.bunch_arena_flop[1].as_ptr(),
            ],
            bunch_arena_flop_len: [
                upload.bunch_arena_flop[0].len() as u32,
                upload.bunch_arena_flop[1].len() as u32,
            ],
            // 寬範圍 Part 2:int16 反量化 scale(per-player;river/turn/flop)。
            bunch_arena_scale: upload.bunch_arena_scale,
            bunch_arena_turn_scale: upload.bunch_arena_turn_scale,
            bunch_arena_flop_scale: upload.bunch_arena_flop_scale,
            // 寬範圍 Part 3:fp16 暫態 buffer 旗標(末端 append-only)。
            fp16_scratch: u32::from(fp16_scratch),
        };
        let mut handle: *mut c_void = core::ptr::null_mut();
        // SAFETY:init 內所有指標借自 `structure`/`iw0`/`iw1`(本呼叫期間有效);
        //   slab_river_init 同步 H2D 拷貝後不再持有(含 per-slot 權重 batch×H)。
        let rc = unsafe { slab_river_init(&init as *const SlabRiverInit, &mut handle) };
        if rc != 0 {
            return Err(rc);
        }
        if handle.is_null() {
            return Err(998);
        }
        let rc =
            unsafe { slab_river_set_wave_workspace_reuse(handle, i32::from(reuse_wave_workspace)) };
        if rc != 0 {
            unsafe { slab_river_free(handle) };
            return Err(rc);
        }
        Ok(Self {
            handle,
            upload: own,
            fp16_scratch,
            batch,
        })
    }

    /// no_cuda stub:不連結 CUDA。
    #[cfg(no_cuda)]
    fn init_with_weights(
        _structure: &GpuUploadData,
        _iw0: &[f32],
        _iw1: &[f32],
        _batch: u32,
        own: GpuUploadData,
        _fp16_scratch: bool,
        _reuse_wave_workspace: bool,
    ) -> Result<Self, i32> {
        let _ = own;
        Err(-1)
    }

    /// 寬範圍 Part 3:此 solver 是否用 fp16 暫態 buffer(供 gate 非退化斷言「確走 fp16 路徑」)。
    pub fn is_fp16_scratch(&self) -> bool {
        self.fp16_scratch
    }

    pub fn workspace_stats(&self) -> Result<GpuWorkspaceStats, i32> {
        #[cfg(no_cuda)]
        {
            Err(-1)
        }
        #[cfg(not(no_cuda))]
        {
            let mut stats = GpuWorkspaceStats::default();
            let rc = unsafe { slab_river_workspace_stats(self.handle, &mut stats) };
            if rc == 0 {
                Ok(stats)
            } else {
                Err(rc)
            }
        }
    }

    /// 私手數 `[OOP, IP]`(供後續 kernel 驅動/驗證)。
    pub fn hand_counts(&self) -> [u32; 2] {
        self.upload.hand_counts
    }

    /// **S3 驗證用**:給合成 `cfreach`(對手側,len 須 = `hand_counts[player ^ 1]`),
    /// 在 GPU 上算單一終端節點 `node_id` 對 `player` 的 per-hand CFV(長度 = `hand_counts[player]`)。
    ///
    /// 對齊 CPU `slab_equity::terminal_fold` / `terminal_showdown_norake`(去牌包含-排除等價,
    /// f64 累加)。回傳 `Err(rc)`:`rc<0`=此 build 無 CUDA;`rc>0`=cudaError_t。
    ///
    /// # Panics
    /// `cfreach.len() != hand_counts[player ^ 1]` 或 `player > 1`。
    pub fn reduce_terminal_test(
        &self,
        node_id: u32,
        player: usize,
        cfreach: &[f32],
    ) -> Result<Vec<f32>, i32> {
        assert!(player <= 1, "player 須為 0/1");
        assert_eq!(
            cfreach.len(),
            self.upload.hand_counts[player ^ 1] as usize,
            "cfreach 長度須 = 對手私手數"
        );
        #[cfg(no_cuda)]
        {
            let _ = node_id;
            return Err(-1);
        }
        #[cfg(not(no_cuda))]
        {
            let h_hero = self.upload.hand_counts[player] as usize;
            let mut cfv = vec![0.0f32; h_hero];
            // SAFETY:handle 有效;cfreach/cfv 指標+長度正確,C 端只在範圍內存取後即同步回拷。
            let rc = unsafe {
                slab_river_reduce_terminal(
                    self.handle,
                    node_id,
                    player as i32,
                    cfreach.as_ptr(),
                    cfreach.len() as u32,
                    cfv.as_mut_ptr(),
                    h_hero as u32,
                )
            };
            if rc != 0 {
                return Err(rc);
            }
            Ok(cfv)
        }
    }

    /// **S4**:在 GPU 上跑完整一個 DCFR+ 迭代(player 0 then 1,各趟 down-sweep→terminal→up-sweep),
    /// 就地更新裝置上的累積策略/遺憾。`alpha/beta/gamma` 由呼叫端以 `DiscountParams`(已驗證 CPU 端)
    /// 算好傳入。回傳 `Err(rc)`:`rc<0`=此 build 無 CUDA;`rc>0`=cudaError_t。
    ///
    /// ⚠️ **非批次路徑**:此(per-launch)與 [`Self::run_persistent`](single-block)路徑**只解 slot 0**;
    /// `batch>1`(`new_batched`/`new_batched_spots`)須用 [`Self::run_persistent_wave`](批次維度只在 wave kernel)。
    ///
    /// # Panics
    /// 任一節點 `num_actions > 16`(超過 kernel 暫存器堆疊 `RCFR_MAXA`)。
    pub fn run_iteration(&self, alpha: f32, beta: f32, gamma: f32) -> Result<(), i32> {
        // 僅 decision 節點用 RCFR_MAXA 暫存陣列;chance(num_actions 可達 48)只用 f64 累加器 → 不限。
        let max_a = self
            .upload
            .nodes
            .iter()
            .filter(|n| n.is_chance == 0 && n.is_terminal == 0)
            .map(|n| n.num_actions)
            .max()
            .unwrap_or(0);
        assert!(
            max_a as usize <= 16,
            "decision 節點動作數 {max_a} 超過 RCFR_MAXA=16"
        );
        // **bunching 僅 wave 路徑支援**:per-launch/single-block kernel 硬寫 `bunch_disabled()` →
        // 若在此解 bunching spot 會靜默解出非-bunching 的錯 Nash(不崩潰)。明確拒絕(Err 994)。
        if self.upload.bunching_enabled {
            return Err(994);
        }
        #[cfg(no_cuda)]
        {
            let _ = (alpha, beta, gamma);
            return Err(-1);
        }
        #[cfg(not(no_cuda))]
        {
            // SAFETY:handle 有效;kernel 只動裝置常駐緩衝。
            let rc = unsafe { slab_river_run_iteration(self.handle, alpha, beta, gamma) };
            if rc != 0 {
                return Err(rc);
            }
            Ok(())
        }
    }

    /// **S5**:持久 kernel —— 在**單次** GPU launch 內跑 `discount.len()/3` 個 DCFR+ 迭代
    /// (消除逐迭代 launch 開銷)。`discount` = `[α0,β0,γ0, α1,β1,γ1, …]`(每迭代 3 個,
    /// 由 `DiscountParams` 算好攤平;長度須為 3 的倍數)。就地更新裝置累積策略/遺憾,語義同
    /// 連續 `run_iteration`(複用相同 device fn → 位元同)。**river 單 block 版**(≤256 手);
    /// 多 block(Phase 2 大樹)需改 cooperative-groups。回傳 `Err(rc)` 同 [`Self::run_iteration`]。
    ///
    /// # Panics
    /// `discount.len()` 非 3 的倍數、為 0,或任一節點 `num_actions > 16`。
    pub fn run_persistent(&self, discount: &[f32]) -> Result<(), i32> {
        assert!(
            !discount.is_empty() && discount.len().is_multiple_of(3),
            "discount 長度須為 3 的非零倍數"
        );
        // 僅 decision 節點用 RCFR_MAXA 暫存陣列;chance(num_actions 可達 48)只用 f64 累加器 → 不限。
        let max_a = self
            .upload
            .nodes
            .iter()
            .filter(|n| n.is_chance == 0 && n.is_terminal == 0)
            .map(|n| n.num_actions)
            .max()
            .unwrap_or(0);
        assert!(
            max_a as usize <= 16,
            "decision 節點動作數 {max_a} 超過 RCFR_MAXA=16"
        );
        // bunching 僅 wave 路徑支援(single-block kernel 硬寫 bunch_disabled → 靜默解錯 Nash)。
        if self.upload.bunching_enabled {
            return Err(994);
        }
        #[cfg(no_cuda)]
        {
            return Err(-1);
        }
        #[cfg(not(no_cuda))]
        {
            let n_iters = (discount.len() / 3) as u32;
            // SAFETY:discount 指標 + 長度正確(C 端讀 n_iters*3);handle 有效。
            let rc = unsafe { slab_river_run_persistent(self.handle, discount.as_ptr(), n_iters) };
            if rc != 0 {
                return Err(rc);
            }
            Ok(())
        }
    }

    /// **P1**:BFS-wave **多 block** grid.sync 持久 kernel —— 逐層平行 `(該層節點 × 手)`,層間
    /// grid-wide barrier。可擴展到 turn/flop 大樹(Phase 2)。river 用以驗證 wave 架構 + grid.sync。
    /// 語義同 [`Self::run_persistent`](單次 launch 跑 `discount.len()/3` 迭代),複用相同 device fn → 位元同。
    /// `Err(992)` = 裝置不支援 cooperative launch(呼叫端可 fallback `run_persistent`/`run_iteration`)。
    ///
    /// # Panics
    /// `discount.len()` 非 3 的非零倍數,或任一節點 `num_actions > 16`。
    pub fn run_persistent_wave(&self, discount: &[f32]) -> Result<(), i32> {
        assert!(
            !discount.is_empty() && discount.len().is_multiple_of(3),
            "discount 長度須為 3 的非零倍數"
        );
        // 僅 decision 節點用 RCFR_MAXA 暫存陣列;chance(num_actions 可達 48)只用 f64 累加器 → 不限。
        let max_a = self
            .upload
            .nodes
            .iter()
            .filter(|n| n.is_chance == 0 && n.is_terminal == 0)
            .map(|n| n.num_actions)
            .max()
            .unwrap_or(0);
        assert!(
            max_a as usize <= 16,
            "decision 節點動作數 {max_a} 超過 RCFR_MAXA=16"
        );
        #[cfg(no_cuda)]
        {
            return Err(-1);
        }
        #[cfg(not(no_cuda))]
        {
            let n_iters = (discount.len() / 3) as u32;
            // SAFETY:discount 指標 + 長度正確;handle 有效。
            let rc =
                unsafe { slab_river_run_persistent_wave(self.handle, discount.as_ptr(), n_iters) };
            if rc != 0 {
                return Err(rc);
            }
            Ok(())
        }
    }

    /// **P4-B1 診斷**:phase 遮罩計時 —— 跳過 `phases`(bit0=down/bit1=terminal/bit2=up)中**未設位**
    /// 那一相的**工作**(但保留所有 grid.sync barrier),供量測各相耗時佔比(定位 compute 瓶頸)。
    /// **結果非正確解**(僅計時用);`phases=7` 等同 [`Self::run_persistent_wave`]。回傳 `Err(rc)` 同上。
    /// Opt-in CUDA Events timing for one complete persistent wave launch.
    /// The normal `run_persistent_wave` path remains event-free.
    pub fn run_persistent_wave_profiled(
        &self,
        discount: &[f32],
    ) -> Result<GpuWaveEventTiming, i32> {
        assert!(
            !discount.is_empty() && discount.len().is_multiple_of(3),
            "discount length must be a non-zero multiple of 3"
        );
        let max_a = self
            .upload
            .nodes
            .iter()
            .filter(|n| n.is_chance == 0 && n.is_terminal == 0)
            .map(|n| n.num_actions)
            .max()
            .unwrap_or(0);
        assert!(
            max_a as usize <= 16,
            "decision node action count exceeds RCFR_MAXA=16"
        );
        if self.upload.bunching_enabled {
            return Err(994);
        }
        #[cfg(no_cuda)]
        {
            let _ = discount;
            Err(-1)
        }
        #[cfg(not(no_cuda))]
        {
            let mut timing = GpuWaveEventTiming::default();
            let rc = unsafe {
                slab_river_run_persistent_wave_profiled(
                    self.handle,
                    discount.as_ptr(),
                    (discount.len() / 3) as u32,
                    &mut timing,
                )
            };
            if rc != 0 {
                Err(rc)
            } else {
                Ok(timing)
            }
        }
    }

    pub fn run_persistent_wave_phases(&self, discount: &[f32], phases: u32) -> Result<(), i32> {
        assert!(
            !discount.is_empty() && discount.len().is_multiple_of(3),
            "discount 長度須為 3 的非零倍數"
        );
        #[cfg(no_cuda)]
        {
            let _ = (discount, phases);
            return Err(-1);
        }
        #[cfg(not(no_cuda))]
        {
            let n_iters = (discount.len() / 3) as u32;
            // SAFETY:discount 指標 + 長度正確;handle 有效。
            let rc = unsafe {
                slab_river_run_persistent_wave_phases(
                    self.handle,
                    discount.as_ptr(),
                    n_iters,
                    phases,
                )
            };
            if rc != 0 {
                return Err(rc);
            }
            Ok(())
        }
    }

    /// **節點鎖定**(study UI lock/re-solve):上傳鎖定策略表(`strategy_blob` 同佈局,長度
    /// 須 = `strat_total_len`;**未鎖 (node,hand) = `-1.0` 哨兵**、鎖定手 = 鎖定分佈機率)。
    /// kernel 對鎖定手以鎖定分佈為當前策略、**跳過**遺憾/累積更新(凍結);未鎖手照常。
    /// `None` → 清除(回無鎖路徑,與今碼逐位元同)。批次模式各 spot 共用同一表(resolve 恆單-spot)。
    ///
    /// ⚠️ **節點鎖定僅支援 `batch == 1`**:C 端 `rcfr_persistent_wave` 把 `locked` 指標**不做** per-slot
    /// 偏移傳入(`regrets`/`strategy` 有 `+ b*spot_strat`,`locked` 無)→ B>1 時 slot>0 會讀 slot0 的鎖表,
    /// 靜默產生錯誤均衡。故 `batch>1` 且傳入非空鎖表 → 直接回 `Err(992)`(而非靜默誤算)。
    pub fn upload_locked(&self, locked: Option<&[f32]>) -> Result<(), i32> {
        if locked.is_some() && self.batch > 1 {
            return Err(992); // 節點鎖定不支援批次(B>1);見上方說明
        }
        #[cfg(no_cuda)]
        {
            let _ = locked;
            return Err(-1);
        }
        #[cfg(not(no_cuda))]
        {
            let (ptr, len) = match locked {
                Some(l) => {
                    assert_eq!(
                        l.len(),
                        self.upload.strat_total_len as usize,
                        "locked 表長度須 = strat_total_len"
                    );
                    (l.as_ptr(), l.len() as u32)
                }
                None => (std::ptr::null(), 0u32),
            };
            // SAFETY:ptr/len 成對正確(None → null,C 端視為清除);handle 有效。
            let rc = unsafe { slab_river_upload_locked(self.handle, ptr, len) };
            if rc != 0 {
                return Err(rc);
            }
            Ok(())
        }
    }

    /// **S4**:下載裝置上的累積策略與累積遺憾(flat,長度皆 = `strat_total_len`,佈局同
    /// `extract_gpu_upload_data` 的 `strat_offset`:依 arena 順序、各 decision 節點 `[action][hand]`)。
    /// 回傳 `(strategy, regrets)`。等同 `download_strategy_regrets_slot(0)`(批次取 slot 0)。
    pub fn download_strategy_regrets(&self) -> Result<(Vec<f32>, Vec<f32>), i32> {
        self.download_strategy_regrets_slot(0)
    }

    /// **解庫 P0**:下載批次中第 `slot` 個 spot 的累積策略 + 遺憾(佈局同 [`Self::download_strategy_regrets`])。
    /// `slot` 須 `< batch`(C 端越界回 `Err(991)`)。
    pub fn download_strategy_regrets_slot(&self, slot: u32) -> Result<(Vec<f32>, Vec<f32>), i32> {
        let len = self.upload.strat_total_len as usize;
        #[cfg(no_cuda)]
        {
            let _ = slot;
            return Err(-1);
        }
        #[cfg(not(no_cuda))]
        {
            let mut strat = vec![0.0f32; len];
            let mut regr = vec![0.0f32; len];
            // SAFETY:兩緩衝長度皆 = strat_total_len(C 端檢查 len 相符 + slot 越界後 D2H 拷貝 slot 偏移段)。
            let rc = unsafe {
                slab_river_download(
                    self.handle,
                    strat.as_mut_ptr(),
                    regr.as_mut_ptr(),
                    len as u32,
                    slot,
                )
            };
            if rc != 0 {
                return Err(rc);
            }
            Ok((strat, regr))
        }
    }

    /// **寬範圍 Part 3 前置量測(唯讀 debug)**:下載最後一次迭代的 cfreach/cfv 暫態 buffer(slot 0,
    /// 長 `num_nodes * max_h`)→ 量值分布定 int16 量化 scale 方案。**不影響求解**。
    pub fn download_scratch(&self) -> Result<(Vec<f32>, Vec<f32>), i32> {
        let max_h = self.upload.hand_counts[0].max(self.upload.hand_counts[1]) as usize;
        let len = self.upload.nodes.len() * max_h;
        #[cfg(no_cuda)]
        {
            return Err(-1);
        }
        #[cfg(not(no_cuda))]
        {
            let mut cfreach = vec![0.0f32; len];
            let mut cfv = vec![0.0f32; len];
            // SAFETY:兩緩衝長度皆 = num_nodes*max_h(C 端檢查 len 相符後 D2H 拷貝 slot 0)。
            let rc = unsafe {
                slab_river_download_scratch(
                    self.handle,
                    cfreach.as_mut_ptr(),
                    cfv.as_mut_ptr(),
                    len as u32,
                )
            };
            if rc != 0 {
                return Err(rc);
            }
            Ok((cfreach, cfv))
        }
    }
}

#[cfg(not(no_cuda))]
impl Drop for GpuRiverSolver {
    fn drop(&mut self) {
        // SAFETY:handle 由 slab_river_init 配出、僅此處釋放一次。
        unsafe { slab_river_free(self.handle) };
    }
}

/// **解庫優化診斷**:查 `rcfr_persistent_wave`(block=256)的占用率與資源 →
/// 回傳 `(blocks_per_sm, smem_bytes, regs_per_thread, sm_count)`。grid = `blocks_per_sm × sm_count`。
/// 判終端相是占用-bound(低 bpsm、smem/reg 限制 → 有 headroom)還是飽和。
pub fn wave_occupancy(sd_cap: u32) -> Result<GpuWaveOccupancy, i32> {
    #[cfg(no_cuda)]
    {
        return Err(-1);
    }
    #[cfg(not(no_cuda))]
    {
        let mut out = GpuWaveOccupancy::default();
        // SAFETY:所有 out 指標皆指向本地 i32;C 端只寫不讀。
        let rc = unsafe {
            slab_river_wave_occupancy(
                sd_cap,
                &mut out.blocks_per_sm,
                &mut out.static_shared_bytes,
                &mut out.registers_per_thread,
                &mut out.sm_count,
                &mut out.dynamic_shared_bytes,
                &mut out.total_shared_bytes,
                &mut out.grid_x,
                &mut out.shared_block_limit,
                &mut out.limiter_mask,
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(out)
    }
}

/// **解庫 M0 PoC**:dense 矩陣終端 microbench(合成資料)。回傳每 pass(處理 `n_terminals` 個 H×V 終端)
/// 平均 ms。`use_arena=1` 讀合成 `arena_mb` MB arena(量 bunching 記憶體頻寬);`grouped=1` 同板終端
/// 連續(L2 重用)、`0` 散射。供「dense 終端是否破 instruction-bound + arena 頻寬」go/no-go。
#[allow(clippy::too_many_arguments)]
pub fn bench_dense_terminal(
    h: i32,
    v: i32,
    n_terminals: i32,
    n_boards: i32,
    arena_mb: i32,
    use_arena: bool,
    grouped: bool,
    f32acc: bool,
    mode: i32,
    reps: i32,
) -> Result<f64, i32> {
    #[cfg(no_cuda)]
    {
        let _ = (
            h,
            v,
            n_terminals,
            n_boards,
            arena_mb,
            use_arena,
            grouped,
            f32acc,
            mode,
            reps,
        );
        return Err(-1);
    }
    #[cfg(not(no_cuda))]
    {
        let mut ms = 0.0f64;
        // SAFETY:out_ms 指向本地 f64;C 端配置/釋放自身合成緩衝。
        let rc = unsafe {
            slab_bench_dense_terminal(
                h,
                v,
                n_terminals,
                n_boards,
                arena_mb,
                use_arena as i32,
                grouped as i32,
                f32acc as i32,
                mode,
                reps,
                &mut ms,
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(ms)
    }
}

/// **解庫 M1b**:dense 終端正確性 harness — 單板 transposed arena `arena_t[v*H+h]` → per-hero CFV。
///
/// 主機端佈局須與 `SlabGame::build_bunching_arena_transposed` 一致:`arena_t` 長 `V*H`、
/// `reach`/`opp_str` 長 `V`(對手)、`hero_str` 長 `H`(英雄)。`is_fold`:fold 終端用 `payoff`、
/// showdown 用 `win`/`lose`(tie=0)。`f32acc`:`true`=f32 累加(量精度成本)、`false`=f64(證佈局)。
/// 回傳長 `H` 的 per-hero CFV。供對 CPU `evaluate_*_bunching` 對拍(M2 kernel 前置正確性 gate)。
#[allow(clippy::too_many_arguments)]
pub fn dense_terminal_eval(
    arena_t: &[f32],
    reach: &[f32],
    opp_str: &[u16],
    hero_str: &[u16],
    is_fold: bool,
    f32acc: bool,
    payoff: f32,
    win: f32,
    lose: f32,
) -> Result<Vec<f32>, i32> {
    let h = hero_str.len();
    let v = reach.len();
    assert_eq!(opp_str.len(), v, "opp_str 長度須 = reach(V)");
    assert_eq!(arena_t.len(), v * h, "arena_t 長度須 = V*H(transposed)");
    #[cfg(no_cuda)]
    {
        let _ = (arena_t, opp_str, is_fold, f32acc, payoff, win, lose);
        Err(-1)
    }
    #[cfg(not(no_cuda))]
    {
        let mut cfv = vec![0.0f32; h];
        // SAFETY:四個輸入切片長度已斷言(arena=V*H、reach/opp_str=V、hero_str=H);cfv 長 H。
        // C 端只在這些範圍存取,自行配置/釋放裝置緩衝。
        let rc = unsafe {
            slab_dense_terminal_eval(
                h as i32,
                v as i32,
                is_fold as i32,
                f32acc as i32,
                arena_t.as_ptr(),
                reach.as_ptr(),
                opp_str.as_ptr(),
                hero_str.as_ptr(),
                payoff,
                win,
                lose,
                cfv.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(cfv)
    }
}
