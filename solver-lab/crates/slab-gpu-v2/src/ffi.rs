use std::ffi::c_void;

pub const NODE_FLAG_TERMINAL: u8 = 1 << 0;
pub const NODE_FLAG_FOLD: u8 = 1 << 1;
pub const NODE_FLAG_CHANCE: u8 = 1 << 2;
pub const V2_MAX_ACTIONS: usize = 16;

pub const ALGO_DCFR_PLUS: u8 = 0;
pub const ALGO_PDCFR_PLUS: u8 = 1;
pub const ALGO_PDCFR_PLUS_REACH: u8 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NodeV2 {
    pub amount: i32,
    pub children_start: u32,
    pub strat_offset: u32,
    pub num_actions: u16,
    pub player: u8,
    pub flags: u8,
    pub cf: u8,
    pub river_card: u8,
    pub _pad0: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StrengthItemV2 {
    pub strength: u16,
    pub index: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HeroBoundV2 {
    pub lo_a: u16,
    pub lo_b: u16,
    pub lower0: u16,
    pub upper0: u16,
    pub lower1: u16,
    pub upper1: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SpotDescV2 {
    pub node_off: u32,
    pub num_nodes: u32,
    pub topo_off: u32,
    pub level_off: u32,
    pub num_levels: u32,
    pub root_index: u32,

    pub term_off: u32,
    pub num_terminals: u32,

    pub strat_off: u32,
    pub strat_len: u32,

    pub scratch_off: u32,
    pub stride: u32,

    pub h0: u32,
    pub h1: u32,
    pub starting_pot: i32,
    pub _pad_comb: u32,
    pub num_combinations: f64,

    pub iw0_off: u32,
    pub iw1_off: u32,

    pub cards0_off: u32,
    pub cards1_off: u32,
    pub same0_off: u32,
    pub same1_off: u32,

    pub turn_valid_off: [u32; 2],
    pub turn_valid_len: [u32; 2],

    pub river_slot_off: u32,
    pub num_river_boards: u32,

    pub river_valid_hdr_off: [u32; 2],
    pub river_valid_base: [u32; 2],

    pub sr_hdr_off: [u32; 2],
    pub sr_base: [u32; 2],
    pub hero_bounds_base: [u32; 2],

    pub bucket_hdr_off: [u32; 2],
    pub bucket_opp_base: [u32; 2],

    pub turn_bucket_hdr_off: [u32; 2],
    pub turn_bucket_opp_base: [u32; 2],

    pub iso_rep_off: u32,
    pub iso_len: u32,
    pub iso_perm_off: u32,

    pub out_cfv0_off: u32,
    pub out_cfv1_off: u32,
    pub _pad_end: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BatchBuffersV2 {
    pub descs: *const SpotDescV2,
    pub num_spots: u32,
    pub total_nodes: u32,
    pub total_topo: u32,
    pub total_levels: u32,
    pub total_terms: u32,
    pub total_strat_elems: u64,
    pub total_scratch_elems: u64,

    pub nodes: *const NodeV2,
    pub topo: *const u32,
    pub level_start: *const u32,
    pub term_ids: *const u32,

    pub iw: *const f32,
    pub total_iw: u32,

    pub cards: *const u8,
    pub total_cards: u32,

    pub same_hand: *const u16,
    pub total_same_hand: u32,

    pub turn_valid: *const u16,
    pub total_turn_valid: u32,

    pub river_slots: *const u8,
    pub total_river_slots: u32,

    pub river_valid_hdr: *const u32,
    pub total_river_valid_hdr: u32,
    pub river_valid: *const u16,
    pub total_river_valid: u32,

    pub sr_hdr: *const u32,
    pub total_sr_hdr: u32,
    pub sr: *const StrengthItemV2,
    pub total_sr: u32,
    pub hero_bounds: *const HeroBoundV2,
    pub total_hero_bounds: u32,

    pub bucket_hdr: *const u32,
    pub total_bucket_hdr: u32,
    pub bucket_opp_hand: *const u16,
    pub total_bucket_opp_hand: u32,

    pub turn_bucket_hdr: *const u32,
    pub total_turn_bucket_hdr: u32,
    pub turn_bucket_opp_hand: *const u16,
    pub total_turn_bucket_opp_hand: u32,

    pub iso_rep: *const u16,
    pub total_iso_rep: u32,
    pub iso_perm: *const u16,
    pub total_iso_perm: u32,

    pub discount: *const f32,
    pub n_iters: u32,
    pub max_m: u32,
    pub block_threads: u32,
    pub use_bf16_cf: u8,
    pub algo: u8,
    pub _pad_flags: u16,
    pub total_out_cfv: u32,
    pub target_chunk_ms: u32,
    pub yield_ms: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BatchTimingV2 {
    pub h2d_ms: f32,
    pub kernel_ms: f32,
    pub d2h_ms: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuV2DeviceInfoRaw {
    pub name: [i8; 128],
    pub device_id: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    pub max_threads_per_sm: i32,
    pub regs_per_sm: i32,
    pub max_smem_per_block: i32,
    pub max_smem_per_block_optin: i32,
    pub l2_cache_bytes: i32,
    pub kernel_exec_timeout_enabled: i32,
    pub tcc_driver: i32,
    pub driver_version: i32,
    pub runtime_version: i32,
    pub _pad0: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
}

impl Default for GpuV2DeviceInfoRaw {
    fn default() -> Self {
        Self {
            name: [0; 128],
            device_id: 0,
            cc_major: 0,
            cc_minor: 0,
            sm_count: 0,
            max_threads_per_sm: 0,
            regs_per_sm: 0,
            max_smem_per_block: 0,
            max_smem_per_block_optin: 0,
            l2_cache_bytes: 0,
            kernel_exec_timeout_enabled: 0,
            tcc_driver: 0,
            driver_version: 0,
            runtime_version: 0,
            _pad0: 0,
            total_vram_bytes: 0,
            free_vram_bytes: 0,
        }
    }
}

extern "C" {
    pub fn slab_gpu_v2_create() -> *mut c_void;
    pub fn slab_gpu_v2_destroy(ctx: *mut c_void);
    pub fn slab_gpu_v2_query_device(ctx: *mut c_void, out: *mut GpuV2DeviceInfoRaw) -> i32;
    pub fn slab_gpu_v2_solve_batch(
        ctx: *mut c_void,
        b: *const BatchBuffersV2,
        out_root_cfv_host: *mut f32,
        timing_out: *mut BatchTimingV2,
    ) -> i32;
}

/// Safe RAII wrapper around CUDA `GpuV2Context`.
pub struct RawGpuV2Context {
    ptr: *mut c_void,
}

// SAFETY: CUDA runtime calls synchronize on the context's dedicated stream inside
// `slab_gpu_v2_solve_batch`; `RawGpuV2Context` takes `&mut self` for solves so concurrent
// un-synchronized access is impossible.
unsafe impl Send for RawGpuV2Context {}

impl RawGpuV2Context {
    pub fn new() -> Result<Self, String> {
        let ptr = unsafe { slab_gpu_v2_create() };
        if ptr.is_null() {
            Err("slab_gpu_v2_create returned null".to_string())
        } else {
            Ok(Self { ptr })
        }
    }

    pub fn query_device(&self) -> Result<GpuV2DeviceInfoRaw, i32> {
        let mut raw = GpuV2DeviceInfoRaw::default();
        let rc = unsafe { slab_gpu_v2_query_device(self.ptr, &mut raw as *mut GpuV2DeviceInfoRaw) };
        if rc == 0 {
            Ok(raw)
        } else {
            Err(rc)
        }
    }

    pub fn solve_batch(
        &mut self,
        buffers: &BatchBuffersV2,
        out_root_cfv: &mut [f32],
    ) -> Result<BatchTimingV2, i32> {
        debug_assert_eq!(out_root_cfv.len(), buffers.total_out_cfv as usize);
        let mut timing = BatchTimingV2::default();
        let rc = unsafe {
            slab_gpu_v2_solve_batch(
                self.ptr,
                buffers as *const BatchBuffersV2,
                out_root_cfv.as_mut_ptr(),
                &mut timing as *mut BatchTimingV2,
            )
        };
        if rc == 0 {
            Ok(timing)
        } else {
            Err(rc)
        }
    }
}

impl Drop for RawGpuV2Context {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                slab_gpu_v2_destroy(self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}
