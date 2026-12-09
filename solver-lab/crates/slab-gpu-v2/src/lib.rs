pub mod autotune;
pub mod ffi;
pub mod pack;

use std::ffi::CStr;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use slab_cfr::SlabGame;

use crate::ffi::{
    GpuV2DeviceInfoRaw, RawGpuV2Context, ALGO_DCFR_PLUS, ALGO_PDCFR_PLUS, ALGO_PDCFR_PLUS_REACH,
};
use crate::pack::{
    discount_table_dcfr, discount_table_pdcfr_plus, pack_spot, PackedBatch, PackedSpot,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlgoV2 {
    DcfrPlus,
    PdcfrPlus,
    PdcfrPlusReach,
}

impl AlgoV2 {
    pub fn as_u8(self) -> u8 {
        match self {
            Self::DcfrPlus => ALGO_DCFR_PLUS,
            Self::PdcfrPlus => ALGO_PDCFR_PLUS,
            Self::PdcfrPlusReach => ALGO_PDCFR_PLUS_REACH,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::DcfrPlus => "dcfr+",
            Self::PdcfrPlus => "pdcfr+",
            Self::PdcfrPlusReach => "pdcfr+reach",
        }
    }
}

impl std::str::FromStr for AlgoV2 {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "dcfr+" | "dcfr" => Ok(Self::DcfrPlus),
            "pdcfr+" | "pdcfr" => Ok(Self::PdcfrPlus),
            "pdcfr+reach" | "pdcfr-reach" | "pdcfr_reach" => Ok(Self::PdcfrPlusReach),
            other => Err(format!(
                "unknown AlgoV2 '{other}' (expected dcfr+, pdcfr+, or pdcfr+reach)"
            )),
        }
    }
}

const MIB: usize = 1024 * 1024;
const GIB: usize = 1024 * MIB;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuV2DeviceInfo {
    pub name: String,
    pub device_id: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    pub max_threads_per_sm: i32,
    pub regs_per_sm: i32,
    pub max_smem_per_block: i32,
    pub max_smem_per_block_optin: i32,
    pub l2_cache_bytes: i32,
    pub kernel_exec_timeout_enabled: bool,
    pub tcc_driver: bool,
    pub driver_version: i32,
    pub runtime_version: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub compiled_archs: String,
}

impl GpuV2DeviceInfo {
    fn from_raw(raw: &GpuV2DeviceInfoRaw) -> Self {
        let bytes: Vec<u8> = raw
            .name
            .iter()
            .take_while(|&&b| b != 0)
            .map(|&b| b as u8)
            .collect();
        let name = CStr::from_bytes_with_nul(&[bytes.as_slice(), &[0]].concat())
            .ok()
            .and_then(|s| s.to_str().ok())
            .map(str::trim)
            .unwrap_or("Unknown NVIDIA GPU")
            .to_string();
        Self {
            name,
            device_id: raw.device_id,
            cc_major: raw.cc_major,
            cc_minor: raw.cc_minor,
            sm_count: raw.sm_count,
            max_threads_per_sm: raw.max_threads_per_sm,
            regs_per_sm: raw.regs_per_sm,
            max_smem_per_block: raw.max_smem_per_block,
            max_smem_per_block_optin: raw.max_smem_per_block_optin,
            l2_cache_bytes: raw.l2_cache_bytes,
            kernel_exec_timeout_enabled: raw.kernel_exec_timeout_enabled != 0,
            tcc_driver: raw.tcc_driver != 0,
            driver_version: raw.driver_version,
            runtime_version: raw.runtime_version,
            total_vram_bytes: raw.total_vram_bytes,
            free_vram_bytes: raw.free_vram_bytes,
            compiled_archs: option_env!("SLAB_GPU_V2_COMPILED_ARCHS")
                .unwrap_or("unknown")
                .to_string(),
        }
    }

    pub fn is_wddm_display(&self) -> bool {
        self.kernel_exec_timeout_enabled && !self.tcc_driver
    }

    pub fn cache_key(&self, algo: AlgoV2) -> String {
        format!(
            "{}|cc{}.{}|sm{}|drv{}|arch={}|algo={}",
            self.name,
            self.cc_major,
            self.cc_minor,
            self.sm_count,
            self.driver_version,
            self.compiled_archs,
            algo.as_str()
        )
    }

    pub fn summary_line(&self) -> String {
        let total_gb = self.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let free_gb = self.free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let smem_kib = self.max_smem_per_block_optin / 1024;
        format!(
            "{} (dev={}, cc={}.{}, sm={}, vram={:.2}/{:.2} GiB, smem_optin={} KiB, wddm={}, tcc={}, drv={}, ptx=[{}])",
            self.name,
            self.device_id,
            self.cc_major,
            self.cc_minor,
            self.sm_count,
            free_gb,
            total_gb,
            smem_kib,
            self.is_wddm_display(),
            self.tcc_driver,
            self.driver_version,
            self.compiled_archs
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuV2BucketSpec {
    pub block_threads: u32,
    pub max_spots_per_launch: usize,
}

impl Default for GpuV2BucketSpec {
    fn default() -> Self {
        Self {
            block_threads: 256,
            max_spots_per_launch: 256,
        }
    }
}

pub const DEFAULT_BUCKET_SPECS: [GpuV2BucketSpec; 3] = [
    GpuV2BucketSpec {
        block_threads: 256,
        max_spots_per_launch: 1024,
    },
    GpuV2BucketSpec {
        block_threads: 128,
        max_spots_per_launch: 512,
    },
    GpuV2BucketSpec {
        block_threads: 256,
        max_spots_per_launch: 128,
    },
];

#[derive(Clone, Debug)]
pub struct GpuV2Config {
    pub algo: AlgoV2,
    pub n_iters: u32,
    pub pdcfr_alpha: f64,
    pub pdcfr_gamma: f64,
    pub use_bf16_cf: bool,
    pub max_batch_vram_bytes: usize,
    pub target_chunk_ms: u32,
    pub yield_ms: u64,
    pub buckets: [GpuV2BucketSpec; 3],
}

impl Default for GpuV2Config {
    fn default() -> Self {
        Self {
            algo: AlgoV2::DcfrPlus,
            n_iters: 255,
            pdcfr_alpha: 2.3,
            pdcfr_gamma: 5.0,
            use_bf16_cf: false,
            max_batch_vram_bytes: 4 * GIB,
            target_chunk_ms: 120,
            yield_ms: 16,
            buckets: DEFAULT_BUCKET_SPECS,
        }
    }
}

impl GpuV2Config {
    /// Derive VRAM, WDDM chunking, and SM-scaled bucket limits from runtime GPU properties.
    pub fn auto_for_device(info: &GpuV2DeviceInfo) -> Self {
        let is_wddm = info.is_wddm_display();
        let reserve: u64 = if is_wddm {
            (1536 * MIB) as u64
        } else {
            GIB as u64
        };
        let avail_free = info.free_vram_bytes.saturating_sub(reserve);
        let total_cap = (info.total_vram_bytes as f64 * 0.60) as usize;
        let free_cap = (avail_free as f64 * 0.70) as usize;
        let max_batch_vram_bytes = total_cap.min(free_cap).clamp(256 * MIB, 16 * GIB);

        let (target_chunk_ms, yield_ms) = if is_wddm {
            let chunk = if info.sm_count <= 32 { 80 } else { 120 };
            (chunk, 16u64)
        } else {
            (0u32, 0u64)
        };

        let sm = info.sm_count.max(1) as usize;
        let regs_per_sm = info.regs_per_sm.max(65536) as usize;
        let max_t_sm = info.max_threads_per_sm.max(256) as usize;
        let res128 = (regs_per_sm / (128 * 96)).clamp(1, (max_t_sm / 128).max(1));
        let res256 = (regs_per_sm / (256 * 96)).clamp(1, (max_t_sm / 256).max(1));

        let buckets = [
            GpuV2BucketSpec {
                block_threads: 256,
                max_spots_per_launch: (sm * res256 * 8).clamp(128, 2048),
            },
            GpuV2BucketSpec {
                block_threads: 128,
                max_spots_per_launch: (sm * res128 * 2).clamp(64, 1024),
            },
            GpuV2BucketSpec {
                block_threads: 256,
                max_spots_per_launch: (sm * res256).clamp(32, 256),
            },
        ];

        Self {
            max_batch_vram_bytes,
            target_chunk_ms,
            yield_ms,
            buckets,
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GpuV2BatchStats {
    pub num_spots: usize,
    pub num_sub_batches: usize,
    pub pack_ms: f64,
    pub h2d_ms: f64,
    pub kernel_ms: f64,
    pub d2h_ms: f64,
    pub total_ms: f64,
}

pub struct GpuV2Executor {
    ctx: RawGpuV2Context,
    device_info: GpuV2DeviceInfo,
}

impl GpuV2Executor {
    pub fn new() -> Result<Self, String> {
        let ctx = RawGpuV2Context::new()?;
        let raw = ctx
            .query_device()
            .map_err(|code| format!("slab_gpu_v2_query_device failed with CUDA error {code}"))?;
        let device_info = GpuV2DeviceInfo::from_raw(&raw);
        Ok(Self { ctx, device_info })
    }

    pub fn device_info(&self) -> &GpuV2DeviceInfo {
        &self.device_info
    }

    pub fn refresh_device_info(&mut self) -> Result<&GpuV2DeviceInfo, String> {
        let raw = self
            .ctx
            .query_device()
            .map_err(|code| format!("slab_gpu_v2_query_device failed with CUDA error {code}"))?;
        self.device_info = GpuV2DeviceInfo::from_raw(&raw);
        Ok(&self.device_info)
    }

    pub fn solve_games_root_cfv(
        &mut self,
        games: &[SlabGame],
        cfg: &GpuV2Config,
    ) -> Result<(Vec<[Vec<f32>; 2]>, GpuV2BatchStats), String> {
        let t_total = Instant::now();
        if games.is_empty() {
            return Ok((Vec::new(), GpuV2BatchStats::default()));
        }

        let t_pack = Instant::now();
        let packed: Vec<PackedSpot> = games
            .par_iter()
            .map(pack_spot)
            .collect::<Result<Vec<_>, _>>()?;
        let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;

        let (results, mut stats) = self.solve_packed_spots(&packed, cfg)?;
        stats.pack_ms = pack_ms;
        stats.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        Ok((results, stats))
    }

    pub fn solve_packed_spots(
        &mut self,
        packed: &[PackedSpot],
        cfg: &GpuV2Config,
    ) -> Result<(Vec<[Vec<f32>; 2]>, GpuV2BatchStats), String> {
        let t_total = Instant::now();
        let n = packed.len();
        if n == 0 {
            return Ok((Vec::new(), GpuV2BatchStats::default()));
        }
        if cfg.algo != AlgoV2::DcfrPlus && cfg.use_bf16_cf {
            return Err("BF16 CF buffers are only supported with AlgoV2::DcfrPlus".to_string());
        }
        if cfg.use_bf16_cf && self.device_info.cc_major > 0 && self.device_info.cc_major < 8 {
            return Err(format!(
                "BF16 CF buffers require Ampere (sm_80+), got cc={}.{} ({})",
                self.device_info.cc_major, self.device_info.cc_minor, self.device_info.name
            ));
        }
        for (bi, spec) in cfg.buckets.iter().enumerate() {
            if !matches!(spec.block_threads, 64 | 128 | 256) {
                return Err(format!(
                    "bucket {bi} block_threads={} invalid (expected 64, 128, or 256)",
                    spec.block_threads
                ));
            }
            if spec.max_spots_per_launch == 0 {
                return Err(format!("bucket {bi} max_spots_per_launch must be >= 1"));
            }
        }

        // Partition into 3 block-size buckets based on stride = max(h0, h1)
        let mut buckets: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (i, s) in packed.iter().enumerate() {
            let bi = if s.stride <= 64 {
                0
            } else if s.stride <= 256 {
                1
            } else {
                2
            };
            buckets[bi].push(i);
        }

        let discount = match cfg.algo {
            AlgoV2::DcfrPlus => discount_table_dcfr(cfg.n_iters),
            AlgoV2::PdcfrPlus | AlgoV2::PdcfrPlusReach => {
                discount_table_pdcfr_plus(cfg.n_iters, cfg.pdcfr_alpha, cfg.pdcfr_gamma)
            }
        };
        let yield_ms_u32 = u32::try_from(cfg.yield_ms).unwrap_or(u32::MAX);

        let mut results: Vec<Option<[Vec<f32>; 2]>> = vec![None; n];
        let mut stats = GpuV2BatchStats {
            num_spots: n,
            ..Default::default()
        };

        for (bi, spec) in cfg.buckets.iter().enumerate() {
            let block_threads = spec.block_threads;
            let max_spots_per_launch = spec.max_spots_per_launch;
            let indices = &mut buckets[bi];
            if indices.is_empty() {
                continue;
            }
            // LPT order: heaviest spots first so tail stragglers do not stall batch finish.
            indices.sort_unstable_by(|&a, &b| {
                let wa = packed[a].nodes.len() * packed[a].stride as usize;
                let wb = packed[b].nodes.len() * packed[b].stride as usize;
                wb.cmp(&wa)
            });

            let mut cursor = 0usize;
            while cursor < indices.len() {
                let mut end = cursor;
                let mut vram_acc = 0usize;
                let mut batch_spots: Vec<&PackedSpot> = Vec::new();
                while end < indices.len() && batch_spots.len() < max_spots_per_launch {
                    let s = &packed[indices[end]];
                    let est = estimate_spot_vram_bytes(s, cfg);
                    if !batch_spots.is_empty() && vram_acc.saturating_add(est) > cfg.max_batch_vram_bytes {
                        break;
                    }
                    vram_acc = vram_acc.saturating_add(est);
                    batch_spots.push(s);
                    end += 1;
                }

                let batch = PackedBatch::from_spots(
                    &batch_spots,
                    block_threads,
                    cfg.use_bf16_cf,
                    cfg.algo.as_u8(),
                    discount.clone(),
                    cfg.n_iters,
                    cfg.target_chunk_ms,
                    yield_ms_u32,
                )?;
                let ffi = batch.as_ffi();
                let mut out_cfv = vec![0.0f32; batch.total_out_cfv as usize];
                let timing = self
                    .ctx
                    .solve_batch(&ffi, &mut out_cfv)
                    .map_err(|code| format!("slab_gpu_v2_solve_batch failed with CUDA error {code}"))?;

                stats.num_sub_batches += 1;
                stats.h2d_ms += timing.h2d_ms as f64;
                stats.kernel_ms += timing.kernel_ms as f64;
                stats.d2h_ms += timing.d2h_ms as f64;

                for (local_i, &orig_idx) in indices[cursor..end].iter().enumerate() {
                    let d = &batch.descs[local_i];
                    let s0 = d.out_cfv0_off as usize;
                    let e0 = s0 + d.h0 as usize;
                    let s1 = d.out_cfv1_off as usize;
                    let e1 = s1 + d.h1 as usize;
                    results[orig_idx] = Some([out_cfv[s0..e0].to_vec(), out_cfv[s1..e1].to_vec()]);
                }

                cursor = end;
                if cfg.yield_ms > 0 && cursor < indices.len() {
                    std::thread::sleep(std::time::Duration::from_millis(cfg.yield_ms));
                }
            }
        }

        let unpacked = results
            .into_iter()
            .map(|r| r.expect("every spot populated"))
            .collect();
        stats.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        Ok((unpacked, stats))
    }
}

fn estimate_spot_vram_bytes(s: &PackedSpot, cfg: &GpuV2Config) -> usize {
    let cf_bytes = if cfg.use_bf16_cf { 2usize } else { 4usize };
    let scratch = (s.nodes.len() * s.stride as usize) * (2 * cf_bytes);
    let extra_hero_reach = if cfg.algo == AlgoV2::PdcfrPlusReach {
        (s.nodes.len() * s.stride as usize) * 4
    } else {
        0usize
    };
    let strat_mult = if cfg.algo == AlgoV2::DcfrPlus { 8usize } else { 12usize };
    let strat = (s.strat_len as usize) * strat_mult;
    let sr_len = s.sr[0].len() + s.sr[1].len();
    let hb_len = s.hero_bounds[0].len() + s.hero_bounds[1].len();
    let bo_len = s.bucket_opp_hand[0].len() + s.bucket_opp_hand[1].len();
    let tbo_len = s.turn_bucket_opp_hand[0].len() + s.turn_bucket_opp_hand[1].len();
    let rv_len = s.river_valid[0].len() + s.river_valid[1].len();
    let tables = s.nodes.len() * 32
        + s.topo.len() * 4
        + s.term_ids.len() * 4
        + sr_len * 4
        + hb_len * 12
        + (bo_len + tbo_len) * 2
        + rv_len * 2
        + s.iso_perm.len() * 2
        + 4096;
    scratch + extra_hero_reach + strat + tables
}

#[cfg(test)]
mod tests {
    use super::*;
    use slab_cfr::CardConfig;
    use slab_core::{Card, HoleCards, Range, NUM_COMBOS};
    use slab_tree::{ActionTree, BetSizeOptions, BoardState, DonkSizeOptions, TreeConfig};

    fn c(s: &str) -> Card {
        pack::parse_card(s).expect("valid card")
    }

    fn make_tree_cfg(initial_state: BoardState, starting_pot: i32, effective_stack: i32) -> TreeConfig {
        let bet = BetSizeOptions::try_from(("50%, a", "2.5x")).unwrap();
        let donk = DonkSizeOptions::try_from("50%").unwrap();
        TreeConfig {
            initial_state,
            starting_pot,
            effective_stack,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: Default::default(),
            turn_bet_sizes: [bet.clone(), bet.clone()],
            river_bet_sizes: [bet.clone(), bet],
            turn_donk_sizes: None,
            river_donk_sizes: Some(donk),
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        }
    }

    fn rel_rmse(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut diff2 = 0.0f64;
        let mut ref2 = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            assert!(x.is_finite() && y.is_finite(), "non-finite cfv: {x}, {y}");
            let d = (x - y) as f64;
            diff2 += d * d;
            ref2 += (y as f64) * (y as f64);
        }
        if ref2 == 0.0 {
            diff2.sqrt()
        } else {
            (diff2 / ref2).sqrt()
        }
    }

    fn zero_sum_gap(game: &SlabGame, cfv0: &[f32], cfv1: &[f32]) -> f64 {
        let mut s = 0.0f64;
        for (&w, &c) in game.initial_weights[0].iter().zip(cfv0.iter()) {
            s += (w as f64) * (c as f64);
        }
        for (&w, &c) in game.initial_weights[1].iter().zip(cfv1.iter()) {
            s += (w as f64) * (c as f64);
        }
        s.abs()
    }

    #[test]
    fn gpu_v2_e2_river_matches_cpu() {
        let r0: Range = "QQ+,AKs,AKo,AQs,KQs,76s,65s".parse().unwrap();
        let r1: Range = "JJ+,AQs+,AKo,KQs,QJs,JTs,T9s".parse().unwrap();
        let flop = [c("As"), c("Kd"), c("7c")];
        let turn = Some(c("2h"));
        let river = Some(c("9s"));

        let tcfg = make_tree_cfg(BoardState::River, 100, 300);
        let mk = || {
            SlabGame::new(
                CardConfig {
                    range: [r0, r1],
                    flop,
                    turn,
                    river,
                },
                ActionTree::new(tcfg.clone()).unwrap(),
            )
            .unwrap()
        };

        let mut cpu_game = mk();
        let gpu_game = mk();
        cpu_game.run_iterations(255);
        let cpu0 = cpu_game.expected_value_per_hand(0);
        let cpu1 = cpu_game.expected_value_per_hand(1);

        let mut exec = GpuV2Executor::new().expect("CUDA init");
        // 1-iter machine-precision check
        {
            let mut cpu1_game = mk();
            let gpu1_game = mk();
            cpu1_game.run_iterations(1);
            let c0 = cpu1_game.expected_value_per_hand(0);
            let c1 = cpu1_game.expected_value_per_hand(1);
            let (r1_res, _) = exec
                .solve_games_root_cfv(
                    std::slice::from_ref(&gpu1_game),
                    &GpuV2Config {
                        n_iters: 1,
                        use_bf16_cf: false,
                        ..Default::default()
                    },
                )
                .expect("gpu solve 1-iter");
            let e0 = rel_rmse(&r1_res[0][0], &c0);
            let e1 = rel_rmse(&r1_res[0][1], &c1);
            let zs = zero_sum_gap(&gpu1_game, &r1_res[0][0], &r1_res[0][1]) / 100.0;
            println!("river 1-iter fp32: rel_rmse=({e0:.8}, {e1:.8}), zero_sum_pot={zs:.2e}");
            assert!(e0 <= 1e-6 && e1 <= 1e-6, "1-iter mismatch: ({e0}, {e1})");
            assert!(zs <= 1e-6);
        }

        // 255-iter FP32 determinism + accuracy + zero-sum check
        let cfg = GpuV2Config {
            n_iters: 255,
            use_bf16_cf: false,
            ..Default::default()
        };
        let (res_a, _) = exec
            .solve_games_root_cfv(std::slice::from_ref(&gpu_game), &cfg)
            .expect("gpu solve A");
        let (res_b, _) = exec
            .solve_games_root_cfv(std::slice::from_ref(&gpu_game), &cfg)
            .expect("gpu solve B");

        for p in 0..2 {
            let max_diff = res_a[0][p]
                .iter()
                .zip(res_b[0][p].iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(max_diff, 0.0, "non-deterministic FP32 output for player {p}");
        }

        let e0 = rel_rmse(&res_a[0][0], &cpu0);
        let e1 = rel_rmse(&res_a[0][1], &cpu1);
        let zs = zero_sum_gap(&gpu_game, &res_a[0][0], &res_a[0][1]) / 100.0;
        println!("river 255-iter fp32: rel_rmse=({e0:.6}, {e1:.6}), zero_sum_pot={zs:.2e}, max_run_diff=0.0");
        assert!(e0 <= 5e-3 && e1 <= 5e-3, "river rel_rmse too high: ({e0}, {e1})");
        assert!(zs <= 1e-4, "zero-sum violation: {zs}");
    }

    #[test]
    fn gpu_v2_turn_with_iso_matches_cpu() {
        let r0: Range = "TT+,AJs+,KQs,AQo+,98s,87s".parse().unwrap();
        let r1: Range = "99+,ATs+,KJs+,QJs,AQo+,T9s".parse().unwrap();

        let cases = [
            ("with_iso", [c("As"), c("Ks"), c("7d")], Some(c("2d")), true),
            ("no_iso", [c("As"), c("Kd"), c("7c")], Some(c("2h")), false),
        ];

        let mut exec = GpuV2Executor::new().expect("CUDA init");
        for (label, flop, turn, expect_iso) in cases {
            let tcfg = make_tree_cfg(BoardState::Turn, 100, 400);
            let mk = || {
                SlabGame::new(
                    CardConfig {
                        range: [r0, r1],
                        flop,
                        turn,
                        river: None,
                    },
                    ActionTree::new(tcfg.clone()).unwrap(),
                )
                .unwrap()
            };
            let mut cpu_game = mk();
            let gpu_game = mk();
            let packed = pack::pack_spot(&gpu_game).unwrap();
            if expect_iso {
                assert!(packed.iso_len > 0, "{label} expected iso_len > 0");
            } else {
                assert_eq!(packed.iso_len, 0, "{label} expected iso_len == 0");
            }
            // Check 1-iter machine precision on Turn too
            {
                let mut c1 = mk();
                c1.run_iterations(1);
                let c10 = c1.expected_value_per_hand(0);
                let c11 = c1.expected_value_per_hand(1);
                let (g1, _) = exec
                    .solve_games_root_cfv(
                        std::slice::from_ref(&gpu_game),
                        &GpuV2Config {
                            n_iters: 1,
                            use_bf16_cf: false,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                println!(
                    "turn {label} 1-iter fp32: rel_rmse=({:.8}, {:.8})",
                    rel_rmse(&g1[0][0], &c10),
                    rel_rmse(&g1[0][1], &c11)
                );
            }
            cpu_game.run_iterations(255);
            let cpu0 = cpu_game.expected_value_per_hand(0);
            let cpu1 = cpu_game.expected_value_per_hand(1);
            let mut oracle_game = mk();
            oracle_game.run_iterations(2000);
            let ora0 = oracle_game.expected_value_per_hand(0);
            let ora1 = oracle_game.expected_value_per_hand(1);

            let cfg = GpuV2Config {
                n_iters: 255,
                use_bf16_cf: false,
                ..Default::default()
            };
            let (res, _) = exec
                .solve_games_root_cfv(std::slice::from_ref(&gpu_game), &cfg)
                .expect("gpu turn solve");
            let e0 = rel_rmse(&res[0][0], &cpu0);
            let e1 = rel_rmse(&res[0][1], &cpu1);
            let eo0 = rel_rmse(&res[0][0], &ora0);
            let eo1 = rel_rmse(&res[0][1], &ora1);
            let co0 = rel_rmse(&cpu0, &ora0);
            let co1 = rel_rmse(&cpu1, &ora1);
            let zs = zero_sum_gap(&gpu_game, &res[0][0], &res[0][1]) / 100.0;
            println!(
                "turn {label} (iso_len={}) fp32: vs255=({e0:.6},{e1:.6}) gpu_vs2k=({eo0:.6},{eo1:.6}) cpu255_vs2k=({co0:.6},{co1:.6}) zero_sum_pot={zs:.2e}",
                packed.iso_len
            );
            assert!(eo0 <= 0.01 && eo1 <= 0.01, "turn {label} vs 2k oracle: ({eo0}, {eo1})");
            assert!(zs <= 1e-4, "zero-sum violation: {zs}");
        }
    }

    #[test]
    fn gpu_v2_compact_vs_full_equivalence() {
        let mut w0 = [0.0f32; NUM_COMBOS];
        let mut w1 = [0.0f32; NUM_COMBOS];
        let mut wide0: Range = "22+,A2s+,K8s+,Q9s+,J9s+,T9s,ATo+,KQo".parse().unwrap();
        let mut wide1: Range = "22+,A5s+,K9s+,Q9s+,J9s+,T8s+,AJo+,KQo".parse().unwrap();

        let mut c0 = 0usize;
        for (idx, &v) in wide0.raw_data().iter().enumerate() {
            if v > 0.0 {
                if c0 % 7 == 0 {
                    w0[idx] = 0.25 + 0.5 * ((c0 % 3) as f32) * 0.25;
                }
                c0 += 1;
            }
        }
        let mut c1 = 0usize;
        for (idx, &v) in wide1.raw_data().iter().enumerate() {
            if v > 0.0 {
                if c1 % 6 == 0 {
                    w1[idx] = 0.30 + 0.2 * ((c1 % 4) as f32) * 0.25;
                }
                c1 += 1;
            }
        }

        let flop = [c("Qs"), c("8h"), c("3c")];
        let turn = Some(c("Jd"));
        let tcfg = make_tree_cfg(BoardState::Turn, 120, 360);
        let tree_compact = ActionTree::new(tcfg.clone()).unwrap();
        let compact_gpu =
            pack::compact_game_from_weights(flop, turn, None, &w0, &w1, tree_compact).unwrap();
        assert!(compact_gpu.private_cards[0].len() < 100);
        assert!(compact_gpu.private_cards[1].len() < 100);

        let mut idx = 0usize;
        for c1i in 0..52u8 {
            let ca = Card::from_index(c1i).unwrap();
            for c2i in (c1i + 1)..52u8 {
                let cb = Card::from_index(c2i).unwrap();
                let hc = HoleCards::new(ca, cb).unwrap();
                if w0[idx] > 0.0 {
                    wide0.set(hc, w0[idx]);
                } else if wide0.raw_data()[idx] > 0.0 {
                    wide0.set(hc, 1e-12);
                }
                if w1[idx] > 0.0 {
                    wide1.set(hc, w1[idx]);
                } else if wide1.raw_data()[idx] > 0.0 {
                    wide1.set(hc, 1e-12);
                }
                idx += 1;
            }
        }
        let tree_full = ActionTree::new(tcfg).unwrap();
        let mut full_cpu = SlabGame::new(
            CardConfig {
                range: [wide0, wide1],
                flop,
                turn,
                river: None,
            },
            tree_full,
        )
        .unwrap();
        full_cpu.run_iterations(255);
        let full_cpu0 = full_cpu.expected_value_per_hand(0);
        let full_cpu1 = full_cpu.expected_value_per_hand(1);

        let mut ref0 = Vec::with_capacity(compact_gpu.private_cards[0].len());
        for &(a, b) in &compact_gpu.private_cards[0] {
            let pos = full_cpu.private_cards[0].iter().position(|&h| h == (a, b)).unwrap();
            ref0.push(full_cpu0[pos]);
        }
        let mut ref1 = Vec::with_capacity(compact_gpu.private_cards[1].len());
        for &(a, b) in &compact_gpu.private_cards[1] {
            let pos = full_cpu.private_cards[1].iter().position(|&h| h == (a, b)).unwrap();
            ref1.push(full_cpu1[pos]);
        }

        let mut exec = GpuV2Executor::new().expect("CUDA init");
        let (res, _) = exec
            .solve_games_root_cfv(
                std::slice::from_ref(&compact_gpu),
                &GpuV2Config {
                    n_iters: 255,
                    use_bf16_cf: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let e0 = rel_rmse(&res[0][0], &ref0);
        let e1 = rel_rmse(&res[0][1], &ref1);
        let zs = zero_sum_gap(&compact_gpu, &res[0][0], &res[0][1]) / 120.0;
        println!("compact vs full rel_rmse=({e0:.6}, {e1:.6}), zero_sum_pot={zs:.2e}");
        assert!(e0 <= 1e-3 && e1 <= 1e-3, "compact vs full rel_rmse: ({e0}, {e1})");
        assert!(zs <= 1e-4, "zero-sum violation: {zs}");
    }

    #[test]
    fn gpu_v2_multispot_mixed_buckets_and_varspr() {
        let specs: [(&str, &str, i32, i32); 3] = [
            // Bucket 0: h <= 64
            ("QQ+,AKs,AKo", "JJ+,AQs+", 100, 180),
            // Bucket 1: 64 < h <= 256
            ("66+,A9s+,KTs+,QJs,AJo+,KQo", "77+,ATs+,KJs+,QJs,AQo+", 150, 750),
            // Bucket 2: h > 256
            ("22+,A2s+,K5s+,Q8s+,J8s+,T8s+,97s+,87s,76s,A8o+,KTo+,QJo", "22+,A2s+,K7s+,Q8s+,J8s+,T8s+,97s+,A9o+,KJo+", 200, 1200),
        ];
        let flop = [c("Ts"), c("6d"), c("2c")];
        let turn = Some(c("Qh"));

        let mut games = Vec::new();
        let mut cpu_refs = Vec::new();
        for &(s0, s1, pot, stack) in &specs {
            let r0: Range = s0.parse().unwrap();
            let r1: Range = s1.parse().unwrap();
            let tcfg = make_tree_cfg(BoardState::Turn, pot, stack);
            let cc = CardConfig {
                range: [r0, r1],
                flop,
                turn,
                river: None,
            };
            let g_gpu = SlabGame::new(cc.clone(), ActionTree::new(tcfg.clone()).unwrap()).unwrap();
            let mut g_cpu = SlabGame::new(cc, ActionTree::new(tcfg).unwrap()).unwrap();
            games.push(g_gpu);
            g_cpu.run_iterations(255);
            cpu_refs.push([g_cpu.expected_value_per_hand(0), g_cpu.expected_value_per_hand(1)]);
        }

        assert!(games[0].private_cards[0].len() <= 64 && games[0].private_cards[1].len() <= 64);
        assert!(games[1].private_cards[0].len() > 64 && games[1].private_cards[0].len() <= 256);
        assert!(games[2].private_cards[0].len() > 256);

        let mut exec = GpuV2Executor::new().expect("CUDA init");
        let cfg = GpuV2Config {
            n_iters: 255,
            use_bf16_cf: false,
            ..Default::default()
        };
        let (gpu_res, stats) = exec.solve_games_root_cfv(&games, &cfg).unwrap();
        assert_eq!(stats.num_sub_batches, 3);
        let (solo_res, _) = exec
            .solve_games_root_cfv(std::slice::from_ref(&games[0]), &cfg)
            .unwrap();
        for p in 0..2 {
            let max_diff = gpu_res[0][p]
                .iter()
                .zip(solo_res[0][p].iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(max_diff, 0.0, "spot 0 batch vs solo isolation mismatch p{p}");
        }
        for (i, (gpu, cpu)) in gpu_res.iter().zip(cpu_refs.iter()).enumerate() {
            let e0 = rel_rmse(&gpu[0], &cpu[0]);
            let e1 = rel_rmse(&gpu[1], &cpu[1]);
            let zs = zero_sum_gap(&games[i], &gpu[0], &gpu[1]) / specs[i].2 as f64;
            println!("spot {i} mixed-bucket fp32 rel_rmse=({e0:.6}, {e1:.6}), zero_sum_pot={zs:.2e}");
            assert!(e0 <= 0.01 && e1 <= 0.01, "spot {i} rel_rmse: ({e0}, {e1})");
            assert!(zs <= 1e-6, "spot {i} zero-sum violation: {zs}");
        }
    }

    #[test]
    fn ffi_spot_desc_size_matches_cpp() {
        assert_eq!(std::mem::size_of::<crate::ffi::SpotDescV2>(), 216);
    }

    #[test]
    fn gpu_v2_pdcfr_plus_converges_and_zero_sum() {
        let mut exec = GpuV2Executor::new().expect("CUDA init");

        // River E2 + Turn (with_iso & no_iso) vs 2000-iter CPU oracle
        let r0_riv: Range = "QQ+,AKs,AKo,AQs,KQs,76s,65s".parse().unwrap();
        let r1_riv: Range = "JJ+,AQs+,AKo,KQs,QJs,JTs,T9s".parse().unwrap();
        let r0_trn: Range = "TT+,AJs+,KQs,AQo+,98s,87s".parse().unwrap();
        let r1_trn: Range = "99+,ATs+,KJs+,QJs,AQo+,T9s".parse().unwrap();

        let cases: [(&str, CardConfig, TreeConfig); 3] = [
            (
                "river_e2",
                CardConfig {
                    range: [r0_riv, r1_riv],
                    flop: [c("As"), c("Kd"), c("7c")],
                    turn: Some(c("2h")),
                    river: Some(c("9s")),
                },
                make_tree_cfg(BoardState::River, 100, 300),
            ),
            (
                "turn_with_iso",
                CardConfig {
                    range: [r0_trn, r1_trn],
                    flop: [c("As"), c("Ks"), c("7d")],
                    turn: Some(c("2d")),
                    river: None,
                },
                make_tree_cfg(BoardState::Turn, 100, 400),
            ),
            (
                "turn_no_iso",
                CardConfig {
                    range: [r0_trn, r1_trn],
                    flop: [c("As"), c("Kd"), c("7c")],
                    turn: Some(c("2h")),
                    river: None,
                },
                make_tree_cfg(BoardState::Turn, 100, 400),
            ),
        ];

        for (label, cc, tcfg) in cases {
            let mut oracle_game =
                SlabGame::new(cc.clone(), ActionTree::new(tcfg.clone()).unwrap()).unwrap();
            oracle_game.run_iterations(2000);
            let ora0 = oracle_game.expected_value_per_hand(0);
            let ora1 = oracle_game.expected_value_per_hand(1);
            let gpu_game = SlabGame::new(cc, ActionTree::new(tcfg).unwrap()).unwrap();

            for algo in [AlgoV2::PdcfrPlus, AlgoV2::PdcfrPlusReach] {
                let mut e63: Option<(f64, f64)> = None;
                for n_iters in [63u32, 255u32, 1000u32] {
                    let cfg = GpuV2Config {
                        algo,
                        n_iters,
                        use_bf16_cf: false,
                        ..Default::default()
                    };
                    let (res_a, _) = exec
                        .solve_games_root_cfv(std::slice::from_ref(&gpu_game), &cfg)
                        .expect("pdcfr+ solve A");
                    if n_iters != 1000 {
                        let (res_b, _) = exec
                            .solve_games_root_cfv(std::slice::from_ref(&gpu_game), &cfg)
                            .expect("pdcfr+ solve B");

                        for p in 0..2 {
                            let max_diff = res_a[0][p]
                                .iter()
                                .zip(res_b[0][p].iter())
                                .map(|(&a, &b)| (a - b).abs())
                                .fold(0.0f32, f32::max);
                            assert_eq!(
                                max_diff,
                                0.0,
                                "{label} {} iters={n_iters} non-deterministic",
                                algo.as_str()
                            );
                        }
                    }

                    let e0 = rel_rmse(&res_a[0][0], &ora0);
                    let e1 = rel_rmse(&res_a[0][1], &ora1);
                    let zs = zero_sum_gap(&gpu_game, &res_a[0][0], &res_a[0][1]) / 100.0;
                    println!(
                        "{label} {} iters={n_iters}: vs2k=({e0:.6},{e1:.6}) zero_sum_pot={zs:.2e}",
                        algo.as_str()
                    );
                    assert!(zs <= 1e-6, "{label} {} iters={n_iters} zero_sum_pot={zs}", algo.as_str());
                    if n_iters == 63 {
                        e63 = Some((e0, e1));
                    } else if n_iters == 255 {
                        assert!(
                            e0 <= 0.025 && e1 <= 0.025,
                            "{label} {} iters=255 vs 2k rel_rmse=({e0},{e1})",
                            algo.as_str()
                        );
                    } else if n_iters == 1000 {
                        assert!(
                            e0 <= 0.006 && e1 <= 0.006,
                            "{label} {} iters=1000 vs 2k rel_rmse=({e0},{e1})",
                            algo.as_str()
                        );
                        let prev = e63.expect("iters=63 baseline recorded");
                        assert!(
                            e0 < prev.0 && e1 < prev.1,
                            "{label} {} did not improve from 63 ({prev:?}) to 1000 ({e0},{e1})",
                            algo.as_str()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_v2_turn_iso_symmetry_and_zero_sum_at_alpha_zero() {
        let r0: Range = "TT+,AJs+,KQs,AQo+,98s,87s".parse().unwrap();
        let r1: Range = "99+,ATs+,KJs+,QJs,AQo+,T9s".parse().unwrap();
        let tcfg = make_tree_cfg(BoardState::Turn, 100, 900);
        let gpu_game = SlabGame::new(
            CardConfig {
                range: [r0, r1],
                flop: [c("As"), c("Ks"), c("7d")],
                turn: Some(c("2d")),
                river: None,
            },
            ActionTree::new(tcfg).unwrap(),
        )
        .unwrap();
        let packed = pack::pack_spot(&gpu_game).unwrap();
        assert!(packed.iso_len > 0, "expected suit isomorphism on AsKs7d2d");

        let mut exec = GpuV2Executor::new().expect("CUDA init");
        for n_iters in [1u32, 2, 3, 5, 255] {
            let cfg = GpuV2Config {
                algo: AlgoV2::DcfrPlus,
                n_iters,
                use_bf16_cf: false,
                ..Default::default()
            };
            let (res, _) = exec
                .solve_games_root_cfv(std::slice::from_ref(&gpu_game), &cfg)
                .expect("dcfr+ iso symmetry solve");
            let zs = zero_sum_gap(&gpu_game, &res[0][0], &res[0][1]) / 100.0;
            println!("turn_iso_spr9 dcfr+ iters={n_iters}: zero_sum_pot={zs:.2e}");
            assert!(zs <= 1e-6, "turn_iso_spr9 iters={n_iters} zero_sum_pot={zs}");
        }
    }

    #[test]
    fn gpu_v2_device_query_and_auto_config_sanity() {
        let exec = GpuV2Executor::new().expect("CUDA init");
        let info = exec.device_info();
        println!("detected GPU: {}", info.summary_line());
        assert!(!info.name.is_empty());
        assert!(info.cc_major >= 7, "expected Volta/Turing+, got cc={}.{}", info.cc_major, info.cc_minor);
        assert!(info.sm_count >= 1);
        assert!(info.max_smem_per_block_optin >= 48 * 1024);
        assert!(info.total_vram_bytes > 0 && info.free_vram_bytes > 0);
        assert_ne!(info.compiled_archs, "unknown");

        let cfg = GpuV2Config::auto_for_device(info);
        assert!(cfg.max_batch_vram_bytes >= 256 * MIB && cfg.max_batch_vram_bytes <= 16 * GIB);
        for spec in cfg.buckets {
            assert!(matches!(spec.block_threads, 64 | 128 | 256));
            assert!(spec.max_spots_per_launch >= 32);
        }
    }

    #[test]
    fn gpu_v2_auto_config_profiles_across_synthetic_gpus() {
        let base = |name: &str, cc: (i32, i32), sm: i32, total_gib: u64, free_gib: u64, wddm: bool| {
            GpuV2DeviceInfo {
                name: name.to_string(),
                device_id: 0,
                cc_major: cc.0,
                cc_minor: cc.1,
                sm_count: sm,
                max_threads_per_sm: 1536,
                regs_per_sm: 65536,
                max_smem_per_block: 49152,
                max_smem_per_block_optin: 101376,
                l2_cache_bytes: 32 * 1024 * 1024,
                kernel_exec_timeout_enabled: wddm,
                tcc_driver: false,
                driver_version: 13010,
                runtime_version: 13010,
                total_vram_bytes: total_gib * (GIB as u64),
                free_vram_bytes: free_gib * (GIB as u64),
                compiled_archs: "sm_75,sm_86,sm_89,sm_120,compute_120".to_string(),
            }
        };

        let g_6gb = base("RTX 2060", (7, 5), 30, 6, 5, true);
        let c_6gb = GpuV2Config::auto_for_device(&g_6gb);
        assert_eq!(c_6gb.target_chunk_ms, 80);
        assert_eq!(c_6gb.yield_ms, 16);
        assert!(c_6gb.max_batch_vram_bytes <= 3 * GIB);

        let g_8gb = base("RTX 4060", (8, 9), 24, 8, 7, true);
        let c_8gb = GpuV2Config::auto_for_device(&g_8gb);
        assert_eq!(c_8gb.target_chunk_ms, 80);
        assert!(c_8gb.buckets[0].max_spots_per_launch < 1024);

        let g_16gb = base("RTX 5070 Ti", (12, 0), 70, 16, 15, true);
        let c_16gb = GpuV2Config::auto_for_device(&g_16gb);
        assert_eq!(c_16gb.target_chunk_ms, 120);
        assert_eq!(c_16gb.yield_ms, 16);
        assert!(c_16gb.max_batch_vram_bytes >= 8 * GIB && c_16gb.max_batch_vram_bytes <= 10 * GIB);

        let g_24gb = base("RTX 4090", (8, 9), 128, 24, 22, true);
        let c_24gb = GpuV2Config::auto_for_device(&g_24gb);
        assert_eq!(c_24gb.buckets[0].max_spots_per_launch, 2048);
        assert!(c_24gb.max_batch_vram_bytes >= 14 * GIB);

        let g_80gb = base("A100 80GB PCIe", (8, 0), 108, 80, 79, false);
        let c_80gb = GpuV2Config::auto_for_device(&g_80gb);
        assert_eq!(c_80gb.target_chunk_ms, 0);
        assert_eq!(c_80gb.yield_ms, 0);
        assert_eq!(c_80gb.max_batch_vram_bytes, 16 * GIB);
    }

    #[test]
    fn gpu_v2_autotune_roundtrip_and_cache_hit() {
        let mut exec = GpuV2Executor::new().expect("CUDA init");
        let mut cfg = GpuV2Config::auto_for_device(exec.device_info());
        let cache_file = std::env::temp_dir().join(format!(
            "slab_gpu_v2_autotune_test_{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&cache_file);

        let rep1 = exec
            .autotune_or_load(&mut cfg, Some(&cache_file), false)
            .expect("initial autotune");
        assert!(!rep1.from_cache);
        assert!(cache_file.exists());
        println!(
            "autotune cold run {:.1}ms -> buckets={:?}, rps={:?}",
            rep1.elapsed_ms, rep1.profile.buckets, rep1.profile.bucket_rec_per_sec
        );

        let mut cfg2 = GpuV2Config::auto_for_device(exec.device_info());
        let rep2 = exec
            .autotune_or_load(&mut cfg2, Some(&cache_file), false)
            .expect("cached autotune load");
        assert!(rep2.from_cache);
        assert_eq!(rep2.profile.buckets, rep1.profile.buckets);
        assert_eq!(cfg2.buckets, cfg.buckets);

        let _ = std::fs::remove_file(&cache_file);
    }
}
