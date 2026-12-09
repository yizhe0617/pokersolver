use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use slab_core::{Range, NUM_COMBOS};
use slab_tree::{ActionTree, BetSizeOptions, BoardState, TreeConfig};

use crate::pack::{compact_game_from_weights, pack_spot, parse_card, PackedSpot};
use crate::{GpuV2BucketSpec, GpuV2Config, GpuV2Executor};

pub const AUTOTUNE_SCHEMA: &str = "slab-gpu-v2-autotune/v1";
const TUNED_ITERS: u32 = 31;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuV2TunedProfile {
    pub buckets: [GpuV2BucketSpec; 3],
    pub bucket_rec_per_sec: [f64; 3],
    pub tuned_iters: u32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct AutotuneCacheFile {
    schema: String,
    #[serde(default)]
    profiles: BTreeMap<String, GpuV2TunedProfile>,
}

#[derive(Clone, Debug)]
pub struct AutotuneReport {
    pub cache_path: PathBuf,
    pub from_cache: bool,
    pub profile: GpuV2TunedProfile,
    pub elapsed_ms: f64,
}

pub fn default_cache_path() -> PathBuf {
    if let Ok(dir) = std::env::var("SLAB_GPU_V2_CACHE_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("autotune_v1.json");
        }
    }
    if cfg!(windows) {
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join("slab-gpu-v2")
                    .join("autotune_v1.json");
            }
        }
        return std::env::temp_dir().join("slab-gpu-v2-autotune_v1.json");
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join("slab-gpu-v2")
                .join("autotune_v1.json");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join(".cache")
                .join("slab-gpu-v2")
                .join("autotune_v1.json");
        }
    }
    std::env::temp_dir().join("slab-gpu-v2-autotune_v1.json")
}

fn fallback_temp_cache_path() -> PathBuf {
    std::env::temp_dir()
        .join("slab-gpu-v2")
        .join("autotune_v1.json")
}

fn is_valid_profile(p: &GpuV2TunedProfile) -> bool {
    p.buckets.iter().all(|b| {
        matches!(b.block_threads, 64 | 128 | 256) && b.max_spots_per_launch >= 1
    })
}

fn read_cache_file(path: &Path) -> Option<AutotuneCacheFile> {
    let text = std::fs::read_to_string(path).ok()?;
    let parsed: AutotuneCacheFile = serde_json::from_str(&text).ok()?;
    if parsed.schema != AUTOTUNE_SCHEMA {
        return None;
    }
    Some(parsed)
}

fn write_cache_file(path: &Path, cache: &AutotuneCacheFile) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create cache dir {}: {e}", parent.display()))?;
        }
    }
    let json = serde_json::to_string_pretty(cache)
        .map_err(|e| format!("serialize autotune cache: {e}"))?;
    let tmp_path = path.with_extension("json.tmp");
    std::fs::write(&tmp_path, json.as_bytes())
        .map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    std::fs::rename(&tmp_path, path)
        .map_err(|e| format!("rename {} -> {}: {e}", tmp_path.display(), path.display()))?;
    Ok(())
}

fn autotune_turn_tree_config() -> TreeConfig {
    let bet = BetSizeOptions::try_from(("50%, a", "2.5x")).unwrap();
    TreeConfig {
        initial_state: BoardState::Turn,
        starting_pot: 100,
        effective_stack: 900,
        rake_rate: 0.0,
        rake_cap: 0.0,
        flop_bet_sizes: Default::default(),
        turn_bet_sizes: [bet.clone(), bet.clone()],
        river_bet_sizes: [bet.clone(), bet],
        turn_donk_sizes: None,
        river_donk_sizes: None,
        add_allin_threshold: 1.5,
        force_allin_threshold: 0.15,
        merging_threshold: 0.1,
    }
}

fn build_bucket_spots(bucket_idx: usize, count: usize) -> Result<Vec<PackedSpot>, String> {
    let wide_r0: Range = "22+,A2s+,K2s+,Q4s+,J6s+,T7s+,96s+,86s+,75s+,64s+,54s,A2o+,K7o+,Q8o+,J8o+,T8o+,98o"
        .parse()
        .map_err(|e| format!("parse range 0: {e}"))?;
    let wide_r1: Range = "22+,A2s+,K4s+,Q6s+,J7s+,T7s+,97s+,86s+,76s,65s,A4o+,K9o+,Q9o+,J9o+,T9o"
        .parse()
        .map_err(|e| format!("parse range 1: {e}"))?;
    let boards = [
        (["As", "Kd", "7c"], "2h"),
        (["Qs", "Jh", "4d"], "9c"),
        (["Ts", "8s", "3c"], "5d"),
        (["Kh", "7d", "2c"], "Qc"),
    ];
    let (keep_stride0, keep_stride1) = match bucket_idx {
        0 => (15usize, 14usize), // ~35-50 hands (guaranteed stride <= 64)
        1 => (4usize, 4usize),   // ~120-165 hands (guaranteed 65 <= stride <= 256)
        _ => (1usize, 1usize),   // ~400+ hands (guaranteed stride > 256)
    };

    let tcfg = autotune_turn_tree_config();

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut w0 = [0.0f32; NUM_COMBOS];
        let mut w1 = [0.0f32; NUM_COMBOS];
        let mut c0 = 0usize;
        let phase0 = i % keep_stride0;
        for (idx, &v) in wide_r0.raw_data().iter().enumerate() {
            if v > 0.0 {
                if c0 % keep_stride0 == phase0 {
                    w0[idx] = 0.25 + 0.25 * (((c0 + i) % 4) as f32);
                }
                c0 += 1;
            }
        }
        let mut c1 = 0usize;
        let phase1 = (i * 3) % keep_stride1;
        for (idx, &v) in wide_r1.raw_data().iter().enumerate() {
            if v > 0.0 {
                if c1 % keep_stride1 == phase1 {
                    w1[idx] = 0.25 + 0.25 * (((c1 + i) % 4) as f32);
                }
                c1 += 1;
            }
        }
        let (fb, tb) = boards[i % boards.len()];
        let flop = [
            parse_card(fb[0])?,
            parse_card(fb[1])?,
            parse_card(fb[2])?,
        ];
        let turn = Some(parse_card(tb)?);
        let tree = ActionTree::new(tcfg.clone()).map_err(|e| format!("build autotune ActionTree: {e:?}"))?;
        let game = compact_game_from_weights(flop, turn, None, &w0, &w1, tree)?;
        let packed = pack_spot(&game)?;
        out.push(packed);
    }
    Ok(out)
}

impl GpuV2Executor {
    /// Load cached per-GPU bucket tuning profile or run a short WDDM-safe micro-benchmark.
    pub fn autotune_or_load(
        &mut self,
        cfg: &mut GpuV2Config,
        cache_path: Option<&Path>,
        force_refresh: bool,
    ) -> Result<AutotuneReport, String> {
        let explicit_path = cache_path.is_some();
        let primary_path = cache_path.map(PathBuf::from).unwrap_or_else(default_cache_path);
        let fallback_path = fallback_temp_cache_path();
        let key = self.device_info.cache_key(cfg.algo);

        if !force_refresh {
            let candidates: Vec<&Path> = if explicit_path || fallback_path == primary_path {
                vec![primary_path.as_path()]
            } else {
                vec![primary_path.as_path(), fallback_path.as_path()]
            };
            for candidate in candidates {
                if let Some(cache) = read_cache_file(candidate) {
                    if let Some(profile) = cache.profiles.get(&key) {
                        if is_valid_profile(profile) {
                            cfg.buckets = profile.buckets;
                            return Ok(AutotuneReport {
                                cache_path: candidate.to_path_buf(),
                                from_cache: true,
                                profile: profile.clone(),
                                elapsed_ms: 0.0,
                            });
                        }
                    }
                }
            }
        }

        let t0 = Instant::now();
        let spot_counts = [48usize, 32usize, 8usize];
        let bucket_spots: [Vec<PackedSpot>; 3] = [
            build_bucket_spots(0, spot_counts[0])?,
            build_bucket_spots(1, spot_counts[1])?,
            build_bucket_spots(2, spot_counts[2])?,
        ];

        // Warmup run (lazy runtime/stream setup does not skew Bucket 0 timing).
        let mut warm_cfg = cfg.clone();
        warm_cfg.n_iters = 7;
        let _ = self.solve_packed_spots(&bucket_spots[0][..8], &warm_cfg)?;

        let mut tuned_buckets = cfg.buckets;
        let mut tuned_rps = [0.0f64; 3];
        let sm_floor = self.device_info.sm_count.max(1) as usize;

        for bi in 0..3 {
            let spots = &bucket_spots[bi];
            let base_spec = cfg.buckets[bi];
            let mut best_bt = base_spec.block_threads;
            let mut best_rps = -1.0f64;

            for &bt in &[64u32, 128u32, 256u32] {
                let mut trial = cfg.clone();
                trial.n_iters = TUNED_ITERS;
                trial.buckets[bi] = GpuV2BucketSpec {
                    block_threads: bt,
                    max_spots_per_launch: base_spec.max_spots_per_launch,
                };
                let (_, st) = self.solve_packed_spots(spots, &trial)?;
                let rps = (spots.len() as f64) * 1000.0 / (st.kernel_ms.max(1e-3));
                if rps > best_rps {
                    best_rps = rps;
                    best_bt = bt;
                }
            }

            let mut best_ms = base_spec.max_spots_per_launch.max(1);
            let half_ms = (best_ms / 2).max(sm_floor).max(1);
            if half_ms != best_ms {
                let mut trial = cfg.clone();
                trial.n_iters = TUNED_ITERS;
                trial.buckets[bi] = GpuV2BucketSpec {
                    block_threads: best_bt,
                    max_spots_per_launch: half_ms,
                };
                let (_, st) = self.solve_packed_spots(spots, &trial)?;
                let rps_half = (spots.len() as f64) * 1000.0 / (st.kernel_ms.max(1e-3));
                if rps_half > best_rps {
                    best_rps = rps_half;
                    best_ms = half_ms;
                }
            }

            tuned_buckets[bi] = GpuV2BucketSpec {
                block_threads: best_bt,
                max_spots_per_launch: best_ms,
            };
            tuned_rps[bi] = best_rps;
        }

        cfg.buckets = tuned_buckets;
        let profile = GpuV2TunedProfile {
            buckets: tuned_buckets,
            bucket_rec_per_sec: tuned_rps,
            tuned_iters: TUNED_ITERS,
        };
        let mut used_path = primary_path.clone();
        let mut cache = read_cache_file(&used_path).unwrap_or_else(|| AutotuneCacheFile {
            schema: AUTOTUNE_SCHEMA.to_string(),
            profiles: BTreeMap::new(),
        });
        cache.schema = AUTOTUNE_SCHEMA.to_string();
        cache.profiles.insert(key.clone(), profile.clone());

        if let Err(primary_err) = write_cache_file(&used_path, &cache) {
            if explicit_path {
                return Err(primary_err);
            }
            if fallback_path != used_path {
                let mut fb_cache = read_cache_file(&fallback_path).unwrap_or_else(|| AutotuneCacheFile {
                    schema: AUTOTUNE_SCHEMA.to_string(),
                    profiles: BTreeMap::new(),
                });
                fb_cache.schema = AUTOTUNE_SCHEMA.to_string();
                fb_cache.profiles.insert(key, profile.clone());
                match write_cache_file(&fallback_path, &fb_cache) {
                    Ok(()) => {
                        used_path = fallback_path;
                    }
                    Err(fb_err) => {
                        eprintln!(
                            "GPU_V2_AUTOTUNE warning: cache write skipped ({primary_err}; fallback: {fb_err})"
                        );
                    }
                }
            } else {
                eprintln!("GPU_V2_AUTOTUNE warning: cache write skipped ({primary_err})");
            }
        }

        Ok(AutotuneReport {
            cache_path: used_path,
            from_cache: false,
            profile,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
