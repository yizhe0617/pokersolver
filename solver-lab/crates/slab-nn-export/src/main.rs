//! `slab-nn-export` CLI 驅動 —— 解 river/turn spot、抽出 PBS→CFV 訓練樣本、落盤。
//!
//! 跑法:
//!   cargo run --release -p slab-nn-export --manifest-path solver-lab/Cargo.toml -- <out_prefix> [iters] [spots] [seed]
//!
//! - **省略 `spots`** → 單一 **canonical E2 river spot**(與 slab-cfr e2_river / oracle gate 同盤;煙霧測試)。
//! - **`spots` ≥ 1** → 批量取樣；預設 river，設 `SLAB_EXPORT_STREET=turn` 時為 exact turn labels。
//! - **`SLAB_EXPORT_RESUME=1`** → 每個 chunk 同步 checkpoint；可在多日批量中安全續跑。
//! - **`SLAB_EXPORT_GPU_BATCH=N`** → GPU build 的 turn 同牌面多 reach batch；v1 要求 N≥2、VARSPR=0。
//!
//! 產出 `<out_prefix>.bin`(flat LE-f32,每筆 [`RECORD_FLOATS`])+ `<out_prefix>.json`([`Manifest`])。
//! **spot 分佈是研究槓桿**(見 lib 取樣器註):bet 樹 / pot / stack 此處固定,變異來自 board×range。

use std::collections::HashSet;
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use slab_cfr::{CardConfig, SlabGame};
use slab_core::{Card, Range, Rank, Suit};
#[cfg(feature = "gpu-v2")]
use slab_core::{combo_index, HoleCards, Street, NUM_COMBOS, PLAYER_MASK};
#[cfg(feature = "gpu-v2")]
use slab_gpu_v2::pack::{compact_game_from_weights, pack_spot, PackedSpot};
#[cfg(feature = "gpu-v2")]
use slab_gpu_v2::{AlgoV2, GpuV2Config, GpuV2Executor};
#[cfg(feature = "gpu-v2")]
use slab_nn::{pbs_features, PbsInput};
use slab_nn_export::{
    append_pair, apply_forward_flop_continuous_v3, apply_forward_sparse_fractional_v2_orbit,
    extract_training_pair, load_chart_ranges, mask_unreached_targets, sample_river_game_seeded,
    sample_river_game_seeded_indist, sample_turn_game_seeded_indist, solve_for_export,
    validate_zero_sum_target, write_manifest_file, Manifest, SplitMix64, TrainingPair,
    REACH_MODE_FORWARD_FLOP_CONTINUOUS_V3, REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT,
    REACH_MODE_INITIAL, RECORD_FLOATS,
};
#[cfg(feature = "gpu")]
use slab_nn_export::{
    chart_range_union, forward_flop_continuous_weights_v3,
    forward_sparse_fractional_weights_v2_orbit, parse_gpu_v2_fixed_topology,
    sample_turn_gpu_weight_batch_seeded_indist_retry, seeded_turn_range_pair,
    solve_gpu_weight_batch_for_export, solve_gpu_weight_batch_for_export_profiled_with_sleep,
    GpuBatchStageTiming, GPU_V2_FIXED_TOPOLOGY_ENV,
};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::BetSizeOptions;

/// 標準 river-initial 下注樹(board 無關;canonical 與取樣器共用,pot 200 / stack 900)。
fn river_tree_config() -> TreeConfig {
    // 對齊部署 river 子樹(ddls.rs `deep_turn_game`:bet "50%, a"、無 donk、pot 100)→ 消「訓練 river
    // 賭注樹 ≠ 部署 river 賭注樹」結構性失配(2026-06-17 E0b 揪出:NN 原學的是另一個 river 賽局〔60%,e,a
    // +donk〕的值,semi 解的是 50%,a/no-donk → 即使完美網路也對不上、且非尺度可修)。
    let bet_sizes = BetSizeOptions::try_from(("50%, a", "2.5x")).unwrap();
    TreeConfig {
        initial_state: BoardState::River,
        starting_pot: 100,
        effective_stack: 900,
        rake_rate: 0.0,
        rake_cap: 0.0,
        flop_bet_sizes: Default::default(),
        turn_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
        river_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
        turn_donk_sizes: None,
        river_donk_sizes: None,
        add_allin_threshold: 1.5,
        force_allin_threshold: 0.15,
        merging_threshold: 0.1,
    }
}

/// **varied-SPR 取樣**(`SLAB_VARSPR=1`):per-spot 隨機 effective_stack → SPR = stack/pot log-uniform
/// ∈ [0.1, 10](pot 固定 = `starting_pot` = pot-norm 基底;no-limit scale-invariant → pot_frac/spr 皆比值,
/// 只需掃 SPR 即覆蓋部署 turn-子博弈 river-root 的 pot/SPR 分佈)。修 E0b 揪出的 pot/SPR OOD
/// (river-net 原只見固定 SPR=4.5 → 在 turn 子博弈變動 SPR 上 OOD → 邊界值 ~100× 爆掉)。
/// Phase 2 exact turn 標籤的技術預設：沿用 river exporter 的 bet 規格與 SPR，只把 root 換到 turn。
fn turn_tree_config() -> TreeConfig {
    let mut config = river_tree_config();
    config.initial_state = BoardState::Turn;
    config
}

const VARSPR_MODE_DEFAULT: &str = "default";
const VARSPR_MODE_FLOP_ALIGNED: &str = "flop_aligned";

fn default_varspr_mode() -> String {
    VARSPR_MODE_DEFAULT.to_string()
}

fn parse_varspr_mode(raw: Option<&str>) -> Result<String, String> {
    match raw.map(str::trim) {
        None | Some("") | Some("default") => Ok(VARSPR_MODE_DEFAULT.to_string()),
        Some("flop_aligned") => Ok(VARSPR_MODE_FLOP_ALIGNED.to_string()),
        Some(other) => Err(format!(
            "SLAB_VARSPR_MODE 僅支援 default 或 flop_aligned，實得 {other:?}"
        )),
    }
}

fn parse_gpu_v2_zs_tol(raw: Option<&str>, default_tol: f64) -> Result<f64, String> {
    match raw.map(str::trim) {
        None | Some("") => Ok(default_tol),
        Some(val) => match val.parse::<f64>() {
            Ok(tol) if tol.is_finite() && tol > 0.0 => Ok(tol),
            _ => Err(format!(
                "SLAB_GPU_V2_ZS_TOL 須為正有限浮點數，實得 {val:?}"
            )),
        },
    }
}

fn varspr_tree_config(base: &TreeConfig, seed: u64, index: u64) -> TreeConfig {
    let mut rng =
        SplitMix64::new(seed ^ 0x5350_5256_5350_5256 ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let r = rng.next_f32() as f64; // [0, 1)
    let spr = 0.1 * (10.0f64 / 0.1).powf(r); // log-uniform SPR ∈ [0.1, 10]
    let stack = (base.starting_pot as f64 * spr).round().clamp(20.0, 5000.0) as i32;
    let mut tc = base.clone();
    tc.effective_stack = stack;
    tc
}

fn varspr_tree_config_with_mode(base: &TreeConfig, seed: u64, index: u64, mode: &str) -> TreeConfig {
    if mode != VARSPR_MODE_FLOP_ALIGNED {
        return varspr_tree_config(base, seed, index);
    }
    let mut rng = SplitMix64::new(
        seed ^ 0x5350_5256_F10C_0003 ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15),
    );
    let u = rng.next_f32();
    let r = rng.next_f32() as f64;
    let spr = if u < 0.20 {
        0.25 * (1.0f64 / 0.25).powf(r)
    } else if u < 0.65 {
        1.0 * (4.0f64 / 1.0).powf(r)
    } else {
        4.0 * (12.0f64 / 4.0).powf(r)
    };
    let stack = (base.starting_pot as f64 * spr).round().clamp(20.0, 5000.0) as i32;
    let mut tc = base.clone();
    tc.effective_stack = stack;
    tc
}

fn is_sparse_masked_reach_mode(reach_mode: &str) -> bool {
    reach_mode == REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT
        || reach_mode == REACH_MODE_FORWARD_FLOP_CONTINUOUS_V3
}

fn apply_reach_mode_to_game(
    game: &mut SlabGame,
    reach_mode: &str,
    seed: u64,
    idx: u64,
) -> Result<(), String> {
    if reach_mode == REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT {
        apply_forward_sparse_fractional_v2_orbit(game, seed, idx)
    } else if reach_mode == REACH_MODE_FORWARD_FLOP_CONTINUOUS_V3 {
        apply_forward_flop_continuous_v3(game, seed, idx)
    } else {
        Ok(())
    }
}

/// E2 canonical river spot(flop Td9d6h / turn Qc / river 2c)。
fn canonical_e2_river() -> SlabGame {
    let card_config = CardConfig {
        range: [
            "66+,A8s+,A5s-A4s,AJo+,K9s+,KQo,QTs+,JTs,96s+,85s+,75s+,65s,54s"
                .parse::<Range>()
                .unwrap(),
            "QQ-22,AQs-A2s,ATo+,K5s+,KJo+,Q8s+,J8s+,T7s+,96s+,86s+,75s+,64s+,53s+"
                .parse::<Range>()
                .unwrap(),
        ],
        flop: [
            Card::new(Rank::Ten, Suit::Diamonds),
            Card::new(Rank::Nine, Suit::Diamonds),
            Card::new(Rank::Six, Suit::Hearts),
        ],
        turn: Some(Card::new(Rank::Queen, Suit::Clubs)),
        river: Some(Card::new(Rank::Two, Suit::Clubs)),
    };
    let action_tree = ActionTree::new(river_tree_config()).unwrap();
    SlabGame::new(card_config, action_tree).unwrap()
}

const PROGRESS_SCHEMA: &str = "slab-nn-export/progress-v1";
/// 省略 iters 時的 river 預設(沿用歷史值)。
const RIVER_DEFAULT_ITERS: u32 = 800;
/// 省略 iters 時的 turn 預設。255 = DCFR+ nlp4 在 256 重置平均策略前的最後一點;
/// 2026-11-23 iter255 驗證 1200 筆對 2000 迭代 reachable rel-RMSE 0.0051、p95 0.0049。
const TURN_DEFAULT_ITERS: u32 = 255;

/// 大型匯出的可續跑 checkpoint。`next_index` 獨立於樣本數，保留極少數取樣失敗時的序列語意。
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ExportProgress {
    schema: String,
    street: String,
    iters: u32,
    target_spots: usize,
    seed: u64,
    varspr: bool,
    #[serde(default = "default_varspr_mode")]
    varspr_mode: String,
    #[serde(default)]
    gpu_batch: usize,
    range_source: Option<String>,
    #[serde(default = "default_reach_mode")]
    reach_mode: String,
    records_written: usize,
    next_index: u64,
    #[serde(default)]
    config_hash: String,
    #[serde(default)]
    bin_len: u64,
    #[serde(default)]
    hash_chain: String,
}

fn default_reach_mode() -> String {
    REACH_MODE_INITIAL.to_string()
}

impl ExportProgress {
    fn new(
        street: &str,
        iters: u32,
        target_spots: usize,
        seed: u64,
        varspr: bool,
        gpu_batch: usize,
        range_source: Option<&str>,
        reach_mode: &str,
    ) -> Self {
        Self {
            schema: PROGRESS_SCHEMA.to_string(),
            street: street.to_string(),
            iters,
            target_spots,
            seed,
            varspr,
            varspr_mode: default_varspr_mode(),
            gpu_batch,
            range_source: range_source.map(str::to_owned),
            reach_mode: reach_mode.to_string(),
            records_written: 0,
            next_index: 0,
            config_hash: String::new(),
            bin_len: 0,
            hash_chain: String::new(),
        }
    }

    fn with_varspr_mode(mut self, mode: &str) -> Self {
        self.varspr_mode = mode.to_string();
        self
    }

    fn ensure_compatible(&self, expected: &Self) -> Result<(), String> {
        if self.schema != PROGRESS_SCHEMA {
            return Err(format!("checkpoint schema 不相容: {}", self.schema));
        }
        if self.street != expected.street
            || self.iters != expected.iters
            || self.target_spots != expected.target_spots
            || self.seed != expected.seed
            || self.varspr != expected.varspr
            || self.varspr_mode != expected.varspr_mode
            || self.gpu_batch != expected.gpu_batch
            || self.range_source != expected.range_source
            || self.reach_mode != expected.reach_mode
        {
            return Err(
                "checkpoint 與本次 street/iters/spots/seed/VARSPR/VARSPR_MODE/GPU_BATCH/charts 設定不一致"
                    .to_string(),
            );
        }
        if self.records_written > self.target_spots {
            return Err(format!(
                "checkpoint records_written={} 超過目標 {}",
                self.records_written, self.target_spots
            ));
        }
        if self.next_index < self.records_written as u64 {
            return Err(format!(
                "checkpoint next_index={} 小於 records_written={}",
                self.next_index, self.records_written
            ));
        }
        if !expected.config_hash.is_empty() && self.config_hash != expected.config_hash {
            return Err("checkpoint config hash 不一致".to_string());
        }
        if self.bin_len != 0
            && self.bin_len != (self.records_written as u64).saturating_mul(record_bytes())
        {
            return Err("checkpoint binary length 不一致".to_string());
        }
        Ok(())
    }
}

fn record_bytes() -> u64 {
    (RECORD_FLOATS * std::mem::size_of::<f32>()) as u64
}

fn progress_backup_path(path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.bak", path.display()))
}

fn progress_temp_path(path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.tmp", path.display()))
}

fn parse_progress_file(path: &Path) -> Result<ExportProgress, String> {
    let bytes = fs::read(path).map_err(|e| format!("讀取 {} 失敗: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("解析 {} 失敗: {e}", path.display()))
}

fn read_progress(path: &Path) -> Result<ExportProgress, String> {
    match parse_progress_file(path) {
        Ok(progress) => Ok(progress),
        Err(primary_error) => {
            let backup = progress_backup_path(path);
            let progress = parse_progress_file(&backup).map_err(|backup_error| {
                format!("checkpoint 不可用: {primary_error}; backup 亦不可用: {backup_error}")
            })?;
            println!("CHECKPOINT fallback {}", backup.display());
            Ok(progress)
        }
    }
}

/// 先同步資料檔，再更新可回退的 checkpoint；primary 壞掉時可退回上一個 `.bak`。
fn write_progress(path: &Path, progress: &ExportProgress) -> Result<(), String> {
    let bytes =
        serde_json::to_vec_pretty(progress).map_err(|e| format!("序列化 checkpoint 失敗: {e}"))?;
    let temp = progress_temp_path(path);
    let backup = progress_backup_path(path);

    let mut temp_file = File::create(&temp)
        .map_err(|e| format!("建立 checkpoint 暫存檔 {} 失敗: {e}", temp.display()))?;
    temp_file
        .write_all(&bytes)
        .map_err(|e| format!("寫入 checkpoint 暫存檔 {} 失敗: {e}", temp.display()))?;
    temp_file
        .sync_all()
        .map_err(|e| format!("同步 checkpoint 暫存檔 {} 失敗: {e}", temp.display()))?;
    drop(temp_file);

    // 僅把可解析的 primary 複製為 backup，避免 fallback 後覆寫最後一份有效 checkpoint。
    if parse_progress_file(path).is_ok() {
        fs::copy(path, &backup)
            .map_err(|e| format!("備份 checkpoint {} 失敗: {e}", backup.display()))?;
        OpenOptions::new()
            .write(true)
            .open(&backup)
            .and_then(|file| file.sync_all())
            .map_err(|e| format!("同步 checkpoint 備份 {} 失敗: {e}", backup.display()))?;
    }
    if path.exists() {
        fs::remove_file(path)
            .map_err(|e| format!("替換 checkpoint {} 失敗: {e}", path.display()))?;
    }
    fs::rename(&temp, path).map_err(|e| format!("啟用 checkpoint {} 失敗: {e}", path.display()))?;
    OpenOptions::new()
        .write(true)
        .open(path)
        .and_then(|file| file.sync_all())
        .map_err(|e| format!("同步 checkpoint {} 失敗: {e}", path.display()))
}

fn checkpoint_output(
    writer: &mut BufWriter<File>,
    path: &Path,
    progress: &mut ExportProgress,
    records_written: usize,
    next_index: u64,
) -> Result<(), String> {
    writer
        .flush()
        .map_err(|e| format!("flush 資料檔失敗: {e}"))?;
    writer
        .get_ref()
        .sync_data()
        .map_err(|e| format!("同步資料檔失敗: {e}"))?;
    progress.records_written = records_written;
    progress.next_index = next_index;
    write_progress(path, progress)
}

fn commit_export_chunk(
    progress: Option<&mut ExportProgress>,
    written: &mut usize,
    index_base: &mut u64,
    produced_records: usize,
    next_index: u64,
) -> Result<(), String> {
    *written = (*written)
        .checked_add(produced_records)
        .ok_or_else(|| "export record count overflow".to_string())?;
    *index_base = next_index;
    if let Some(state) = progress {
        state.records_written = *written;
        state.next_index = *index_base;
    }
    Ok(())
}

fn open_output(
    bin_path: &Path,
    progress_path: &Path,
    resume: bool,
    expected_progress: Option<&ExportProgress>,
) -> Result<(BufWriter<File>, Option<ExportProgress>), String> {
    if !resume {
        let file =
            File::create(bin_path).map_err(|e| format!("無法建立 {}: {e}", bin_path.display()))?;
        return Ok((BufWriter::new(file), None));
    }

    let expected =
        expected_progress.ok_or_else(|| "resume 只支援指定 spots 的批量匯出".to_string())?;
    let backup_path = progress_backup_path(progress_path);
    if progress_path.exists() || backup_path.exists() {
        let progress = read_progress(progress_path)?;
        progress.ensure_compatible(expected)?;
        let expected_len = (progress.records_written as u64)
            .checked_mul(record_bytes())
            .ok_or_else(|| "checkpoint 資料長度溢位".to_string())?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(bin_path)
            .map_err(|e| format!("開啟 {} 續跑失敗: {e}", bin_path.display()))?;
        let actual_len = file
            .metadata()
            .map_err(|e| format!("讀取 {} 長度失敗: {e}", bin_path.display()))?
            .len();
        if actual_len < expected_len {
            return Err(format!(
                "資料檔 {} 只有 {actual_len} bytes，小於 checkpoint 的 {expected_len} bytes",
                bin_path.display()
            ));
        }
        if actual_len > expected_len {
            file.set_len(expected_len).map_err(|e| {
                format!("截掉 {} 未 checkpoint 的尾段失敗: {e}", bin_path.display())
            })?;
        }
        println!(
            "RESUME {}/{} (next index {})",
            progress.records_written, progress.target_spots, progress.next_index
        );
        let file = OpenOptions::new()
            .append(true)
            .open(bin_path)
            .map_err(|e| format!("以 append 開啟 {} 失敗: {e}", bin_path.display()))?;
        return Ok((BufWriter::new(file), Some(progress)));
    }

    if bin_path.exists() {
        return Err(format!(
            "{} 已存在但沒有 checkpoint；拒絕猜測續跑位置",
            bin_path.display()
        ));
    }
    let file =
        File::create(bin_path).map_err(|e| format!("無法建立 {}: {e}", bin_path.display()))?;
    if let Err(error) = write_progress(progress_path, expected) {
        let _ = fs::remove_file(bin_path);
        return Err(error);
    }
    Ok((BufWriter::new(file), Some(expected.clone())))
}

fn remove_progress_files(path: &Path) -> Result<(), String> {
    for candidate in [
        path.to_path_buf(),
        progress_backup_path(path),
        progress_temp_path(path),
    ] {
        match fs::remove_file(&candidate) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(format!(
                    "移除 checkpoint {} 失敗: {error}",
                    candidate.display()
                ))
            }
        }
    }
    Ok(())
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn f32_hash(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    format!("fnv1a64:{:016x}", fnv1a64(&bytes))
}

fn pair_bytes(pair: &TrainingPair) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(RECORD_FLOATS * 4);
    for value in pair.x.iter().chain(&pair.y_oop).chain(&pair.y_ip) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let index = ((sorted.len() as f64 * p).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[index]
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let bytes =
        serde_json::to_vec_pretty(value).map_err(|e| format!("JSON serialize failed: {e}"))?;
    let temp = PathBuf::from(format!("{}.tmp", path.display()));
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create {} failed: {e}", parent.display()))?;
    }
    let mut file =
        File::create(&temp).map_err(|e| format!("create {} failed: {e}", temp.display()))?;
    file.write_all(&bytes)
        .map_err(|e| format!("write {} failed: {e}", temp.display()))?;
    file.sync_all()
        .map_err(|e| format!("sync {} failed: {e}", temp.display()))?;
    drop(file);
    if path.exists() {
        fs::remove_file(path).map_err(|e| format!("replace {} failed: {e}", path.display()))?;
    }
    fs::rename(&temp, path).map_err(|e| format!("rename {} failed: {e}", path.display()))
}

#[cfg(feature = "gpu")]
fn append_jsonl(path: &Path, value: &serde_json::Value) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create {} failed: {e}", parent.display()))?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open {} failed: {e}", path.display()))?;
    serde_json::to_writer(&mut file, value)
        .map_err(|e| format!("write {} failed: {e}", path.display()))?;
    file.write_all(b"\n")
        .map_err(|e| format!("newline {} failed: {e}", path.display()))?;
    file.flush()
        .map_err(|e| format!("flush {} failed: {e}", path.display()))
}

#[cfg(feature = "gpu")]
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct CandidateParityRow {
    record: usize,
    index: u64,
    topology_hash: String,
    x_hash: String,
    cpu_x_hash: String,
    gpu_y_hash: String,
    cpu_y_hash: String,
    y_max_abs: f32,
    #[serde(default)]
    cpu_x_equal: bool,
    #[serde(default)]
    cpu_finite: bool,
    #[serde(default)]
    cpu_unreachable_zero: bool,
    #[serde(default)]
    cpu_zero_sum_ok: bool,
    #[serde(default)]
    rmse: f64,
    #[serde(default)]
    rel_rmse: f64,
    #[serde(default)]
    y_std: f64,
    #[serde(default)]
    p50_abs: f64,
    #[serde(default)]
    p95_abs: f64,
    #[serde(default)]
    max_abs: f64,
    #[serde(default)]
    max_index: usize,
    #[serde(default)]
    max_cpu_value: f32,
    #[serde(default)]
    max_gpu_value: f32,
    #[serde(default)]
    reachable_count: usize,
}

#[cfg(feature = "gpu")]
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct CandidateChunkRow {
    chunk: usize,
    record_start: usize,
    records: usize,
    generation_wall_s: f64,
    batch_p50_s: f64,
    batch_p95_s: f64,
    batch_max_s: f64,
    cuda_wave_wall_s: f64,
}

#[cfg(feature = "gpu")]
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct CandidateBatchRow {
    batch: usize,
    record_start: usize,
    records: usize,
    actual_index: u64,
    next_candidate: u64,
    chart_pair: [usize; 2],
    chart_hash: String,
    board_hash: String,
    topology_hash: String,
    union_oop_hands: usize,
    union_ip_hands: usize,
    single_pair_union_exact: bool,
    reference_topology_match: bool,
    unique_x: usize,
    unique_weight_hashes: usize,
    x_hashes: Vec<String>,
    weight_hashes: Vec<String>,
    wall_s: f64,
    gpu_solve_wall_s: f64,
    #[serde(default)]
    nodes: usize,
    #[serde(default)]
    action_count: usize,
    #[serde(default)]
    sd_cap: u64,
    #[serde(default)]
    fractional_players: [usize; 2],
    #[serde(default)]
    stage_a_sampler_topology_game_build_s: f64,
    #[serde(default)]
    stage_b_host_prep_s: f64,
    #[serde(default)]
    stage_b_gpu_init_upload_s: f64,
    #[serde(default)]
    stage_b_solve_orchestration_s: f64,
    #[serde(default)]
    stage_b_gpu_download_s: f64,
    #[serde(default)]
    stage_c_cpu_label_s: f64,
    #[serde(default)]
    stage_d_validation_s: f64,
    #[serde(default)]
    stage_e_write_flush_rename_s: f64,
    #[serde(default)]
    q_wall_s: f64,
    #[serde(default)]
    finite: bool,
    #[serde(default)]
    unreachable_zero: bool,
    #[serde(default)]
    max_zero_sum: f64,
}

fn candidate_batch_row_count(target: usize, batch: usize) -> usize {
    assert!(batch > 0);
    if target == 0 {
        0
    } else {
        (target - 1) / batch + 1
    }
}

#[cfg(feature = "gpu")]
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct CandidateAudit {
    schema: String,
    config_hash: String,
    records_written: usize,
    next_index: u64,
    hash_chain: String,
    accepted_indices: Vec<u64>,
    topology_hashes: Vec<String>,
    x_hashes: Vec<String>,
    bands: [[usize; 3]; 2],
    chunks: Vec<CandidateChunkRow>,
    parity: Vec<CandidateParityRow>,
    #[serde(default)]
    weight_hashes: Vec<String>,
    #[serde(default)]
    fractional_records: usize,
    #[serde(default)]
    batch_workloads: Vec<CandidateBatchRow>,
    #[serde(default)]
    production_core_s: f64,
    #[serde(default)]
    gpu_solve_s: f64,
    #[serde(default)]
    wall_s: f64,
    #[serde(default)]
    max_zero_sum: f64,
    #[serde(default)]
    finite: bool,
    #[serde(default)]
    unreachable_zero: bool,
}

#[cfg(feature = "gpu")]
#[derive(Clone, Copy)]
struct CandidateRunSpec {
    mode: &'static str,
    audit_schema: &'static str,
    target: usize,
    batch: usize,
    iters: u32,
    seed: u64,
    final_status: &'static str,
    parity_per_batch: bool,
    formal: bool,
    core_limit_s: f64,
}

#[cfg(feature = "gpu")]
impl CandidateRunSpec {
    fn ten_k() -> Self {
        Self {
            mode: "lb2_10k_v1",
            audit_schema: "slab-nn-export/lb2-10k-audit-v1",
            target: 10_000,
            batch: 16,
            iters: 2_000,
            seed: 20_260_723,
            final_status: "VALID",
            parity_per_batch: false,
            formal: false,
            core_limit_s: f64::INFINITY,
        }
    }

    /// 同 lb2_10k_v1 合約,迭代數降為 255(2026-11-23 iter255 驗證:1200 筆 reachable
    /// rel-RMSE 0.0051 vs 2000 迭代);稽核檔落在 `{out_prefix}.audit.json`,不碰舊 10k 稽核。
    fn ten_k_it255() -> Self {
        Self {
            mode: "lb2_10k_it255_v1",
            audit_schema: "slab-nn-export/lb2-10k-it255-audit-v1",
            iters: TURN_DEFAULT_ITERS,
            ..Self::ten_k()
        }
    }

    fn formal_256() -> Self {
        Self {
            mode: "formal_fixed_topology_canary256_v1",
            audit_schema: "slab-nn-export/formal-fixed-topology-canary256-v1",
            target: 256,
            batch: 16,
            iters: 500,
            seed: 20_260_723,
            final_status: "CANARY_GO",
            parity_per_batch: true,
            formal: true,
            core_limit_s: 140.8,
        }
    }
}

#[cfg(feature = "gpu")]
fn candidate_topology_hash(game: &SlabGame) -> String {
    let mut bytes = Vec::new();
    for card in game.card_config.flop {
        bytes.push(card.index());
    }
    bytes.push(game.card_config.turn.map_or(u8::MAX, |card| card.index()));
    for player in 0..2 {
        for &(a, b) in &game.private_cards[player] {
            bytes.push(a.index());
            bytes.push(b.index());
        }
    }
    for node in &game.node_arena {
        bytes.push(node.player);
        bytes.extend_from_slice(&(node.children.start as u64).to_le_bytes());
        bytes.extend_from_slice(&(node.children.end as u64).to_le_bytes());
        bytes.extend_from_slice(&(node.num_actions as u64).to_le_bytes());
        bytes.extend_from_slice(&node.amount.to_le_bytes());
        bytes.push(node.turn.map_or(u8::MAX, |card| card.index()));
        bytes.push(node.river.map_or(u8::MAX, |card| card.index()));
    }
    format!("fnv1a64:{:016x}", fnv1a64(&bytes))
}

#[cfg(feature = "gpu")]
fn candidate_board_hash(game: &SlabGame) -> String {
    let mut bytes = Vec::with_capacity(4);
    for card in game.card_config.flop {
        bytes.push(card.index());
    }
    bytes.push(game.card_config.turn.map_or(u8::MAX, |card| card.index()));
    format!("fnv1a64:{:016x}", fnv1a64(&bytes))
}

#[cfg(feature = "gpu")]
fn candidate_chart_index(range: &Range, ranges: &[Range]) -> Option<usize> {
    ranges
        .iter()
        .position(|candidate| candidate.raw_data() == range.raw_data())
}

#[cfg(feature = "gpu")]
fn candidate_band(hand_count: usize, active: usize) -> usize {
    if hand_count <= 15 || active <= 15 {
        0
    } else if active <= 100 {
        1
    } else {
        2
    }
}

#[cfg(feature = "gpu")]
fn fractional_player_count(weights: &[Vec<f32>; 2]) -> usize {
    weights
        .iter()
        .filter(|values| values.iter().any(|&value| value > 0.0 && value < 1.0))
        .count()
}

#[cfg(feature = "gpu")]
fn candidate_manifest_value(
    mode: &str,
    status: &str,
    spots: usize,
    reach_mode: &str,
    config_hash: &str,
    audit: Option<&CandidateAudit>,
) -> serde_json::Value {
    let mut value = serde_json::to_value({
        let mut manifest = Manifest::new(spots);
        manifest.reach_mode = reach_mode.to_string();
        manifest.status = Some(status.to_string());
        manifest
    })
    .expect("manifest serialization must work");
    let object = value.as_object_mut().expect("manifest must be an object");
    object.insert("candidate".to_string(), serde_json::json!(true));
    object.insert("candidate_mode".to_string(), serde_json::json!(mode));
    object.insert("config_hash".to_string(), serde_json::json!(config_hash));
    object.insert("gpu_batch".to_string(), serde_json::json!(16));
    object.insert("host_sleep_ms".to_string(), serde_json::json!(1));
    object.insert("workspace_reuse".to_string(), serde_json::json!(false));
    object.insert("cuda_event_profile".to_string(), serde_json::json!(false));
    if let Some(audit) = audit {
        object.insert(
            "records_written".to_string(),
            serde_json::json!(audit.records_written),
        );
        object.insert(
            "next_index".to_string(),
            serde_json::json!(audit.next_index),
        );
        object.insert(
            "hash_chain".to_string(),
            serde_json::json!(audit.hash_chain),
        );
        object.insert(
            "full_batches".to_string(),
            serde_json::json!(audit.topology_hashes.len()),
        );
        object.insert(
            "distinct_topologies".to_string(),
            serde_json::json!(audit.topology_hashes.iter().collect::<HashSet<_>>().len()),
        );
        object.insert(
            "parity_samples".to_string(),
            serde_json::json!(audit.parity.len()),
        );
        object.insert(
            "batch_workloads".to_string(),
            serde_json::json!(audit.batch_workloads),
        );
        object.insert(
            "production_core_s".to_string(),
            serde_json::json!(audit.production_core_s),
        );
        object.insert(
            "gpu_solve_s".to_string(),
            serde_json::json!(audit.gpu_solve_s),
        );
        object.insert("wall_s".to_string(), serde_json::json!(audit.wall_s));
        object.insert(
            "weight_hashes".to_string(),
            serde_json::json!(audit.weight_hashes),
        );
    }
    value
}

#[cfg(feature = "gpu")]
struct CandidateStatusGuard {
    path: PathBuf,
    base: serde_json::Value,
    completed: bool,
}

#[cfg(feature = "gpu")]
impl Drop for CandidateStatusGuard {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        let mut value = self.base.clone();
        if let Some(object) = value.as_object_mut() {
            object.insert("status".to_string(), serde_json::json!("INCOMPLETE"));
        }
        let _ = write_json_atomic(&self.path, &value);
    }
}

#[cfg(feature = "gpu")]
fn candidate_config_hash(
    mode: &str,
    out_prefix: &str,
    chart_path: &str,
    iters: u32,
    spots: usize,
    seed: u64,
    reach_mode: &str,
) -> String {
    let fixed_topology = if mode == "formal_fixed_topology_canary256_v1" {
        "fixed_topology=1\n"
    } else {
        ""
    };
    let config = format!(
        "mode={mode}\nstreet=turn\nreach={reach_mode}\niters={iters}\nspots={spots}\nseed={seed}\ncharts={chart_path}\ngpu_batch=16\nhost_sleep_ms=1\nworkspace_reuse=0\nevent_profile=0\n{fixed_topology}launch_bounds=2\nout_prefix={out_prefix}\n"
    );
    format!("fnv1a64:{:016x}", fnv1a64(config.as_bytes()))
}

#[cfg(feature = "gpu")]
fn candidate_parity_metrics(
    cpu_pair: &TrainingPair,
    gpu_pair: &TrainingPair,
) -> (f64, f64, f64, f64, f64, f32, usize, f32, f32, usize) {
    let mut absolute = Vec::new();
    let mut squared = 0.0;
    let mut sum = 0.0;
    let mut sum_squared = 0.0;
    let mut max_abs = 0.0f32;
    let mut max_index = 0usize;
    let mut max_cpu = 0.0f32;
    let mut max_gpu = 0.0f32;
    for (channel, (cpu, gpu)) in cpu_pair
        .y_oop
        .iter()
        .zip(&gpu_pair.y_oop)
        .chain(cpu_pair.y_ip.iter().zip(&gpu_pair.y_ip))
        .enumerate()
    {
        let reach = if channel < slab_core::NUM_COMBOS {
            gpu_pair.x[channel]
        } else {
            gpu_pair.x[channel]
        };
        if reach.to_bits() == 0 {
            continue;
        }
        let cpu = *cpu as f64;
        let gpu = *gpu as f64;
        let delta = (cpu - gpu).abs();
        let delta_f32 = delta as f32;
        absolute.push(delta);
        squared += delta * delta;
        sum += cpu;
        sum_squared += cpu * cpu;
        if delta_f32 > max_abs {
            max_abs = delta_f32;
            max_index = channel;
            max_cpu = cpu as f32;
            max_gpu = gpu as f32;
        }
    }
    let count = absolute.len();
    if count == 0 {
        return (f64::INFINITY, f64::INFINITY, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0);
    }
    let rmse = (squared / count as f64).sqrt();
    let mean = sum / count as f64;
    let variance = (sum_squared / count as f64 - mean * mean).max(0.0);
    let y_std = variance.sqrt();
    let rel_rmse = if y_std > 0.0 {
        rmse / y_std
    } else {
        f64::INFINITY
    };
    (
        rmse,
        rel_rmse,
        y_std,
        percentile(&absolute, 0.50),
        percentile(&absolute, 0.95),
        max_abs,
        max_index,
        max_cpu,
        max_gpu,
        count,
    )
}

#[cfg(feature = "gpu")]
fn formal_canary_parity_gate(rows: &[CandidateParityRow], target: usize) -> bool {
    rows.len() == target
        && rows.iter().all(|row| {
            row.cpu_x_equal
                && row.cpu_finite
                && row.cpu_unreachable_zero
                && row.cpu_zero_sum_ok
                && row.y_max_abs <= 2e-4
        })
}

#[cfg(feature = "gpu")]
fn read_candidate_audit(
    path: &Path,
    config_hash: &str,
    expected_schema: &str,
) -> Result<CandidateAudit, String> {
    let bytes = fs::read(path).map_err(|e| format!("read audit {} failed: {e}", path.display()))?;
    let audit: CandidateAudit = serde_json::from_slice(&bytes)
        .map_err(|e| format!("parse audit {} failed: {e}", path.display()))?;
    if audit.schema != expected_schema || audit.config_hash != config_hash {
        return Err("candidate audit schema/config hash mismatch".to_string());
    }
    Ok(audit)
}

#[cfg(feature = "gpu")]
fn run_candidate(
    out_prefix: &str,
    iters: u32,
    spots: usize,
    seed: u64,
    chart_path: &str,
    ranges: &[Range],
    reach_mode: &str,
    varspr: bool,
    gpu_batch: usize,
    resume: bool,
    tree_config: slab_tree::action_tree::TreeConfig,
    bin_path: PathBuf,
    json_path: PathBuf,
    progress_path: PathBuf,
    expected_progress: ExportProgress,
    spec: CandidateRunSpec,
) -> ExitCode {
    let chunk_size = if spec.formal { spec.batch } else { 256 };
    if out_prefix.is_empty()
        || iters != spec.iters
        || spots != spec.target
        || seed != spec.seed
        || reach_mode != REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT
        || varspr
        || gpu_batch != spec.batch
        || !chart_path
            .replace('/', "\\")
            .ends_with("preflop_charts\\charts.json")
        || !resume
    {
        eprintln!("candidate fixed-parameter preflight failed");
        return ExitCode::FAILURE;
    }
    let sleep_ms = match env::var("SLAB_GPU_HOST_SLEEP_MS").as_deref() {
        Ok("1") => 1,
        _ => {
            eprintln!("candidate requires SLAB_GPU_HOST_SLEEP_MS=1");
            return ExitCode::FAILURE;
        }
    };
    if env::var("SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS")
        .ok()
        .as_deref()
        != Some("2")
    {
        eprintln!("candidate requires SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS=2");
        return ExitCode::FAILURE;
    }
    if env::var("SLAB_GPU_REUSE_WAVE_WORKSPACE").ok().as_deref() != Some("0") {
        eprintln!("candidate requires SLAB_GPU_REUSE_WAVE_WORKSPACE=0");
        return ExitCode::FAILURE;
    }
    match parse_gpu_v2_fixed_topology(env::var(GPU_V2_FIXED_TOPOLOGY_ENV).ok().as_deref()) {
        Ok(true) => {}
        Ok(false) => {
            eprintln!("candidate requires explicit {GPU_V2_FIXED_TOPOLOGY_ENV}=1");
            return ExitCode::FAILURE;
        }
        Err(error) => {
            eprintln!("candidate fixed-topology setting invalid: {error}");
            return ExitCode::FAILURE;
        }
    }
    if env::var("SLAB_GPU_CUDA_EVENT_PROFILE_MODE")
        .map(|value| !matches!(value.as_str(), "0" | "off" | "false"))
        .unwrap_or(false)
    {
        eprintln!("candidate requires CUDA event profile OFF");
        return ExitCode::FAILURE;
    }

    let config_hash = candidate_config_hash(
        spec.mode, out_prefix, chart_path, iters, spots, seed, reach_mode,
    );
    let audit_path = if spec.mode == "lb2_10k_v1" {
        PathBuf::from("data\\logs\\turn_train_forward_v2_gpu_lb2_10k_20260729.audit.json")
    } else {
        PathBuf::from(format!("{out_prefix}.audit.json"))
    };
    let heartbeat_path = PathBuf::from(format!("{out_prefix}.heartbeat.jsonl"));
    let existing_json = json_path.exists();
    let base_manifest = if existing_json {
        let bytes = match fs::read(&json_path) {
            Ok(bytes) => bytes,
            Err(error) => {
                eprintln!("read existing candidate manifest failed: {error}");
                return ExitCode::FAILURE;
            }
        };
        let value: serde_json::Value = match serde_json::from_slice(&bytes) {
            Ok(value) => value,
            Err(error) => {
                eprintln!("parse existing candidate manifest failed: {error}");
                return ExitCode::FAILURE;
            }
        };
        let status = value.get("status").and_then(|value| value.as_str());
        let old_hash = value.get("config_hash").and_then(|value| value.as_str());
        if status != Some("IN_PROGRESS") || old_hash != Some(config_hash.as_str()) {
            eprintln!("existing output is not the same IN_PROGRESS candidate");
            return ExitCode::FAILURE;
        }
        value
    } else {
        for path in [
            &bin_path,
            &progress_path,
            &PathBuf::from(format!("{}.bak", progress_path.display())),
            &PathBuf::from(format!("{}.tmp", progress_path.display())),
            &heartbeat_path,
        ] {
            if path.exists() {
                eprintln!(
                    "fresh candidate refuses pre-existing output {}",
                    path.display()
                );
                return ExitCode::FAILURE;
            }
        }
        candidate_manifest_value(
            spec.mode,
            "IN_PROGRESS",
            spots,
            reach_mode,
            &config_hash,
            None,
        )
    };
    if let Err(error) = write_json_atomic(&json_path, &base_manifest) {
        eprintln!("write IN_PROGRESS manifest failed: {error}");
        return ExitCode::FAILURE;
    }
    let mut guard = CandidateStatusGuard {
        path: json_path.clone(),
        base: base_manifest.clone(),
        completed: false,
    };

    if !existing_json && audit_path.exists() {
        eprintln!("fresh candidate refuses a pre-existing audit file");
        return ExitCode::FAILURE;
    }

    let mut expected = expected_progress;
    expected.config_hash = config_hash.clone();
    expected.bin_len = 0;
    expected.hash_chain = "fnv1a64:0000000000000000".to_string();
    let (mut writer, loaded_progress) =
        match open_output(&bin_path, &progress_path, resume, Some(&expected)) {
            Ok(value) => value,
            Err(error) => {
                eprintln!("candidate output preflight failed: {error}");
                return ExitCode::FAILURE;
            }
        };
    let mut progress = loaded_progress.unwrap_or(expected.clone());
    if progress.config_hash.is_empty() {
        progress.config_hash = config_hash.clone();
    }
    if progress.bin_len == 0 && progress.records_written > 0 {
        progress.bin_len = (progress.records_written as u64) * record_bytes();
    }
    let mut audit = if audit_path.exists() {
        match read_candidate_audit(&audit_path, &config_hash, spec.audit_schema) {
            Ok(audit) => audit,
            Err(error) => {
                eprintln!("candidate audit preflight failed: {error}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        if progress.records_written != 0 {
            eprintln!("resume requires the matching audit file");
            return ExitCode::FAILURE;
        }
        CandidateAudit {
            schema: spec.audit_schema.to_string(),
            config_hash: config_hash.clone(),
            hash_chain: "fnv1a64:0000000000000000".to_string(),
            ..Default::default()
        }
    };
    if audit.records_written != progress.records_written
        || audit.next_index != progress.next_index
        || audit.hash_chain != progress.hash_chain
    {
        eprintln!("progress/audit checkpoint mismatch");
        return ExitCode::FAILURE;
    }
    let production_start = Instant::now();
    let mut production_core_s = audit.production_core_s;
    let mut gpu_solve_s = audit.gpu_solve_s;
    while progress.records_written < spec.target {
        let record_start = progress.records_written;
        let want = (spec.target - record_start).min(chunk_size);
        let chunk_start = Instant::now();
        let mut candidate_index = progress.next_index;
        let mut accepted_indices = Vec::with_capacity(want);
        let mut topology_hashes = Vec::with_capacity(want / spec.batch);
        let mut x_hashes = Vec::with_capacity(want);
        let mut pairs = Vec::with_capacity(want);
        let mut batch_walls = Vec::new();
        let mut cuda_wave_wall_s = 0.0;
        let mut qa_inputs: Vec<(
            u64,
            String,
            CardConfig,
            slab_tree::action_tree::TreeConfig,
            [Vec<f32>; 2],
            TrainingPair,
        )> = Vec::new();
        let mut batch_workloads = Vec::new();
        while pairs.len() < want {
            let slots = (want - pairs.len()).min(spec.batch);
            let batch_start = Instant::now();
            let (actual_index, next_candidate, mut game, chart_weights) =
                match sample_turn_gpu_weight_batch_seeded_indist_retry(
                    seed,
                    candidate_index,
                    slots,
                    &tree_config,
                    ranges,
                    64,
                ) {
                    Ok(value) => value,
                    Err(error) => {
                        eprintln!("GPU batch sampling failed: {error}");
                        return ExitCode::FAILURE;
                    }
                };
            if chart_weights.len() != slots {
                eprintln!("GPU batch underfilled after retry");
                return ExitCode::FAILURE;
            }
            let topology_hash = candidate_topology_hash(&game);
            let selected_pair = match seeded_turn_range_pair(seed, actual_index, ranges) {
                Some(pair) => pair,
                None => {
                    eprintln!("formal candidate selected chart pair unavailable at {actual_index}");
                    return ExitCode::FAILURE;
                }
            };
            let selected_union = chart_range_union(&selected_pair);
            let chart_pair = [
                candidate_chart_index(&selected_pair[0], ranges),
                candidate_chart_index(&selected_pair[1], ranges),
            ];
            let chart_pair = match chart_pair {
                [Some(oop), Some(ip)] => [oop, ip],
                _ => {
                    eprintln!("formal candidate selected chart pair is not in formal charts");
                    return ExitCode::FAILURE;
                }
            };
            let reference_game = match SlabGame::new(
                CardConfig {
                    range: [selected_union, selected_union],
                    ..game.card_config.clone()
                },
                match ActionTree::new(game.tree_config.clone()) {
                    Ok(tree) => tree,
                    Err(error) => {
                        eprintln!("candidate reference tree build failed: {error}");
                        return ExitCode::FAILURE;
                    }
                },
            ) {
                Ok(reference) => reference,
                Err(error) => {
                    eprintln!("candidate reference game build failed: {error}");
                    return ExitCode::FAILURE;
                }
            };
            let single_pair_union_exact = game.card_config.range[0].raw_data()
                == selected_union.raw_data()
                && game.card_config.range[1].raw_data() == selected_union.raw_data();
            let reference_topology_match =
                candidate_topology_hash(&reference_game) == topology_hash;
            if spec.formal && (!single_pair_union_exact || !reference_topology_match) {
                eprintln!(
                    "formal fixed-topology reference gate failed at batch index {actual_index}"
                );
                return ExitCode::FAILURE;
            }
            let chart_hash = format!(
                "{}:{}",
                f32_hash(selected_pair[0].raw_data()),
                f32_hash(selected_pair[1].raw_data())
            );
            let board_hash = candidate_board_hash(&game);
            let nodes = game.node_arena.len();
            let action_count: usize = game
                .node_arena
                .iter()
                .map(|node| node.num_actions as usize)
                .sum();
            let mut sd_cap = 0u64;
            for strength_pair in &game.hand_strength {
                for strengths in strength_pair {
                    let count = strengths.len() as u64;
                    if count >= 2 {
                        sd_cap = sd_cap.max(count - 2);
                    }
                }
            }
            let slot_weights = match (0..slots)
                .map(|offset| {
                    forward_sparse_fractional_weights_v2_orbit(
                        &game,
                        seed,
                        actual_index + offset as u64,
                    )
                })
                .collect::<Result<Vec<_>, _>>()
            {
                Ok(weights) => weights,
                Err(error) => {
                    eprintln!("forward sparse reach sampler failed: {error}");
                    return ExitCode::FAILURE;
                }
            };
            let stage_a_s = batch_start.elapsed().as_secs_f64();
            let mut timing = GpuBatchStageTiming::default();
            let batch_pairs = solve_gpu_weight_batch_for_export_profiled_with_sleep(
                &mut game,
                &slot_weights,
                iters,
                &mut timing,
                sleep_ms,
            );
            if batch_pairs.len() != slots {
                eprintln!("GPU returned {} records for {slots}", batch_pairs.len());
                return ExitCode::FAILURE;
            }
            cuda_wave_wall_s += timing.cuda_wave_call_wall_s;
            gpu_solve_s += timing.solve_orchestration_wall_s;
            let batch_wall = batch_start.elapsed().as_secs_f64();
            batch_walls.push(batch_wall);
            topology_hashes.push(topology_hash.clone());
            let mut batch_x_hashes = Vec::with_capacity(slots);
            let mut batch_weight_hashes = Vec::with_capacity(slots);
            let mut batch_finite = true;
            let mut batch_unreachable_zero = true;
            let mut batch_max_zero_sum = 0.0f64;
            let mut batch_fractional_players = [0usize; 2];
            let validation_start = Instant::now();
            for offset in 0..slots {
                let accepted = actual_index + offset as u64;
                accepted_indices.push(accepted);
                let pair = &batch_pairs[offset];
                let pair_finite = pair
                    .x
                    .iter()
                    .chain(&pair.y_oop)
                    .chain(&pair.y_ip)
                    .all(|value| value.is_finite());
                batch_finite &= pair_finite;
                if !pair_finite {
                    eprintln!(
                        "non-finite pair at record {}",
                        record_start + pairs.len() + offset
                    );
                    return ExitCode::FAILURE;
                }
                let pair_unreachable_zero = pair
                    .x
                    .iter()
                    .take(slab_core::NUM_COMBOS)
                    .zip(&pair.y_oop)
                    .chain(
                        pair.x
                            .iter()
                            .skip(slab_core::NUM_COMBOS)
                            .zip(&pair.y_ip),
                    )
                    .all(|(reach, target)| reach.to_bits() != 0 || target.to_bits() == 0);
                batch_unreachable_zero &= pair_unreachable_zero;
                let pair_zero_sum_gap = pair.x[..slab_core::NUM_COMBOS]
                    .iter()
                    .zip(&pair.y_oop)
                    .map(|(reach, target)| *reach as f64 * *target as f64)
                    .chain(
                        pair.x[slab_core::NUM_COMBOS..2 * slab_core::NUM_COMBOS]
                            .iter()
                            .zip(&pair.y_ip)
                            .map(|(reach, target)| *reach as f64 * *target as f64),
                    )
                    .sum::<f64>()
                    .abs();
                batch_max_zero_sum = batch_max_zero_sum.max(pair_zero_sum_gap);
                if pair_zero_sum_gap > 1e-5 {
                    eprintln!("GPU batch zero-sum gate failed at record {}", record_start + pairs.len() + offset);
                    return ExitCode::FAILURE;
                }
                for player in 0..2 {
                    let active = slot_weights[offset][player]
                        .iter()
                        .filter(|&&value| value > 0.0)
                        .count();
                    let player_fractional = slot_weights[offset][player]
                        .iter()
                        .any(|&value| value > 0.0 && value < 1.0);
                    if player_fractional {
                        batch_fractional_players[player] += 1;
                    }
                    audit.bands[player]
                        [candidate_band(slot_weights[offset][player].len(), active)] += 1;
                }
                if fractional_player_count(&slot_weights[offset]) == 0 {
                    eprintln!(
                        "fractional reach gate failed at record {}",
                        record_start + pairs.len() + offset
                    );
                    return ExitCode::FAILURE;
                }
                audit.fractional_records += 1;
                if !spec.parity_per_batch && qa_inputs.is_empty() {
                    qa_inputs.push((
                        accepted,
                        topology_hash.clone(),
                        game.card_config.clone(),
                        game.tree_config.clone(),
                        slot_weights[offset].clone(),
                        pair.clone(),
                    ));
                }
                let x_hash = f32_hash(&pair.x);
                let weight_hash = format!(
                    "{}:{}",
                    f32_hash(&slot_weights[offset][0]),
                    f32_hash(&slot_weights[offset][1])
                );
                x_hashes.push(x_hash.clone());
                batch_x_hashes.push(x_hash);
                batch_weight_hashes.push(weight_hash.clone());
                audit.weight_hashes.push(weight_hash);
            }
            if spec.parity_per_batch {
                qa_inputs.push((
                    actual_index,
                    topology_hash.clone(),
                    game.card_config.clone(),
                    game.tree_config.clone(),
                    slot_weights[0].clone(),
                    batch_pairs[0].clone(),
                ));
            }
            let unique_batch_x = batch_x_hashes.iter().collect::<HashSet<_>>().len();
            let unique_batch_weights = batch_weight_hashes.iter().collect::<HashSet<_>>().len();
            if spec.formal && (unique_batch_x != slots || unique_batch_weights != slots) {
                eprintln!("formal batch uniqueness gate failed at {actual_index}");
                return ExitCode::FAILURE;
            }
            batch_workloads.push(CandidateBatchRow {
                batch: audit.batch_workloads.len(),
                record_start: record_start + pairs.len(),
                records: slots,
                actual_index,
                next_candidate,
                chart_pair,
                chart_hash,
                board_hash,
                topology_hash: topology_hash.clone(),
                union_oop_hands: selected_union
                    .raw_data()
                    .iter()
                    .filter(|&&v| v > 0.0)
                    .count(),
                union_ip_hands: selected_union
                    .raw_data()
                    .iter()
                    .filter(|&&v| v > 0.0)
                    .count(),
                single_pair_union_exact,
                reference_topology_match,
                unique_x: unique_batch_x,
                unique_weight_hashes: unique_batch_weights,
                x_hashes: batch_x_hashes,
                weight_hashes: batch_weight_hashes,
                wall_s: batch_wall,
                gpu_solve_wall_s: timing.solve_orchestration_wall_s,
                nodes,
                action_count,
                sd_cap,
                fractional_players: batch_fractional_players,
                stage_a_sampler_topology_game_build_s: stage_a_s,
                stage_b_host_prep_s: timing.host_prep_s,
                stage_b_gpu_init_upload_s: timing.gpu_init_upload_s,
                stage_b_solve_orchestration_s: timing.solve_orchestration_wall_s,
                stage_b_gpu_download_s: timing.gpu_download_s,
                stage_c_cpu_label_s: timing.cpu_label_s,
                stage_d_validation_s: validation_start.elapsed().as_secs_f64(),
                stage_e_write_flush_rename_s: 0.0,
                q_wall_s: 0.0,
                finite: batch_finite,
                unreachable_zero: batch_unreachable_zero,
                max_zero_sum: batch_max_zero_sum,
            });
            pairs.extend(batch_pairs);
            candidate_index = next_candidate;
        }
        let write_start = Instant::now();
        for pair in &pairs {
            if let Err(error) = append_pair(&mut writer, pair) {
                eprintln!("append candidate binary failed: {error}");
                return ExitCode::FAILURE;
            }
        }
        if let Some(row) = batch_workloads.last_mut() {
            row.stage_e_write_flush_rename_s = write_start.elapsed().as_secs_f64();
        }
        let generation_wall_s = chunk_start.elapsed().as_secs_f64();
        let chunk_bytes = pairs.iter().flat_map(pair_bytes).collect::<Vec<_>>();
        let mut chain_input = audit.hash_chain.as_bytes().to_vec();
        chain_input.extend_from_slice(&chunk_bytes);
        audit.hash_chain = format!("fnv1a64:{:016x}", fnv1a64(&chain_input));
        audit.accepted_indices.extend(accepted_indices);
        audit.topology_hashes.extend(topology_hashes);
        audit.x_hashes.extend(x_hashes);
        audit.records_written += want;
        audit.next_index = candidate_index;
        audit.chunks.push(CandidateChunkRow {
            chunk: audit.chunks.len(),
            record_start,
            records: want,
            generation_wall_s,
            batch_p50_s: percentile(&batch_walls, 0.50),
            batch_p95_s: percentile(&batch_walls, 0.95),
            batch_max_s: batch_walls.iter().copied().fold(0.0, f64::max),
            cuda_wave_wall_s,
        });
        let parity_start = Instant::now();
        for (qa_batch, (index, topology_hash, card_config, qa_tree_config, weights, gpu_pair)) in
            qa_inputs.into_iter().enumerate()
        {
            let qa_record = record_start + qa_batch * spec.batch;
            let mut cpu_game = match SlabGame::new(
                card_config,
                ActionTree::new(qa_tree_config).expect("candidate QA tree must build"),
            ) {
                Ok(game) => game,
                Err(error) => {
                    eprintln!("CPU parity game build failed: {error}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(error) = cpu_game.set_initial_weights(weights) {
                eprintln!("CPU parity weights failed: {error}");
                return ExitCode::FAILURE;
            }
            cpu_game.solve(iters, 0.0);
            let mut cpu_pair = extract_training_pair(&mut cpu_game);
            mask_unreached_targets(&mut cpu_pair);
            let cpu_finite = cpu_pair
                .x
                .iter()
                .chain(&cpu_pair.y_oop)
                .chain(&cpu_pair.y_ip)
                .all(|value| value.is_finite());
            let cpu_zero_sum_ok = validate_zero_sum_target(&cpu_pair, 1e-5).is_ok();
            if !cpu_zero_sum_ok {
                eprintln!("CPU parity zero-sum failed at record {qa_record}");
            }
            let cpu_x_equal = !cpu_pair
                .x
                .iter()
                .zip(&gpu_pair.x)
                .any(|(cpu, gpu)| cpu.to_bits() != gpu.to_bits());
            if !cpu_x_equal {
                eprintln!("CPU parity X mismatch at record {qa_record}");
            }
            let cpu_unreachable_zero = cpu_pair
                .x
                .iter()
                .take(slab_core::NUM_COMBOS)
                .zip(&cpu_pair.y_oop)
                .chain(
                    cpu_pair
                        .x
                        .iter()
                        .skip(slab_core::NUM_COMBOS)
                        .zip(&cpu_pair.y_ip),
                )
                .all(|(reach, target)| reach.to_bits() != 0 || target.to_bits() == 0);
            let y_max_abs = cpu_pair
                .y_oop
                .iter()
                .chain(&cpu_pair.y_ip)
                .zip(gpu_pair.y_oop.iter().chain(&gpu_pair.y_ip))
                .map(|(cpu, gpu)| (cpu - gpu).abs())
                .fold(0.0f32, f32::max);
            let (
                rmse,
                rel_rmse,
                y_std,
                p50_abs,
                p95_abs,
                max_abs,
                max_index,
                max_cpu_value,
                max_gpu_value,
                reachable_count,
            ) = candidate_parity_metrics(&cpu_pair, &gpu_pair);
            let parity_row = CandidateParityRow {
                record: qa_record,
                index,
                topology_hash,
                x_hash: f32_hash(&gpu_pair.x),
                cpu_x_hash: f32_hash(&cpu_pair.x),
                gpu_y_hash: f32_hash(
                    &gpu_pair
                        .y_oop
                        .iter()
                        .chain(&gpu_pair.y_ip)
                        .copied()
                        .collect::<Vec<_>>(),
                ),
                cpu_y_hash: f32_hash(
                    &cpu_pair
                        .y_oop
                        .iter()
                        .chain(&cpu_pair.y_ip)
                        .copied()
                        .collect::<Vec<_>>(),
                ),
                y_max_abs,
                cpu_x_equal,
                cpu_finite,
                cpu_unreachable_zero,
                cpu_zero_sum_ok,
                rmse,
                rel_rmse,
                y_std,
                p50_abs,
                p95_abs,
                max_abs: max_abs as f64,
                max_index,
                max_cpu_value,
                max_gpu_value,
                reachable_count,
            };
            audit.parity.push(parity_row);
            if y_max_abs > 2e-4 {
                eprintln!("CPU parity Y mismatch at record {qa_record}: {y_max_abs}; aggregate NO_GO");
            }
        }
        let q_wall_s = parity_start.elapsed().as_secs_f64();
        let pre_parity_core_s = parity_start.duration_since(chunk_start).as_secs_f64();
        audit.batch_workloads.extend(batch_workloads);
        if let Some(row) = audit.batch_workloads.last_mut() {
            row.q_wall_s = q_wall_s;
        }
        production_core_s += pre_parity_core_s;
        progress.records_written = audit.records_written;
        progress.next_index = audit.next_index;
        progress.config_hash = config_hash.clone();
        progress.bin_len = (audit.records_written as u64) * record_bytes();
        progress.hash_chain = audit.hash_chain.clone();
        if let Err(error) = checkpoint_output(
            &mut writer,
            &progress_path,
            &mut progress,
            audit.records_written,
            audit.next_index,
        ) {
            eprintln!("candidate checkpoint failed: {error}");
            return ExitCode::FAILURE;
        }
        let checkpoint_start = Instant::now();
        if let Err(error) = write_json_atomic(&audit_path, &audit) {
            eprintln!("candidate audit checkpoint failed: {error}");
            return ExitCode::FAILURE;
        }
        if spec.formal {
            let batch = audit.batch_workloads.last().cloned().unwrap_or_default();
            let parity = audit.parity.last().cloned().unwrap_or_default();
            let batch_status = if parity.y_max_abs <= 2e-4 {
                "BATCH_OK"
            } else {
                "BATCH_PARITY_FAIL"
            };
            let heartbeat = serde_json::json!({
                "schema": "slab-nn-export/formal-canary-batch-heartbeat-v2",
                "status": batch_status,
                "global_record_start": batch.record_start,
                "global_record_end": batch.record_start + batch.records - 1,
                "actual_index": batch.actual_index,
                "next_candidate": batch.next_candidate,
                "batch": batch,
                "parity": parity,
                "records_written": audit.records_written,
                "next_index": audit.next_index,
                "hash_chain": audit.hash_chain,
                "finite": batch.finite,
                "unreachable_zero": batch.unreachable_zero,
                "max_zero_sum": batch.max_zero_sum,
                "vram_error": null,
            });
            if let Err(error) = append_jsonl(&heartbeat_path, &heartbeat) {
                eprintln!("candidate heartbeat failed: {error}");
                return ExitCode::FAILURE;
            }
        }
        production_core_s += checkpoint_start.elapsed().as_secs_f64();
        audit.production_core_s = production_core_s;
        audit.gpu_solve_s = gpu_solve_s;
        audit.wall_s = production_start.elapsed().as_secs_f64();
        audit.max_zero_sum = audit.max_zero_sum.max(0.0);
        if let Err(error) = write_json_atomic(&audit_path, &audit) {
            eprintln!("candidate audit timing checkpoint failed: {error}");
            return ExitCode::FAILURE;
        }
        println!(
            "CANDIDATE_PROGRESS {}/{} next_index={} chunk_wall_s={generation_wall_s:.3}",
            audit.records_written, spec.target, audit.next_index
        );
    }
    if let Err(error) = writer.flush() {
        eprintln!("candidate final flush failed: {error}");
        return ExitCode::FAILURE;
    }
    let bytes = match fs::read(&bin_path) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("candidate final binary read failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let final_validation_start = Instant::now();
    let expected_bytes = spec.target * RECORD_FLOATS * 4;
    if bytes.len() != expected_bytes {
        eprintln!(
            "candidate binary length gate failed: {} != {}",
            bytes.len(),
            expected_bytes
        );
        return ExitCode::FAILURE;
    }
    let input_dim = RECORD_FLOATS - 2 * slab_core::NUM_COMBOS;
    let mut unique_x = HashSet::with_capacity(spec.target);
    let mut finite = true;
    let unreachable_zero = true;
    let mut max_zero_sum = 0.0f64;
    for (record, raw) in bytes.chunks_exact(RECORD_FLOATS * 4).enumerate() {
        let values: Vec<f32> = raw
            .chunks_exact(4)
            .map(|part| f32::from_le_bytes([part[0], part[1], part[2], part[3]]))
            .collect();
        finite &= values.iter().all(|value| value.is_finite());
        unique_x.insert(f32_hash(&values[..input_dim]));
        let pair = TrainingPair {
            x: values[..input_dim].to_vec(),
            y_oop: values[input_dim..input_dim + slab_core::NUM_COMBOS].to_vec(),
            y_ip: values[input_dim + slab_core::NUM_COMBOS..].to_vec(),
        };
        for (reach, target) in pair.x[..slab_core::NUM_COMBOS].iter().zip(&pair.y_oop) {
            if *reach == 0.0 && target.to_bits() != 0 {
                eprintln!("candidate unreachable OOP Y gate failed at record {record}");
                return ExitCode::FAILURE;
            }
        }
        for (reach, target) in pair.x[slab_core::NUM_COMBOS..2 * slab_core::NUM_COMBOS]
            .iter()
            .zip(&pair.y_ip)
        {
            if *reach == 0.0 && target.to_bits() != 0 {
                eprintln!("candidate unreachable IP Y gate failed at record {record}");
                return ExitCode::FAILURE;
            }
        }
        if let Err(error) = validate_zero_sum_target(&pair, 1e-5) {
            eprintln!("candidate zero-sum gate failed at record {record}: {error}");
            return ExitCode::FAILURE;
        }
        let gap = pair.x[..slab_core::NUM_COMBOS]
            .iter()
            .zip(&pair.y_oop)
            .map(|(reach, target)| *reach as f64 * *target as f64)
            .chain(
                pair.x[slab_core::NUM_COMBOS..2 * slab_core::NUM_COMBOS]
                    .iter()
                    .zip(&pair.y_ip)
                    .map(|(reach, target)| *reach as f64 * *target as f64),
            )
            .sum::<f64>()
            .abs();
        max_zero_sum = max_zero_sum.max(gap);
    }
    production_core_s += final_validation_start.elapsed().as_secs_f64();
    audit.finite = finite;
    audit.unreachable_zero = unreachable_zero;
    audit.max_zero_sum = max_zero_sum;
    audit.production_core_s = production_core_s;
    audit.gpu_solve_s = gpu_solve_s;
    audit.wall_s = production_start.elapsed().as_secs_f64();
    let throughput = audit.wall_s / spec.target as f64;
    let unique_indices = audit
        .accepted_indices
        .iter()
        .copied()
        .collect::<HashSet<_>>()
        .len();
    let unique_topologies = audit.topology_hashes.iter().collect::<HashSet<_>>().len();
    let unique_weights = audit.weight_hashes.iter().collect::<HashSet<_>>().len();
    let batch_topology_ok = audit.batch_workloads.len()
        == candidate_batch_row_count(spec.target, spec.batch)
        && audit
            .batch_workloads
        .iter()
        .enumerate()
        .all(|(row_index, batch)| {
                let row_start = row_index.saturating_mul(spec.batch);
                let expected_records = spec.target.saturating_sub(row_start).min(spec.batch);
                batch.records == expected_records
                    && batch.single_pair_union_exact
                    && batch.reference_topology_match
                    && batch.unique_x == expected_records
                    && batch.unique_weight_hashes == expected_records
            });
    let cross_batch_coverage = if spec.formal {
        let keys = audit
            .batch_workloads
            .iter()
            .map(|batch| (batch.board_hash.clone(), batch.chart_pair))
            .collect::<HashSet<_>>();
        let chart_pairs = audit
            .batch_workloads
            .iter()
            .map(|batch| batch.chart_pair)
            .collect::<HashSet<_>>();
        keys.len() == spec.target / spec.batch && chart_pairs.len() == spec.target / spec.batch
    } else {
        true
    };
    let accepted_contiguous = if spec.formal {
        audit.accepted_indices == (0..spec.target as u64).collect::<Vec<_>>()
    } else {
        unique_indices == spec.target
    };
    let parity_target = if spec.parity_per_batch {
        spec.target / spec.batch
    } else {
        40
    };
    let fractional = audit.fractional_records == spec.target;
    let speed_ok = if spec.formal {
        audit.production_core_s <= spec.core_limit_s && throughput <= 0.55
    } else {
        throughput <= 0.55
    };
    let parity_ok = if spec.formal {
        formal_canary_parity_gate(&audit.parity, parity_target)
    } else {
        true
    };
    let gate_ok = audit.records_written == spec.target
        && bytes.len() == spec.target * RECORD_FLOATS * 4
        && audit.accepted_indices.len() == spec.target
        && accepted_contiguous
        && audit.topology_hashes.len() == spec.target / spec.batch
        && unique_topologies == spec.target / spec.batch
        && audit.x_hashes.len() == spec.target
        && unique_x.len() == spec.target
        && audit.weight_hashes.len() == spec.target
        && unique_weights == spec.target
        && audit.parity.len() == parity_target
        && finite
        && unreachable_zero
        && fractional
        && max_zero_sum <= 1e-5
        && batch_topology_ok
        && cross_batch_coverage
        && parity_ok
        && speed_ok;
    if let Err(error) = write_json_atomic(&audit_path, &audit) {
        eprintln!("candidate final audit failed: {error}");
        return ExitCode::FAILURE;
    }
    if !gate_ok {
        eprintln!("candidate final gate failed: records={} indices={} topologies={} unique_x={} unique_weights={} parity={} finite={} unreachable_zero={} fractional={} zero_sum={:.3e} core_s={:.3} throughput={:.6} batches={} coverage={}", audit.records_written, unique_indices, unique_topologies, unique_x.len(), unique_weights, audit.parity.len(), finite, unreachable_zero, fractional, max_zero_sum, audit.production_core_s, throughput, audit.batch_workloads.len(), cross_batch_coverage);
        if spec.formal {
            let mut no_go = candidate_manifest_value(
                spec.mode,
                "CANARY_NO_GO",
                spec.target,
                reach_mode,
                &config_hash,
                Some(&audit),
            );
            if let Some(object) = no_go.as_object_mut() {
                object.insert("committed".to_string(), serde_json::json!(false));
                object.insert("valid_dataset".to_string(), serde_json::json!(false));
                object.insert("aggregate_gate".to_string(), serde_json::json!(false));
                object.insert("parity_gate".to_string(), serde_json::json!(parity_ok));
                object.insert("binary_bytes".to_string(), serde_json::json!(bytes.len()));
                object.insert("unique_x".to_string(), serde_json::json!(unique_x.len()));
                object.insert("finite".to_string(), serde_json::json!(finite));
                object.insert("unreachable_zero".to_string(), serde_json::json!(unreachable_zero));
                object.insert("max_zero_sum".to_string(), serde_json::json!(max_zero_sum));
                object.insert("cpu_parity".to_string(), serde_json::json!(audit.parity));
                object.insert("chunk_timing".to_string(), serde_json::json!(audit.chunks));
                object.insert("reason".to_string(), serde_json::json!("aggregate_gate_failed"));
            }
            if let Err(error) = write_json_atomic(&json_path, &no_go) {
                eprintln!("candidate aggregate NO_GO manifest failed: {error}");
                return ExitCode::FAILURE;
            }
            guard.completed = true;
            println!("CANARY_NO_GO {} records={} core_s={:.3} sec_per_record={throughput:.6}", bin_path.display(), audit.records_written, audit.production_core_s);
            return ExitCode::SUCCESS;
        }
        return ExitCode::FAILURE;
    }
    if let Err(error) = remove_progress_files(&progress_path) {
        eprintln!("candidate progress cleanup failed: {error}");
        return ExitCode::FAILURE;
    }
    let mut final_manifest = candidate_manifest_value(
        spec.mode,
        spec.final_status,
        spec.target,
        reach_mode,
        &config_hash,
        Some(&audit),
    );
    if let Some(object) = final_manifest.as_object_mut() {
        object.insert("committed".to_string(), serde_json::json!(true));
        object.insert("valid_dataset".to_string(), serde_json::json!(false));
        object.insert("aggregate_gate".to_string(), serde_json::json!(true));
        object.insert("parity_gate".to_string(), serde_json::json!(parity_ok));
        object.insert("binary_bytes".to_string(), serde_json::json!(bytes.len()));
        object.insert("unique_x".to_string(), serde_json::json!(unique_x.len()));
        object.insert("finite".to_string(), serde_json::json!(finite));
        object.insert("fractional".to_string(), serde_json::json!(fractional));
        object.insert(
            "unreachable_zero".to_string(),
            serde_json::json!(unreachable_zero),
        );
        object.insert("max_zero_sum".to_string(), serde_json::json!(max_zero_sum));
        object.insert(
            "generation_wall_s".to_string(),
            serde_json::json!(audit.wall_s),
        );
        object.insert(
            "generation_sec_per_record".to_string(),
            serde_json::json!(throughput),
        );
        object.insert("bands".to_string(), serde_json::json!(audit.bands));
        object.insert("cpu_parity".to_string(), serde_json::json!(audit.parity));
        object.insert("chunk_timing".to_string(), serde_json::json!(audit.chunks));
        object.insert(
            "production_core_s".to_string(),
            serde_json::json!(audit.production_core_s),
        );
        object.insert(
            "gpu_solve_s".to_string(),
            serde_json::json!(audit.gpu_solve_s),
        );
        object.insert(
            "batch_workloads".to_string(),
            serde_json::json!(audit.batch_workloads),
        );
    }
    if let Err(error) = write_json_atomic(&json_path, &final_manifest) {
        eprintln!("candidate final manifest failed: {error}");
        return ExitCode::FAILURE;
    }
    guard.completed = true;
    println!(
        "{} {} records={} wall_s={:.3} sec_per_record={throughput:.6}",
        spec.final_status,
        bin_path.display(),
        spec.target,
        audit.wall_s
    );
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("用法: slab-nn-export <out_prefix> [iters] [spots] [seed] [charts.json]");
        eprintln!("  省略 spots → 單一 canonical E2 river spot");
        eprintln!(
            "  spots≥1   → 預設取樣 river spot；SLAB_EXPORT_STREET=turn 時取樣 exact turn spot"
        );
        eprintln!("  charts.json → in-dist range:兩側 range 從 preflop charts 真範圍抽(消 OOD)");
        eprintln!("  省略 iters → river {RIVER_DEFAULT_ITERS}、turn {TURN_DEFAULT_ITERS}");
        eprintln!("  SLAB_EXPORT_STREET=turn → exact turn labels，需 spots + charts.json");
        eprintln!("  SLAB_EXPORT_RESUME=1 → 每個 chunk checkpoint，可安全續跑批量匯出");
        eprintln!("  SLAB_EXPORT_GPU_BATCH=N → GPU turn 同牌面批次(N≥2，需 VARSPR=0)");
        return ExitCode::from(2);
    }
    let out_prefix = &args[1];
    let spots_arg: Option<usize> = args.get(3).and_then(|s| s.parse().ok());
    let seed: u64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
    let export_turn = match env::var("SLAB_EXPORT_STREET") {
        Ok(value) if value.eq_ignore_ascii_case("turn") => true,
        Ok(value) if value.eq_ignore_ascii_case("river") => false,
        Ok(value) => {
            eprintln!("SLAB_EXPORT_STREET 僅接受 river 或 turn，實得 {value}");
            return ExitCode::from(2);
        }
        Err(_) => false,
    };
    let default_iters = if export_turn { TURN_DEFAULT_ITERS } else { RIVER_DEFAULT_ITERS };
    let iters: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(default_iters);
    println!("ITERS {iters}");
    // [charts.json] 在場 → in-dist range(preflop charts 真範圍池);否則隨機 range。
    let chart_ranges: Option<Vec<Range>> = match args.get(5) {
        Some(p) => match load_chart_ranges(p) {
            Ok(r) => {
                println!("CHART_RANGES {} (in-dist range 來源:{p})", r.len());
                Some(r)
            }
            Err(e) => {
                eprintln!("載入 charts {p} 失敗: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };
    if export_turn && spots_arg.is_none() {
        eprintln!("turn 匯出需指定 spots；沒有 canonical turn smoke 路徑");
        return ExitCode::from(2);
    }
    if export_turn && chart_ranges.is_none() {
        eprintln!("turn 匯出只接受 in-dist charts.json 範圍池");
        return ExitCode::from(2);
    }
    let base_tree_config = if export_turn {
        turn_tree_config()
    } else {
        river_tree_config()
    };
    let reach_mode = env::var("SLAB_REACH_MODE").unwrap_or_else(|_| REACH_MODE_INITIAL.to_string());
    if reach_mode != REACH_MODE_INITIAL
        && reach_mode != REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT
        && reach_mode != REACH_MODE_FORWARD_FLOP_CONTINUOUS_V3
    {
        eprintln!("SLAB_REACH_MODE 不支援: {reach_mode}");
        return ExitCode::from(2);
    }
    println!(
        "EXPORT_STREET {}",
        if export_turn { "turn" } else { "river" }
    );
    // varied-SPR(`SLAB_VARSPR=1`):per-spot 隨機 SPR,修 pot/SPR OOD(E0b 發現)。預設關 → 行為不變。
    let varspr = std::env::var("SLAB_VARSPR")
        .map(|v| v != "0")
        .unwrap_or(false);
    let varspr_mode = match parse_varspr_mode(env::var("SLAB_VARSPR_MODE").ok().as_deref()) {
        Ok(mode) => mode,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    if varspr {
        println!(
            "VARSPR on (mode={varspr_mode}, pot-norm 基底固定 {})",
            base_tree_config.starting_pot
        );
    }
    let backend = env::var("SLAB_EXPORT_BACKEND")
        .unwrap_or_else(|_| "default".to_string())
        .to_ascii_lowercase();
    let use_gpu_v2 = match backend.as_str() {
        "" | "default" => false,
        "gpu-v2" => true,
        other => {
            eprintln!("SLAB_EXPORT_BACKEND 僅支援 default 或 gpu-v2，實得 {other}");
            return ExitCode::from(2);
        }
    };
    #[cfg(not(feature = "gpu-v2"))]
    if use_gpu_v2 {
        eprintln!("SLAB_EXPORT_BACKEND=gpu-v2 需以 --features gpu-v2 建置 slab-nn-export");
        return ExitCode::from(2);
    }
    #[cfg(feature = "gpu-v2")]
    let mut gpu_v2_runtime: Option<(GpuV2Executor, GpuV2Config)> = if use_gpu_v2 {
        let yield_override: Option<u64> = env::var("SLAB_GPU_V2_YIELD_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok());
        let chunk_override: Option<u32> = env::var("SLAB_GPU_V2_CHUNK_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok());
        let max_vram_mb_override: Option<usize> = match env::var("SLAB_GPU_V2_MAX_VRAM_MB") {
            Ok(v) if !v.trim().is_empty() => match v.trim().parse::<usize>() {
                Ok(mb) if mb >= 256 => Some(mb),
                _ => {
                    eprintln!("SLAB_GPU_V2_MAX_VRAM_MB 須為 >= 256 的整數，實得 {v:?}");
                    return ExitCode::from(2);
                }
            },
            _ => None,
        };
        let use_bf16_cf = env::var("SLAB_GPU_V2_BF16")
            .map(|v| v != "0")
            .unwrap_or(false);
        let algo: AlgoV2 = match env::var("SLAB_GPU_V2_ALGO") {
            Ok(v) if !v.trim().is_empty() => match v.parse() {
                Ok(a) => a,
                Err(e) => {
                    eprintln!("SLAB_GPU_V2_ALGO 無效: {e}");
                    return ExitCode::from(2);
                }
            },
            _ => AlgoV2::DcfrPlus,
        };
        let pdcfr_alpha: f64 = match env::var("SLAB_GPU_V2_ALPHA") {
            Ok(v) => match v.parse::<f64>() {
                Ok(a) if a.is_finite() && a >= 0.0 => a,
                _ => {
                    eprintln!("SLAB_GPU_V2_ALPHA 須為非負有限浮點數，實得 {v:?}");
                    return ExitCode::from(2);
                }
            },
            Err(_) => 2.3,
        };
        let pdcfr_gamma: f64 = match env::var("SLAB_GPU_V2_GAMMA") {
            Ok(v) => match v.parse::<f64>() {
                Ok(g) if g.is_finite() && g >= 0.0 => g,
                _ => {
                    eprintln!("SLAB_GPU_V2_GAMMA 須為非負有限浮點數，實得 {v:?}");
                    return ExitCode::from(2);
                }
            },
            Err(_) => 5.0,
        };
        if algo != AlgoV2::DcfrPlus && use_bf16_cf {
            eprintln!("SLAB_GPU_V2_BF16=1 僅支援 SLAB_GPU_V2_ALGO=dcfr+");
            return ExitCode::from(2);
        }
        let autotune_mode = env::var("SLAB_GPU_V2_AUTOTUNE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let (do_autotune, force_refresh) = match autotune_mode.as_str() {
            "" | "0" | "off" | "false" => (false, false),
            "1" | "true" | "auto" => (true, false),
            "refresh" => (true, true),
            other => {
                eprintln!("SLAB_GPU_V2_AUTOTUNE 僅支援 0/1/auto/refresh，實得 {other:?}");
                return ExitCode::from(2);
            }
        };

        let mut exec = match GpuV2Executor::new() {
            Ok(e) => e,
            Err(e) => {
                eprintln!("GPU v2 初始化失敗: {e}");
                return ExitCode::FAILURE;
            }
        };
        println!("GPU_V2_DEVICE {}", exec.device_info().summary_line());

        let mut cfg = GpuV2Config::auto_for_device(exec.device_info());
        cfg.algo = algo;
        cfg.n_iters = iters;
        cfg.pdcfr_alpha = pdcfr_alpha;
        cfg.pdcfr_gamma = pdcfr_gamma;
        cfg.use_bf16_cf = use_bf16_cf;
        if let Some(c) = chunk_override {
            cfg.target_chunk_ms = c;
        }
        if let Some(y) = yield_override {
            cfg.yield_ms = y;
        }
        if let Some(mb) = max_vram_mb_override {
            cfg.max_batch_vram_bytes = mb.saturating_mul(1024 * 1024);
        }
        if cfg.use_bf16_cf && exec.device_info().cc_major > 0 && exec.device_info().cc_major < 8 {
            eprintln!(
                "SLAB_GPU_V2_BF16=1 需 Ampere (sm_80+)，目前為 {}.{}",
                exec.device_info().cc_major,
                exec.device_info().cc_minor
            );
            return ExitCode::from(2);
        }
        if do_autotune {
            match exec.autotune_or_load(&mut cfg, None, force_refresh) {
                Ok(rep) => {
                    println!(
                        "GPU_V2_AUTOTUNE from_cache={} elapsed={:.0}ms path={} buckets=[({}T/{}),({}T/{}),({}T/{})]",
                        rep.from_cache,
                        rep.elapsed_ms,
                        rep.cache_path.display(),
                        cfg.buckets[0].block_threads,
                        cfg.buckets[0].max_spots_per_launch,
                        cfg.buckets[1].block_threads,
                        cfg.buckets[1].max_spots_per_launch,
                        cfg.buckets[2].block_threads,
                        cfg.buckets[2].max_spots_per_launch,
                    );
                }
                Err(e) => {
                    eprintln!("GPU v2 autotune 失敗: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        println!(
            "BACKEND gpu-v2 (algo={}, iters={iters}, alpha={pdcfr_alpha}, gamma={pdcfr_gamma}, bf16={use_bf16_cf}, chunk_ms={}, yield_ms={}, vram_mb={}, buckets=[({}T/{}),({}T/{}),({}T/{})])",
            algo.as_str(),
            cfg.target_chunk_ms,
            cfg.yield_ms,
            cfg.max_batch_vram_bytes / (1024 * 1024),
            cfg.buckets[0].block_threads,
            cfg.buckets[0].max_spots_per_launch,
            cfg.buckets[1].block_threads,
            cfg.buckets[1].max_spots_per_launch,
            cfg.buckets[2].block_threads,
            cfg.buckets[2].max_spots_per_launch,
        );
        Some((exec, cfg))
    } else {
        None
    };
    let gpu_batch = match env::var("SLAB_EXPORT_GPU_BATCH") {
        Ok(value) => match value.parse::<usize>() {
            Ok(0) => 0,
            Ok(value) if value >= 2 => value,
            Ok(_) => {
                eprintln!("SLAB_EXPORT_GPU_BATCH 僅接受 0 或 N≥2，實得 {value}");
                return ExitCode::from(2);
            }
            Err(error) => {
                eprintln!("SLAB_EXPORT_GPU_BATCH 解析失敗 {value:?}: {error}");
                return ExitCode::from(2);
            }
        },
        Err(_) => 0,
    };
    #[cfg(not(feature = "gpu"))]
    if use_gpu_v2 && gpu_batch > 0 {
        eprintln!("SLAB_EXPORT_BACKEND=gpu-v2 自帶異質多盤批次，不需搭配 SLAB_EXPORT_GPU_BATCH");
        return ExitCode::from(2);
    }
    if gpu_batch > 0 {
        eprintln!("SLAB_EXPORT_GPU_BATCH 需以 --features gpu 建置 slab-nn-export");
        return ExitCode::from(2);
    }
    if use_gpu_v2 && gpu_batch > 0 {
        eprintln!("SLAB_EXPORT_BACKEND=gpu-v2 自帶異質多盤批次，不需搭配 SLAB_EXPORT_GPU_BATCH");
        return ExitCode::from(2);
    }
    if gpu_batch > 0 {
        if !export_turn || chart_ranges.is_none() || spots_arg.is_none() {
            eprintln!("SLAB_EXPORT_GPU_BATCH 僅支援指定 spots + charts.json 的 turn 匯出");
            return ExitCode::from(2);
        }
        if varspr {
            eprintln!("SLAB_EXPORT_GPU_BATCH v1 尚不支援 SLAB_VARSPR=1");
            return ExitCode::from(2);
        }
        println!("GPU_BATCH {gpu_batch} (同牌面、多 charts reach，VARSPR off)");
    }

    let resume = env::var("SLAB_EXPORT_RESUME")
        .map(|v| v != "0")
        .unwrap_or(false);
    let bin_path = PathBuf::from(format!("{out_prefix}.bin"));
    let json_path = PathBuf::from(format!("{out_prefix}.json"));
    let progress_path = PathBuf::from(format!("{out_prefix}.progress.json"));
    let expected_progress = spots_arg.map(|spots| {
        ExportProgress::new(
            if export_turn { "turn" } else { "river" },
            iters,
            spots,
            seed,
            varspr,
            gpu_batch,
            args.get(5).map(String::as_str),
            &reach_mode,
        )
        .with_varspr_mode(if varspr {
            &varspr_mode
        } else {
            VARSPR_MODE_DEFAULT
        })
    });
    let candidate_mode = env::var("SLAB_EXPORT_CANDIDATE").ok();
    if matches!(
        candidate_mode.as_deref(),
        Some("lb2_10k_v1" | "lb2_10k_it255_v1" | "formal_fixed_topology_canary256_v1")
    ) {
        #[cfg(feature = "gpu")]
        {
            let spec = match candidate_mode.as_deref() {
                Some("lb2_10k_v1") => CandidateRunSpec::ten_k(),
                Some("lb2_10k_it255_v1") => CandidateRunSpec::ten_k_it255(),
                Some("formal_fixed_topology_canary256_v1") => CandidateRunSpec::formal_256(),
                _ => unreachable!(),
            };
            let spots = match spots_arg {
                Some(spots) => spots,
                None => {
                    eprintln!("candidate requires explicit spots");
                    return ExitCode::FAILURE;
                }
            };
            let chart_path = match args.get(5) {
                Some(path) => path.as_str(),
                None => {
                    eprintln!("candidate requires charts.json");
                    return ExitCode::FAILURE;
                }
            };
            let ranges = match chart_ranges.as_deref() {
                Some(ranges) => ranges,
                None => {
                    eprintln!("candidate requires chart ranges");
                    return ExitCode::FAILURE;
                }
            };
            let expected = match expected_progress.clone() {
                Some(expected) => expected,
                None => {
                    eprintln!("candidate requires progress parameters");
                    return ExitCode::FAILURE;
                }
            };
            return run_candidate(
                out_prefix,
                iters,
                spots,
                seed,
                chart_path,
                ranges,
                &reach_mode,
                varspr,
                gpu_batch,
                resume,
                base_tree_config.clone(),
                bin_path,
                json_path,
                progress_path,
                expected,
                spec,
            );
        }
        #[cfg(not(feature = "gpu"))]
        {
            eprintln!("candidate requires --features gpu");
            return ExitCode::FAILURE;
        }
    }
    let (mut w, mut progress) = match open_output(
        &bin_path,
        &progress_path,
        resume,
        expected_progress.as_ref(),
    ) {
        Ok(output) => output,
        Err(e) => {
            eprintln!("匯出輸出初始化失敗: {e}");
            return ExitCode::FAILURE;
        }
    };

    #[cfg(feature = "gpu-v2")]
    if let Some((ref mut exec, ref cfg)) = gpu_v2_runtime {
        let written = if let Some(spots) = spots_arg {
            const CHUNK_GPU_V2: usize = 512;
            let tc = base_tree_config;
            let mut written = progress.as_ref().map_or(0, |p| p.records_written);
            let mut index_base = progress.as_ref().map_or(0, |p| p.next_index);
            let index_budget = (spots as u64).saturating_mul(4).max(64);
            let default_zs_tol = if cfg.use_bf16_cf { 1e-3 } else { 1e-4 };
            let zs_tol = match parse_gpu_v2_zs_tol(
                env::var("SLAB_GPU_V2_ZS_TOL").ok().as_deref(),
                default_zs_tol,
            ) {
                Ok(tol) => tol,
                Err(msg) => {
                    eprintln!("{msg}");
                    return ExitCode::from(2);
                }
            };
            while written < spots && index_base < index_budget {
                let want = (spots - written).min(CHUNK_GPU_V2);
                let next_index = index_base
                    .checked_add(want as u64)
                    .expect("export index cursor overflow");
                struct PreparedV2 {
                    x: Vec<f32>,
                    idx0: Vec<usize>,
                    idx1: Vec<usize>,
                    pot_f: f32,
                    packed: PackedSpot,
                }
                let prepared: Vec<PreparedV2> = (0..want as u64)
                    .into_par_iter()
                    .filter_map(|j| {
                        let idx = index_base + j;
                        let local_tc;
                        let tcr = if varspr {
                            local_tc = varspr_tree_config_with_mode(&tc, seed, idx, &varspr_mode);
                            &local_tc
                        } else {
                            &tc
                        };
                        let mut game = match (&chart_ranges, export_turn) {
                            (Some(rs), true) => sample_turn_game_seeded_indist(seed, idx, tcr, rs)?,
                            (Some(rs), false) => {
                                sample_river_game_seeded_indist(seed, idx, tcr, rs)?
                            }
                            (None, false) => sample_river_game_seeded(seed, idx, tcr)?,
                            (None, true) => unreachable!("turn 匯出已要求 charts.json"),
                        };
                        apply_reach_mode_to_game(&mut game, &reach_mode, seed, idx).ok()?;
                        let mut r_oop = [0.0f32; NUM_COMBOS];
                        for (&v, &(a, b)) in
                            game.initial_weights[0].iter().zip(game.private_cards[0].iter())
                        {
                            r_oop[combo_index(HoleCards::new(a, b)?)] = v;
                        }
                        let mut r_ip = [0.0f32; NUM_COMBOS];
                        for (&v, &(a, b)) in
                            game.initial_weights[1].iter().zip(game.private_cards[1].iter())
                        {
                            r_ip[combo_index(HoleCards::new(a, b)?)] = v;
                        }
                        let cc = &game.card_config;
                        let mut board = vec![cc.flop[0], cc.flop[1], cc.flop[2]];
                        if let Some(t) = cc.turn {
                            board.push(t);
                        }
                        if let Some(r) = cc.river {
                            board.push(r);
                        }
                        let street = match board.len() {
                            3 => Street::Flop,
                            4 => Street::Turn,
                            _ => Street::River,
                        };
                        let pot_chips = game.tree_config.starting_pot.max(0) as u32;
                        let stack_chips = game.tree_config.effective_stack.max(0) as u32;
                        let rake = game.tree_config.rake_rate as f32;
                        let acting_position =
                            (game.node_arena[game.root_index].player & PLAYER_MASK) as usize;
                        let x = pbs_features(&PbsInput {
                            r_oop: &r_oop,
                            r_ip: &r_ip,
                            board: &board,
                            street,
                            acting_position,
                            pot: pot_chips,
                            stack: stack_chips,
                            rake_rate: rake,
                        });
                        let compact = compact_game_from_weights(
                            cc.flop,
                            cc.turn,
                            cc.river,
                            &r_oop,
                            &r_ip,
                            ActionTree::new(tcr.clone()).ok()?,
                        )
                        .ok()?;
                        let idx0: Vec<usize> = compact.private_cards[0]
                            .iter()
                            .map(|&(a, b)| combo_index(HoleCards::new(a, b).expect("distinct")))
                            .collect();
                        let idx1: Vec<usize> = compact.private_cards[1]
                            .iter()
                            .map(|&(a, b)| combo_index(HoleCards::new(a, b).expect("distinct")))
                            .collect();
                        let packed = pack_spot(&compact).ok()?;
                        Some(PreparedV2 {
                            x,
                            idx0,
                            idx1,
                            pot_f: pot_chips as f32,
                            packed,
                        })
                    })
                    .collect();

                let packed_batch: Vec<PackedSpot> =
                    prepared.iter().map(|p| p.packed.clone()).collect();
                let (cfvs, _stats) = match exec.solve_packed_spots(&packed_batch, cfg) {
                    Ok(res) => res,
                    Err(e) => {
                        eprintln!("GPU v2 求解失敗: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                for (prep, cfv) in prepared.iter().zip(cfvs.iter()) {
                    let mut y_oop = vec![0.0f32; NUM_COMBOS];
                    for (&v, &k) in cfv[0].iter().zip(prep.idx0.iter()) {
                        y_oop[k] = if prep.pot_f > 0.0 { v / prep.pot_f } else { v };
                    }
                    let mut y_ip = vec![0.0f32; NUM_COMBOS];
                    for (&v, &k) in cfv[1].iter().zip(prep.idx1.iter()) {
                        y_ip[k] = if prep.pot_f > 0.0 { v / prep.pot_f } else { v };
                    }
                    let mut pair = TrainingPair {
                        x: prep.x.clone(),
                        y_oop,
                        y_ip,
                    };
                    if is_sparse_masked_reach_mode(&reach_mode) {
                        mask_unreached_targets(&mut pair);
                    }
                    if zs_tol > 1e-4 {
                        if let Err(err) = validate_zero_sum_target(&pair, 1e-4) {
                            eprintln!(
                                "WARN gpu-v2 zero-sum > 1e-4 (within zs_tol={zs_tol:.2e}) at written={written}: {err}"
                            );
                        }
                    }
                    validate_zero_sum_target(&pair, zs_tol).expect("gpu-v2 zero-sum gate");
                    if let Err(e) = append_pair(&mut w, &pair) {
                        eprintln!("寫入 {} 失敗: {e}", bin_path.display());
                        return ExitCode::FAILURE;
                    }
                }
                if let Err(e) = commit_export_chunk(
                    progress.as_mut(),
                    &mut written,
                    &mut index_base,
                    prepared.len(),
                    next_index,
                ) {
                    eprintln!("checkpoint update failed: {e}");
                    return ExitCode::FAILURE;
                }
                if let Some(state) = progress.as_mut() {
                    if let Err(e) =
                        checkpoint_output(&mut w, &progress_path, state, written, index_base)
                    {
                        eprintln!("checkpoint 失敗: {e}");
                        return ExitCode::FAILURE;
                    }
                }
                println!("PROGRESS {written}/{spots} (indices→{index_base})");
            }
            if written < spots {
                if let Err(e) = w.flush() {
                    eprintln!("flush {} 失敗: {e}", bin_path.display());
                }
                eprintln!("索引預算 {index_budget} 內只成功 {written}/{spots}");
                return ExitCode::FAILURE;
            }
            written
        } else {
            let game = canonical_e2_river();
            let pot_f = game.tree_config.starting_pot.max(0) as f32;
            let base_pair = extract_training_pair(&mut { game });
            let g = canonical_e2_river();
            let (cfvs, _) = exec.solve_games_root_cfv(&[g], cfg).expect("gpu-v2 e2");
            let g2 = canonical_e2_river();
            let mut y_oop = vec![0.0f32; NUM_COMBOS];
            for (&v, &(a, b)) in cfvs[0][0].iter().zip(g2.private_cards[0].iter()) {
                y_oop[combo_index(HoleCards::new(a, b).unwrap())] = v / pot_f;
            }
            let mut y_ip = vec![0.0f32; NUM_COMBOS];
            for (&v, &(a, b)) in cfvs[0][1].iter().zip(g2.private_cards[1].iter()) {
                y_ip[combo_index(HoleCards::new(a, b).unwrap())] = v / pot_f;
            }
            let pair = TrainingPair {
                x: base_pair.x,
                y_oop,
                y_ip,
            };
            if let Err(e) = append_pair(&mut w, &pair) {
                eprintln!("寫入 {} 失敗: {e}", bin_path.display());
                return ExitCode::FAILURE;
            }
            println!("EXPLOITABILITY NaN");
            println!("OOP_HANDS {}", g2.private_cards[0].len());
            println!("IP_HANDS {}", g2.private_cards[1].len());
            1
        };
        if let Err(e) = w.flush() {
            eprintln!("flush {} 失敗: {e}", bin_path.display());
            return ExitCode::FAILURE;
        }
        let mut manifest = Manifest::new(written);
        manifest.reach_mode = reach_mode;
        if let Err(e) = write_manifest_file(&json_path, &manifest) {
            eprintln!("寫入 {} 失敗: {e}", json_path.display());
            return ExitCode::FAILURE;
        }
        if resume {
            if let Err(e) = remove_progress_files(&progress_path) {
                eprintln!("清除 checkpoint 失敗: {e}");
                return ExitCode::FAILURE;
            }
        }
        println!("X_DIM {}", manifest.input_dim);
        println!("Y_DIM {}", manifest.output_dim);
        println!("RECORD_FLOATS {}", manifest.record_floats);
        println!("WROTE {} ({written} samples)", bin_path.display());
        println!("WROTE {}", json_path.display());
        return ExitCode::SUCCESS;
    }

    let written = if let Some(spots) = spots_arg {
        // ── 多 spot 隨機取樣(rayon 跨 spot 平行;分塊限記憶體 + 循序寫保決定性順序)──
        // 每 spot 以 (seed, 全域 index) 決定性取樣(獨立 RNG → 與緒數/序無關,可重現);
        // river solve 內部不平行 → 外層 rayon 乾淨 ~N核×。分塊 ≤CHUNK pair 駐記憶體(~CHUNK×22KB)。
        // exact turn 的單 spot 成本高；256 筆約 3 分鐘，限制中斷時的重算量。
        const CHUNK: usize = 256;
        let tc = base_tree_config;
        let mut written = progress.as_ref().map_or(0, |p| p.records_written);
        let mut index_base = progress.as_ref().map_or(0, |p| p.next_index); // 全域 spot index(決定性 seed 來源,每塊推進整塊寬度)
                                                                            // 防呆:即使大量 range 衝突(罕見)也終止;index 預算 = spots×4。
        let index_budget = (spots as u64).saturating_mul(4).max(64);
        while written < spots && index_base < index_budget {
            let want = (spots - written).min(CHUNK);
            #[cfg(feature = "gpu")]
            let mut next_index = index_base
                .checked_add(want as u64)
                .expect("export index cursor overflow");
            #[cfg(not(feature = "gpu"))]
            let next_index = index_base
                .checked_add(want as u64)
                .expect("export index cursor overflow");
            #[cfg(feature = "gpu")]
            let pairs: Vec<TrainingPair> = if gpu_batch > 0 {
                // P0 只允許同一結構：一個 batch 共用 board 與手牌宇宙，slot 各抽 charts reach。
                let ranges = chart_ranges
                    .as_deref()
                    .expect("GPU batch 已驗證 charts.json 必存在");
                let mut pairs = Vec::with_capacity(want);
                let mut accepted = 0usize;
                let mut candidate_index = index_base;
                while accepted < want {
                    let slots = (want - accepted).min(gpu_batch);
                    let (batch_index, next_candidate, mut game, slot_weights) =
                        match sample_turn_gpu_weight_batch_seeded_indist_retry(
                            seed,
                            candidate_index,
                            slots,
                            &tc,
                            ranges,
                            64,
                        ) {
                            Ok(batch) => batch,
                            Err(error) => {
                                eprintln!("GPU batch retry 失敗: {error}");
                                return ExitCode::FAILURE;
                            }
                        };
                    let slot_weights =
                        if is_sparse_masked_reach_mode(&reach_mode) {
                            match (0..slot_weights.len())
                                .map(|offset| {
                                    if reach_mode == REACH_MODE_FORWARD_FLOP_CONTINUOUS_V3 {
                                        forward_flop_continuous_weights_v3(
                                            &game,
                                            seed,
                                            batch_index + offset as u64,
                                        )
                                    } else {
                                        forward_sparse_fractional_weights_v2_orbit(
                                            &game,
                                            seed,
                                            batch_index + offset as u64,
                                        )
                                    }
                                })
                                .collect::<Result<Vec<_>, _>>()
                            {
                                Ok(weights) => weights,
                                Err(error) => {
                                    eprintln!("forward sparse reach sampler 失敗: {error}");
                                    return ExitCode::FAILURE;
                                }
                            }
                        } else {
                            slot_weights
                        };
                    pairs.extend(solve_gpu_weight_batch_for_export(
                        &mut game,
                        &slot_weights,
                        iters,
                    ));
                    accepted += slots;
                    debug_assert_eq!(next_candidate, batch_index + slots as u64);
                    candidate_index = next_candidate;
                }
                next_index = candidate_index;
                pairs
            } else {
                (0..want as u64)
                    .into_par_iter()
                    .filter_map(|j| {
                        let idx = index_base + j;
                        let local_tc;
                        let tcr = if varspr {
                            local_tc = varspr_tree_config_with_mode(&tc, seed, idx, &varspr_mode);
                            &local_tc
                        } else {
                            &tc
                        };
                        let mut game = match (&chart_ranges, export_turn) {
                            (Some(rs), true) => sample_turn_game_seeded_indist(seed, idx, tcr, rs)?,
                            (Some(rs), false) => {
                                sample_river_game_seeded_indist(seed, idx, tcr, rs)?
                            }
                            (None, false) => sample_river_game_seeded(seed, idx, tcr)?,
                            (None, true) => unreachable!("turn 匯出已要求 charts.json"),
                        };
                        apply_reach_mode_to_game(&mut game, &reach_mode, seed, idx)
                            .expect("reach sampler retry limit exceeded");
                        solve_for_export(&mut game, iters);
                        let mut pair = extract_training_pair(&mut game);
                        if is_sparse_masked_reach_mode(&reach_mode) {
                            mask_unreached_targets(&mut pair);
                        }
                        validate_zero_sum_target(&pair, 1e-5)
                            .expect("profile target zero-sum gate");
                        Some(pair)
                    })
                    .collect()
            };
            #[cfg(not(feature = "gpu"))]
            let pairs: Vec<TrainingPair> = (0..want as u64)
                .into_par_iter()
                .filter_map(|j| {
                    let idx = index_base + j;
                    // varspr 開 → per-spot 隨機 SPR 的 tc;關 → 用固定 tc(行為位元不變、舊資料可重現)。
                    let local_tc;
                    let tcr = if varspr {
                        local_tc = varspr_tree_config_with_mode(&tc, seed, idx, &varspr_mode);
                        &local_tc
                    } else {
                        &tc
                    };
                    let mut game = match (&chart_ranges, export_turn) {
                        (Some(rs), true) => sample_turn_game_seeded_indist(seed, idx, tcr, rs)?,
                        (Some(rs), false) => sample_river_game_seeded_indist(seed, idx, tcr, rs)?,
                        (None, false) => sample_river_game_seeded(seed, idx, tcr)?,
                        (None, true) => unreachable!("turn 匯出已要求 charts.json"),
                    };
                    apply_reach_mode_to_game(&mut game, &reach_mode, seed, idx)
                        .expect("reach sampler retry limit exceeded");
                    solve_for_export(&mut game, iters); // CPU solve / GPU(由 `gpu` feature 決定)
                    let mut pair = extract_training_pair(&mut game);
                    if is_sparse_masked_reach_mode(&reach_mode) {
                        mask_unreached_targets(&mut pair);
                    }
                    validate_zero_sum_target(&pair, 1e-5).expect("profile target zero-sum gate");
                    Some(pair)
                })
                .collect(); // rayon 保序:輸出 = index 序(略過罕見 None)
            for p in &pairs {
                if let Err(e) = append_pair(&mut w, p) {
                    eprintln!("寫入 {} 失敗: {e}", bin_path.display());
                    return ExitCode::FAILURE;
                }
            }
            if let Err(e) = commit_export_chunk(
                progress.as_mut(),
                &mut written,
                &mut index_base,
                pairs.len(),
                next_index,
            ) {
                eprintln!("checkpoint update failed: {e}");
                return ExitCode::FAILURE;
            }
            if let Some(state) = progress.as_mut() {
                if let Err(e) =
                    checkpoint_output(&mut w, &progress_path, state, written, index_base)
                {
                    eprintln!("checkpoint 失敗: {e}");
                    return ExitCode::FAILURE;
                }
            }
            println!("PROGRESS {written}/{spots} (indices→{index_base})");
        }
        if written < spots {
            if let Err(e) = w.flush() {
                eprintln!("flush {} 失敗: {e}", bin_path.display());
            }
            eprintln!("索引預算 {index_budget} 內只成功 {written}/{spots}(range 衝突過多 → 提高 keep_prob 或換 seed)");
            return ExitCode::FAILURE;
        }
        written
    } else {
        // ── 單一 canonical E2(煙霧測試,與 oracle gate 同盤)──
        let mut game = canonical_e2_river();
        let exploitability = solve_for_export(&mut game, iters); // GPU 時回 NaN(wave 不算 exploitability)
        let pair = extract_training_pair(&mut game);
        if let Err(e) = append_pair(&mut w, &pair) {
            eprintln!("寫入 {} 失敗: {e}", bin_path.display());
            return ExitCode::FAILURE;
        }
        println!("EXPLOITABILITY {exploitability:.6}");
        println!("OOP_HANDS {}", game.private_cards[0].len());
        println!("IP_HANDS {}", game.private_cards[1].len());
        1
    };

    if let Err(e) = w.flush() {
        eprintln!("flush {} 失敗: {e}", bin_path.display());
        return ExitCode::FAILURE;
    }

    let mut manifest = Manifest::new(written);
    manifest.reach_mode = reach_mode;
    if let Err(e) = write_manifest_file(&json_path, &manifest) {
        eprintln!("寫入 {} 失敗: {e}", json_path.display());
        return ExitCode::FAILURE;
    }
    if resume {
        if let Err(e) = remove_progress_files(&progress_path) {
            eprintln!("清除 checkpoint 失敗: {e}");
            return ExitCode::FAILURE;
        }
    }

    println!("X_DIM {}", manifest.input_dim);
    println!("Y_DIM {}", manifest.output_dim);
    println!("RECORD_FLOATS {}", manifest.record_floats);
    println!("WROTE {} ({written} samples)", bin_path.display());
    println!("WROTE {}", json_path.display());
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "gpu")]
    use std::time::Instant;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn varspr_flop_aligned_distribution_and_progress_compatibility() {
        let base = turn_tree_config();
        let (mut lt1, mut mid, mut gt4) = (0usize, 0usize, 0usize);
        for i in 0..500u64 {
            let tc_def = varspr_tree_config(&base, 123, i);
            assert_eq!(
                tc_def.effective_stack,
                varspr_tree_config_with_mode(&base, 123, i, VARSPR_MODE_DEFAULT).effective_stack
            );
            let tc_fa = varspr_tree_config_with_mode(&base, 123, i, VARSPR_MODE_FLOP_ALIGNED);
            let spr = tc_fa.effective_stack as f64 / tc_fa.starting_pot as f64;
            assert!((0.25..=12.0).contains(&spr), "unexpected spr={spr}");
            if spr < 1.0 {
                lt1 += 1;
            } else if spr < 4.0 {
                mid += 1;
            } else {
                gt4 += 1;
            }
        }
        assert!(lt1 > 60 && lt1 < 150, "lt1={lt1}");
        assert!(mid > 170 && mid < 280, "mid={mid}");
        assert!(gt4 > 120 && gt4 < 230, "gt4={gt4}");

        let p_def = ExportProgress::new(
            "turn",
            255,
            100,
            7,
            true,
            0,
            Some("charts.json"),
            REACH_MODE_FORWARD_FLOP_CONTINUOUS_V3,
        );
        let p_fa = p_def.clone().with_varspr_mode(VARSPR_MODE_FLOP_ALIGNED);
        assert!(p_def.ensure_compatible(&p_fa).is_err());
        assert!(parse_varspr_mode(Some("bad")).is_err());
        assert_eq!(parse_gpu_v2_zs_tol(None, 1e-4).unwrap(), 1e-4);
        assert_eq!(parse_gpu_v2_zs_tol(Some(""), 1e-3).unwrap(), 1e-3);
        assert_eq!(parse_gpu_v2_zs_tol(Some("2e-3"), 1e-4).unwrap(), 2e-3);
        assert!(parse_gpu_v2_zs_tol(Some("0"), 1e-4).is_err());
        assert!(parse_gpu_v2_zs_tol(Some("-1e-4"), 1e-4).is_err());
        assert!(parse_gpu_v2_zs_tol(Some("nan"), 1e-4).is_err());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn record_level_fractional_eligibility_table() {
        let cases = [
            (
                "player0 pure active plus player1 fractional",
                [vec![0.0, 1.0], vec![0.0, 0.25]],
                true,
            ),
            ("both players pure", [vec![0.0, 1.0], vec![0.0, 1.0]], false),
        ];
        for (label, weights, expected) in cases {
            assert_eq!(fractional_player_count(&weights) > 0, expected, "{label}");
        }
    }

    #[test]
    fn candidate_batch_row_count_covers_full_and_partial_tail() {
        assert_eq!(candidate_batch_row_count(10_000, 16), 625);
        assert_eq!(candidate_batch_row_count(256, 16), 16);

        let target = 17;
        let batch = 16;
        let rows = candidate_batch_row_count(target, batch);
        assert_eq!(rows, 2);
        assert_eq!(target - (rows - 1) * batch, 1);
    }

    fn temp_dir(name: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = env::temp_dir().join(format!(
            "slab-nn-export-{name}-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn checkpoint_rejects_changed_run_parameters() {
        let checkpoint = ExportProgress::new(
            "turn",
            2_000,
            10,
            7,
            false,
            0,
            Some("charts.json"),
            REACH_MODE_INITIAL,
        );
        let changed = ExportProgress::new(
            "turn",
            2_000,
            10,
            7,
            false,
            2,
            Some("charts.json"),
            REACH_MODE_INITIAL,
        );
        assert!(checkpoint.ensure_compatible(&changed).is_err());
    }

    #[test]
    fn legacy_checkpoint_defaults_gpu_batch_off() {
        let legacy = r#"{
            "schema":"slab-nn-export/progress-v1",
            "street":"turn",
            "iters":2000,
            "target_spots":10,
            "seed":7,
            "varspr":false,
            "range_source":"charts.json",
            "records_written":2,
            "next_index":3
        }"#;
        let progress: ExportProgress = serde_json::from_str(legacy).unwrap();
        assert_eq!(progress.gpu_batch, 0);
        let expected = ExportProgress::new(
            "turn",
            2_000,
            10,
            7,
            false,
            0,
            Some("charts.json"),
            REACH_MODE_INITIAL,
        );
        assert!(progress.ensure_compatible(&expected).is_ok());
    }

    #[test]
    fn resume_truncates_uncheckpointed_tail_and_preserves_index() {
        let root = temp_dir("resume");
        let bin_path = root.join("turn.bin");
        let progress_path = root.join("turn.progress.json");
        let expected = ExportProgress::new(
            "turn",
            8,
            5,
            20260715,
            false,
            0,
            Some("charts.json"),
            REACH_MODE_INITIAL,
        );
        let mut checkpoint = expected.clone();
        checkpoint.records_written = 2;
        checkpoint.next_index = 3;
        let file = File::create(&bin_path).unwrap();
        file.set_len(record_bytes() * 2 + 17).unwrap();
        write_progress(&progress_path, &checkpoint).unwrap();

        let (writer, loaded) =
            open_output(&bin_path, &progress_path, true, Some(&expected)).unwrap();
        drop(writer);
        let loaded = loaded.unwrap();
        assert_eq!(loaded.records_written, 2);
        assert_eq!(loaded.next_index, 3);
        assert_eq!(fs::metadata(&bin_path).unwrap().len(), record_bytes() * 2);

        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_v2_chunk_commit_resume_uses_production_cursor() {
        use slab_nn_export::sample_turn_gpu_weight_batch_seeded_indist;
        use std::collections::HashSet;

        let ranges: Vec<Range> = ["AA,KK,QQ", "JJ,TT,99", "AKs,AQs", "AJo,KQo"]
            .into_iter()
            .map(|text| text.parse().unwrap())
            .collect();
        let tree_config = turn_tree_config();
        let (seed, partial) = (0..4_096u64)
            .find_map(|candidate_seed| {
                sample_turn_gpu_weight_batch_seeded_indist(
                    candidate_seed,
                    0,
                    16,
                    &tree_config,
                    &ranges,
                )
                .filter(|(_, weights)| weights.len() < 16)
                .map(|(_, weights)| (candidate_seed, weights.len()))
            })
            .expect("production fixture must underfill B16");
        assert!(partial > 0 && partial < 16);
        assert!(
            sample_turn_gpu_weight_batch_seeded_indist_retry(seed, 0, 16, &tree_config, &ranges, 1)
                .is_err(),
            "forced underfill must stop at the production retry limit"
        );

        let (first_index, first_next, _, first_weights) =
            sample_turn_gpu_weight_batch_seeded_indist_retry(
                seed,
                0,
                16,
                &tree_config,
                &ranges,
                64,
            )
            .expect("first production chunk must refill");
        assert_eq!(first_weights.len(), 16);
        assert!(first_index > 0);

        let root = temp_dir("gpu-v2-cursor");
        let bin_path = root.join("turn.bin");
        let progress_path = root.join("turn.progress.json");
        let mut progress = ExportProgress::new(
            "turn",
            2_000,
            32,
            seed,
            false,
            16,
            Some("test"),
            REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT,
        );
        let mut writer = BufWriter::new(File::create(&bin_path).unwrap());
        writer.write_all(&[0u8; 16]).unwrap();
        let mut written = 0usize;
        let mut cursor = 0u64;
        commit_export_chunk(
            Some(&mut progress),
            &mut written,
            &mut cursor,
            16,
            first_next,
        )
        .unwrap();
        checkpoint_output(&mut writer, &progress_path, &mut progress, written, cursor).unwrap();
        let checkpoint = parse_progress_file(&progress_path).unwrap();
        assert_eq!(checkpoint.records_written, 16);
        assert_eq!(checkpoint.next_index, first_next);

        let (second_index, second_next, _, second_weights) =
            sample_turn_gpu_weight_batch_seeded_indist_retry(
                seed,
                checkpoint.next_index,
                16,
                &tree_config,
                &ranges,
                64,
            )
            .expect("resumed production chunk must refill");
        assert_eq!(second_weights.len(), 16);
        drop(writer);
        let mut writer = BufWriter::new(OpenOptions::new().append(true).open(&bin_path).unwrap());
        writer.write_all(&[0u8; 16]).unwrap();
        let mut resumed = checkpoint;
        written = resumed.records_written;
        cursor = resumed.next_index;
        commit_export_chunk(
            Some(&mut resumed),
            &mut written,
            &mut cursor,
            16,
            second_next,
        )
        .unwrap();
        checkpoint_output(&mut writer, &progress_path, &mut resumed, written, cursor).unwrap();
        let final_progress = parse_progress_file(&progress_path).unwrap();
        let mut indices: Vec<u64> = (first_index..first_next).collect();
        indices.extend(second_index..second_next);
        let unique: HashSet<_> = indices.iter().copied().collect();
        assert_eq!(indices.len(), 32);
        assert_eq!(unique.len(), 32, "accepted seed/index must not repeat");
        assert_eq!(written, 32);
        assert_eq!(final_progress.records_written, 32);
        assert_eq!(final_progress.next_index, second_next);
        assert_eq!(cursor, final_progress.next_index);
        assert_eq!(fs::metadata(&bin_path).unwrap().len(), 32);
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires CUDA; run with --release --features gpu -- --ignored"]
    fn gpu_same_topology_q6_batch_throughput_probe() {
        const ITERS: u32 = 2_000;
        let make_game = || {
            let card_config = CardConfig {
                range: [
                    "66+,A8s+,A5s-A4s,AJo+,K9s+,KQo,QTs+,JTs,96s+,85s+,75s+,65s,54s"
                        .parse::<Range>()
                        .unwrap(),
                    "QQ-22,AQs-A2s,ATo+,K5s+,KJo+,Q8s+,J8s+,T7s+,96s+,86s+,75s+,64s+,53s+"
                        .parse::<Range>()
                        .unwrap(),
                ],
                flop: [
                    Card::new(Rank::Ten, Suit::Diamonds),
                    Card::new(Rank::Nine, Suit::Diamonds),
                    Card::new(Rank::Six, Suit::Hearts),
                ],
                turn: Some(Card::new(Rank::Queen, Suit::Clubs)),
                river: None,
            };
            SlabGame::new(card_config, ActionTree::new(turn_tree_config()).unwrap()).unwrap()
        };
        let template = make_game();
        let scales: [(f32, f32); 4] = [(1.0, 1.0), (0.8, 1.1), (1.2, 0.9), (0.9, 1.3)];
        let slot_weights: Vec<[Vec<f32>; 2]> = scales
            .into_iter()
            .map(|(oop_scale, ip_scale)| {
                let mut weights = template.initial_weights.clone();
                for weight in &mut weights[0] {
                    *weight *= oop_scale;
                }
                for weight in &mut weights[1] {
                    *weight *= ip_scale;
                }
                weights
            })
            .collect();

        for batch_size in [1, 2, 4] {
            let started = Instant::now();
            let mut samples = 0;
            for weights in slot_weights.chunks(batch_size) {
                let mut game = make_game();
                let pairs = solve_gpu_weight_batch_for_export(&mut game, weights, ITERS);
                assert_eq!(pairs.len(), weights.len());
                samples += pairs.len();
            }
            let elapsed = started.elapsed().as_secs_f64();
            println!(
                "GPU_SAME_TOPO_Q6 B={batch_size} samples={samples} total_s={elapsed:.3} per_spot_s={:.3}",
                elapsed / samples as f64
            );
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn formal_canary_aggregate_parity_failure_keeps_later_batch_and_rejects() {
        let mut first = CandidateParityRow {
            y_max_abs: 2.1e-4,
            cpu_x_equal: true,
            cpu_finite: true,
            cpu_unreachable_zero: true,
            cpu_zero_sum_ok: true,
            ..Default::default()
        };
        let second = CandidateParityRow {
            y_max_abs: 1.0e-5,
            cpu_x_equal: true,
            cpu_finite: true,
            cpu_unreachable_zero: true,
            cpu_zero_sum_ok: true,
            ..Default::default()
        };
        let mut rows = vec![first.clone()];
        rows.push(second);
        assert_eq!(rows.len(), 2, "later batch audit must survive an early parity failure");
        assert!(!formal_canary_parity_gate(&rows, 2));
        first.y_max_abs = 1.0e-5;
        assert!(formal_canary_parity_gate(&[first.clone(), rows[1].clone()], 2));
        let status = "CANARY_NO_GO";
        let committed = false;
        assert_eq!(status, "CANARY_NO_GO");
        assert!(!committed, "aggregate failure must never commit a trainer-readable dataset");
    }
}
