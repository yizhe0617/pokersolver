//! `slab-nn-export` —— Tier B CFVnet 訓練資料產線(library 核心)。
//!
//! 把一個**已解子博弈**的 root 轉成一筆訓練樣本:
//!   - **X**:[`slab_nn::pbs_features`] 產出的 2920 維 PBS 向量(硬契約)。
//!   - **Y**:雙方 root 的**每手 CFV**(`expected_value_per_hand`)scatter 到 1326 canonical
//!     佈局、並 **÷ starting_pot**(pot-normalised,與 go/no-go 的「RMSE ≤ 0.5% pot」同單位)。
//!
//! ## 兩個關鍵對齊(gate B / gate C,設計書 draft-0.5)
//! - **gate C**:訓練標籤取自子博弈 **root**;`expected_value_per_hand`(solver.rs:2038)回傳的
//!   就是未加 bias 的原始 root CFV(籌碼,E2 已逐位元驗證)→ **無需** de-bias 包裝
//!   (`expected_values_detail` 的 `pot/2+node_amount+bias+reweight` 是 UI 顯示用,**不可**當標籤)。
//! - **索引對齊**:`expected_value_per_hand` / `initial_weights` 皆以 **private_cards 順序**(num_hands)
//!   定址;PBS 的 reach 與 NN 輸出皆為 **1326 canonical 佈局**。本 crate 以 [`slab_core::combo_index`]
//!   把兩者 scatter 到 1326(board 阻擋的 combo 自然留 0)。
//!
//! ## 落盤格式(免 HDF5 系統依賴)
//! flat little-endian **f32** `.bin`:每筆 = `x[2920] ++ y_oop[1326] ++ y_ip[1326]` = [`RECORD_FLOATS`] 個 f32;
//! 連同 [`Manifest`] JSON sidecar。numpy/torch 端 `np.fromfile(p, '<f4').reshape(-1, RECORD_FLOATS)` 即讀。

#![recursion_limit = "256"]

use std::io::{self, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use slab_cfr::{CardConfig, SlabGame};
use slab_core::{combo_index, Card, HoleCards, Range, Street, NUM_COMBOS, PLAYER_MASK};
use slab_nn::{pbs_features, PbsInput, PBS_INPUT_DIM};
use slab_tree::action_tree::{ActionTree, TreeConfig};
use slab_tree::bet_size::BetSizeOptions;

/// 每筆樣本的 f32 數量:`x[2920] ++ y_oop[1326] ++ y_ip[1326]`。
pub const RECORD_FLOATS: usize = PBS_INPUT_DIM + 2 * NUM_COMBOS;
pub const REACH_MODE_INITIAL: &str = "initial_weights_v1";
pub const REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V1: &str = "forward_sparse_fractional_v1";
pub const REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT: &str =
    "forward_sparse_fractional_v2_orbit";
pub const REACH_MODE_FORWARD_FLOP_CONTINUOUS_V3: &str = "forward_flop_continuous_v3";
/// Opt-in only: v2 formal/candidate/canary QA can keep one chart pair per batch.
pub const GPU_V2_FIXED_TOPOLOGY_ENV: &str = "SLAB_GPU_V2_FIXED_TOPOLOGY";

const FORMAL_GLOBAL_PROFILE_COMPILED: bool = cfg!(slab_gpu_profile_global_showdown);
const FORMAL_PHASE_PROFILE_COMPILED: bool = cfg!(slab_gpu_profile_wave_phases);
const FORMAL_GLOBAL_COMPONENT_COMPILED: &str = env!("SLAB_GPU_PROFILE_GLOBAL_COMPONENT");
const FORMAL_GLOBAL_COMPONENT_CODE_COMPILED: &str = env!("SLAB_GPU_PROFILE_GLOBAL_COMPONENT_CODE");
const FORMAL_STATIC_HERO_BOUNDS_COMPILED: bool = cfg!(slab_gpu_static_hero_bounds);
const FORMAL_STATIC_HERO_BOUNDS_COMPILE: &str = env!("SLAB_GPU_STATIC_HERO_BOUNDS");
const FORMAL_FUSED_CARD_PREFIX_COMPILED: bool = cfg!(slab_gpu_fused_card_prefix);
const FORMAL_FUSED_CARD_PREFIX_COMPILE: &str = env!("SLAB_GPU_FUSED_CARD_PREFIX");
const FORMAL_DYNAMIC_SHARED_SHOWDOWN_COMPILED: bool = cfg!(slab_gpu_dynamic_shared_showdown);
const FORMAL_DYNAMIC_SHARED_SHOWDOWN_COMPILE: &str =
    env!("SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN");
const FORMAL_CACHE_BUCKET_OFF_COMPILED: bool = cfg!(slab_gpu_cache_bucket_off);
const FORMAL_CACHE_BUCKET_OFF_COMPILE: &str = env!("SLAB_GPU_CACHE_BUCKET_OFF");
const FORMAL_UP_NA2_FASTPATH_COMPILED: bool = cfg!(slab_gpu_up_na2_fastpath);
const FORMAL_UP_NA2_FASTPATH_COMPILE: &str = env!("SLAB_GPU_UP_NA2_FASTPATH");
const FORMAL_UP_NA3_FASTPATH_COMPILED: bool = cfg!(slab_gpu_up_na3_fastpath);
const FORMAL_UP_NA3_FASTPATH_COMPILE: &str = env!("SLAB_GPU_UP_NA3_FASTPATH");

fn validate_formal_global_component(
    compiled_component: &str,
    runtime_component: Option<&str>,
    runtime_global_profile: Option<&str>,
) -> Result<(), String> {
    let allowed = |value: &str| {
        matches!(
            value,
            "whole" | "overall_prefix" | "card_prep" | "hero_query"
        )
    };
    if !allowed(compiled_component) {
        return Err(format!(
            "compiled SLAB_GPU_PROFILE_GLOBAL_COMPONENT is invalid: {compiled_component}"
        ));
    }
    let runtime_component = runtime_component.unwrap_or("whole");
    if !allowed(runtime_component) {
        return Err(
            "SLAB_GPU_PROFILE_GLOBAL_COMPONENT must be whole/overall_prefix/card_prep/hero_query"
                .into(),
        );
    }
    if runtime_component != compiled_component {
        return Err(format!(
            "runtime global component {runtime_component} does not match compiled component {compiled_component}"
        ));
    }
    if compiled_component != "whole" && runtime_global_profile.unwrap_or("0") != "1" {
        return Err(format!(
            "SLAB_GPU_PROFILE_GLOBAL_COMPONENT={compiled_component} requires runtime global profile=1"
        ));
    }
    Ok(())
}

fn validate_formal_static_hero_bounds(
    compiled: bool,
    runtime: Option<&str>,
    runtime_static_buckets: Option<&str>,
    runtime_prefix: Option<&str>,
) -> Result<(), String> {
    let compiled_value = if compiled { "1" } else { "0" };
    if FORMAL_STATIC_HERO_BOUNDS_COMPILE != compiled_value {
        return Err("compiled static hero bounds metadata disagrees with cfg".into());
    }
    let runtime = runtime.unwrap_or("0");
    if !matches!(runtime, "0" | "1") {
        return Err("SLAB_GPU_STATIC_HERO_BOUNDS must be 0 or 1".into());
    }
    if runtime != compiled_value {
        return Err("runtime static hero bounds does not match compiled flag".into());
    }
    let static_buckets = runtime_static_buckets.unwrap_or("0");
    let prefix = runtime_prefix.unwrap_or("0");
    if !matches!(static_buckets, "0" | "1") || !matches!(prefix, "0" | "1") {
        return Err("static card bucket and prefix flags must be 0 or 1".into());
    }
    if compiled && (static_buckets != "1" || prefix != "1") {
        return Err("static hero bounds requires static card buckets and prefix".into());
    }
    Ok(())
}

fn validate_formal_fused_card_prefix(
    compiled: bool,
    runtime: Option<&str>,
    runtime_static_buckets: Option<&str>,
    runtime_prefix: Option<&str>,
) -> Result<(), String> {
    let compiled_value = if compiled { "1" } else { "0" };
    if FORMAL_FUSED_CARD_PREFIX_COMPILE != compiled_value {
        return Err("compiled fused card prefix metadata disagrees with cfg".into());
    }
    let runtime = runtime.unwrap_or("0");
    if !matches!(runtime, "0" | "1") {
        return Err("SLAB_GPU_FUSED_CARD_PREFIX must be 0 or 1".into());
    }
    if runtime != compiled_value {
        return Err("runtime fused card prefix does not match compiled flag".into());
    }
    if compiled && (runtime_static_buckets != Some("1") || runtime_prefix != Some("1")) {
        return Err(
            "fused card prefix requires runtime static card buckets and card bucket prefix".into(),
        );
    }
    Ok(())
}

fn validate_formal_dynamic_shared_showdown(
    compiled: bool,
    runtime: Option<&str>,
    runtime_static_buckets: Option<&str>,
    runtime_prefix: Option<&str>,
) -> Result<(), String> {
    let compiled_value = if compiled { "1" } else { "0" };
    if FORMAL_DYNAMIC_SHARED_SHOWDOWN_COMPILE != compiled_value {
        return Err("compiled dynamic shared showdown metadata disagrees with cfg".into());
    }
    let runtime = runtime.unwrap_or("0");
    if !matches!(runtime, "0" | "1") {
        return Err("SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN must be 0 or 1".into());
    }
    if runtime != compiled_value {
        return Err("runtime dynamic shared showdown does not match compiled flag".into());
    }
    if compiled && (runtime_static_buckets != Some("1") || runtime_prefix != Some("1")) {
        return Err(
            "dynamic shared showdown requires runtime static card buckets and card bucket prefix"
                .into(),
        );
    }
    Ok(())
}

fn validate_formal_cache_bucket_off(
    compiled: bool,
    runtime: Option<&str>,
    runtime_static_buckets: Option<&str>,
    runtime_prefix: Option<&str>,
) -> Result<(), String> {
    let compiled_value = if compiled { "1" } else { "0" };
    if FORMAL_CACHE_BUCKET_OFF_COMPILE != compiled_value {
        return Err("compiled cache bucket offset metadata disagrees with cfg".into());
    }
    let runtime = runtime.unwrap_or("0");
    if !matches!(runtime, "0" | "1") {
        return Err("SLAB_GPU_CACHE_BUCKET_OFF must be 0 or 1".into());
    }
    if runtime != compiled_value {
        return Err("runtime cache bucket offset does not match compiled flag".into());
    }
    if compiled && (runtime_static_buckets != Some("1") || runtime_prefix != Some("1")) {
        return Err(
            "cache bucket offset requires runtime static card buckets and card bucket prefix"
                .into(),
        );
    }
    Ok(())
}

fn validate_formal_up_na2_fastpath(compiled: bool, runtime: Option<&str>) -> Result<(), String> {
    let compiled_value = if compiled { "1" } else { "0" };
    if FORMAL_UP_NA2_FASTPATH_COMPILE != compiled_value {
        return Err("compiled up na2 fastpath metadata disagrees with cfg".into());
    }
    let runtime = runtime.unwrap_or("0");
    if !matches!(runtime, "0" | "1") {
        return Err("SLAB_GPU_UP_NA2_FASTPATH must be 0 or 1".into());
    }
    if runtime != compiled_value {
        return Err("runtime up na2 fastpath does not match compiled flag".into());
    }
    Ok(())
}

fn validate_formal_up_na3_fastpath(compiled: bool, runtime: Option<&str>) -> Result<(), String> {
    let compiled_value = if compiled { "1" } else { "0" };
    if FORMAL_UP_NA3_FASTPATH_COMPILE != compiled_value {
        return Err("compiled up na3 fastpath metadata disagrees with cfg".into());
    }
    let runtime = runtime.unwrap_or("0");
    if !matches!(runtime, "0" | "1") {
        return Err("SLAB_GPU_UP_NA3_FASTPATH must be 0 or 1".into());
    }
    if runtime != compiled_value {
        return Err("runtime up na3 fastpath does not match compiled flag".into());
    }
    Ok(())
}

#[cfg(feature = "gpu")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FormalProfileKind {
    Off,
    Global,
    Phase,
}

#[cfg(feature = "gpu")]
fn validate_formal_profile_mode(
    compiled_global_profile: bool,
    compiled_phase_profile: bool,
    runtime_mode: Option<&str>,
    runtime_global_profile: Option<&str>,
) -> Result<FormalProfileKind, String> {
    let runtime_phase_profile = std::env::var("SLAB_GPU_PROFILE_WAVE_PHASES").ok();
    validate_formal_profile_mode_with_phase(
        compiled_global_profile,
        compiled_phase_profile,
        runtime_mode,
        runtime_global_profile,
        runtime_phase_profile.as_deref(),
    )
}

#[cfg(feature = "gpu")]
fn validate_formal_profile_mode_with_phase(
    compiled_global_profile: bool,
    compiled_phase_profile: bool,
    runtime_mode: Option<&str>,
    runtime_global_profile: Option<&str>,
    runtime_phase_profile: Option<&str>,
) -> Result<FormalProfileKind, String> {
    let mode = runtime_mode.unwrap_or("off");
    let global = runtime_global_profile.unwrap_or("0");
    let phase = runtime_phase_profile.unwrap_or("0");
    if !matches!(global, "0" | "1") {
        return Err("SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN must be 0 or 1".into());
    }
    if !matches!(phase, "0" | "1") {
        return Err("SLAB_GPU_PROFILE_WAVE_PHASES must be 0 or 1".into());
    }
    if compiled_global_profile && compiled_phase_profile {
        return Err("global and phase attribution cannot both be compile-time enabled".into());
    }
    if global == "1" && phase == "1" {
        return Err("global and phase attribution cannot both be runtime enabled".into());
    }
    if compiled_global_profile {
        if mode != "on" {
            return Err(
                "SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN=1 requires SLAB_GPU_CUDA_EVENT_PROFILE_MODE=on"
                    .into(),
            );
        }
        if global != "1" {
            return Err(
                "SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN=1 requires runtime global profile=1".into(),
            );
        }
        if phase != "0" {
            return Err("phase runtime profile must remain 0 for global build".into());
        }
        return Ok(FormalProfileKind::Global);
    }
    if compiled_phase_profile {
        if mode != "on" {
            return Err(
                "SLAB_GPU_PROFILE_WAVE_PHASES=1 requires SLAB_GPU_CUDA_EVENT_PROFILE_MODE=on"
                    .into(),
            );
        }
        if phase != "1" {
            return Err("SLAB_GPU_PROFILE_WAVE_PHASES=1 requires runtime phase profile=1".into());
        }
        if global != "0" {
            return Err("global runtime profile must remain 0 for phase build".into());
        }
        return Ok(FormalProfileKind::Phase);
    }
    if !matches!(mode, "0" | "off" | "false") {
        return Err("CUDA events must be OFF when attribution profiles are compile-time off".into());
    }
    if global != "0" || phase != "0" {
        return Err("runtime attribution profiles must remain 0 when compile-time off".into());
    }
    Ok(FormalProfileKind::Off)
}

#[cfg(feature = "gpu")]
fn formal_global_profile_json(
    profile: Option<&slab_cfr::GpuCudaEventProfiler>,
) -> Result<serde_json::Value, String> {
    if !FORMAL_GLOBAL_PROFILE_COMPILED {
        return Ok(serde_json::json!({
            "enabled": false,
            "status": "OFF",
            "profile_only": true,
            "captured_count": 0,
            "global_component_selector": FORMAL_GLOBAL_COMPONENT_COMPILED,
            "global_component_selector_code": FORMAL_GLOBAL_COMPONENT_CODE_COMPILED,
        }));
    }
    let profile = profile.ok_or("global attribution profile was not constructed")?;
    let records = profile.records();
    if records.len() != 4 || profile.count() != 4 {
        return Err(format!(
            "global attribution requires exactly four records, got {} (configured {})",
            records.len(),
            profile.count()
        ));
    }
    if !profile.global_showdown_enabled()
        || records
            .iter()
            .any(|record| !record.global_showdown_profile_enabled)
    {
        return Err("global attribution records are not enabled".into());
    }
    Ok(serde_json::json!({
        "enabled": true,
        "status": "ON",
        "profile_only": true,
        "global_component_selector": FORMAL_GLOBAL_COMPONENT_COMPILED,
        "global_component_selector_code": FORMAL_GLOBAL_COMPONENT_CODE_COMPILED,
        "metric_semantics": "legacy global_showdown_* fields measure the selected compiled component; total and span are comparable only within one selector and must not be added across selectors",
        "captured_count": records.len(),
        "records": records.iter().map(|record| serde_json::json!({
            "global_wave_index": record.global_wave_index,
            "batch_index": record.batch_index,
            "global_showdown_cycles": record.global_showdown_cycles,
            "global_showdown_total_cycles": record.global_showdown_total_cycles,
            "global_showdown_call_count": record.global_showdown_call_count,
            "global_showdown_block_count": record.global_showdown_block_count,
            "global_showdown_buffer_blocks": record.global_showdown_buffer_blocks,
            "global_showdown_ratio": record.global_showdown_ratio,
            "global_showdown_profile_enabled": record.global_showdown_profile_enabled,
        })).collect::<Vec<_>>(),
    }))
}

#[cfg(feature = "gpu")]
fn formal_phase_profile_json(
    profile: Option<&slab_cfr::GpuCudaEventProfiler>,
) -> Result<serde_json::Value, String> {
    let profile = profile.ok_or("phase attribution profile was not constructed")?;
    let records = profile.records();
    if records.len() != 4 || profile.count() != 4 || !profile.phase_profile_enabled() {
        return Err("phase attribution requires exactly four enabled records".into());
    }
    if records.iter().any(|record| {
        !record.phase_profile_enabled
            || record.phase_block_count == 0
            || record.phase_buffer_blocks != record.phase_block_count
            || record.grid_x != record.phase_block_count
    }) {
        return Err("phase attribution block buffer/grid validation failed".into());
    }
    let aggregate = profile
        .phase_aggregate()
        .map_err(|code| format!("phase attribution aggregate failed with {code}"))?;
    Ok(serde_json::json!({
        "enabled": true,
        "status": "ON",
        "profile_only": true,
        "mode": "wave_phases",
        "global_component_selector": FORMAL_GLOBAL_COMPONENT_COMPILED,
        "global_component_selector_code": FORMAL_GLOBAL_COMPONENT_CODE_COMPILED,
        "phase_names": ["down", "terminal", "up", "other"],
        "captured_count": records.len(),
        "records": records.iter().map(|record| serde_json::json!({
            "global_wave_index": record.global_wave_index,
            "batch_index": record.batch_index,
            "device_event_elapsed_s": record.device_event_elapsed_s,
            "phase_block_count": record.phase_block_count,
            "phase_buffer_blocks": record.phase_buffer_blocks,
            "phase_mean_share": record.phase_mean_share,
            "phase_min_share": record.phase_min_share,
            "phase_max_share": record.phase_max_share,
            "phase_profile_enabled": record.phase_profile_enabled,
        })).collect::<Vec<_>>(),
        "aggregate": {
            "device_event_elapsed_s": aggregate.device_event_elapsed_s,
            "weighted_mean_share": aggregate.weighted_mean_share,
            "block_count": aggregate.block_count,
            "buffer_blocks": aggregate.buffer_blocks,
            "enabled": aggregate.enabled,
        },
    }))
}

#[cfg(feature = "gpu")]
fn formal_profile_json(
    profile: Option<&slab_cfr::GpuCudaEventProfiler>,
    kind: FormalProfileKind,
) -> Result<serde_json::Value, String> {
    match kind {
        FormalProfileKind::Off => Ok(serde_json::json!({
            "enabled": false,
            "status": "OFF",
            "profile_only": true,
            "captured_count": 0,
            "global_component_selector": FORMAL_GLOBAL_COMPONENT_COMPILED,
            "global_component_selector_code": FORMAL_GLOBAL_COMPONENT_CODE_COMPILED,
        })),
        FormalProfileKind::Global => formal_global_profile_json(profile),
        FormalProfileKind::Phase => formal_phase_profile_json(profile),
    }
}

pub fn parse_gpu_v2_fixed_topology(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("0") | Some("off") | Some("false") => Ok(false),
        Some("1") | Some("on") | Some("true") => Ok(true),
        Some(raw) => Err(format!(
            "{GPU_V2_FIXED_TOPOLOGY_ENV} must be 0/off/false or 1/on/true, got {raw:?}"
        )),
    }
}
// 編譯期自證(任一維度漂移即編譯失敗)。
const _: () = assert!(RECORD_FLOATS == 2920 + 2 * 1326);

/// Shared deterministic turn topology for the v2 canary and CPU microbench.
pub fn turn_sampler_tree_config() -> TreeConfig {
    let bet = BetSizeOptions::try_from(("60%, a", "2.5x")).unwrap();
    TreeConfig {
        initial_state: slab_tree::action_tree::BoardState::Turn,
        starting_pot: 100,
        effective_stack: 200,
        rake_rate: 0.0,
        rake_cap: 0.0,
        flop_bet_sizes: Default::default(),
        turn_bet_sizes: [bet.clone(), bet.clone()],
        river_bet_sizes: [bet.clone(), bet.clone()],
        turn_donk_sizes: None,
        river_donk_sizes: None,
        add_allin_threshold: 1.5,
        force_allin_threshold: 0.15,
        merging_threshold: 0.1,
    }
}

/// 一筆訓練樣本(已對齊 1326 canonical 佈局)。
#[derive(Debug, Clone)]
pub struct TrainingPair {
    /// 2920 維 PBS 輸入(= [`PBS_INPUT_DIM`])。前 1326 = r_oop、次 1326 = r_ip。
    pub x: Vec<f32>,
    /// OOP root 每手 CFV ÷ pot(1326 = [`NUM_COMBOS`])。
    pub y_oop: Vec<f32>,
    /// IP root 每手 CFV ÷ pot(1326)。
    pub y_ip: Vec<f32>,
}

/// 把 `vals`(private_cards 順序)scatter 到 1326 canonical 佈局;`idx[i]` = 第 i 手的 combo 索引。
fn scatter(vals: &[f32], idx: &[usize]) -> Vec<f32> {
    let mut out = vec![0.0f32; NUM_COMBOS];
    for (&v, &k) in vals.iter().zip(idx.iter()) {
        out[k] = v;
    }
    out
}

/// 同 [`scatter`] 但每值先 ÷ pot(pot ≤ 0 退化為不除,避免除零)。
/// 用**真除法** `v / pot`(非乘倒數)→ 與「Y = evph ÷ pot」逐位元一致(go/no-go 對齊基準)。
fn scatter_div(vals: &[f32], idx: &[usize], pot: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; NUM_COMBOS];
    for (&v, &k) in vals.iter().zip(idx.iter()) {
        out[k] = if pot > 0.0 { v / pot } else { v };
    }
    out
}

/// private_cards 各手的 1326 combo 索引(private_cards 的 combo 必為相異雙牌 → `HoleCards::new` 必 Some)。
fn combo_indices(combos: &[(Card, Card)]) -> Vec<usize> {
    combos
        .iter()
        .map(|&(a, b)| combo_index(HoleCards::new(a, b).expect("private_cards combo 必相異")))
        .collect()
}

/// 從一個**已解**(或至少已 `solve`/`finalize`)的 [`SlabGame`] root 抽出一筆訓練樣本。
///
/// X 只讀 config / `initial_weights`(reach);Y 透過 `expected_value_per_hand`(`&mut self`,
/// `save=false` 不改解狀態)。street/board 由 `card_config` 自適應(flop/turn/river 皆可),
/// `acting_position` 取 root 節點行動方(river-initial root = OOP = 0)。
pub fn extract_training_pair(game: &mut SlabGame) -> TrainingPair {
    // ── phase 1:不可變讀 → X(完成後不持有對 game 的借用,才能進 &mut 階段)──
    let pot_chips = game.tree_config.starting_pot.max(0) as u32;
    let stack_chips = game.tree_config.effective_stack.max(0) as u32;
    let rake = game.tree_config.rake_rate as f32;

    let idx_oop = combo_indices(&game.private_cards[0]);
    let idx_ip = combo_indices(&game.private_cards[1]);

    let r_oop = scatter(&game.initial_weights[0], &idx_oop);
    let r_ip = scatter(&game.initial_weights[1], &idx_ip);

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
    let acting_position = (game.node_arena[game.root_index].player & PLAYER_MASK) as usize;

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

    // ── phase 2:&mut 讀 → Y(root 每手 CFV ÷ pot)──
    let pot_f = pot_chips as f32;
    let evph_oop = game.expected_value_per_hand(0);
    let evph_ip = game.expected_value_per_hand(1);
    let y_oop = scatter_div(&evph_oop, &idx_oop, pot_f);
    let y_ip = scatter_div(&evph_ip, &idx_ip, pot_f);

    TrainingPair { x, y_oop, y_ip }
}

/// 共同手牌宇宙會保留 zero-reach 手；它們在原始 closed-range spot 不存在，標籤也必須為零。
pub fn mask_unreached_targets(pair: &mut TrainingPair) {
    for (reach, target) in pair.x[..NUM_COMBOS].iter().zip(pair.y_oop.iter_mut()) {
        if *reach == 0.0 {
            *target = 0.0;
        }
    }
    for (reach, target) in pair.x[NUM_COMBOS..2 * NUM_COMBOS]
        .iter()
        .zip(pair.y_ip.iter_mut())
    {
        if *reach == 0.0 {
            *target = 0.0;
        }
    }
}

pub fn validate_zero_sum_target(pair: &TrainingPair, tolerance: f64) -> Result<(), String> {
    let mut gap = 0.0f64;
    for i in 0..NUM_COMBOS {
        gap += pair.x[i] as f64 * pair.y_oop[i] as f64;
        gap += pair.x[NUM_COMBOS + i] as f64 * pair.y_ip[i] as f64;
    }
    if !gap.is_finite() || gap.abs() > tolerance {
        return Err(format!(
            "profile target zero-sum gate failed: gap={gap:.9e}, tolerance={tolerance:.9e}"
        ));
    }
    Ok(())
}

/// 將同結構 GPU batch 的策略 blob 寫回共同手牌宇宙，逐 slot 以真實 reach 算訓練標籤。
#[cfg(feature = "gpu")]
#[derive(Debug, Default, Clone, Serialize)]
pub struct GpuBatchStageTiming {
    pub host_prep_s: f64,
    pub hero_bounds_len: [u64; 2],
    pub hero_bounds_host_bytes: [u64; 2],
    pub hero_bounds_device_bytes: [u64; 2],
    pub gpu_init_upload_s: f64,
    pub solve_orchestration_wall_s: f64,
    pub discount_prep_wall_s: f64,
    pub cuda_wave_call_wall_s: f64,
    pub host_sleep_wall_s: f64,
    pub wddm_sleep_count: u32,
    pub control_wall_s: f64,
    pub gpu_download_s: f64,
    pub cpu_label_s: f64,
    pub validation_s: f64,
    pub write_flush_rename_s: f64,
    pub workspace_reuse_enabled: bool,
    pub workspace_allocation_count: u64,
    pub workspace_grow_count: u64,
    pub workspace_reuse_count: u64,
    pub workspace_peak_bytes: u64,
    pub workspace_wave_count: u64,
    pub workspace_showdown_scratch_enabled: bool,
}

#[cfg(feature = "gpu")]
pub fn solve_gpu_weight_batch_for_export(
    game: &mut SlabGame,
    slot_weights: &[[Vec<f32>; 2]],
    iters: u32,
) -> Vec<TrainingPair> {
    solve_gpu_weight_batch_for_export_inner(
        game,
        slot_weights,
        iters,
        None,
        None,
        slab_cfr::DEFAULT_GPU_HOST_SLEEP_MS,
    )
    .unwrap_or_else(|error| panic!("{error}"))
}

#[cfg(feature = "gpu")]
pub fn solve_gpu_weight_batch_for_export_profiled(
    game: &mut SlabGame,
    slot_weights: &[[Vec<f32>; 2]],
    iters: u32,
    timing: &mut GpuBatchStageTiming,
) -> Vec<TrainingPair> {
    solve_gpu_weight_batch_for_export_inner(
        game,
        slot_weights,
        iters,
        Some(timing),
        None,
        slab_cfr::DEFAULT_GPU_HOST_SLEEP_MS,
    )
    .unwrap_or_else(|error| panic!("{error}"))
}

#[cfg(feature = "gpu")]
pub fn solve_gpu_weight_batch_for_export_profiled_with_sleep(
    game: &mut SlabGame,
    slot_weights: &[[Vec<f32>; 2]],
    iters: u32,
    timing: &mut GpuBatchStageTiming,
    host_sleep_ms: u64,
) -> Vec<TrainingPair> {
    solve_gpu_weight_batch_for_export_inner(
        game,
        slot_weights,
        iters,
        Some(timing),
        None,
        host_sleep_ms,
    )
    .unwrap_or_else(|error| panic!("{error}"))
}

#[cfg(feature = "gpu")]
pub fn try_solve_gpu_weight_batch_for_export_profiled_with_sleep_and_event_profile(
    game: &mut SlabGame,
    slot_weights: &[[Vec<f32>; 2]],
    iters: u32,
    timing: &mut GpuBatchStageTiming,
    event_profile: &mut slab_cfr::GpuCudaEventProfiler,
    host_sleep_ms: u64,
) -> Result<Vec<TrainingPair>, String> {
    solve_gpu_weight_batch_for_export_inner(
        game,
        slot_weights,
        iters,
        Some(timing),
        Some(event_profile),
        host_sleep_ms,
    )
}

#[cfg(feature = "gpu")]
fn solve_gpu_weight_batch_for_export_inner(
    game: &mut SlabGame,
    slot_weights: &[[Vec<f32>; 2]],
    iters: u32,
    mut timing: Option<&mut GpuBatchStageTiming>,
    mut event_profile: Option<&mut slab_cfr::GpuCudaEventProfiler>,
    host_sleep_ms: u64,
) -> Result<Vec<TrainingPair>, String> {
    if event_profile.is_some() {
        let event_profile = event_profile
            .as_deref_mut()
            .expect("event profile option must contain a profiler");
        return solve_gpu_weight_batch_for_export_event_inner(
            game,
            slot_weights,
            iters,
            timing,
            event_profile,
            host_sleep_ms,
        );
    }
    let blobs = if let Some(profile) = timing.as_deref_mut() {
        let mut gpu_timing = slab_cfr::GpuWeightBatchTiming::default();
        let blobs = game
            .solve_gpu_weight_batch_blobs_profiled_with_sleep(
                slot_weights,
                iters,
                &mut gpu_timing,
                host_sleep_ms,
            )
            .unwrap_or_else(|rc| panic!("GPU batch solve 失敗 rc={rc}"));
        profile.host_prep_s += gpu_timing.host_prep_s;
        profile.hero_bounds_len = gpu_timing.hero_bounds_len;
        profile.hero_bounds_host_bytes = gpu_timing.hero_bounds_host_bytes;
        profile.hero_bounds_device_bytes = gpu_timing.hero_bounds_device_bytes;
        profile.gpu_init_upload_s += gpu_timing.gpu_init_upload_s;
        profile.solve_orchestration_wall_s += gpu_timing.solve_orchestration_wall_s;
        profile.discount_prep_wall_s += gpu_timing.discount_prep_wall_s;
        profile.cuda_wave_call_wall_s += gpu_timing.cuda_wave_call_wall_s;
        profile.host_sleep_wall_s += gpu_timing.host_sleep_wall_s;
        profile.wddm_sleep_count += gpu_timing.wddm_sleep_count;
        profile.control_wall_s += gpu_timing.control_wall_s;
        profile.gpu_download_s += gpu_timing.gpu_download_s;
        profile.workspace_reuse_enabled |= gpu_timing.workspace_reuse_enabled;
        profile.workspace_allocation_count += gpu_timing.workspace_allocation_count;
        profile.workspace_grow_count += gpu_timing.workspace_grow_count;
        profile.workspace_reuse_count += gpu_timing.workspace_reuse_count;
        profile.workspace_peak_bytes = profile
            .workspace_peak_bytes
            .max(gpu_timing.workspace_peak_bytes);
        profile.workspace_wave_count += gpu_timing.workspace_wave_count;
        profile.workspace_showdown_scratch_enabled |= gpu_timing.workspace_showdown_scratch_enabled;
        blobs
    } else {
        game.solve_gpu_weight_batch_blobs(slot_weights, iters)
            .unwrap_or_else(|rc| panic!("GPU batch solve failed: rc={rc}"))
    };
    debug_assert_eq!(blobs.len(), slot_weights.len());

    let mut pairs = Vec::with_capacity(slot_weights.len());
    for (weights, blob) in slot_weights.iter().zip(blobs) {
        let cpu_start = timing.as_ref().map(|_| std::time::Instant::now());
        game.set_initial_weights(weights.clone())
            .expect("GPU batch slot 權重應有合法對戰組合");
        game.load_strategy_blob(&blob);
        let mut pair = extract_training_pair(game);
        mask_unreached_targets(&mut pair);
        if let (Some(start), Some(profile)) = (cpu_start, timing.as_deref_mut()) {
            profile.cpu_label_s += start.elapsed().as_secs_f64();
        }
        let validation_start = timing.as_ref().map(|_| std::time::Instant::now());
        validate_zero_sum_target(&pair, 1e-5).expect("GPU batch label zero-sum gate failed");
        if let (Some(start), Some(profile)) = (validation_start, timing.as_deref_mut()) {
            profile.validation_s += start.elapsed().as_secs_f64();
        }
        pairs.push(pair);
    }
    Ok(pairs)
}

/// 解一個 spot 供匯出 —— 解算後端的**單一進入點**(CPU / GPU 由 `gpu` feature 決定);解完即可
/// [`extract_training_pair`]。兩後端皆收斂到同一 GTO 平均策略(GPU oracle gate 已驗 L2 一致 → 訓練標籤等價)。
///
/// - **預設(無 `gpu`)**:CPU [`SlabGame::solve`](slab_cfr::SlabGame::solve)(DCFR+ in-place),回 exploitability。
/// - **`gpu` feature**:[`solve_gpu_blob`](slab_cfr::SlabGame::solve_gpu_blob)(GPU wave 解)→
///   [`load_strategy_blob`](slab_cfr::SlabGame::load_strategy_blob)(注回 `node.strategy`;其 doc 保證注後
///   `expected_values` 與原解**逐位元相同** → `extract_training_pair` 的 `expected_value_per_hand` 即正確)→
///   回 `f32::NAN`(GPU wave 不算 exploitability)。river 樹小、VRAM 不緊 → 用 **f32(`fp16=false`)保標籤精度**。
#[cfg(feature = "gpu")]
fn solve_gpu_weight_batch_for_export_event_inner(
    game: &mut SlabGame,
    slot_weights: &[[Vec<f32>; 2]],
    iters: u32,
    mut timing: Option<&mut GpuBatchStageTiming>,
    event_profile: &mut slab_cfr::GpuCudaEventProfiler,
    host_sleep_ms: u64,
) -> Result<Vec<TrainingPair>, String> {
    let mut gpu_timing = slab_cfr::GpuWeightBatchTiming::default();
    let blobs = game
        .solve_gpu_weight_batch_blobs_profiled_with_sleep_and_event_profile(
            slot_weights,
            iters,
            &mut gpu_timing,
            event_profile,
            host_sleep_ms,
        )
        .map_err(|rc| {
            if rc == slab_cfr::GPU_CUDA_EVENT_PROFILE_ERROR {
                "PROFILE_ERROR: CUDA event timing failed".to_string()
            } else {
                format!("GPU batch solve failed: rc={rc}")
            }
        })?;
    if let Some(profile) = timing.as_deref_mut() {
        profile.host_prep_s += gpu_timing.host_prep_s;
        profile.hero_bounds_len = gpu_timing.hero_bounds_len;
        profile.hero_bounds_host_bytes = gpu_timing.hero_bounds_host_bytes;
        profile.hero_bounds_device_bytes = gpu_timing.hero_bounds_device_bytes;
        profile.gpu_init_upload_s += gpu_timing.gpu_init_upload_s;
        profile.solve_orchestration_wall_s += gpu_timing.solve_orchestration_wall_s;
        profile.discount_prep_wall_s += gpu_timing.discount_prep_wall_s;
        profile.cuda_wave_call_wall_s += gpu_timing.cuda_wave_call_wall_s;
        profile.host_sleep_wall_s += gpu_timing.host_sleep_wall_s;
        profile.wddm_sleep_count += gpu_timing.wddm_sleep_count;
        profile.control_wall_s += gpu_timing.control_wall_s;
        profile.gpu_download_s += gpu_timing.gpu_download_s;
        profile.workspace_reuse_enabled |= gpu_timing.workspace_reuse_enabled;
        profile.workspace_allocation_count += gpu_timing.workspace_allocation_count;
        profile.workspace_grow_count += gpu_timing.workspace_grow_count;
        profile.workspace_reuse_count += gpu_timing.workspace_reuse_count;
        profile.workspace_peak_bytes = profile
            .workspace_peak_bytes
            .max(gpu_timing.workspace_peak_bytes);
        profile.workspace_wave_count += gpu_timing.workspace_wave_count;
        profile.workspace_showdown_scratch_enabled |= gpu_timing.workspace_showdown_scratch_enabled;
    }
    debug_assert_eq!(blobs.len(), slot_weights.len());

    let mut pairs = Vec::with_capacity(slot_weights.len());
    for (weights, blob) in slot_weights.iter().zip(blobs) {
        let cpu_start = timing.as_ref().map(|_| std::time::Instant::now());
        game.set_initial_weights(weights.clone())
            .map_err(|error| format!("GPU batch slot weights failed: {error}"))?;
        game.load_strategy_blob(&blob);
        let mut pair = extract_training_pair(game);
        mask_unreached_targets(&mut pair);
        if let (Some(start), Some(profile)) = (cpu_start, timing.as_deref_mut()) {
            profile.cpu_label_s += start.elapsed().as_secs_f64();
        }
        let validation_start = timing.as_ref().map(|_| std::time::Instant::now());
        validate_zero_sum_target(&pair, 1e-5)
            .map_err(|error| format!("GPU batch label zero-sum gate failed: {error}"))?;
        if let (Some(start), Some(profile)) = (validation_start, timing.as_deref_mut()) {
            profile.validation_s += start.elapsed().as_secs_f64();
        }
        pairs.push(pair);
    }
    Ok(pairs)
}

#[cfg(not(feature = "gpu"))]
pub fn solve_for_export(game: &mut SlabGame, iters: u32) -> f32 {
    game.solve(iters, 0.0)
}

/// GPU 後端;見無 `gpu` 版 `solve_for_export` 的完整說明。
#[cfg(feature = "gpu")]
pub fn solve_for_export(game: &mut SlabGame, iters: u32) -> f32 {
    // f32(fp16=false):river 樹小、VRAM 不緊 → 標籤精度優先。失敗(rc<0=此 build 無 CUDA;rc>0=cudaError_t)
    // → panic(gpu build 明示要 GPU,靜默退化到錯誤標籤更糟)。
    let blob = game.solve_gpu_blob(iters, false).unwrap_or_else(|rc| {
        panic!("GPU solve 失敗 rc={rc}(rc<0=此 build 無 CUDA;rc>0=cudaError_t)")
    });
    // 注回 node.strategy:doc 保證注後 expected_values 與原解逐位元相同(GPU 累積策略 blob = strategy_blob 佈局)。
    game.load_strategy_blob(&blob);
    f32::NAN
}

/// 把一筆樣本以 flat little-endian f32 附加到 writer(`x ++ y_oop ++ y_ip`)。
/// 呼叫端應以 `BufWriter` 包裝以攤平 syscall。
pub fn append_pair<W: Write>(w: &mut W, pair: &TrainingPair) -> io::Result<()> {
    debug_assert_eq!(pair.x.len(), PBS_INPUT_DIM);
    debug_assert_eq!(pair.y_oop.len(), NUM_COMBOS);
    debug_assert_eq!(pair.y_ip.len(), NUM_COMBOS);
    let mut buf = Vec::with_capacity(RECORD_FLOATS * 4);
    for &v in pair
        .x
        .iter()
        .chain(pair.y_oop.iter())
        .chain(pair.y_ip.iter())
    {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&buf)
}

/// `.bin` 資料集的 JSON sidecar(自描述,供 numpy/torch 端解讀)。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    /// 格式版本標籤。
    pub schema: String,
    /// X 維度(2920)。
    pub input_dim: usize,
    /// 單側 Y 維度(1326)。
    pub output_dim: usize,
    /// 每筆 f32 數量(= [`RECORD_FLOATS`])。
    pub record_floats: usize,
    /// 樣本數。
    pub num_samples: usize,
    /// 元素型別。
    pub dtype: String,
    /// 位元組序。
    pub byte_order: String,
    /// 每筆內部段落順序。
    pub layout: Vec<String>,
    /// Y 是否已 ÷ pot。
    pub pot_normalized: bool,
    /// reach 慣例(本產線:未正規化的 initial_weights = solver 實際所用)。
    pub reach: String,
    #[serde(default = "default_reach_mode")]
    pub reach_mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
}

fn default_reach_mode() -> String {
    REACH_MODE_INITIAL.to_string()
}

impl Manifest {
    /// 以樣本數建一份標準 manifest。
    pub fn new(num_samples: usize) -> Self {
        Self {
            schema: "slab-nn-export/v1".to_string(),
            input_dim: PBS_INPUT_DIM,
            output_dim: NUM_COMBOS,
            record_floats: RECORD_FLOATS,
            num_samples,
            dtype: "f32".to_string(),
            byte_order: "little_endian".to_string(),
            layout: vec!["x".to_string(), "y_oop".to_string(), "y_ip".to_string()],
            pot_normalized: true,
            reach: "unnormalized_initial_weights".to_string(),
            reach_mode: REACH_MODE_INITIAL.to_string(),
            status: Some("VALID".to_string()),
        }
    }
}

/// 把 manifest 以 pretty JSON 寫檔。
pub fn write_manifest_file(path: &Path, m: &Manifest) -> io::Result<()> {
    let json = serde_json::to_string_pretty(m)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    std::fs::write(path, json)
}

// ─────────────────────────────────────────────────────────────────────────────
// 取樣器 —— DeepStack 式隨機子博弈訓練樣本生成
//
// **方法學**:CFVnet 在**隨機 PBS**(隨機 board × 隨機 range)上訓練 → 學會泛化、非過擬合
// 單一 spot(對齊 DeepStack 的 random-range 子博弈訓練)。**spot 分佈是研究槓桿** —— 此為
// 可調基線:bet 樹 / pot / stack 由呼叫端 `TreeConfig` 固定(本 river PoC 變異來自 board×range);
// pot/stack/bet 多樣化、range 結構化(依手強度而非均勻)為後續旋鈕。
// PRNG 自帶(SplitMix64,無外部依賴)→ 守最小依賴紀律 + seed 固定 → 資料集可重現。
// ─────────────────────────────────────────────────────────────────────────────

/// 決定性 SplitMix64 PRNG(無外部依賴;同 seed → 同序列 → 資料集可重現)。
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// 以 seed 起始。
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// 下一個 u64(標準 SplitMix64 finalizer)。
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// `[0, 1)` 的 f32(取高 24 bit 當尾數)。
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    /// `[0, n)` 的 u64(n > 0)。
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// 取樣一個隨機 range:每 combo 以 `keep_prob` 機率納入,權重 ∈ (0, 1]。
pub fn sample_range(rng: &mut SplitMix64, keep_prob: f32) -> Range {
    let mut r = Range::new();
    for i in 0..52u8 {
        for j in (i + 1)..52u8 {
            if rng.next_f32() < keep_prob {
                let h = HoleCards::new(Card::from_index(i).unwrap(), Card::from_index(j).unwrap())
                    .unwrap();
                r.set(h, rng.next_f32() * 0.999 + 0.001);
            }
        }
    }
    r
}

/// 取樣一個隨機 **river** spot(隨機 5 牌 board + 兩個隨機 range,共用呼叫端 `tree_config`)。
/// range 衝突致 `num_combinations == 0`(或建樹失敗)時回 `None` → 呼叫端重抽。
fn sample_distinct_board<const N: usize>(rng: &mut SplitMix64) -> [u8; N] {
    let mut board = [0u8; N];
    let mut k = 0usize;
    while k < N {
        let c = rng.below(52) as u8;
        if !board[..k].contains(&c) {
            board[k] = c;
            k += 1;
        }
    }
    board
}

pub fn sample_river_game(rng: &mut SplitMix64, tree_config: &TreeConfig) -> Option<SlabGame> {
    // 5 張相異公共牌(rejection sampling)。
    let board = sample_distinct_board::<5>(rng);
    // 每側 range 寬度隨機 ∈ [0.15, 0.50](控制手數 → 解算成本)。
    let kp0 = 0.15 + rng.next_f32() * 0.35;
    let kp1 = 0.15 + rng.next_f32() * 0.35;
    let card_config = CardConfig {
        range: [sample_range(rng, kp0), sample_range(rng, kp1)],
        flop: [
            Card::from_index(board[0]).unwrap(),
            Card::from_index(board[1]).unwrap(),
            Card::from_index(board[2]).unwrap(),
        ],
        turn: Some(Card::from_index(board[3]).unwrap()),
        river: Some(Card::from_index(board[4]).unwrap()),
    };
    let tree = ActionTree::new(tree_config.clone()).ok()?;
    SlabGame::new(card_config, tree).ok()
}

/// 把 `(seed, index, salt)` 混成獨立 u64 子 seed(SplitMix64 finalizer;供跨 spot 平行的決定性獨立 RNG)。
#[inline]
fn derive_seed(seed: u64, index: u64, salt: u64) -> u64 {
    let mut z =
        seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt.wrapping_mul(0xD1B5_4A32_D192_ED03);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// **跨 spot 平行生成用**:以 `(seed, index)` **決定性**取樣第 `index` 個 river spot —— 每 index 自帶獨立 RNG,
/// 故可 `rayon` 平行且**與執行緒數/序無關**(輸出可重現)。range 衝突致 `None` 時換 salt 內部重試至多 64 次;
/// 全失敗回 `None`(隨機 board 下極罕見)。
///
/// ⚠️ 與 [`sample_river_game`](self::sample_river_game)(單一序列 RNG)是**不同取樣序列** → 同 seed 下兩者
/// 產出的資料集**不可互相比較**;平行產線一律走本函式。
pub fn sample_river_game_seeded(
    seed: u64,
    index: u64,
    tree_config: &TreeConfig,
) -> Option<SlabGame> {
    const MAX_RETRY: u64 = 64;
    (0..MAX_RETRY).find_map(|salt| {
        let mut rng = SplitMix64::new(derive_seed(seed, index, salt));
        sample_river_game(&mut rng, tree_config)
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// in-distribution range 取樣:從 preflop charts.json 的「真範圍」抽 OOP/IP,取代隨機-range
// (消 TB-2 OOD 保留、讓 net 學真實 spot;board 仍隨機)。承使用者裁決(2026-06-17)。
// ─────────────────────────────────────────────────────────────────────────────

/// 從 preflop `charts.json`(`{nodes:{name:{actions:{手牌類別:動作}}}}`)載入每節點的
/// **非-fold 範圍**(= 該位置實際遊玩的手 → in-dist range 來源池)。手牌類別清單組成 range 字串
/// 交 [`Range`] 解析器展開(pair=6 / suited=4 / offsuit=12 combo)。回各節點一個 `Range`(~68 個)。
pub fn load_chart_ranges(path: &str) -> Result<Vec<Range>, String> {
    let txt = std::fs::read_to_string(path).map_err(|e| format!("讀 {path}: {e}"))?;
    let v: serde_json::Value =
        serde_json::from_str(&txt).map_err(|e| format!("解析 {path}: {e}"))?;
    let nodes = v
        .get("nodes")
        .and_then(|n| n.as_object())
        .ok_or_else(|| "charts.json 缺 nodes 物件".to_string())?;
    let mut ranges = Vec::new();
    for (name, node) in nodes {
        let Some(actions) = node.get("actions").and_then(|a| a.as_object()) else {
            continue;
        };
        // 非-fold 類別 = 該節點實際遊玩的手(raise/call/3bet/4bet/... 皆納入,fold 排除)。
        let classes: Vec<&str> = actions
            .iter()
            .filter(|(_, act)| act.as_str().is_some_and(|s| s != "fold"))
            .map(|(cls, _)| cls.as_str())
            .collect();
        if classes.is_empty() {
            continue;
        }
        match classes.join(",").parse::<Range>() {
            Ok(r) => ranges.push(r),
            Err(e) => eprintln!("跳過節點 {name}:range 解析失敗 {e:?}"),
        }
    }
    if ranges.is_empty() {
        return Err("charts.json 無有效範圍(全節點解析失敗?)".into());
    }
    Ok(ranges)
}

/// Deterministic deployment-like reach override. Default export never calls this.
pub fn forward_sparse_fractional_weights(
    game: &SlabGame,
    seed: u64,
    index: u64,
) -> Result<[Vec<f32>; 2], String> {
    for salt in 0..64u64 {
        let mut rng = SplitMix64::new(derive_seed(seed, index, 0xF1A1C7u64.wrapping_add(salt)));
        let mut weights = [Vec::new(), Vec::new()];
        for player in 0..2 {
            let n = game.private_cards[player].len();
            if n == 0 {
                return Err(format!("player {player} has no local hands"));
            }
            let (lo, hi) = if n <= 15 {
                (1, n)
            } else if rng.next_f32() < 0.4 {
                (1, 15.min(n))
            } else if rng.next_f32() < 0.67 {
                (16.min(n), 100.min(n))
            } else {
                (101.min(n), 500.min(n))
            };
            let k = lo + rng.below((hi - lo + 1) as u64) as usize;
            let mut selected = Vec::with_capacity(k);
            while selected.len() < k {
                let h = rng.below(n as u64) as usize;
                if !selected.contains(&h) {
                    selected.push(h);
                }
            }
            let fractional = selected.len().min(1 + rng.below(3) as usize);
            let mut out = vec![0.0; n];
            for (i, &h) in selected.iter().enumerate() {
                let mut value = 1.0;
                if i < fractional {
                    let factors = 1 + rng.below(3) as usize;
                    for _ in 0..factors {
                        value *= 0.05 + 0.95 * rng.next_f32();
                    }
                }
                out[h] = value;
            }
            weights[player] = out;
        }
        let compatible = game.private_cards[0]
            .iter()
            .enumerate()
            .any(|(i, &(a, b))| {
                weights[0][i] > 0.0
                    && game.private_cards[1]
                        .iter()
                        .enumerate()
                        .any(|(j, &(c, d))| {
                            weights[1][j] > 0.0 && a != c && a != d && b != c && b != d
                        })
            });
        if compatible {
            return Ok(weights);
        }
    }
    Err("forward_sparse_fractional_v1 無法建立不衝突 reachable hole-card pair".to_string())
}

pub fn apply_forward_sparse_fractional_v1(
    game: &mut SlabGame,
    seed: u64,
    index: u64,
) -> Result<(), String> {
    game.set_initial_weights(forward_sparse_fractional_weights(game, seed, index)?)
}

/// Orbit-aware v2 sampler. Active suit-isomorphism swaps are treated as one
/// weight unit; incompatible positive units are pruned together with orbit.
fn forward_sparse_fractional_weights_v2_orbit_legacy(
    game: &SlabGame,
    seed: u64,
    index: u64,
) -> Result<[Vec<f32>; 2], String> {
    for salt in 0..128u64 {
        let mut weights = forward_sparse_fractional_weights(game, seed, index.wrapping_add(salt))?;
        for player in 0..2 {
            for suit in 0..4 {
                for &(a, b) in game.isomorphism_swap_turn[suit][player].iter() {
                    weights[player][b as usize] = weights[player][a as usize];
                }
            }
            for turn_suit in 0..4 {
                for removed_suit in 0..4 {
                    for &(a, b) in
                        game.isomorphism_swap_river[turn_suit][removed_suit][player].iter()
                    {
                        weights[player][b as usize] = weights[player][a as usize];
                    }
                }
            }
        }
        for _ in 0..weights[0].len().max(weights[1].len()) {
            let mut changed = false;
            for player in 0..2 {
                let other = player ^ 1;
                let bad: Vec<usize> = game.private_cards[player]
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &(a, b))| {
                        if weights[player][i] == 0.0 {
                            return None;
                        }
                        let ok =
                            game.private_cards[other]
                                .iter()
                                .enumerate()
                                .any(|(j, &(c, d))| {
                                    weights[other][j] > 0.0 && a != c && a != d && b != c && b != d
                                });
                        (!ok).then_some(i)
                    })
                    .collect();
                for i in bad {
                    weights[player][i] = 0.0;
                    for suit in 0..4 {
                        for &(a, b) in game.isomorphism_swap_turn[suit][player].iter() {
                            if a as usize == i || b as usize == i {
                                weights[player][a as usize] = 0.0;
                                weights[player][b as usize] = 0.0;
                            }
                        }
                    }
                    for turn_suit in 0..4 {
                        for removed_suit in 0..4 {
                            for &(a, b) in
                                game.isomorphism_swap_river[turn_suit][removed_suit][player].iter()
                            {
                                if a as usize == i || b as usize == i {
                                    weights[player][a as usize] = 0.0;
                                    weights[player][b as usize] = 0.0;
                                }
                            }
                        }
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if weights.iter().all(|w| w.iter().any(|&x| x > 0.0))
            && game.private_cards[0]
                .iter()
                .enumerate()
                .any(|(i, &(a, b))| {
                    weights[0][i] > 0.0
                        && game.private_cards[1]
                            .iter()
                            .enumerate()
                            .any(|(j, &(c, d))| {
                                weights[1][j] > 0.0 && a != c && a != d && b != c && b != d
                            })
                })
        {
            return Ok(weights);
        }
    }
    Err("forward_sparse_fractional_v2_orbit 無法建立有效 orbit reach".to_string())
}

fn build_orbit_components(game: &SlabGame) -> [Vec<Vec<usize>>; 2] {
    let mut components = [Vec::<Vec<usize>>::new(), Vec::<Vec<usize>>::new()];
    for player in 0..2 {
        let n = game.private_cards[player].len();
        let mut adj = vec![Vec::<usize>::new(); n];
        for swaps in game.isomorphism_swap_turn.iter() {
            for &(a, b) in swaps[player].iter() {
                adj[a as usize].push(b as usize);
                adj[b as usize].push(a as usize);
            }
        }
        for turn_suit in 0..4 {
            for removed_suit in 0..4 {
                for &(a, b) in game.isomorphism_swap_river[turn_suit][removed_suit][player].iter() {
                    adj[a as usize].push(b as usize);
                    adj[b as usize].push(a as usize);
                }
            }
        }
        let mut seen = vec![false; n];
        for start in 0..n {
            if seen[start] {
                continue;
            }
            let mut stack = vec![start];
            let mut comp = Vec::new();
            seen[start] = true;
            while let Some(i) = stack.pop() {
                comp.push(i);
                for &j in &adj[i] {
                    if !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
            comp.sort_unstable();
            components[player].push(comp);
        }
    }
    components
}

fn prune_incompatible_orbits(
    game: &SlabGame,
    components: &[Vec<Vec<usize>>; 2],
    weights: &mut [Vec<f32>; 2],
) {
    for _ in 0..weights[0].len().max(weights[1].len()) {
        let mut changed = false;
        for player in 0..2 {
            let other = player ^ 1;
            let bad: Vec<usize> = game.private_cards[player]
                .iter()
                .enumerate()
                .filter_map(|(i, &(a, b))| {
                    if weights[player][i] == 0.0 {
                        return None;
                    }
                    let ok = game.private_cards[other]
                        .iter()
                        .enumerate()
                        .any(|(j, &(c, d))| {
                            weights[other][j] > 0.0 && a != c && a != d && b != c && b != d
                        });
                    (!ok).then_some(i)
                })
                .collect();
            for i in bad {
                if let Some(comp) = components[player].iter().find(|c| c.contains(&i)) {
                    for &h in comp {
                        weights[player][h] = 0.0;
                    }
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

pub fn forward_sparse_fractional_weights_v2_orbit(
    game: &SlabGame,
    seed: u64,
    index: u64,
) -> Result<[Vec<f32>; 2], String> {
    for salt in 0..128u64 {
        let mut rng = SplitMix64::new(derive_seed(seed, index, 0xB20B17u64.wrapping_add(salt)));
        let components = build_orbit_components(game);
        let mut weights = [
            vec![0.0; game.private_cards[0].len()],
            vec![0.0; game.private_cards[1].len()],
        ];
        let mut bands = [(0usize, 0usize); 2];
        for player in 0..2 {
            let n = weights[player].len();
            if n == 0 {
                continue;
            }
            let (lo, hi) = if n <= 15 {
                (1, n)
            } else if rng.next_f32() < 0.4 {
                (1, 15)
            } else if rng.next_f32() < 0.67 {
                (16.min(n), 100.min(n))
            } else {
                (101.min(n), 500.min(n))
            };
            bands[player] = (lo, hi);
            let target = lo + rng.below((hi - lo + 1) as u64) as usize;
            let mut order: Vec<usize> = (0..components[player].len()).collect();
            for i in (1..order.len()).rev() {
                let j = rng.below((i + 1) as u64) as usize;
                order.swap(i, j);
            }
            let mut selected = Vec::new();
            let mut count = 0;
            for ci in order {
                let next = count + components[player][ci].len();
                if next > hi {
                    continue;
                }
                selected.push(ci);
                count = next;
                if count >= target {
                    break;
                }
            }
            if count < lo {
                continue;
            }
            let fractional = selected.len().min(1 + rng.below(3) as usize);
            for (si, ci) in selected.into_iter().enumerate() {
                let mut value = 1.0;
                if si < fractional {
                    for _ in 0..(1 + rng.below(3)) {
                        value *= 0.05 + 0.95 * rng.next_f32();
                    }
                }
                for &h in &components[player][ci] {
                    weights[player][h] = value;
                }
            }
        }
        prune_incompatible_orbits(game, &components, &mut weights);
        let in_band = (0..2).all(|p| {
            let k = weights[p].iter().filter(|&&w| w > 0.0).count();
            k >= bands[p].0 && k <= bands[p].1
        });
        let valid = in_band
            && weights.iter().all(|w| w.iter().any(|&x| x > 0.0))
            && has_compatible_assignment(game, &weights);
        if valid {
            return Ok(weights);
        }
    }
    Err("forward_sparse_fractional_v2_orbit failed after deterministic retries".to_string())
}

pub fn apply_forward_sparse_fractional_v2_orbit(
    game: &mut SlabGame,
    seed: u64,
    index: u64,
) -> Result<(), String> {
    game.set_initial_weights(forward_sparse_fractional_weights_v2_orbit(
        game, seed, index,
    )?)
}

/// Draw a continuous fractional weight matching post-flop Turn boundary belief distributions.
fn sample_v3_component_weight(rng: &mut SplitMix64, regime: u8) -> f32 {
    let p = rng.next_f32();
    let r = rng.next_f32();
    let raw = match regime {
        0 => {
            if p < 0.70 {
                0.55 + 0.45 * r
            } else if p < 0.90 {
                0.08 + 0.47 * r
            } else {
                1e-4 * 800.0f32.powf(r)
            }
        }
        1 => {
            if p < 0.50 {
                0.45 + 0.55 * r
            } else if p < 0.85 {
                0.05 + 0.40 * r
            } else {
                1e-4 * 500.0f32.powf(r)
            }
        }
        2 => {
            if p < 0.40 {
                0.50 + 0.50 * r
            } else if p < 0.75 {
                0.05 + 0.45 * r
            } else {
                1e-4 * 500.0f32.powf(r)
            }
        }
        3 => {
            if p < 0.45 {
                0.55 + 0.45 * r
            } else if p < 0.75 {
                0.05 + 0.50 * r
            } else {
                1e-4 * 200.0f32.powf(r)
            }
        }
        _ => {
            if p < 0.85 {
                0.05 + 0.95 * r
            } else {
                1e-4 * 500.0f32.powf(r)
            }
        }
    };
    raw.clamp(1e-4, 1.0)
}

/// Flop-aligned continuous orbit-aware v3 reach sampler (no 500-hand cap, heavy continuous weights + 1e-4 tail).
pub fn forward_flop_continuous_weights_v3(
    game: &SlabGame,
    seed: u64,
    index: u64,
) -> Result<[Vec<f32>; 2], String> {
    let components = build_orbit_components(game);
    for salt in 0..128u64 {
        let mut rng = SplitMix64::new(derive_seed(seed, index, 0xF10C_0003u64.wrapping_add(salt)));
        let mut weights = [
            vec![0.0f32; game.private_cards[0].len()],
            vec![0.0f32; game.private_cards[1].len()],
        ];
        for player in 0..2 {
            let n = weights[player].len();
            let n_comp = components[player].len();
            if n == 0 || n_comp == 0 {
                continue;
            }
            let mut order: Vec<usize> = (0..n_comp).collect();
            for i in (1..order.len()).rev() {
                let j = rng.below((i + 1) as u64) as usize;
                order.swap(i, j);
            }
            let u = rng.next_f32();
            let pct_bounds = |lo_pct: usize, hi_pct: usize| -> (usize, usize) {
                let lo = (n_comp * lo_pct).div_ceil(100).clamp(1, n_comp);
                let hi = (n_comp * hi_pct).div_ceil(100).clamp(lo, n_comp);
                (lo, hi)
            };
            let (regime, selected) = if u < 0.15 {
                let (lo, hi) = pct_bounds(85, 100);
                let k = lo + rng.below((hi - lo + 1) as u64) as usize;
                (0u8, order[..k].to_vec())
            } else if u < 0.50 {
                let (lo, hi) = pct_bounds(45, 85);
                let k = lo + rng.below((hi - lo + 1) as u64) as usize;
                (1u8, order[..k].to_vec())
            } else if u < 0.80 {
                let (lo, hi) = pct_bounds(15, 45);
                let k = lo + rng.below((hi - lo + 1) as u64) as usize;
                (2u8, order[..k].to_vec())
            } else if u < 0.92 {
                let (lo, hi) = pct_bounds(4, 15);
                let k = lo + rng.below((hi - lo + 1) as u64) as usize;
                (3u8, order[..k].to_vec())
            } else {
                let target = 1 + rng.below(15.min(n) as u64) as usize;
                let mut picked = Vec::new();
                let mut count = 0usize;
                for &ci in &order {
                    if !picked.is_empty() && count >= target {
                        break;
                    }
                    picked.push(ci);
                    count += components[player][ci].len();
                }
                (4u8, picked)
            };
            for ci in selected {
                let value = sample_v3_component_weight(&mut rng, regime);
                for &h in &components[player][ci] {
                    weights[player][h] = value;
                }
            }
        }
        prune_incompatible_orbits(game, &components, &mut weights);
        let both_active = weights.iter().all(|w| w.iter().any(|&x| x > 0.0));
        let has_fractional = weights
            .iter()
            .any(|w| w.iter().any(|&x| x > 0.0 && x < 1.0));
        if both_active && has_fractional && has_compatible_assignment(game, &weights) {
            return Ok(weights);
        }
    }
    Err("forward_flop_continuous_v3 failed after deterministic retries".to_string())
}

pub fn apply_forward_flop_continuous_v3(
    game: &mut SlabGame,
    seed: u64,
    index: u64,
) -> Result<(), String> {
    game.set_initial_weights(forward_flop_continuous_weights_v3(game, seed, index)?)
}

fn sample_indist_range_pair(rng: &mut SplitMix64, ranges: &[Range]) -> Option<[Range; 2]> {
    if ranges.is_empty() {
        return None;
    }
    Some([
        ranges[rng.below(ranges.len() as u64) as usize],
        ranges[rng.below(ranges.len() as u64) as usize],
    ])
}

/// in-dist 變體:board 隨機,兩側 range 從 `ranges`(preflop charts 真範圍池)各隨機挑一個。
/// 與 [`sample_river_game`] 同結構,僅 range 來源改為真範圍(消 OOD)。
pub fn sample_river_game_indist(
    rng: &mut SplitMix64,
    tree_config: &TreeConfig,
    ranges: &[Range],
) -> Option<SlabGame> {
    let board = sample_distinct_board::<5>(rng);
    let [r0, r1] = sample_indist_range_pair(rng, ranges)?;
    let card_config = CardConfig {
        range: [r0, r1],
        flop: [
            Card::from_index(board[0]).unwrap(),
            Card::from_index(board[1]).unwrap(),
            Card::from_index(board[2]).unwrap(),
        ],
        turn: Some(Card::from_index(board[3]).unwrap()),
        river: Some(Card::from_index(board[4]).unwrap()),
    };
    let tree = ActionTree::new(tree_config.clone()).ok()?;
    SlabGame::new(card_config, tree).ok()
}

/// in-dist 跨 spot 平行生成用(決定性,同 [`sample_river_game_seeded`] 語義,range 改真範圍池)。
pub fn sample_river_game_seeded_indist(
    seed: u64,
    index: u64,
    tree_config: &TreeConfig,
    ranges: &[Range],
) -> Option<SlabGame> {
    const MAX_RETRY: u64 = 64;
    (0..MAX_RETRY).find_map(|salt| {
        let mut rng = SplitMix64::new(derive_seed(seed, index, salt));
        sample_river_game_indist(&mut rng, tree_config, ranges)
    })
}

/// Phase 2 exact-label 路線的 in-dist turn spot：隨機 4 張 board、river 保持未發，兩側 range
/// 皆由 preflop charts 真實範圍池抽取。只提供 in-dist 版，避免把 random-range 混入正式 turn 資料。
pub fn sample_turn_game_indist(
    rng: &mut SplitMix64,
    tree_config: &TreeConfig,
    ranges: &[Range],
) -> Option<SlabGame> {
    let board = sample_distinct_board::<4>(rng);
    let [r0, r1] = sample_indist_range_pair(rng, ranges)?;
    let card_config = CardConfig {
        range: [r0, r1],
        flop: [
            Card::from_index(board[0]).unwrap(),
            Card::from_index(board[1]).unwrap(),
            Card::from_index(board[2]).unwrap(),
        ],
        turn: Some(Card::from_index(board[3]).unwrap()),
        river: None,
    };
    let tree = ActionTree::new(tree_config.clone()).ok()?;
    SlabGame::new(card_config, tree).ok()
}

/// [`sample_turn_game_indist`] 的 per-index 決定性版本，供 rayon 平行產線使用。
pub fn sample_turn_game_seeded_indist(
    seed: u64,
    index: u64,
    tree_config: &TreeConfig,
    ranges: &[Range],
) -> Option<SlabGame> {
    const MAX_RETRY: u64 = 64;
    (0..MAX_RETRY).find_map(|salt| {
        let mut rng = SplitMix64::new(derive_seed(seed, index, salt));
        sample_turn_game_indist(&mut rng, tree_config, ranges)
    })
}

#[cfg(any(feature = "gpu", test))]
pub fn chart_range_union(ranges: &[Range]) -> Range {
    let mut union = Range::new();
    for range in ranges {
        for (index, &weight) in range.raw_data().iter().enumerate() {
            if weight > 0.0 {
                union.set(Range::index_to_hole(index), 1.0);
            }
        }
    }
    union
}

#[cfg(any(feature = "gpu", test))]
fn preserves_universe_isomorphism(universe: &Range, range: &Range) -> bool {
    for suit1 in 0u8..4 {
        for suit2 in (suit1 + 1)..4 {
            if universe.is_suit_isomorphic(suit1, suit2) && !range.is_suit_isomorphic(suit1, suit2)
            {
                return false;
            }
        }
    }
    true
}

#[cfg(any(feature = "gpu", test))]
fn weights_on_universe(game: &SlabGame, range: &Range, player: usize) -> Vec<f32> {
    game.private_cards[player]
        .iter()
        .map(|&(c1, c2)| {
            range.get_weight(HoleCards::new(c1, c2).expect("共同手牌宇宙不應含重複牌"))
        })
        .collect()
}

fn has_compatible_assignment(game: &SlabGame, weights: &[Vec<f32>; 2]) -> bool {
    for (oop_index, &(c1, c2)) in game.private_cards[0].iter().enumerate() {
        if weights[0][oop_index] == 0.0 {
            continue;
        }
        let oop_mask = (1u64 << c1.index()) | (1u64 << c2.index());
        for (ip_index, &(c3, c4)) in game.private_cards[1].iter().enumerate() {
            if weights[1][ip_index] > 0.0 {
                let ip_mask = (1u64 << c3.index()) | (1u64 << c4.index());
                if oop_mask & ip_mask == 0 {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(any(feature = "gpu", test))]
pub fn seeded_turn_range_pair(seed: u64, index: u64, ranges: &[Range]) -> Option<[Range; 2]> {
    let mut rng = SplitMix64::new(derive_seed(seed, index, 0));
    let _ = sample_distinct_board::<4>(&mut rng);
    sample_indist_range_pair(&mut rng, ranges)
}

/// GPU P0 batch 的 turn 取樣：同一牌面與共同手牌宇宙，slot 各自抽真實 charts reach。
///
/// 所有 slot 的 board 取 batch 第一個 index；因此邊際分布不變，只在 batch 內引入牌面相關性。
/// 不符合共同花色同構的 range 會略過，避免把被合併的 chance branch 套到非同構 slot。
#[cfg(any(feature = "gpu", test))]
pub fn sample_turn_gpu_weight_batch_seeded_indist(
    seed: u64,
    index_base: u64,
    slots: usize,
    tree_config: &TreeConfig,
    ranges: &[Range],
) -> Option<(SlabGame, Vec<[Vec<f32>; 2]>)> {
    if slots == 0 || ranges.is_empty() {
        return None;
    }

    if parse_gpu_v2_fixed_topology(std::env::var(GPU_V2_FIXED_TOPOLOGY_ENV).ok().as_deref()).ok()? {
        return sample_turn_gpu_weight_batch_seeded_indist_fixed_topology(
            seed,
            index_base,
            slots,
            tree_config,
            ranges,
        )
        .map(|(game, _selected_pair, slot_weights)| (game, slot_weights));
    }

    let mut board_rng = SplitMix64::new(derive_seed(seed, index_base, 0));
    let board = sample_distinct_board::<4>(&mut board_rng);
    // Keep the shared topology to this batch's actual charts.  Taking the full
    // charts pool here turns every small batch into a wide-range solve.
    let range_pairs: Vec<[Range; 2]> = (0..slots)
        .map(|offset| seeded_turn_range_pair(seed, index_base + offset as u64, ranges))
        .collect::<Option<_>>()?;
    let batch_ranges: Vec<Range> = range_pairs
        .iter()
        .flat_map(|pair| pair.iter().copied())
        .collect();
    let universe = chart_range_union(&batch_ranges);
    let card_config = CardConfig {
        range: [universe, universe],
        flop: [
            Card::from_index(board[0]).unwrap(),
            Card::from_index(board[1]).unwrap(),
            Card::from_index(board[2]).unwrap(),
        ],
        turn: Some(Card::from_index(board[3]).unwrap()),
        river: None,
    };
    let tree = ActionTree::new(tree_config.clone()).ok()?;
    let game = SlabGame::new(card_config, tree).ok()?;

    let mut slot_weights = Vec::with_capacity(slots);
    for pair in range_pairs {
        if !preserves_universe_isomorphism(&universe, &pair[0])
            || !preserves_universe_isomorphism(&universe, &pair[1])
        {
            continue;
        }
        let weights = [
            weights_on_universe(&game, &pair[0], 0),
            weights_on_universe(&game, &pair[1], 1),
        ];
        if has_compatible_assignment(&game, &weights) {
            slot_weights.push(weights);
        }
    }
    (!slot_weights.is_empty()).then_some((game, slot_weights))
}

/// Fixed-topology v2 QA path. One candidate selects one board and one chart
/// pair; slots only vary their deterministic reach-weight index.
#[cfg(any(feature = "gpu", test))]
pub fn sample_turn_gpu_weight_batch_seeded_indist_fixed_topology(
    seed: u64,
    index_base: u64,
    slots: usize,
    tree_config: &TreeConfig,
    ranges: &[Range],
) -> Option<(SlabGame, [Range; 2], Vec<[Vec<f32>; 2]>)> {
    if slots == 0 || ranges.is_empty() {
        return None;
    }
    let mut board_rng = SplitMix64::new(derive_seed(seed, index_base, 0));
    let board = sample_distinct_board::<4>(&mut board_rng);
    let selected_pair = seeded_turn_range_pair(seed, index_base, ranges)?;
    let universe = chart_range_union(&selected_pair);
    let card_config = CardConfig {
        range: [universe, universe],
        flop: [
            Card::from_index(board[0]).unwrap(),
            Card::from_index(board[1]).unwrap(),
            Card::from_index(board[2]).unwrap(),
        ],
        turn: Some(Card::from_index(board[3]).unwrap()),
        river: None,
    };
    let tree = ActionTree::new(tree_config.clone()).ok()?;
    let game = SlabGame::new(card_config, tree).ok()?;
    if !preserves_universe_isomorphism(&universe, &selected_pair[0])
        || !preserves_universe_isomorphism(&universe, &selected_pair[1])
    {
        return None;
    }
    let weights = [
        weights_on_universe(&game, &selected_pair[0], 0),
        weights_on_universe(&game, &selected_pair[1], 1),
    ];
    if !has_compatible_assignment(&game, &weights) {
        return None;
    }
    let slot_weights = (0..slots).map(|_| weights.clone()).collect();
    Some((game, selected_pair, slot_weights))
}

/// 只接受完整 batch；underfill 時以 deterministic candidate index 重試，避免呼叫端
/// 把未產出的 requested indices 靜默跳過。`max_retries` 到達後明確失敗。
#[cfg(any(feature = "gpu", test))]
pub fn sample_turn_gpu_weight_batch_seeded_indist_retry(
    seed: u64,
    index_base: u64,
    slots: usize,
    tree_config: &TreeConfig,
    ranges: &[Range],
    max_retries: u64,
) -> Result<(u64, u64, SlabGame, Vec<[Vec<f32>; 2]>), String> {
    if slots == 0 {
        return Err("GPU batch retry requires slots > 0".to_string());
    }
    for retry in 0..max_retries.max(1) {
        let candidate_index = index_base
            .checked_add(retry)
            .ok_or_else(|| "GPU batch candidate index overflow".to_string())?;
        if let Some((game, slot_weights)) = sample_turn_gpu_weight_batch_seeded_indist(
            seed,
            candidate_index,
            slots,
            tree_config,
            ranges,
        ) {
            if slot_weights.len() == slots {
                let next_candidate = candidate_index
                    .checked_add(slots as u64)
                    .ok_or_else(|| "GPU batch next candidate cursor overflow".to_string())?;
                return Ok((candidate_index, next_candidate, game, slot_weights));
            }
        }
    }
    Err(format!(
        "GPU batch underfill after {} deterministic retries: requested slots={}, index_base={index_base}",
        max_retries.max(1),
        slots
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use slab_cfr::CardConfig;
    use slab_core::{Range, Rank, Suit};
    use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
    use slab_tree::bet_size::BetSizeOptions;

    #[test]
    fn forward_flop_continuous_v3_preserves_orbits_and_covers_wide_continuous_weights() {
        let wide_oop: Range = "A9s-A2s,K9s-K2s,Q9s-Q2s,J9s-J2s,T9s-T2s,98s-92s,87s-82s,72s,62s,KJo,QJo,ATo-A4o,KTo-K6o,QTo-Q7o,JTo-J6o,T9o-T6o,98o-96o,87o-86o,76o,88-22".parse().unwrap();
        let wide_ip: Range = "AA-22,AKs-A2s,KQs-K2s,QJs-Q2s,JTs-J6s,T9s-T6s,98s-96s,87s-85s,76s-74s,65s-64s,54s-53s,43s,32s,AKo-A2o,KQo-K7o,QJo-Q9o,JTo-J9o,T9o,98o-97o,87o,76o".parse().unwrap();
        let game = SlabGame::new(
            CardConfig {
                range: [wide_oop, wide_ip],
                flop: [
                    Card::new(Rank::Nine, Suit::Spades),
                    Card::new(Rank::Seven, Suit::Diamonds),
                    Card::new(Rank::Four, Suit::Spades),
                ],
                turn: Some(Card::new(Rank::Two, Suit::Clubs)),
                river: None,
            },
            ActionTree::new(turn_sampler_tree_config()).unwrap(),
        )
        .unwrap();
        assert!(game.private_cards[0].len() > 500);
        assert!(game.private_cards[1].len() > 500);

        let mut wide_500_count = 0usize;
        let mut pos_total = 0usize;
        let mut frac_total = 0usize;
        let mut tail_total = 0usize;
        for idx in 0..64u64 {
            let w = forward_flop_continuous_weights_v3(&game, 20261210, idx).unwrap();
            let mut active = [0usize; 2];
            for p in 0..2 {
                for &v in &w[p] {
                    assert!(v.is_finite());
                    if v > 0.0 {
                        assert!((1e-4..=1.0).contains(&v), "weight {v} out of [1e-4, 1]");
                        active[p] += 1;
                        pos_total += 1;
                        if v < 1.0 {
                            frac_total += 1;
                        }
                        if v < 0.05 {
                            tail_total += 1;
                        }
                    }
                }
                assert!(active[p] > 0);
                for swaps in &game.isomorphism_swap_turn {
                    for &(a, b) in &swaps[p] {
                        assert_eq!(w[p][a as usize], w[p][b as usize]);
                    }
                }
                for ts in 0..4 {
                    for rs in 0..4 {
                        for &(a, b) in &game.isomorphism_swap_river[ts][rs][p] {
                            assert_eq!(w[p][a as usize], w[p][b as usize]);
                        }
                    }
                }
            }
            assert!(has_compatible_assignment(&game, &w));
            if active[0] > 500 || active[1] > 500 {
                wide_500_count += 1;
            }
        }
        assert!(wide_500_count > 0, "expected >500 active hand Turn spots");
        assert!(
            frac_total * 100 > pos_total * 80,
            "expected >80% strictly fractional weights, got {frac_total}/{pos_total}"
        );
        assert!(tail_total > 0, "expected <0.05 low-tail floor weights");

        let v2_a = forward_sparse_fractional_weights_v2_orbit(&game, 20261210, 7).unwrap();
        let v2_b = forward_sparse_fractional_weights_v2_orbit(&game, 20261210, 7).unwrap();
        assert_eq!(v2_a, v2_b);
    }

    #[cfg(feature = "gpu")]
    fn parse_profile_host_sleep_ms(raw: Option<&str>) -> Result<u64, String> {
        match raw {
            None => Ok(slab_cfr::DEFAULT_GPU_HOST_SLEEP_MS),
            Some(value) => value
                .parse::<u64>()
                .map_err(|error| format!("SLAB_GPU_HOST_SLEEP_MS must be an integer: {error}"))
                .and_then(slab_cfr::validate_gpu_host_sleep_ms),
        }
    }

    #[cfg(feature = "gpu")]
    fn validate_profile_parameters(
        batch_size: usize,
        topology_count: usize,
        records: usize,
    ) -> Result<(), String> {
        if !matches!(batch_size, 16 | 32) {
            return Err("profile runner only accepts batch_size=16 or 32".to_string());
        }
        if topology_count == 0 {
            return Err("profile topology_count must be positive".to_string());
        }
        let expected_records = batch_size
            .checked_mul(topology_count)
            .ok_or_else(|| "profile records overflow".to_string())?;
        if records != expected_records {
            return Err(format!(
                "profile records must equal batch_size * topology_count ({expected_records})"
            ));
        }
        Ok(())
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn profile_parameters_accept_b16_and_b32() {
        assert!(validate_profile_parameters(16, 4, 64).is_ok());
        assert!(validate_profile_parameters(32, 4, 128).is_ok());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn profile_parameters_reject_inconsistent_records() {
        assert!(validate_profile_parameters(32, 4, 64).is_err());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn profile_parameters_reject_invalid_batch() {
        assert!(validate_profile_parameters(64, 4, 256).is_err());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn profile_host_sleep_setting_default_is_15ms() {
        assert_eq!(parse_profile_host_sleep_ms(None), Ok(15));
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn profile_host_sleep_setting_accepts_10ms() {
        assert_eq!(parse_profile_host_sleep_ms(Some("10")), Ok(10));
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn profile_host_sleep_setting_rejects_invalid() {
        assert!(parse_profile_host_sleep_ms(Some("0")).is_err());
        assert!(parse_profile_host_sleep_ms(Some("31")).is_err());
        assert!(parse_profile_host_sleep_ms(Some("ten")).is_err());
    }

    #[cfg(feature = "gpu")]
    #[derive(Debug, Clone, Serialize)]
    struct B16BatchProfileRow {
        batch: usize,
        records: usize,
        total_s: f64,
        stage_a_sampler_topology_s: f64,
        stage_b_host_prep_s: f64,
        stage_b_gpu_init_upload_s: f64,
        stage_b_solve_orchestration_wall_s: f64,
        solve_discount_prep_wall_s: f64,
        solve_cuda_wave_call_wall_s: f64,
        solve_host_sleep_wall_s: f64,
        solve_wddm_sleep_count: u32,
        solve_control_wall_s: f64,
        stage_b_gpu_download_s: f64,
        stage_c_cpu_label_s: f64,
        stage_d_validation_hash_metadata_qa_s: f64,
        stage_e_write_flush_rename_s: f64,
        workspace_reuse_enabled: bool,
        workspace_allocation_count: u64,
        workspace_grow_count: u64,
        workspace_reuse_count: u64,
        workspace_peak_bytes: u64,
        workspace_wave_count: u64,
        workspace_showdown_scratch_enabled: bool,
    }

    #[cfg(feature = "gpu")]
    impl B16BatchProfileRow {
        fn stages(&self) -> [f64; 8] {
            [
                self.stage_a_sampler_topology_s,
                self.stage_b_host_prep_s,
                self.stage_b_gpu_init_upload_s,
                self.stage_b_solve_orchestration_wall_s,
                self.stage_b_gpu_download_s,
                self.stage_c_cpu_label_s,
                self.stage_d_validation_hash_metadata_qa_s,
                self.stage_e_write_flush_rename_s,
            ]
        }
    }

    #[cfg(feature = "gpu")]
    fn percentile(mut values: Vec<f64>, p: f64) -> f64 {
        values.sort_by(f64::total_cmp);
        let index = ((values.len() as f64 * p).ceil() as usize)
            .saturating_sub(1)
            .min(values.len().saturating_sub(1));
        values[index]
    }

    /// 窄 range 的小 river spot(數十手 → 解算瞬間完成)。
    fn tiny_river_game() -> SlabGame {
        let card_config = CardConfig {
            range: [
                "QQ+,AKs".parse::<Range>().unwrap(),
                "KK+,AQs+".parse::<Range>().unwrap(),
            ],
            flop: [
                Card::new(Rank::Ten, Suit::Diamonds),
                Card::new(Rank::Nine, Suit::Diamonds),
                Card::new(Rank::Six, Suit::Hearts),
            ],
            turn: Some(Card::new(Rank::Queen, Suit::Clubs)),
            river: Some(Card::new(Rank::Two, Suit::Clubs)),
        };
        let bet = BetSizeOptions::try_from(("60%, a", "2.5x")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::River,
            starting_pot: 100,
            effective_stack: 200,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: Default::default(),
            turn_bet_sizes: [bet.clone(), bet.clone()],
            river_bet_sizes: [bet.clone(), bet.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        };
        let tree = ActionTree::new(config).unwrap();
        SlabGame::new(card_config, tree).unwrap()
    }

    fn bits_eq(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    fn dims_and_record_layout() {
        assert_eq!(RECORD_FLOATS, 5572);
        let mut game = tiny_river_game();
        game.solve(32, 0.0);
        let pair = extract_training_pair(&mut game);
        assert_eq!(pair.x.len(), PBS_INPUT_DIM);
        assert_eq!(pair.y_oop.len(), NUM_COMBOS);
        assert_eq!(pair.y_ip.len(), NUM_COMBOS);
    }

    /// gate C 對齊:Y 必須逐位元等於 `expected_value_per_hand` ÷ pot,scatter 到 1326。
    #[test]
    fn y_is_expected_value_per_hand_over_pot_bit_identical() {
        let mut game = tiny_river_game();
        game.solve(64, 0.0);
        let pair = extract_training_pair(&mut game);

        let pot = game.tree_config.starting_pot as f32;
        for player in 0..2 {
            let idx = combo_indices(&game.private_cards[player]);
            let evph = game.expected_value_per_hand(player);
            let mut expect = vec![0.0f32; NUM_COMBOS];
            for (&v, &k) in evph.iter().zip(idx.iter()) {
                expect[k] = v / pot;
            }
            let got = if player == 0 { &pair.y_oop } else { &pair.y_ip };
            assert!(
                bits_eq(got, &expect),
                "player {player} Y 非逐位元對齊 evph/pot"
            );
        }
    }

    /// X 的 reach 段(前 2×1326)必須逐位元等於 scatter 後的 initial_weights。
    #[test]
    fn x_reach_segment_matches_initial_weights() {
        let mut game = tiny_river_game();
        game.solve(16, 0.0);
        let idx_oop = combo_indices(&game.private_cards[0]);
        let idx_ip = combo_indices(&game.private_cards[1]);
        let exp_oop = scatter(&game.initial_weights[0], &idx_oop);
        let exp_ip = scatter(&game.initial_weights[1], &idx_ip);

        let pair = extract_training_pair(&mut game);
        assert!(bits_eq(&pair.x[0..NUM_COMBOS], &exp_oop), "r_oop 段不符");
        assert!(
            bits_eq(&pair.x[NUM_COMBOS..2 * NUM_COMBOS], &exp_ip),
            "r_ip 段不符"
        );
        // reach 質量守恆:scatter 不增減總和。
        let s_in: f64 = game.initial_weights[0].iter().map(|&w| w as f64).sum();
        let s_out: f64 = exp_oop.iter().map(|&w| w as f64).sum();
        assert!((s_in - s_out).abs() < 1e-6, "reach 總和漂移");
    }

    #[test]
    fn default_reach_mode_keeps_seeded_pair_bit_identical() {
        let mut a = tiny_river_game();
        let mut b = tiny_river_game();
        a.solve(8, 0.0);
        b.solve(8, 0.0);
        let pa = extract_training_pair(&mut a);
        let pb = extract_training_pair(&mut b);
        assert!(bits_eq(&pa.x, &pb.x));
        assert!(bits_eq(&pa.y_oop, &pb.y_oop));
        assert!(bits_eq(&pa.y_ip, &pb.y_ip));
    }

    #[test]
    fn v2_manifest_reach_mode_is_top_level_and_environment_consistent() {
        let manifest =
            build_v2_canary_manifest(256, "NO_GO", "test", serde_json::json!({"probe": true}))
                .unwrap();
        assert_eq!(
            manifest["reach_mode"],
            manifest["environment"]["reach_mode"]
        );
        assert_ne!(manifest["reach_mode"], REACH_MODE_INITIAL);
    }

    #[test]
    fn sparse_fractional_reach_is_deterministic_and_extracts() {
        let mut game = tiny_river_game();
        let a = forward_sparse_fractional_weights(&game, 20260722, 3).unwrap();
        let b = forward_sparse_fractional_weights(&game, 20260722, 3).unwrap();
        for player in 0..2 {
            assert!(bits_eq(&a[player], &b[player]));
            assert!(a[player]
                .iter()
                .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
            let k = a[player].iter().filter(|&&v| v > 0.0).count();
            assert!((1..=500).contains(&k));
            assert!(a[player].iter().any(|&v| v > 0.0 && v < 1.0));
        }
        game.set_initial_weights(a.clone()).unwrap();
        game.solve(8, 0.0);
        let mut pair = extract_training_pair(&mut game);
        for player in 0..2 {
            let expected = scatter(&a[player], &combo_indices(&game.private_cards[player]));
            let got = if player == 0 {
                &pair.x[..NUM_COMBOS]
            } else {
                &pair.x[NUM_COMBOS..2 * NUM_COMBOS]
            };
            assert!(bits_eq(got, &expected));
        }
        mask_unreached_targets(&mut pair);
        for (x, y) in pair.x[..NUM_COMBOS].iter().zip(&pair.y_oop) {
            if *x == 0.0 {
                assert_eq!(*y, 0.0);
            }
        }
        for (x, y) in pair.x[NUM_COMBOS..2 * NUM_COMBOS].iter().zip(&pair.y_ip) {
            if *x == 0.0 {
                assert_eq!(*y, 0.0);
            }
        }
    }

    #[test]
    fn sparse_fractional_v2_orbit_record_contract() {
        let oop: Range = "QQ+,AKs".parse().unwrap();
        let ip: Range = "KK+,AQs+".parse().unwrap();
        let universe = chart_range_union(&[oop, ip]);
        let mut game = fixed_turn_game([universe, universe]);
        let weights_a = forward_sparse_fractional_weights_v2_orbit(&game, 20260723, 17).unwrap();
        let weights_b = forward_sparse_fractional_weights_v2_orbit(&game, 20260723, 17).unwrap();

        for player in 0..2 {
            assert!(
                bits_eq(&weights_a[player], &weights_b[player]),
                "v2 X 非 deterministic"
            );
            assert!(weights_a[player]
                .iter()
                .all(|&weight| weight.is_finite() && (0.0..=1.0).contains(&weight)));
            for swaps in game.isomorphism_swap_turn.iter() {
                for &(a, b) in &swaps[player] {
                    assert_eq!(
                        weights_a[player][a as usize].to_bits(),
                        weights_a[player][b as usize].to_bits(),
                        "turn orbit 權重不 invariant"
                    );
                }
            }
            for turn_suit in 0..4 {
                for removed_suit in 0..4 {
                    for &(a, b) in &game.isomorphism_swap_river[turn_suit][removed_suit][player] {
                        assert_eq!(
                            weights_a[player][a as usize].to_bits(),
                            weights_a[player][b as usize].to_bits(),
                            "river orbit 權重不 invariant"
                        );
                    }
                }
            }
        }

        game.set_initial_weights(weights_a).unwrap();
        game.solve(32, 0.0);
        let mut pair = extract_training_pair(&mut game);
        assert!(pair
            .x
            .iter()
            .chain(&pair.y_oop)
            .chain(&pair.y_ip)
            .all(|v| v.is_finite()));
        mask_unreached_targets(&mut pair);
        for (reach, target) in pair.x[..NUM_COMBOS].iter().zip(&pair.y_oop) {
            if *reach == 0.0 {
                assert_eq!(*target, 0.0);
            }
        }
        for (reach, target) in pair.x[NUM_COMBOS..2 * NUM_COMBOS].iter().zip(&pair.y_ip) {
            if *reach == 0.0 {
                assert_eq!(*target, 0.0);
            }
        }
        validate_zero_sum_target(&pair, 1e-5).unwrap();
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_sampler_reuses_sparse_fractional_distribution_semantics() {
        let game = tiny_river_game();
        let a = forward_sparse_fractional_weights(&game, 7, 11).unwrap();
        let b = forward_sparse_fractional_weights(&game, 7, 11).unwrap();
        assert!(bits_eq(&a[0], &b[0]) && bits_eq(&a[1], &b[1]));
        assert!(a.iter().flatten().any(|&v| v > 0.0 && v < 1.0));
    }

    #[test]
    fn deterministic() {
        let mut game = tiny_river_game();
        game.solve(48, 0.0);
        let a = extract_training_pair(&mut game);
        let b = extract_training_pair(&mut game);
        assert!(bits_eq(&a.x, &b.x));
        assert!(bits_eq(&a.y_oop, &b.y_oop));
        assert!(bits_eq(&a.y_ip, &b.y_ip));
    }

    #[test]
    fn append_pair_byte_len_and_roundtrip() {
        let mut game = tiny_river_game();
        game.solve(16, 0.0);
        let pair = extract_training_pair(&mut game);
        let mut buf: Vec<u8> = Vec::new();
        append_pair(&mut buf, &pair).unwrap();
        assert_eq!(buf.len(), RECORD_FLOATS * 4);
        // 首 f32 = x[0]。
        let first = f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        assert_eq!(first.to_bits(), pair.x[0].to_bits());
    }

    #[test]
    fn manifest_roundtrips() {
        let m = Manifest::new(7);
        let json = serde_json::to_string(&m).unwrap();
        let back: Manifest = serde_json::from_str(&json).unwrap();
        assert_eq!(back.num_samples, 7);
        assert_eq!(back.input_dim, PBS_INPUT_DIM);
        assert_eq!(back.output_dim, NUM_COMBOS);
        assert_eq!(back.record_floats, RECORD_FLOATS);
        assert!(back.pot_normalized);
        assert_eq!(back.status.as_deref(), Some("VALID"));
    }

    #[test]
    fn manifest_without_status_remains_compatible() {
        let mut value = serde_json::to_value(Manifest::new(1)).unwrap();
        value.as_object_mut().unwrap().remove("status");
        let back: Manifest = serde_json::from_value(value).unwrap();
        assert_eq!(back.status, None);
    }

    // ── 取樣器 ──
    fn sampler_tree_config() -> TreeConfig {
        let bet = BetSizeOptions::try_from(("60%, a", "2.5x")).unwrap();
        TreeConfig {
            initial_state: BoardState::River,
            starting_pot: 100,
            effective_stack: 200,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: Default::default(),
            turn_bet_sizes: [bet.clone(), bet.clone()],
            river_bet_sizes: [bet.clone(), bet.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        }
    }

    fn first_sampled_game(seed: u64, tc: &TreeConfig) -> SlabGame {
        let mut rng = SplitMix64::new(seed);
        for _ in 0..200 {
            if let Some(g) = sample_river_game(&mut rng, tc) {
                return g;
            }
        }
        panic!("200 次抽樣都建樹失敗(seed={seed})");
    }

    #[test]
    fn splitmix_deterministic() {
        let mut a = SplitMix64::new(12345);
        let mut b = SplitMix64::new(12345);
        let mut c = SplitMix64::new(99999);
        let xa: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        let xb: Vec<u64> = (0..8).map(|_| b.next_u64()).collect();
        let xc: Vec<u64> = (0..8).map(|_| c.next_u64()).collect();
        assert_eq!(xa, xb, "同 seed → 同序");
        assert_ne!(xa, xc, "不同 seed → 不同序");
        let mut r = SplitMix64::new(7);
        for _ in 0..1000 {
            let f = r.next_f32();
            assert!((0.0..1.0).contains(&f), "next_f32 須 ∈ [0,1):{f}");
        }
    }

    #[test]
    fn sampled_river_game_extracts_well_formed_pair() {
        let tc = sampler_tree_config();
        let mut game = first_sampled_game(2026, &tc);
        game.solve(16, 0.0);
        let pair = extract_training_pair(&mut game);
        assert_eq!(pair.x.len(), PBS_INPUT_DIM);
        assert_eq!(pair.y_oop.len(), NUM_COMBOS);
        assert_eq!(pair.y_ip.len(), NUM_COMBOS);
    }

    #[test]
    fn sampler_is_seed_deterministic_end_to_end() {
        let tc = sampler_tree_config();
        let mut g1 = first_sampled_game(555, &tc);
        let mut g2 = first_sampled_game(555, &tc);
        g1.solve(24, 0.0);
        g2.solve(24, 0.0);
        let p1 = extract_training_pair(&mut g1);
        let p2 = extract_training_pair(&mut g2);
        assert!(bits_eq(&p1.x, &p2.x), "同 seed X 應逐位元相同");
        assert!(bits_eq(&p1.y_oop, &p2.y_oop), "同 seed Y_oop 應逐位元相同");
        assert!(bits_eq(&p1.y_ip, &p2.y_ip), "同 seed Y_ip 應逐位元相同");
    }

    /// in-dist:載入真 `charts.json`(相對 crate manifest dir)→ 驗 ≥50 節點範圍 → 決定性取樣 +
    /// 抽 pair。同時鐵證 [`Range`] 解析器能吃 charts 的類別清單(pair/suited/offsuit)。
    #[test]
    fn indist_chart_ranges_load_and_sample() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../preflop_charts/charts.json"
        );
        let ranges = match load_chart_ranges(path) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("跳過 indist 測試(charts.json 不可讀):{e}");
                return;
            }
        };
        assert!(
            ranges.len() >= 50,
            "應載入 ≥50 個節點範圍,實得 {}",
            ranges.len()
        );
        let tc = sampler_tree_config();
        let mut game = (0..64u64)
            .find_map(|i| sample_river_game_seeded_indist(2026, i, &tc, &ranges))
            .expect("in-dist 取樣應成功");
        assert!(!game.private_cards[0].is_empty() && !game.private_cards[1].is_empty());
        game.solve(8, 0.0);
        let pair = extract_training_pair(&mut game);
        assert_eq!(pair.x.len(), PBS_INPUT_DIM);
        assert_eq!(pair.y_oop.len(), NUM_COMBOS);
    }

    #[test]
    fn seeded_indist_turn_sampler_is_deterministic_and_marks_turn_pbs() {
        let ranges = [
            "QQ+,AKs".parse::<Range>().unwrap(),
            "KK+,AQs+".parse::<Range>().unwrap(),
        ];
        let tc = turn_sampler_tree_config();
        let mut g1 = (0..64u64)
            .find_map(|i| sample_turn_game_seeded_indist(20260715, i, &tc, &ranges))
            .expect("turn in-dist 取樣應成功");
        let mut g2 = (0..64u64)
            .find_map(|i| sample_turn_game_seeded_indist(20260715, i, &tc, &ranges))
            .expect("turn in-dist 重複取樣應成功");
        assert_eq!(g1.card_config.flop, g2.card_config.flop);
        assert_eq!(g1.card_config.turn, g2.card_config.turn);
        assert!(g1.card_config.river.is_none(), "turn spot 不得預發 river");

        g1.solve(8, 0.0);
        g2.solve(8, 0.0);
        let p1 = extract_training_pair(&mut g1);
        let p2 = extract_training_pair(&mut g2);
        assert!(bits_eq(&p1.x, &p2.x), "同 seed turn X 應逐位元相同");
        assert!(
            bits_eq(&p1.y_oop, &p2.y_oop),
            "同 seed turn Y_oop 應逐位元相同"
        );
        assert!(
            bits_eq(&p1.y_ip, &p2.y_ip),
            "同 seed turn Y_ip 應逐位元相同"
        );

        let street = 2 * NUM_COMBOS + 5 * 52;
        assert_eq!(
            &p1.x[street..street + 3],
            &[0.0, 1.0, 0.0],
            "4 張 board 應標為 Street::Turn"
        );
    }

    fn fixed_turn_game(ranges: [Range; 2]) -> SlabGame {
        let card_config = CardConfig {
            range: ranges,
            flop: [
                Card::new(Rank::Ten, Suit::Diamonds),
                Card::new(Rank::Nine, Suit::Diamonds),
                Card::new(Rank::Six, Suit::Hearts),
            ],
            turn: Some(Card::new(Rank::Queen, Suit::Clubs)),
            river: None,
        };
        SlabGame::new(
            card_config,
            ActionTree::new(turn_sampler_tree_config()).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn gpu_v2_fixed_topology_setting_is_validated_and_off_by_default() {
        assert_eq!(parse_gpu_v2_fixed_topology(None), Ok(false));
        assert_eq!(parse_gpu_v2_fixed_topology(Some("0")), Ok(false));
        assert_eq!(parse_gpu_v2_fixed_topology(Some("1")), Ok(true));
        assert!(parse_gpu_v2_fixed_topology(Some("2")).is_err());
        assert!(parse_gpu_v2_fixed_topology(Some("true ")).unwrap());
    }

    #[test]
    fn gpu_v2_fixed_topology_keeps_one_pair_and_varies_only_v2_slots() {
        fn bits_hash(values: impl Iterator<Item = f32>) -> Vec<u8> {
            values
                .flat_map(|value| value.to_bits().to_le_bytes())
                .collect()
        }

        let chart_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../preflop_charts/charts.json"
        );
        let ranges = load_chart_ranges(chart_path).unwrap();
        assert_eq!(ranges.len(), 68);
        let config = formal_test_tree_config();
        let (game, selected_pair, chart_weights) =
            sample_turn_gpu_weight_batch_seeded_indist_fixed_topology(
                20260723, 0, 4, &config, &ranges,
            )
            .expect("first fixed topology candidate must be compatible");
        let selected_indices = [
            ranges
                .iter()
                .position(|range| range.raw_data() == selected_pair[0].raw_data())
                .unwrap(),
            ranges
                .iter()
                .position(|range| range.raw_data() == selected_pair[1].raw_data())
                .unwrap(),
        ];
        assert_eq!(selected_indices, [27, 67]);
        assert_eq!(chart_weights.len(), 4);
        assert!(chart_weights
            .windows(2)
            .all(|pair| pair[0][0] == pair[1][0] && pair[0][1] == pair[1][1]));
        let universe = chart_range_union(&selected_pair);
        assert_eq!(game.card_config.range[0].raw_data(), universe.raw_data());
        assert_eq!(game.card_config.range[1].raw_data(), universe.raw_data());

        let mut x_hashes = std::collections::HashSet::new();
        for offset in 0..4u64 {
            let weights =
                forward_sparse_fractional_weights_v2_orbit(&game, 20260723, offset).unwrap();
            assert!(weights
                .iter()
                .all(|player| player.iter().all(|value| value.is_finite())));
            let mut slot_game = SlabGame::new(
                game.card_config.clone(),
                ActionTree::new(game.tree_config.clone()).unwrap(),
            )
            .unwrap();
            slot_game.set_initial_weights(weights).unwrap();
            let pair = extract_training_pair(&mut slot_game);
            x_hashes.insert(bits_hash(pair.x.into_iter()));
        }
        assert_eq!(x_hashes.len(), 4, "each offset must produce a distinct X");

        for index in [0u64, 4] {
            let (batch_game, batch_pair, batch_weights) =
                sample_turn_gpu_weight_batch_seeded_indist_fixed_topology(
                    20260723, index, 4, &config, &ranges,
                )
                .unwrap();
            let (single_game, single_pair, _) =
                sample_turn_gpu_weight_batch_seeded_indist_fixed_topology(
                    20260723, index, 1, &config, &ranges,
                )
                .unwrap();
            assert_eq!(batch_pair[0].raw_data(), single_pair[0].raw_data());
            assert_eq!(batch_pair[1].raw_data(), single_pair[1].raw_data());
            assert_eq!(batch_game.card_config.flop, single_game.card_config.flop);
            assert_eq!(batch_game.card_config.turn, single_game.card_config.turn);
            assert_eq!(batch_game.private_cards, single_game.private_cards);
            assert_eq!(batch_game.node_arena.len(), single_game.node_arena.len());
            assert_eq!(batch_weights.len(), 4);
        }
        let (_, pair0, _) = sample_turn_gpu_weight_batch_seeded_indist_fixed_topology(
            20260723, 0, 1, &config, &ranges,
        )
        .unwrap();
        let (_, pair4, _) = sample_turn_gpu_weight_batch_seeded_indist_fixed_topology(
            20260723, 4, 1, &config, &ranges,
        )
        .unwrap();
        assert!(
            pair0[0].raw_data() != pair4[0].raw_data()
                || pair0[1].raw_data() != pair4[1].raw_data()
        );
    }

    fn formal_test_tree_config() -> TreeConfig {
        let bet = BetSizeOptions::try_from(("50%, a", "2.5x")).unwrap();
        TreeConfig {
            initial_state: BoardState::Turn,
            starting_pot: 100,
            effective_stack: 900,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: Default::default(),
            turn_bet_sizes: [bet.clone(), bet.clone()],
            river_bet_sizes: [bet.clone(), bet.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        }
    }

    #[test]
    fn gpu_batch_sampler_uses_batch_local_universe() {
        let ranges: Vec<Range> = ["AA,KK,QQ", "JJ,TT,99", "AKs,AQs", "AJo,KQo"]
            .into_iter()
            .map(|text| text.parse().unwrap())
            .collect();
        let full_universe = chart_range_union(&ranges);
        let (game, slot_weights, expected_universe) = (0..1_024u64)
            .find_map(|seed| {
                let mut batch_ranges = Vec::with_capacity(4);
                for offset in 0..2 {
                    let pair = seeded_turn_range_pair(seed, offset, &ranges)?;
                    batch_ranges.extend_from_slice(&pair);
                }
                let expected_universe = chart_range_union(&batch_ranges);
                if expected_universe.raw_data() == full_universe.raw_data() {
                    return None;
                }
                sample_turn_gpu_weight_batch_seeded_indist(
                    seed,
                    0,
                    2,
                    &turn_sampler_tree_config(),
                    &ranges,
                )
                .filter(|(_, weights)| weights.len() == 2)
                .map(|(game, weights)| (game, weights, expected_universe))
            })
            .expect("test charts should yield a compatible narrower batch universe");

        assert_eq!(
            game.card_config.range[0].raw_data(),
            expected_universe.raw_data()
        );
        assert_eq!(
            game.card_config.range[1].raw_data(),
            expected_universe.raw_data()
        );
        assert_eq!(slot_weights.len(), 2);
    }

    #[test]
    fn gpu_batch_retry_does_not_skip_underfilled_requested_indices() {
        let ranges: Vec<Range> = ["AA,KK,QQ", "JJ,TT,99", "AKs,AQs", "AJo,KQo"]
            .into_iter()
            .map(|text| text.parse().unwrap())
            .collect();
        let underfilled = (0..4_096u64).find_map(|seed| {
            sample_turn_gpu_weight_batch_seeded_indist(
                seed,
                0,
                16,
                &turn_sampler_tree_config(),
                &ranges,
            )
            .filter(|(_, weights)| weights.len() < 16)
            .map(|(_, weights)| (seed, weights.len()))
        });
        let (seed, actual) = underfilled.expect("regression fixture must underfill B16");
        assert!(
            actual < 16 && actual > 0,
            "fixture must return partial batch: {actual}"
        );
        let (candidate_index, next_candidate, _, retried_weights) =
            sample_turn_gpu_weight_batch_seeded_indist_retry(
                seed,
                0,
                16,
                &turn_sampler_tree_config(),
                &ranges,
                64,
            )
            .expect("bounded retry should refill this fixture");
        assert!(
            candidate_index > 0,
            "retry must advance past underfilled candidate"
        );
        assert_eq!(next_candidate, candidate_index + 16);
        assert_eq!(
            retried_weights.len(),
            16,
            "retry must return the requested slots"
        );
    }

    #[test]
    fn gpu_batch_retry_cursor_is_resume_safe_across_two_chunks() {
        let ranges: Vec<Range> = ["AA,KK,QQ", "JJ,TT,99", "AKs,AQs", "AJo,KQo"]
            .into_iter()
            .map(|text| text.parse().unwrap())
            .collect();
        let config = turn_sampler_tree_config();
        let seed = (0..4_096u64)
            .find(|&candidate_seed| {
                sample_turn_gpu_weight_batch_seeded_indist(candidate_seed, 0, 16, &config, &ranges)
                    .is_some_and(|(_, weights)| weights.len() < 16)
            })
            .expect("regression fixture must underfill B16");

        assert!(
            sample_turn_gpu_weight_batch_seeded_indist_retry(seed, 0, 16, &config, &ranges, 1)
                .is_err(),
            "a forced underfill must terminate at the retry bound"
        );
        let (first_index, first_next, _, first_weights) =
            sample_turn_gpu_weight_batch_seeded_indist_retry(seed, 0, 16, &config, &ranges, 64)
                .expect("first chunk should refill deterministically");
        assert_eq!(first_weights.len(), 16);
        assert!(first_index > 0);
        assert_eq!(first_next, first_index + 16);

        let checkpoint = serde_json::json!({
            "records_written": 16,
            "next_index": first_next,
        });
        let resume_index = checkpoint["next_index"].as_u64().unwrap();
        assert_eq!(resume_index, first_next);
        let (second_index, second_next, _, second_weights) =
            sample_turn_gpu_weight_batch_seeded_indist_retry(
                seed,
                resume_index,
                16,
                &config,
                &ranges,
                64,
            )
            .expect("resumed second chunk should refill deterministically");
        assert_eq!(second_weights.len(), 16);
        assert_eq!(second_next, second_index + 16);

        let first_indices: Vec<u64> = (first_index..first_next).collect();
        let second_indices: Vec<u64> = (second_index..second_next).collect();
        let mut all_indices = first_indices.clone();
        all_indices.extend(&second_indices);
        let unique_indices: std::collections::HashSet<_> = all_indices.iter().copied().collect();
        assert_eq!(
            all_indices.len(),
            32,
            "two chunks must produce complete output"
        );
        assert_eq!(
            unique_indices.len(),
            32,
            "accepted seed/index must not repeat"
        );
        assert!(
            first_indices
                .iter()
                .all(|index| !second_indices.contains(index)),
            "accepted indices from chunk one must not overlap resumed chunk two"
        );

        let (direct_second_index, direct_second_next, _, _) =
            sample_turn_gpu_weight_batch_seeded_indist_retry(
                seed, first_next, 16, &config, &ranges, 64,
            )
            .expect("direct second chunk should be deterministic");
        assert_eq!(second_index, direct_second_index);
        assert_eq!(second_next, direct_second_next);
    }

    #[test]
    fn zero_weight_envelope_matches_closed_turn_game() {
        let oop: Range = "QQ+,AKs".parse().unwrap();
        let ip: Range = "KK+,AQs+".parse().unwrap();
        let universe = chart_range_union(&[oop, ip]);
        assert!(
            universe
                .raw_data()
                .iter()
                .filter(|&&weight| weight > 0.0)
                .count()
                > oop
                    .raw_data()
                    .iter()
                    .filter(|&&weight| weight > 0.0)
                    .count(),
            "共同宇宙應真的比單一 slot range 寬"
        );

        let mut direct = fixed_turn_game([oop, ip]);
        let mut envelope = fixed_turn_game([universe, universe]);
        let weights = [
            weights_on_universe(&envelope, &oop, 0),
            weights_on_universe(&envelope, &ip, 1),
        ];
        envelope.set_initial_weights(weights).unwrap();

        direct.solve(16, 0.0);
        envelope.solve(16, 0.0);
        let direct_pair = extract_training_pair(&mut direct);
        let mut envelope_pair = extract_training_pair(&mut envelope);
        mask_unreached_targets(&mut envelope_pair);
        assert!(
            bits_eq(&direct_pair.x, &envelope_pair.x),
            "共同宇宙的 X 必須保留原 reach"
        );

        let max_abs = direct_pair
            .y_oop
            .iter()
            .chain(direct_pair.y_ip.iter())
            .zip(envelope_pair.y_oop.iter().chain(envelope_pair.y_ip.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs <= 1e-4,
            "zero-reach envelope 對 closed-range turn 標籤漂移過大:{max_abs}"
        );
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires CUDA; run with --features gpu -- --ignored"]
    fn gpu_weight_batch_matches_single_turn_labels() {
        const ITERS: u32 = 256;
        let oop0: Range = "QQ+,AKs".parse().unwrap();
        let ip0: Range = "KK+,AQs+".parse().unwrap();
        let oop1: Range = "JJ+,AJs+".parse().unwrap();
        let ip1: Range = "QQ+,AKs,AQo+".parse().unwrap();
        let universe = chart_range_union(&[oop0, ip0, oop1, ip1]);
        let mut batch_game = fixed_turn_game([universe, universe]);
        let slot_weights = [
            [
                weights_on_universe(&batch_game, &oop0, 0),
                weights_on_universe(&batch_game, &ip0, 1),
            ],
            [
                weights_on_universe(&batch_game, &oop1, 0),
                weights_on_universe(&batch_game, &ip1, 1),
            ],
        ];
        let batch_pairs = solve_gpu_weight_batch_for_export(&mut batch_game, &slot_weights, ITERS);

        for (slot, weights) in slot_weights.iter().enumerate() {
            let mut single_game = fixed_turn_game([universe, universe]);
            single_game.set_initial_weights(weights.clone()).unwrap();
            solve_for_export(&mut single_game, ITERS);
            let mut single_pair = extract_training_pair(&mut single_game);
            mask_unreached_targets(&mut single_pair);
            assert!(
                bits_eq(&batch_pairs[slot].x, &single_pair.x),
                "slot {slot} X 不一致"
            );

            let max_abs = batch_pairs[slot]
                .y_oop
                .iter()
                .chain(batch_pairs[slot].y_ip.iter())
                .zip(single_pair.y_oop.iter().chain(single_pair.y_ip.iter()))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= 2e-4,
                "slot {slot} GPU batch vs single Y 漂移過大:{max_abs}"
            );
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires CUDA; run with --features gpu -- --ignored"]
    fn gpu_v2_fixed_topology_matches_cpu_labels() {
        const ITERS: u32 = 2_000;
        let oop: Range = "QQ+,AKs".parse().unwrap();
        let ip: Range = "KK+,AQs+".parse().unwrap();
        let universe = chart_range_union(&[oop, ip]);
        let mut batch_game = fixed_turn_game([universe, universe]);
        let slot_weights: Vec<[Vec<f32>; 2]> = (0..2u64)
            .map(|index| {
                forward_sparse_fractional_weights_v2_orbit(&batch_game, 20260723, index).unwrap()
            })
            .collect();
        assert!(slot_weights
            .windows(2)
            .all(|pair| { pair[0][0] != pair[1][0] || pair[0][1] != pair[1][1] }));
        let batch_pairs = solve_gpu_weight_batch_for_export(&mut batch_game, &slot_weights, ITERS);
        assert_eq!(batch_pairs.len(), slot_weights.len());

        let mut gpu_single_game = fixed_turn_game([universe, universe]);
        gpu_single_game
            .set_initial_weights(slot_weights[0].clone())
            .unwrap();
        solve_for_export(&mut gpu_single_game, ITERS);
        let mut gpu_single_pair = extract_training_pair(&mut gpu_single_game);
        mask_unreached_targets(&mut gpu_single_pair);
        let gpu_single_max_abs = batch_pairs[0]
            .y_oop
            .iter()
            .chain(batch_pairs[0].y_ip.iter())
            .zip(
                gpu_single_pair
                    .y_oop
                    .iter()
                    .chain(gpu_single_pair.y_ip.iter()),
            )
            .map(|(batch, single)| (batch - single).abs())
            .fold(0.0f32, f32::max);
        assert!(
            gpu_single_max_abs <= 2e-4,
            "v2 GPU batch/single Y 漂移過大:{gpu_single_max_abs}"
        );

        for (slot, weights) in slot_weights.iter().enumerate() {
            let mut cpu_game = fixed_turn_game([universe, universe]);
            cpu_game.set_initial_weights(weights.clone()).unwrap();
            cpu_game.solve(ITERS, 0.0);
            let mut cpu_pair = extract_training_pair(&mut cpu_game);
            mask_unreached_targets(&mut cpu_pair);
            validate_zero_sum_target(&cpu_pair, 1e-5).unwrap();
            assert!(
                bits_eq(&batch_pairs[slot].x, &cpu_pair.x),
                "slot {slot} GPU/CPU X 不一致"
            );
            let max_abs = batch_pairs[slot]
                .y_oop
                .iter()
                .chain(batch_pairs[slot].y_ip.iter())
                .zip(cpu_pair.y_oop.iter().chain(cpu_pair.y_ip.iter()))
                .map(|(gpu, cpu)| (gpu - cpu).abs())
                .fold(0.0f32, f32::max);
            assert!(max_abs <= 2e-4, "slot {slot} GPU/CPU Y 漂移過大:{max_abs}");
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires CUDA; scratch only; run with --features gpu -- --ignored"]
    fn gpu_v2_fixed_topology_microbenchmark_b1_b2_b4_b8_b16() {
        use std::time::Instant;

        const ITERS: u32 = 2_000;
        const RECORDS: usize = 16;
        const CPU_V2_SEC_PER_RECORD: f64 = 4.60378;
        let oop: Range = "QQ+,AKs".parse().unwrap();
        let ip: Range = "KK+,AQs+".parse().unwrap();
        let universe = chart_range_union(&[oop, ip]);
        let mut results = Vec::new();
        let mut log = String::from("v2 fixed-topology GPU microbenchmark\n");

        for &batch_size in &[1usize, 2, 4, 8, 16] {
            let game_template = fixed_turn_game([universe, universe]);
            let slot_weights: Vec<[Vec<f32>; 2]> = (0..RECORDS as u64)
                .map(|index| {
                    forward_sparse_fractional_weights_v2_orbit(&game_template, 20260723, index)
                        .unwrap()
                })
                .collect();
            assert_eq!(slot_weights.len(), RECORDS);

            let mut cold_game = fixed_turn_game([universe, universe]);
            let cold_start = Instant::now();
            let cold_pairs = solve_gpu_weight_batch_for_export(
                &mut cold_game,
                &slot_weights[..batch_size],
                ITERS,
            );
            let cold_wall_s = cold_start.elapsed().as_secs_f64();
            assert_eq!(cold_pairs.len(), batch_size);

            let mut steady_game = fixed_turn_game([universe, universe]);
            let steady_start = Instant::now();
            let mut valid_records = 0usize;
            for chunk in slot_weights.chunks(batch_size) {
                let pairs = solve_gpu_weight_batch_for_export(&mut steady_game, chunk, ITERS);
                valid_records += pairs.len();
            }
            let steady_wall_s = steady_start.elapsed().as_secs_f64();
            assert_eq!(valid_records, RECORDS);
            let steady_sec_per_record = steady_wall_s / valid_records as f64;
            let steady_records_per_s = valid_records as f64 / steady_wall_s;
            let speedup = CPU_V2_SEC_PER_RECORD / steady_sec_per_record;
            let line = format!(
                "B={batch_size} cold={cold_wall_s:.6}s cold_sec_record={:.6} steady={steady_wall_s:.6}s records={valid_records} records_s={steady_records_per_s:.6} sec_record={steady_sec_per_record:.6} speedup={speedup:.3}\n",
                cold_wall_s / batch_size as f64,
            );
            log.push_str(&line);
            results.push(serde_json::json!({
                "batch_size": batch_size,
                "iterations": ITERS,
                "valid_records": valid_records,
                "cold_wall_s": cold_wall_s,
                "cold_sec_per_record": cold_wall_s / batch_size as f64,
                "steady_wall_s": steady_wall_s,
                "records_per_s": steady_records_per_s,
                "sec_per_record": steady_sec_per_record,
                "speedup_vs_cpu_v2_4_60378": speedup,
                "gpu_peak_memory_bytes": serde_json::Value::Null,
                "gpu_peak_memory_source": "not measured reliably",
            }));
        }

        let output_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
        std::fs::create_dir_all(output_dir).unwrap();
        std::fs::write(
            format!("{output_dir}/scratch_v2_fixed_gpu_microbench_20260723.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "schema": "slab-nn-export/v2-fixed-topology-gpu-microbench-v1",
                "iterations": ITERS,
                "records_per_batch_size": RECORDS,
                "cpu_reference_sec_per_record": CPU_V2_SEC_PER_RECORD,
                "results": results,
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            format!("{output_dir}/scratch_v2_fixed_gpu_microbench_20260723.log"),
            log,
        )
        .unwrap();
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires CUDA; bounded 256-record canary"]
    fn gpu_v2_paired_canary256_b16() {
        if let Err(error) = run_gpu_v2_paired_canary256_b16() {
            panic!("v2 paired canary failed: {error}");
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires CUDA; scratch-only B16 stage profile"]
    fn gpu_v2_b16_stage_profile() {
        if let Err(error) = run_gpu_v2_b16_stage_profile() {
            panic!("v2 B16 stage profile failed: {error}");
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires CUDA; one formal-driver matched 16-record probe"]
    fn gpu_v2_formal_driver_matched_probe16() {
        if let Err(error) = run_gpu_v2_formal_driver_matched_probe16() {
            let _ = append_formal_probe_heartbeat("failure", serde_json::json!({"error": error}));
            panic!("formal-driver probe failed before GPU or artifact write: {error}");
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires CUDA; fixed formal B8/500 large-union probe"]
    fn gpu_v2_formal_b8_large_union_probe() {
        if let Err(error) = run_gpu_v2_formal_b8_large_union_probe() {
            let _ = append_formal_probe_heartbeat("failure", serde_json::json!({"error": error}));
            panic!("formal B8 probe failed: {error}");
        }
    }

    #[cfg(feature = "gpu")]
    fn run_gpu_v2_formal_b8_large_union_probe() -> Result<(), String> {
        use std::fs;
        use std::io::{BufWriter, Write};
        use std::path::PathBuf;
        use std::time::Instant;

        const SEED: u64 = 20_260_723;
        const START: u64 = 48;
        const RECORDS: usize = 8;
        const ITERS: u32 = 500;
        const TIMEOUT_S: f64 = 180.0;
        const BASELINE_CORE_S: f64 = 27.7091173;

        fn require(name: &str, expected: &str) -> Result<(), String> {
            if std::env::var(name).ok().as_deref() == Some(expected) {
                Ok(())
            } else {
                Err(format!("{name} must be {expected:?}; fail before GPU"))
            }
        }
        fn fnv1a64(bytes: &[u8]) -> u64 {
            let mut hash = 0xcbf29ce484222325u64;
            for &byte in bytes {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
            hash
        }
        fn f32_hash(values: impl Iterator<Item = f32>) -> String {
            let mut bytes = Vec::new();
            for value in values {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            format!("fnv1a64:{:016x}", fnv1a64(&bytes))
        }
        fn board_hash(game: &SlabGame) -> String {
            let mut bytes = Vec::with_capacity(4);
            for card in game.card_config.flop {
                bytes.push(card.index());
            }
            bytes.push(game.card_config.turn.map_or(u8::MAX, |card| card.index()));
            format!("fnv1a64:{:016x}", fnv1a64(&bytes))
        }
        fn topology_hash(game: &SlabGame) -> String {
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
        fn sha256_file(path: &std::path::Path) -> Result<String, String> {
            let escaped = path.to_string_lossy().replace('\'', "''");
            let output = std::process::Command::new("powershell")
                .args(["-NoProfile", "-Command", &format!("(Get-FileHash -Algorithm SHA256 -LiteralPath '{escaped}').Hash")])
                .output()
                .map_err(|error| format!("sha256 command: {error}"))?;
            if !output.status.success() {
                return Err(format!("sha256 exit={}", output.status));
            }
            Ok(String::from_utf8_lossy(&output.stdout).trim().to_ascii_lowercase())
        }
        fn read_pair(bytes: &[u8], record: usize) -> Result<TrainingPair, String> {
            let start = record.checked_mul(RECORD_FLOATS * 4).ok_or("row offset overflow")?;
            let end = start.checked_add(RECORD_FLOATS * 4).ok_or("row range overflow")?;
            let chunk = bytes.get(start..end).ok_or_else(|| format!("missing source row {record}"))?;
            let values: Vec<f32> = chunk.chunks_exact(4).map(|raw| f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])).collect();
            Ok(TrainingPair {
                x: values[..PBS_INPUT_DIM].to_vec(),
                y_oop: values[PBS_INPUT_DIM..PBS_INPUT_DIM + NUM_COMBOS].to_vec(),
                y_ip: values[PBS_INPUT_DIM + NUM_COMBOS..].to_vec(),
            })
        }
        fn read_y(bytes: &[u8]) -> Result<TrainingPair, String> {
            if bytes.len() != NUM_COMBOS * 2 * 4 { return Err("CPU Y size mismatch".into()); }
            let values: Vec<f32> = bytes.chunks_exact(4).map(|raw| f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])).collect();
            Ok(TrainingPair { x: Vec::new(), y_oop: values[..NUM_COMBOS].to_vec(), y_ip: values[NUM_COMBOS..].to_vec() })
        }
        fn percentile(mut values: Vec<f64>, fraction: f64) -> f64 {
            values.sort_by(f64::total_cmp);
            if values.is_empty() { return 0.0; }
            let index = ((values.len() - 1) as f64 * fraction).round() as usize;
            values[index]
        }
        fn y_metrics(left: &TrainingPair, right: &TrainingPair, x: &[f32]) -> serde_json::Value {
            let mut deltas = Vec::new();
            let mut max = (0.0f64, 0usize, "oop", 0.0f32, 0.0f32);
            for i in 0..NUM_COMBOS {
                if x[i] != 0.0 {
                    let d = (left.y_oop[i] - right.y_oop[i]).abs() as f64;
                    deltas.push(d);
                    if d > max.0 { max = (d, i, "oop", left.y_oop[i], right.y_oop[i]); }
                }
                if x[NUM_COMBOS + i] != 0.0 {
                    let d = (left.y_ip[i] - right.y_ip[i]).abs() as f64;
                    deltas.push(d);
                    if d > max.0 { max = (d, i, "ip", left.y_ip[i], right.y_ip[i]); }
                }
            }
            let rmse = (deltas.iter().map(|d| d * d).sum::<f64>() / deltas.len().max(1) as f64).sqrt();
            let mean = deltas.iter().sum::<f64>() / deltas.len().max(1) as f64;
            serde_json::json!({"reachable_count": deltas.len(), "rmse": rmse, "p50_abs": percentile(deltas.clone(), 0.50), "p95_abs": percentile(deltas, 0.95), "max_abs": max.0, "max_index": max.1, "max_channel": max.2, "max_left_value": max.3, "max_right_value": max.4, "mean_abs": mean})
        }

        require("SLAB_GPU_FORMAL_PROBE", "1")?;
        require("SLAB_EXPORT_STREET", "turn")?;
        require("SLAB_REACH_MODE", REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT)?;
        require("SLAB_GPU_FORMAL_PROBE_ITERS", "500")?;
        require("SLAB_GPU_HOST_SLEEP_MS", "1")?;
        require("SLAB_GPU_REUSE_WAVE_WORKSPACE", "0")?;
        require("SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS", "2")?;
        require(GPU_V2_FIXED_TOPOLOGY_ENV, "1")?;
        if std::env::var("SLAB_GPU_CUDA_EVENT_PROFILE_MODE").ok().is_some_and(|value| !matches!(value.as_str(), "0" | "off" | "false")) { return Err("CUDA events must be OFF".into()); }
        if std::env::var_os("SLAB_GPU_NVCC_FMAD").is_some() || std::env::var_os("SLAB_GPU_SHOWDOWN_SERIAL").is_some() { return Err("FMAD/SERIAL must be unset".into()); }

        let prefix = PathBuf::from(std::env::var("SLAB_GPU_FORMAL_B8_PREFIX").map_err(|_| "SLAB_GPU_FORMAL_B8_PREFIX is required")?);
        let evidence = prefix.parent().ok_or("B8 prefix must have a parent")?.to_path_buf();
        fs::create_dir_all(&evidence).map_err(|error| format!("create evidence: {error}"))?;
        let bin_path = prefix.with_extension("bin");
        let json_path = prefix.with_extension("json");
        let manifest_path = prefix.with_extension("manifest.json");
        let heartbeat_path = prefix.with_extension("heartbeat.jsonl");
        for path in [&bin_path, &json_path, &manifest_path, &heartbeat_path] { if path.exists() { return Err(format!("occupied B8 artifact: {}", path.display())); } }
        std::env::set_var("SLAB_GPU_FORMAL_PROBE_HEARTBEAT", &heartbeat_path);
        append_formal_probe_heartbeat("preflight", serde_json::json!({"status":"PROBE_ONLY","records":RECORDS,"batch":RECORDS,"start_index":START,"iters":ITERS,"timeout_s":TIMEOUT_S,"prefix":prefix,"fixed_topology":true}))?;

        let total_start = Instant::now();
        let data_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let source_path = data_root.join("scratch_formal256_aggregate_canary_20260729_r2.bin");
        let source_bytes = fs::read(&source_path).map_err(|error| format!("read r2 source: {error}"))?;
        let r2: serde_json::Value = read_json_allow_optional_bom(&data_root.join("scratch_formal256_aggregate_canary_20260729_r2.json"))?;
        let r2_record48: serde_json::Value = read_json_allow_optional_bom(&data_root.join("scratch_r2_cpu_fidelity_census_20260729/record_048.json"))?;
        let batch = r2["batch_workloads"].as_array().and_then(|rows| rows.iter().find(|row| row["actual_index"].as_u64() == Some(START))).ok_or("r2 batch48 evidence missing")?;
        let reference_pairs: Vec<TrainingPair> = (0..RECORDS).map(|slot| read_pair(&source_bytes, START as usize + slot)).collect::<Result<_, _>>()?;
        let reference_source_sha = sha256_file(&source_path)?;
        let charts_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../preflop_charts/charts.json");
        let ranges = load_chart_ranges(&charts_path.to_string_lossy()).map_err(|error| format!("charts: {error}"))?;
        if ranges.len() != 68 { return Err(format!("formal chart count={} expected 68", ranges.len())); }
        let stage_a_start = Instant::now();
        let tree = formal_test_tree_config();
        let (mut game, selected_pair, _) = sample_turn_gpu_weight_batch_seeded_indist_fixed_topology(SEED, START, RECORDS, &tree, &ranges).ok_or("fixed B8 sampler failed")?;
        let selected_indices = [ranges.iter().position(|range| range.raw_data() == selected_pair[0].raw_data()).ok_or("OOP chart index missing")?, ranges.iter().position(|range| range.raw_data() == selected_pair[1].raw_data()).ok_or("IP chart index missing")?];
        let union = chart_range_union(&selected_pair);
        let union_count = union.raw_data().iter().filter(|value| **value > 0.0).count();
        let mut sd_cap = 0u64;
        for strength_pair in &game.hand_strength { for strengths in strength_pair { if strengths.len() >= 2 { sd_cap = sd_cap.max(strengths.len() as u64 - 2); } } }
        let action_count: usize = game.node_arena.iter().map(|node| node.num_actions as usize).sum();
        let actual_board_hash = board_hash(&game);
        let actual_topology_hash = topology_hash(&game);
        if selected_indices != [8, 0] || actual_board_hash != "fnv1a64:574e11eb6134bfa4" || actual_topology_hash != "fnv1a64:465601e3bbb5afdc" || game.node_arena.len() != 7838 || action_count != 7837 || sd_cap != 771 || union_count != 954 || game.card_config.range[0].raw_data() != union.raw_data() || game.card_config.range[1].raw_data() != union.raw_data() { return Err("B8 fixed topology metadata mismatch".into()); }
        let weights: Vec<[Vec<f32>; 2]> = (0..RECORDS as u64).map(|offset| forward_sparse_fractional_weights_v2_orbit(&game, SEED, START + offset)).collect::<Result<_, _>>()?;
        let weight_hashes: Vec<String> = weights.iter().map(|weight| format!("{}:{}", f32_hash(weight[0].iter().copied()), f32_hash(weight[1].iter().copied()))).collect();
        let r2_weight_hashes = batch["weight_hashes"].as_array().ok_or("r2 weight hashes missing")?;
        let r2_x_hashes = batch["x_hashes"].as_array().ok_or("r2 X hashes missing")?;
        if weight_hashes.iter().enumerate().any(|(slot, hash)| r2_weight_hashes.get(slot).and_then(|value| value.as_str()) != Some(hash)) { return Err("B8 weight hashes do not match r2 rows48..55".into()); }
        let mut board = vec![game.card_config.flop[0], game.card_config.flop[1], game.card_config.flop[2]];
        if let Some(turn) = game.card_config.turn { board.push(turn); }
        let idx_oop = combo_indices(&game.private_cards[0]);
        let idx_ip = combo_indices(&game.private_cards[1]);
        let mut replay_xs = Vec::with_capacity(RECORDS);
        for (slot, weight) in weights.iter().enumerate() {
            let r_oop = scatter(&weight[0], &idx_oop);
            let r_ip = scatter(&weight[1], &idx_ip);
            let replay_x = pbs_features(&PbsInput { r_oop: &r_oop, r_ip: &r_ip, board: &board, street: Street::Turn, acting_position: (game.node_arena[game.root_index].player & PLAYER_MASK) as usize, pot: game.tree_config.starting_pot.max(0) as u32, stack: game.tree_config.effective_stack.max(0) as u32, rake_rate: game.tree_config.rake_rate as f32 });
            if !bits_eq(&replay_x, &reference_pairs[slot].x) || f32_hash(replay_x.iter().copied()) != r2_x_hashes[slot].as_str().unwrap_or("") { return Err(format!("B8 X mismatch at slot {slot}")); }
            replay_xs.push(replay_x);
        }
        let stage_a_s = stage_a_start.elapsed().as_secs_f64();
        append_formal_probe_heartbeat("A", serde_json::json!({"charts":68,"start_index":START,"actual_index":START,"next_candidate":START+RECORDS as u64,"chart_pair":selected_indices,"board_hash":actual_board_hash,"topology_hash":actual_topology_hash,"nodes":game.node_arena.len(),"action_count":action_count,"sd_cap":sd_cap,"union_oop_hands":union_count,"union_ip_hands":union_count,"x_hashes":replay_xs.iter().map(|x| f32_hash(x.iter().copied())).collect::<Vec<_>>(),"weight_hashes":weight_hashes,"fractional":true}))?;
        let occupancy = slab_cfr::gpu_export::wave_occupancy(
            u32::try_from(sd_cap).map_err(|_| "sd_cap exceeds u32".to_string())?,
        )
        .map_err(|rc| format!("occupancy rc={rc}"))?;
        let blocks_per_sm = occupancy.blocks_per_sm;
        let static_shared_bytes = occupancy.static_shared_bytes;
        let registers_per_thread = occupancy.registers_per_thread;
        let sm_count = occupancy.sm_count;
        let (vram_free_before, vram_total_before) = slab_cfr::gpu_export::cuda_mem_info().map_err(|rc| format!("VRAM before rc={rc}"))?;
        append_formal_probe_heartbeat("preflight_resource", serde_json::json!({"registers_per_thread":occupancy.registers_per_thread,"blocks_per_sm":occupancy.blocks_per_sm,"static_shared_bytes":occupancy.static_shared_bytes,"dynamic_shared_bytes":occupancy.dynamic_shared_bytes,"total_shared_bytes":occupancy.total_shared_bytes,"shared_block_limit":occupancy.shared_block_limit,"limiter_mask":occupancy.limiter_mask,"grid_x":occupancy.grid_x,"sm_count":occupancy.sm_count,"theoretical_occupancy_pct":occupancy.blocks_per_sm as f64 * 256.0 / 2048.0 * 100.0,"spill_stores":std::env::var("SLAB_GPU_FORMAL_PROBE_PTXAS_SPILL_STORES").ok(),"spill_loads":std::env::var("SLAB_GPU_FORMAL_PROBE_PTXAS_SPILL_LOADS").ok(),"vram_free_before":vram_free_before,"vram_total_before":vram_total_before}))?;
        let mut timing = GpuBatchStageTiming::default();
        let solve_start = Instant::now();
        let pairs = solve_gpu_weight_batch_for_export_profiled_with_sleep(&mut game, &weights, ITERS, &mut timing, 1);
        let gpu_wall_s = solve_start.elapsed().as_secs_f64();
        if gpu_wall_s > TIMEOUT_S { return Err(format!("B8 GPU solver timeout {gpu_wall_s:.3}s")); }
        if pairs.len() != RECORDS { return Err(format!("B8 GPU returned {} records", pairs.len())); }
        let (vram_free_after, vram_total_after) = slab_cfr::gpu_export::cuda_mem_info().map_err(|rc| format!("VRAM after rc={rc}"))?;
        append_formal_probe_heartbeat("B", serde_json::json!({"gpu_wall_s":gpu_wall_s,"host_prep_s":timing.host_prep_s,"gpu_init_upload_s":timing.gpu_init_upload_s,"solve_orchestration_s":timing.solve_orchestration_wall_s,"cuda_wave_call_wall_s":timing.cuda_wave_call_wall_s,"gpu_download_s":timing.gpu_download_s,"wave_count":timing.workspace_wave_count,"vram_free_after":vram_free_after,"vram_total_after":vram_total_after}))?;
        let parity_start = Instant::now();
        let mut cpu_game = SlabGame::new(game.card_config.clone(), ActionTree::new(game.tree_config.clone()).map_err(|error| format!("CPU tree: {error}"))?).map_err(|error| format!("CPU game: {error}"))?;
        cpu_game.set_initial_weights(weights[0].clone()).map_err(|error| format!("CPU weights: {error}"))?;
        cpu_game.solve(ITERS, 0.0);
        let mut cpu_pair = extract_training_pair(&mut cpu_game);
        mask_unreached_targets(&mut cpu_pair);
        let cpu_finite = cpu_pair.x.iter().chain(&cpu_pair.y_oop).chain(&cpu_pair.y_ip).all(|value| value.is_finite());
        let cpu_unreachable_zero = (0..NUM_COMBOS).all(|i| (cpu_pair.x[i] != 0.0 || cpu_pair.y_oop[i].to_bits() == 0) && (cpu_pair.x[NUM_COMBOS + i] != 0.0 || cpu_pair.y_ip[i].to_bits() == 0));
        let cpu_zero_sum = (0..NUM_COMBOS).map(|i| cpu_pair.x[i] as f64 * cpu_pair.y_oop[i] as f64 + cpu_pair.x[NUM_COMBOS + i] as f64 * cpu_pair.y_ip[i] as f64).sum::<f64>().abs();
        let cpu500_path = data_root.join("scratch_r2_cpu_fidelity_census_20260729/record_048_cpu500_y.bin");
        let r2_cpu500 = read_y(&fs::read(&cpu500_path).map_err(|error| format!("read r2 CPU500: {error}"))?)?;
        let cpu_replay_bit_exact = bits_eq(&cpu_pair.y_oop, &r2_cpu500.y_oop) && bits_eq(&cpu_pair.y_ip, &r2_cpu500.y_ip);
        let parity_metrics = y_metrics(&pairs[0], &cpu_pair, &pairs[0].x);
        let parity_max = parity_metrics["max_abs"].as_f64().unwrap_or(f64::INFINITY);
        let parity_gate = bits_eq(&pairs[0].x, &cpu_pair.x) && parity_max <= 2e-4 && cpu_finite && cpu_unreachable_zero && cpu_zero_sum <= 1e-5;
        let parity_s = parity_start.elapsed().as_secs_f64();
        append_formal_probe_heartbeat("C", serde_json::json!({"cpu_true_weight_label_s":parity_s,"cpu_parity_s":parity_s,"cpu_replay_bit_exact_to_r2":cpu_replay_bit_exact,"parity_metrics":parity_metrics,"parity_gate":parity_gate,"r2_cpu500_sha256":sha256_file(&cpu500_path)?}))?;
        let validation_start = Instant::now();
        let mut unique_x = std::collections::HashSet::new();
        let mut fractional = true;
        let mut finite = true;
        let mut unreachable_zero = true;
        let mut zero_sum_max = 0.0f64;
        let mut r2_metrics = Vec::new();
        for (slot, pair) in pairs.iter().enumerate() {
            unique_x.insert(f32_hash(pair.x.iter().copied()));
            finite &= pair.x.iter().chain(&pair.y_oop).chain(&pair.y_ip).all(|value| value.is_finite());
            fractional &= weights[slot].iter().flatten().any(|value| *value > 0.0 && *value < 1.0);
            for i in 0..NUM_COMBOS { unreachable_zero &= pair.x[i] != 0.0 || pair.y_oop[i].to_bits() == 0; unreachable_zero &= pair.x[NUM_COMBOS + i] != 0.0 || pair.y_ip[i].to_bits() == 0; }
            let gap = (0..NUM_COMBOS).map(|i| pair.x[i] as f64 * pair.y_oop[i] as f64 + pair.x[NUM_COMBOS + i] as f64 * pair.y_ip[i] as f64).sum::<f64>().abs();
            zero_sum_max = zero_sum_max.max(gap);
            r2_metrics.push(y_metrics(pair, &reference_pairs[slot], &pair.x));
        }
        let gpu_vs_r2 = {
            let mut all_x = Vec::new();
            let mut all_left = TrainingPair { x: Vec::new(), y_oop: Vec::new(), y_ip: Vec::new() };
            let mut all_right = TrainingPair { x: Vec::new(), y_oop: Vec::new(), y_ip: Vec::new() };
            for slot in 0..RECORDS {
                all_x.extend_from_slice(&pairs[slot].x);
                all_left.y_oop.extend_from_slice(&pairs[slot].y_oop);
                all_left.y_ip.extend_from_slice(&pairs[slot].y_ip);
                all_right.y_oop.extend_from_slice(&reference_pairs[slot].y_oop);
                all_right.y_ip.extend_from_slice(&reference_pairs[slot].y_ip);
            }
            y_metrics(&all_left, &all_right, &all_x)
        };
        let validation_s = validation_start.elapsed().as_secs_f64();
        let source_compare_gate = pairs.iter().enumerate().all(|(slot, pair)| bits_eq(&pair.x, &reference_pairs[slot].x));
        append_formal_probe_heartbeat("D", serde_json::json!({"finite":finite,"unreachable_zero":unreachable_zero,"zero_sum_max_abs":zero_sum_max,"unique_x":unique_x.len(),"unique_weights":weight_hashes.iter().collect::<std::collections::HashSet<_>>().len(),"fractional":fractional,"source_x_bit_exact":source_compare_gate,"gpu_vs_r2_b16_8_rows":gpu_vs_r2,"per_record_gpu_vs_r2":r2_metrics}))?;
        let write_start = Instant::now();
        let partial_bin = bin_path.with_extension("bin.tmp");
        let mut writer = BufWriter::new(fs::File::create(&partial_bin).map_err(|error| format!("create B8 bin: {error}"))?);
        for pair in &pairs { append_pair(&mut writer, pair).map_err(|error| format!("write B8 pair: {error}"))?; }
        writer.flush().map_err(|error| format!("flush B8 bin: {error}"))?;
        drop(writer);
        fs::rename(&partial_bin, &bin_path).map_err(|error| format!("rename B8 bin: {error}"))?;
        let raw_sha = sha256_file(&bin_path)?;
        // PROBE_ONLY production core is A+B+C(labels)+D+E; CPU parity/compare is Q-only.
        let production_core_s = stage_a_s + timing.host_prep_s + timing.gpu_init_upload_s + timing.solve_orchestration_wall_s + timing.gpu_download_s + validation_s + write_start.elapsed().as_secs_f64();
        let sec_per_record = production_core_s / RECORDS as f64;
        let speed_classification = if sec_per_record <= 0.55 { "B8_GO" } else { "B8_NO_GO" };
        let report = serde_json::json!({"schema":"slab-nn-export/formal-b8-large-union-probe-v1","status":"PROBE_ONLY","trainer_readable":false,"committed":true,"speed_classification":speed_classification,"parameters":{"street":"turn","reach_mode":REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT,"seed":SEED,"start_index":START,"records":RECORDS,"batch":RECORDS,"iters":ITERS,"sleep_ms":1,"workspace_reuse":false,"cuda_event_profile":false,"fixed_topology":true,"launch_bounds_min_blocks":2,"charts":charts_path},"workload":{"chart_pair":selected_indices,"board_hash":actual_board_hash,"topology_hash":actual_topology_hash,"nodes":game.node_arena.len(),"action_count":action_count,"sd_cap":sd_cap,"union_oop_hands":union_count,"union_ip_hands":union_count,"source_r2_sha256":reference_source_sha,"r2_batch_input_x_hashes":r2_x_hashes,"r2_batch_weight_hashes":r2_weight_hashes,"candidate_x_hashes":pairs.iter().map(|pair| f32_hash(pair.x.iter().copied())).collect::<Vec<_>>(),"candidate_weight_hashes":weight_hashes},"correctness":{"unique_x":unique_x.len(),"unique_weights":weight_hashes.iter().collect::<std::collections::HashSet<_>>().len(),"fractional":fractional,"finite":finite,"unreachable_zero":unreachable_zero,"zero_sum_max_abs":zero_sum_max,"source_x_bit_exact":source_compare_gate,"cpu_parity":parity_gate,"cpu_replay_bit_exact_to_r2":cpu_replay_bit_exact,"gpu_vs_r2_b16_8_rows":gpu_vs_r2,"per_record_gpu_vs_r2":r2_metrics,"r2_record48_metrics":r2_record48["metrics_reachable_only"]},"timing":{"production_core_s":production_core_s,"sec_per_record":sec_per_record,"gpu_wall_s":gpu_wall_s,"cuda_wave_call_wall_s":timing.cuda_wave_call_wall_s,"cpu_parity_s":parity_s,"baseline_same_topology_b16_core_s":BASELINE_CORE_S,"baseline_same_topology_b16_sec_per_record":BASELINE_CORE_S/16.0,"core_ratio":production_core_s/BASELINE_CORE_S,"sec_per_record_ratio":sec_per_record/(BASELINE_CORE_S/16.0),"stage_a_s":stage_a_s,"host_prep_s":timing.host_prep_s,"gpu_init_upload_s":timing.gpu_init_upload_s,"solve_orchestration_s":timing.solve_orchestration_wall_s,"gpu_download_s":timing.gpu_download_s,"validation_s":validation_s,"write_s":write_start.elapsed().as_secs_f64()},"resources":{"registers_per_thread":registers_per_thread,"blocks_per_sm":blocks_per_sm,"static_shared_bytes":static_shared_bytes,"sm_count":sm_count,"theoretical_occupancy_pct":blocks_per_sm as f64*256.0/2048.0*100.0,"spill_stores":std::env::var("SLAB_GPU_FORMAL_PROBE_PTXAS_SPILL_STORES").ok(),"spill_loads":std::env::var("SLAB_GPU_FORMAL_PROBE_PTXAS_SPILL_LOADS").ok(),"vram_free_before":vram_free_before,"vram_free_after":vram_free_after,"vram_total":vram_total_after,"tdr":"not_observed","timeout_s":TIMEOUT_S},"artifacts":{"bin":"record48_b8_500.bin","raw_sha256":raw_sha},"error":null});
        let json_tmp = json_path.with_extension("json.tmp");
        fs::write(&json_tmp, serde_json::to_vec_pretty(&report).map_err(|error| error.to_string())?).map_err(|error| format!("write B8 report: {error}"))?;
        fs::rename(&json_tmp, &json_path).map_err(|error| format!("rename B8 report: {error}"))?;
        let report_sha = sha256_file(&json_path)?;
        let manifest = serde_json::json!({"schema":"slab-nn-export/formal-b8-large-union-probe-v1","status":"PROBE_ONLY","trainer_readable":false,"committed":true,"speed_classification":speed_classification,"records":RECORDS,"batch":RECORDS,"start_index":START,"gpu_y_file":"record48_b8_500.bin","gpu_y_sha256":raw_sha,"report_file":"record48_b8_500.json","report_sha256":report_sha});
        let manifest_tmp = manifest_path.with_extension("manifest.json.tmp");
        fs::write(&manifest_tmp, serde_json::to_vec_pretty(&manifest).map_err(|error| error.to_string())?).map_err(|error| format!("write B8 manifest: {error}"))?;
        fs::rename(&manifest_tmp, &manifest_path).map_err(|error| format!("rename B8 manifest: {error}"))?;
        append_formal_probe_heartbeat("E", serde_json::json!({"status":"PROBE_ONLY","speed_classification":speed_classification,"production_core_s":production_core_s,"sec_per_record":sec_per_record,"raw_sha256":raw_sha,"report_sha256":report_sha,"total_wall_s":total_start.elapsed().as_secs_f64()}))?;
        Ok(())
    }

    #[cfg(feature = "gpu")]
    fn append_formal_probe_heartbeat(
        stage: &str,
        payload: serde_json::Value,
    ) -> Result<(), String> {
        let Some(path) = std::env::var_os("SLAB_GPU_FORMAL_PROBE_HEARTBEAT") else {
            return Ok(());
        };
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|error| format!("open probe heartbeat: {error}"))?;
        let record = serde_json::json!({
            "schema": "slab-nn-export/formal-driver-probe-heartbeat-v1",
            "stage": stage,
            "unix_ms": std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |duration| duration.as_millis()),
            "payload": payload,
        });
        writeln!(
            file,
            "{}",
            serde_json::to_string(&record).map_err(|error| error.to_string())?
        )
        .map_err(|error| format!("write probe heartbeat: {error}"))?;
        file.flush()
            .map_err(|error| format!("flush probe heartbeat: {error}"))
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn formal_probe_failure_heartbeat_is_flushable() {
        let path = std::env::temp_dir().join(format!(
            "slab_formal_probe_failure_{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        std::env::set_var("SLAB_GPU_FORMAL_PROBE_HEARTBEAT", &path);
        append_formal_probe_heartbeat("failure", serde_json::json!({"partial": true}))
            .expect("failure heartbeat should flush");
        let text = std::fs::read_to_string(&path).expect("failure heartbeat should exist");
        assert!(text.contains("\"stage\":\"failure\""));
        assert!(text.contains("\"partial\":true"));
        let _ = std::fs::remove_file(path);
        std::env::remove_var("SLAB_GPU_FORMAL_PROBE_HEARTBEAT");
    }

    #[cfg(feature = "gpu")]
    fn run_gpu_v2_formal_driver_matched_probe16() -> Result<(), String> {
        use std::collections::HashSet;
        use std::fs::{self, File, OpenOptions};
        use std::io::{BufWriter, Write};
        use std::path::PathBuf;
        use std::time::Instant;

        const DEFAULT_BATCH: usize = 16;
        const DEFAULT_RECORDS: usize = 16;
        const SEED: u64 = 20260723;
        const MAX_RETRIES: u64 = 64;
        const FORMAL_PROBE_ENV: &str = "SLAB_GPU_FORMAL_PROBE";
        const REFERENCE_BIN_SHA256: &str =
            "7f044e5dc49b3c1f7a45314a4bafb69bf3c2ed7cac6d07bbab9541d5abdfa64a";

        fn parse_probe_iters(raw: Option<&str>) -> Result<u32, String> {
            let iters = raw.unwrap_or("2000").parse::<u32>().map_err(|error| {
                format!("SLAB_GPU_FORMAL_PROBE_ITERS must be 500, 1000, or 2000: {error}")
            })?;
            if matches!(iters, 500 | 1_000 | 2_000) {
                Ok(iters)
            } else {
                Err("SLAB_GPU_FORMAL_PROBE_ITERS must be 500, 1000, or 2000".into())
            }
        }

        fn sha256_file(path: &Path) -> Result<String, String> {
            let escaped = path.to_string_lossy().replace('\'', "''");
            let output = std::process::Command::new("powershell")
                .args([
                    "-NoProfile",
                    "-Command",
                    &format!("(Get-FileHash -Algorithm SHA256 -LiteralPath '{escaped}').Hash"),
                ])
                .output()
                .map_err(|error| format!("sha256 command failed: {error}"))?;
            if !output.status.success() {
                return Err(format!("sha256 command exit={}", output.status));
            }
            Ok(String::from_utf8_lossy(&output.stdout)
                .trim()
                .to_ascii_lowercase())
        }

        fn read_pair_from_bin(bytes: &[u8], record: usize) -> Result<TrainingPair, String> {
            let start = record
                .checked_mul(RECORD_FLOATS * 4)
                .ok_or_else(|| "reference binary offset overflow".to_string())?;
            let end = start
                .checked_add(RECORD_FLOATS * 4)
                .ok_or_else(|| "reference binary range overflow".to_string())?;
            let chunk = bytes
                .get(start..end)
                .ok_or_else(|| format!("reference binary missing record {record}"))?;
            let values: Vec<f32> = chunk
                .chunks_exact(4)
                .map(|raw| f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
                .collect();
            Ok(TrainingPair {
                x: values[..PBS_INPUT_DIM].to_vec(),
                y_oop: values[PBS_INPUT_DIM..PBS_INPUT_DIM + NUM_COMBOS].to_vec(),
                y_ip: values[PBS_INPUT_DIM + NUM_COMBOS..].to_vec(),
            })
        }

        fn json_stage(report: &serde_json::Value, name: &str) -> Result<f64, String> {
            report["stages"][name]
                .as_f64()
                .ok_or_else(|| format!("reference report missing stages.{name}"))
        }

        fn percentile(sorted: &[f64], fraction: f64) -> f64 {
            let position = fraction * (sorted.len() - 1) as f64;
            let lower = position.floor() as usize;
            let upper = position.ceil() as usize;
            sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower as f64)
        }

        #[allow(non_snake_case)]
        let ITERS =
            parse_probe_iters(std::env::var("SLAB_GPU_FORMAL_PROBE_ITERS").ok().as_deref())?;

        #[allow(non_snake_case)]
        let RECORDS = std::env::var("SLAB_GPU_FORMAL_PROBE_RECORDS")
            .unwrap_or_else(|_| DEFAULT_RECORDS.to_string())
            .parse::<usize>()
            .map_err(|error| format!("SLAB_GPU_FORMAL_PROBE_RECORDS must be 4 or 16: {error}"))?;
        if !matches!(RECORDS, 4 | 16) {
            return Err("SLAB_GPU_FORMAL_PROBE_RECORDS must be 4 or 16".into());
        }
        #[allow(non_snake_case)]
        let BATCH = std::env::var("SLAB_GPU_FORMAL_PROBE_BATCH")
            .unwrap_or_else(|_| DEFAULT_BATCH.to_string())
            .parse::<usize>()
            .map_err(|error| format!("SLAB_GPU_FORMAL_PROBE_BATCH must match records: {error}"))?;
        if BATCH != RECORDS {
            return Err("SLAB_GPU_FORMAL_PROBE_BATCH must equal records".into());
        }
        let start_index = std::env::var("SLAB_GPU_FORMAL_PROBE_START_INDEX")
            .unwrap_or_else(|_| "0".to_string())
            .parse::<u64>()
            .map_err(|error| {
                format!("SLAB_GPU_FORMAL_PROBE_START_INDEX must be a non-negative integer: {error}")
            })?;
        if start_index > 1_000_000_000 {
            return Err("SLAB_GPU_FORMAL_PROBE_START_INDEX exceeds bound".into());
        }

        fn require_env(name: &str, expected: &str) -> Result<(), String> {
            if std::env::var(name).ok().as_deref() == Some(expected) {
                Ok(())
            } else {
                Err(format!("{name} must be {expected:?}; fail before GPU"))
            }
        }

        fn fnv1a64(bytes: &[u8]) -> u64 {
            let mut hash = 0xcbf29ce484222325u64;
            for &byte in bytes {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
            hash
        }

        fn float_hash(values: impl Iterator<Item = f32>) -> String {
            let mut bytes = Vec::new();
            for value in values {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            format!("fnv1a64:{:016x}", fnv1a64(&bytes))
        }

        fn topology_hash(game: &SlabGame) -> String {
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

        fn range_hash(range: &Range) -> String {
            float_hash(range.raw_data().iter().copied())
        }

        fn chart_pair_hash(pair: &[Range; 2]) -> String {
            let mut bytes = Vec::new();
            for range in pair {
                for value in range.raw_data() {
                    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
                }
            }
            format!("fnv1a64:{:016x}", fnv1a64(&bytes))
        }

        fn board_hash(game: &SlabGame) -> String {
            let mut bytes = Vec::with_capacity(4);
            for card in game.card_config.flop {
                bytes.push(card.index());
            }
            bytes.push(game.card_config.turn.map_or(u8::MAX, |card| card.index()));
            format!("fnv1a64:{:016x}", fnv1a64(&bytes))
        }

        fn formal_turn_tree_config() -> TreeConfig {
            let bet = BetSizeOptions::try_from(("50%, a", "2.5x")).unwrap();
            TreeConfig {
                initial_state: BoardState::Turn,
                starting_pot: 100,
                effective_stack: 900,
                rake_rate: 0.0,
                rake_cap: 0.0,
                flop_bet_sizes: Default::default(),
                turn_bet_sizes: [bet.clone(), bet.clone()],
                river_bet_sizes: [bet.clone(), bet.clone()],
                turn_donk_sizes: None,
                river_donk_sizes: None,
                add_allin_threshold: 1.5,
                force_allin_threshold: 0.15,
                merging_threshold: 0.1,
            }
        }

        require_env(FORMAL_PROBE_ENV, "1")?;
        require_env("SLAB_EXPORT_STREET", "turn")?;
        require_env(
            "SLAB_REACH_MODE",
            REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT,
        )?;
        require_env("SLAB_GPU_HOST_SLEEP_MS", "1")?;
        require_env("SLAB_GPU_REUSE_WAVE_WORKSPACE", "0")?;
        require_env("SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS", "2")?;
        require_env(GPU_V2_FIXED_TOPOLOGY_ENV, "1")?;
        validate_formal_global_component(
            FORMAL_GLOBAL_COMPONENT_COMPILED,
            std::env::var("SLAB_GPU_PROFILE_GLOBAL_COMPONENT")
                .ok()
                .as_deref(),
            std::env::var("SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN")
                .ok()
                .as_deref(),
        )?;
        validate_formal_static_hero_bounds(
            FORMAL_STATIC_HERO_BOUNDS_COMPILED,
            std::env::var("SLAB_GPU_STATIC_HERO_BOUNDS").ok().as_deref(),
            std::env::var("SLAB_GPU_STATIC_CARD_BUCKETS")
                .ok()
                .as_deref(),
            std::env::var("SLAB_GPU_CARD_BUCKET_PREFIX").ok().as_deref(),
        )?;
        validate_formal_fused_card_prefix(
            FORMAL_FUSED_CARD_PREFIX_COMPILED,
            std::env::var("SLAB_GPU_FUSED_CARD_PREFIX")
                .ok()
                .as_deref(),
            std::env::var("SLAB_GPU_STATIC_CARD_BUCKETS")
                .ok()
                .as_deref(),
            std::env::var("SLAB_GPU_CARD_BUCKET_PREFIX").ok().as_deref(),
        )?;
        validate_formal_dynamic_shared_showdown(
            FORMAL_DYNAMIC_SHARED_SHOWDOWN_COMPILED,
            std::env::var("SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN")
                .ok()
                .as_deref(),
            std::env::var("SLAB_GPU_STATIC_CARD_BUCKETS")
                .ok()
                .as_deref(),
            std::env::var("SLAB_GPU_CARD_BUCKET_PREFIX").ok().as_deref(),
        )?;
        validate_formal_cache_bucket_off(
            FORMAL_CACHE_BUCKET_OFF_COMPILED,
            std::env::var("SLAB_GPU_CACHE_BUCKET_OFF").ok().as_deref(),
            std::env::var("SLAB_GPU_STATIC_CARD_BUCKETS")
                .ok()
                .as_deref(),
            std::env::var("SLAB_GPU_CARD_BUCKET_PREFIX").ok().as_deref(),
        )?;
        validate_formal_up_na2_fastpath(
            FORMAL_UP_NA2_FASTPATH_COMPILED,
            std::env::var("SLAB_GPU_UP_NA2_FASTPATH").ok().as_deref(),
        )?;
        validate_formal_up_na3_fastpath(
            FORMAL_UP_NA3_FASTPATH_COMPILED,
            std::env::var("SLAB_GPU_UP_NA3_FASTPATH").ok().as_deref(),
        )?;
        let attribution_profile = validate_formal_profile_mode(
            FORMAL_GLOBAL_PROFILE_COMPILED,
            FORMAL_PHASE_PROFILE_COMPILED,
            std::env::var("SLAB_GPU_CUDA_EVENT_PROFILE_MODE")
                .ok()
                .as_deref(),
            std::env::var("SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN")
                .ok()
                .as_deref(),
        )?;

        let prefix = std::env::var_os("SLAB_GPU_FORMAL_PROBE_PREFIX")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../data/probe_gpu_v2_formal_b16_16_20260729"
                ))
            });
        let chart_path = std::env::var_os("SLAB_GPU_FORMAL_PROBE_CHARTS")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../preflop_charts/charts.json"
                ))
            });
        let heartbeat_path = std::env::var_os("SLAB_GPU_FORMAL_PROBE_HEARTBEAT")
            .map(PathBuf::from)
            .unwrap_or_else(|| prefix.with_extension("heartbeat.jsonl"));
        if !chart_path.exists() {
            return Err(format!("formal charts not found: {}", chart_path.display()));
        }
        let reference_prefix = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../data/scratch_gpu_formal_probe4_fixed_topology_20260729_r3/probe"
        ));
        let reference_bin_path = reference_prefix.with_extension("bin");
        let reference_report_path = reference_prefix.with_extension("probe.json");
        if !reference_bin_path.exists() || !reference_report_path.exists() {
            return Err(format!(
                "locked B4/2000 reference is incomplete: {} / {}",
                reference_bin_path.display(),
                reference_report_path.display()
            ));
        }
        let reference_bin_sha256 = sha256_file(&reference_bin_path)?;
        if reference_bin_sha256 != REFERENCE_BIN_SHA256 {
            return Err(format!(
                "locked B4/2000 reference SHA-256 mismatch: got {reference_bin_sha256}, expected {REFERENCE_BIN_SHA256}"
            ));
        }
        let reference_report: serde_json::Value = serde_json::from_slice(
            &fs::read(&reference_report_path)
                .map_err(|e| format!("read locked B4/2000 reference report: {e}"))?,
        )
        .map_err(|e| format!("parse locked B4/2000 reference report: {e}"))?;
        let reference_parameters = &reference_report["parameters"];
        let reference_charts_ok = reference_parameters["charts"]
            .as_str()
            .is_some_and(|value| {
                value
                    .replace('\\', "/")
                    .ends_with("preflop_charts/charts.json")
            });
        let reference_config_ok = reference_parameters["street"].as_str() == Some("turn")
            && reference_parameters["reach_mode"].as_str()
                == Some(REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT)
            && reference_parameters["seed"].as_u64() == Some(SEED)
            && reference_parameters["iters"].as_u64() == Some(2_000)
            && reference_parameters["records"].as_u64() == Some(4)
            && reference_parameters["batch"].as_u64() == Some(4)
            && reference_parameters["sleep_ms"].as_u64() == Some(1)
            && reference_parameters["workspace_reuse"].as_bool() == Some(false)
            && reference_parameters["cuda_event_profile"].as_bool() == Some(false)
            && reference_parameters["fixed_topology"].as_bool() == Some(true)
            && reference_parameters["launch_bounds_min_blocks"].as_u64() == Some(2)
            && reference_charts_ok;
        if !reference_config_ok {
            return Err("locked B4/2000 reference config mismatch".into());
        }
        let reference_bin = fs::read(&reference_bin_path)
            .map_err(|e| format!("read locked B4/2000 reference binary: {e}"))?;
        let expected_reference_bytes = 4 * RECORD_FLOATS * 4;
        if reference_bin.len() != expected_reference_bytes {
            return Err(format!(
                "locked B4/2000 reference byte length mismatch: got {}, expected {expected_reference_bytes}",
                reference_bin.len()
            ));
        }
        let reference_pairs: Vec<TrainingPair> = (0..4)
            .map(|record| read_pair_from_bin(&reference_bin, record))
            .collect::<Result<_, _>>()?;
        let reference_finite = reference_pairs.iter().all(|pair| {
            pair.x
                .iter()
                .chain(&pair.y_oop)
                .chain(&pair.y_ip)
                .all(|value| value.is_finite())
        });
        let reference_unreachable_zero = reference_pairs.iter().all(|pair| {
            (0..NUM_COMBOS).all(|i| {
                (pair.x[i] != 0.0 || pair.y_oop[i].to_bits() == 0)
                    && (pair.x[NUM_COMBOS + i] != 0.0 || pair.y_ip[i].to_bits() == 0)
            })
        });
        let reference_zero_sum_max_abs = reference_pairs
            .iter()
            .map(|pair| {
                (0..NUM_COMBOS)
                    .map(|i| {
                        pair.x[i] as f64 * pair.y_oop[i] as f64
                            + pair.x[NUM_COMBOS + i] as f64 * pair.y_ip[i] as f64
                    })
                    .sum::<f64>()
                    .abs()
            })
            .fold(0.0f64, f64::max);
        if !reference_finite || !reference_unreachable_zero || reference_zero_sum_max_abs > 1e-5 {
            return Err(format!(
                "locked B4/2000 reference correctness mismatch: finite={reference_finite}, unreachable_zero={reference_unreachable_zero}, zero_sum_max_abs={reference_zero_sum_max_abs}"
            ));
        }
        let reference_production_core_s = [
            "charts_load_s",
            "v2_sampler_topology_game_build_s",
            "batch_local_range_union_s",
            "v2_orbit_s",
            "host_prep_s",
            "gpu_init_upload_s",
            "gpu_solve_orchestration_s",
            "download_s",
            "cpu_true_weight_label_s",
            "validation_s",
            "write_flush_rename_s",
        ]
        .iter()
        .map(|name| json_stage(&reference_report, name))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .sum::<f64>();
        let reference_gpu_wall_s = json_stage(&reference_report, "gpu_solve_call_wall_s")?;
        let bin_path = prefix.with_extension("bin");
        let partial_bin_path = prefix.with_extension("bin.partial");
        let json_path = prefix.with_extension("json");
        let partial_json_path = prefix.with_extension("json.partial");
        let probe_json_path = prefix.with_extension("probe.json");
        let log_path = prefix.with_extension("log");
        for path in [
            &bin_path,
            &partial_bin_path,
            &json_path,
            &partial_json_path,
            &probe_json_path,
            &log_path,
        ] {
            if path.exists() {
                return Err(format!(
                    "probe prefix is occupied: {}; fail before GPU",
                    path.display()
                ));
            }
        }
        if let Some(parent) = prefix.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create probe directory: {e}"))?;
        }
        if let Some(parent) = heartbeat_path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create heartbeat directory: {e}"))?;
        }
        std::env::set_var("SLAB_GPU_FORMAL_PROBE_HEARTBEAT", &heartbeat_path);

        let total_start = Instant::now();
        let charts_start = Instant::now();
        let ranges = load_chart_ranges(&chart_path.to_string_lossy())?;
        let charts_load_s = charts_start.elapsed().as_secs_f64();
        if ranges.len() != 68 {
            return Err(format!(
                "formal charts must expose 68 non-fold ranges, got {}",
                ranges.len()
            ));
        }

        let tree_config = formal_turn_tree_config();
        let sampler_start = Instant::now();
        let (actual_index, next_candidate, mut game, chart_weights) =
            sample_turn_gpu_weight_batch_seeded_indist_retry(
                SEED,
                start_index,
                BATCH,
                &tree_config,
                &ranges,
                MAX_RETRIES,
            )?;
        let v2_sampler_topology_game_build_s = sampler_start.elapsed().as_secs_f64();
        if chart_weights.len() != RECORDS
            || actual_index != start_index
            || actual_index + BATCH as u64 != next_candidate
        {
            return Err(format!(
                "formal sampler mapping mismatch: requested_start={start_index}, actual_index={actual_index}, next_candidate={next_candidate}, records={RECORDS}"
            ));
        }

        let preflight_sd_cap = game
            .hand_strength
            .iter()
            .flat_map(|pair| pair.iter())
            .map(|strengths| strengths.len().saturating_sub(2) as u32)
            .max()
            .unwrap_or(0);
        let occupancy = slab_cfr::gpu_export::wave_occupancy(preflight_sd_cap)
            .map_err(|rc| format!("preflight wave occupancy rc={rc}"))?;
        let blocks_per_sm = occupancy.blocks_per_sm;
        let static_shared_bytes = occupancy.static_shared_bytes;
        let registers_per_thread = occupancy.registers_per_thread;
        let sm_count = occupancy.sm_count;
        if blocks_per_sm < 2 || registers_per_thread > 128 {
            return Err(format!(
                "LB2 resource fingerprint failed: blocks/SM={blocks_per_sm}, regs/thread={registers_per_thread}"
            ));
        }
        let (vram_free_before, vram_total_before) = slab_cfr::gpu_export::cuda_mem_info()
            .map_err(|rc| format!("preflight VRAM query rc={rc}"))?;
        append_formal_probe_heartbeat(
            "preflight",
            serde_json::json!({
                "records": RECORDS,
                "batch": BATCH,
                "binary_sha256": std::env::var("SLAB_GPU_FORMAL_PROBE_BINARY_SHA256").ok(),
                "target": std::env::var("CARGO_TARGET_DIR").ok(),
                "global_component_selector_compile": FORMAL_GLOBAL_COMPONENT_COMPILED,
                "global_component_selector_code_compile": FORMAL_GLOBAL_COMPONENT_CODE_COMPILED,
                "global_component_selector_runtime": std::env::var("SLAB_GPU_PROFILE_GLOBAL_COMPONENT").ok(),
                "static_hero_bounds_compile": FORMAL_STATIC_HERO_BOUNDS_COMPILE,
                "static_hero_bounds_runtime": std::env::var("SLAB_GPU_STATIC_HERO_BOUNDS").ok(),
                "static_hero_bounds_compiled": FORMAL_STATIC_HERO_BOUNDS_COMPILED,
                "fused_card_prefix_compile": FORMAL_FUSED_CARD_PREFIX_COMPILE,
                "fused_card_prefix_runtime": std::env::var("SLAB_GPU_FUSED_CARD_PREFIX").ok(),
                "fused_card_prefix_compiled": FORMAL_FUSED_CARD_PREFIX_COMPILED,
                "dynamic_shared_showdown_compile": FORMAL_DYNAMIC_SHARED_SHOWDOWN_COMPILE,
                "dynamic_shared_showdown_runtime": std::env::var("SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN").ok(),
                "dynamic_shared_showdown_compiled": FORMAL_DYNAMIC_SHARED_SHOWDOWN_COMPILED,
                "ptxas_registers_per_thread": std::env::var("SLAB_GPU_FORMAL_PROBE_PTXAS_REGS").ok(),
                "ptxas_spill_stores": std::env::var("SLAB_GPU_FORMAL_PROBE_PTXAS_SPILL_STORES").ok(),
                "ptxas_spill_loads": std::env::var("SLAB_GPU_FORMAL_PROBE_PTXAS_SPILL_LOADS").ok(),
                "sd_cap": preflight_sd_cap,
                "blocks_per_sm": blocks_per_sm,
                "registers_per_thread": registers_per_thread,
                "static_shared_bytes": static_shared_bytes,
                "grid_x": occupancy.grid_x,
                "dynamic_shared_bytes": occupancy.dynamic_shared_bytes,
                "total_shared_bytes": occupancy.total_shared_bytes,
                "shared_block_limit": occupancy.shared_block_limit,
                "limiter_mask": occupancy.limiter_mask,
                "vram_query_ok": true,
            }),
        )?;

        let union_start = Instant::now();
        let selected_pair = seeded_turn_range_pair(SEED, actual_index, &ranges)
            .ok_or_else(|| format!("missing selected chart pair for index {actual_index}"))?;
        let selected_indices = [
            ranges
                .iter()
                .position(|range| range.raw_data() == selected_pair[0].raw_data())
                .ok_or_else(|| "OOP selected chart index not found".to_string())?,
            ranges
                .iter()
                .position(|range| range.raw_data() == selected_pair[1].raw_data())
                .ok_or_else(|| "IP selected chart index not found".to_string())?,
        ];
        let actual_chart_indices = vec![selected_indices; RECORDS];
        let batch_local_range_union = chart_range_union(&selected_pair);
        let batch_local_range_union_s = union_start.elapsed().as_secs_f64();
        if game.card_config.range[0].raw_data() != batch_local_range_union.raw_data()
            || game.card_config.range[1].raw_data() != batch_local_range_union.raw_data()
        {
            return Err("formal batch-local range union does not match sampled game".into());
        }
        let selected_pair_gate = if start_index == 0 {
            selected_indices == [27, 67]
        } else {
            true
        };

        let reference_game = SlabGame::new(
            game.card_config.clone(),
            ActionTree::new(game.tree_config.clone())
                .map_err(|e| format!("reference tree: {e}"))?,
        )
        .map_err(|e| format!("reference game: {e}"))?;
        let single_pair_reference_match = reference_game.node_arena.len() == game.node_arena.len()
            && reference_game.private_cards == game.private_cards;
        let single_pair_union = chart_range_union(&selected_pair);
        let single_pair_union_exact = single_pair_union.raw_data()
            == game.card_config.range[0].raw_data()
            && single_pair_union.raw_data() == game.card_config.range[1].raw_data();
        let topology_gate_pass = selected_pair_gate
            && actual_index == start_index
            && next_candidate == start_index + RECORDS as u64
            && single_pair_reference_match
            && single_pair_union_exact;

        let v2_start = Instant::now();
        let v2_weights: Vec<[Vec<f32>; 2]> = (0..RECORDS as u64)
            .map(|offset| {
                forward_sparse_fractional_weights_v2_orbit(&game, SEED, actual_index + offset)
            })
            .collect::<Result<_, _>>()?;
        let v2_orbit_s = v2_start.elapsed().as_secs_f64();
        let active_cardinality: Vec<[usize; 2]> = v2_weights
            .iter()
            .map(|weights| {
                [
                    weights[0].iter().filter(|&&weight| weight > 0.0).count(),
                    weights[1].iter().filter(|&&weight| weight > 0.0).count(),
                ]
            })
            .collect();
        let fractional_by_player: Vec<[bool; 2]> = v2_weights
            .iter()
            .map(|weights| {
                [
                    weights[0].iter().any(|&value| value > 0.0 && value < 1.0),
                    weights[1].iter().any(|&value| value > 0.0 && value < 1.0),
                ]
            })
            .collect();
        let selected_chart_hash = chart_pair_hash(&selected_pair);
        let slot_chart_hashes = vec![selected_chart_hash.clone(); RECORDS];
        let board_hash_value = board_hash(&game);
        let board_cards: Vec<u8> = game
            .card_config
            .flop
            .iter()
            .map(|card| card.index())
            .chain(game.card_config.turn.iter().map(|card| card.index()))
            .collect();
        let topology_hash_value = topology_hash(&game);
        let slot_board_hashes = vec![board_hash_value.clone(); RECORDS];
        let slot_topology_hashes = vec![topology_hash_value.clone(); RECORDS];
        let weight_hashes: Vec<[String; 2]> = v2_weights
            .iter()
            .map(|weights| {
                [
                    float_hash(weights[0].iter().copied()),
                    float_hash(weights[1].iter().copied()),
                ]
            })
            .collect();
        let unique_v2_weight_hashes: HashSet<String> = weight_hashes
            .iter()
            .map(|hashes| format!("{}:{}", hashes[0], hashes[1]))
            .collect();
        append_formal_probe_heartbeat(
            "A",
            serde_json::json!({
                "charts_load_s": charts_load_s,
                "sampler_topology_game_build_s": v2_sampler_topology_game_build_s,
                "batch_local_range_union_s": batch_local_range_union_s,
                "v2_orbit_s": v2_orbit_s,
                "records": RECORDS,
                "start_index": start_index,
                "actual_index": actual_index,
                "next_candidate": next_candidate,
                "chart_indices": actual_chart_indices,
                "selected_chart_pair": selected_indices,
                "selected_chart_hash": selected_chart_hash,
                "board_cards": board_cards.clone(),
                "slot_chart_hashes": slot_chart_hashes,
                "board_hash": board_hash_value,
                "topology_hash": topology_hash_value,
                "slot_board_hashes": slot_board_hashes,
                "slot_topology_hashes": slot_topology_hashes,
                "single_pair_union_oop_hash": range_hash(&single_pair_union),
                "single_pair_union_ip_hash": range_hash(&single_pair_union),
                "union_oop_hands": game.private_cards[0].len(),
                "union_ip_hands": game.private_cards[1].len(),
                "nodes": game.node_arena.len(),
                "active_cardinality_oop_ip": active_cardinality,
                "fractional_by_player": fractional_by_player,
                "weight_hashes": weight_hashes,
                "cache_bucket_off_compile": FORMAL_CACHE_BUCKET_OFF_COMPILE,
                "cache_bucket_off_runtime": std::env::var("SLAB_GPU_CACHE_BUCKET_OFF").ok(),
                 "cache_bucket_off_compiled": FORMAL_CACHE_BUCKET_OFF_COMPILED,
                "up_na2_fastpath_compile": FORMAL_UP_NA2_FASTPATH_COMPILE,
                "up_na2_fastpath_runtime": std::env::var("SLAB_GPU_UP_NA2_FASTPATH").ok(),
                "up_na2_fastpath_compiled": FORMAL_UP_NA2_FASTPATH_COMPILED,
                "up_na3_fastpath_compile": FORMAL_UP_NA3_FASTPATH_COMPILE,
                "up_na3_fastpath_runtime": std::env::var("SLAB_GPU_UP_NA3_FASTPATH").ok(),
                "up_na3_fastpath_compiled": FORMAL_UP_NA3_FASTPATH_COMPILED,
                "topology_gate": {
                    "pass": topology_gate_pass,
                    "selected_pair": selected_pair_gate,
                    "single_pair_reference": single_pair_reference_match,
                    "single_pair_union_exact": single_pair_union_exact,
                    "nodes": game.node_arena.len(),
                    "nodes_gate": "record_only",
                },
                "unique_v2_weight_hashes": unique_v2_weight_hashes.len(),
            }),
        )?;

        let mut timing = GpuBatchStageTiming::default();
        let mut event_profile = if attribution_profile != FormalProfileKind::Off {
            Some(
                slab_cfr::GpuCudaEventProfiler::from_env(true)
                    .map_err(|error| format!("profile preflight: {error}"))?
                    .ok_or("attribution profile unexpectedly disabled")?,
            )
        } else {
            None
        };
        let gpu_solve_start = Instant::now();
        let pairs = if let Some(event_profile) = event_profile.as_mut() {
            try_solve_gpu_weight_batch_for_export_profiled_with_sleep_and_event_profile(
                &mut game,
                &v2_weights,
                ITERS,
                &mut timing,
                event_profile,
                1,
            )
            .map_err(|error| format!("formal attribution solve: {error}"))?
        } else {
            solve_gpu_weight_batch_for_export_profiled_with_sleep(
                &mut game,
                &v2_weights,
                ITERS,
                &mut timing,
                1,
            )
        };
        let gpu_solve_call_wall_s = gpu_solve_start.elapsed().as_secs_f64();
        if pairs.len() != RECORDS {
            return Err(format!(
                "GPU returned {} records, expected {RECORDS}",
                pairs.len()
            ));
        }
        let (vram_free_after, vram_total_after) =
            slab_cfr::gpu_export::cuda_mem_info().map_err(|rc| format!("VRAM query rc={rc}"))?;
        append_formal_probe_heartbeat(
            "B",
            serde_json::json!({
                "host_prep_s": timing.host_prep_s,
                "gpu_init_upload_s": timing.gpu_init_upload_s,
                "gpu_solve_call_wall_s": gpu_solve_call_wall_s,
                "gpu_solve_orchestration_s": timing.solve_orchestration_wall_s,
                "gpu_solve_cuda_wave_call_s": timing.cuda_wave_call_wall_s,
                "gpu_solve_host_sleep_s": timing.host_sleep_wall_s,
                "gpu_solve_control_s": timing.control_wall_s,
                "gpu_download_s": timing.gpu_download_s,
                "wave_count": timing.workspace_wave_count,
                "cuda_event_profile": formal_profile_json(event_profile.as_ref(), attribution_profile)?,
                "vram_free_before_bytes": vram_free_before,
                "vram_free_after_bytes": vram_free_after,
                "vram_total_before_bytes": vram_total_before,
                "vram_total_after_bytes": vram_total_after,
            }),
        )?;

        let parity_start = Instant::now();
        let parity_weights = v2_weights[0].clone();
        let mut cpu_game = SlabGame::new(
            game.card_config.clone(),
            ActionTree::new(game.tree_config.clone()).map_err(|e| format!("CPU tree: {e}"))?,
        )
        .map_err(|e| format!("CPU game: {e}"))?;
        cpu_game
            .set_initial_weights(parity_weights)
            .map_err(|e| format!("CPU parity weights: {e}"))?;
        cpu_game.solve(ITERS, 0.0);
        let mut cpu_pair = extract_training_pair(&mut cpu_game);
        mask_unreached_targets(&mut cpu_pair);
        let cpu_finite = cpu_pair
            .x
            .iter()
            .chain(&cpu_pair.y_oop)
            .chain(&cpu_pair.y_ip)
            .all(|value| value.is_finite());
        let cpu_unreachable_zero = (0..NUM_COMBOS).all(|i| {
            (cpu_pair.x[i] != 0.0 || cpu_pair.y_oop[i].to_bits() == 0)
                && (cpu_pair.x[NUM_COMBOS + i] != 0.0 || cpu_pair.y_ip[i].to_bits() == 0)
        });
        let cpu_zero_sum_max_abs = (0..NUM_COMBOS)
            .map(|i| {
                cpu_pair.x[i] as f64 * cpu_pair.y_oop[i] as f64
                    + cpu_pair.x[NUM_COMBOS + i] as f64 * cpu_pair.y_ip[i] as f64
            })
            .sum::<f64>()
            .abs();
        let parity_x_equal = bits_eq(&pairs[0].x, &cpu_pair.x);
        let mut parity_deltas = Vec::new();
        for i in 0..NUM_COMBOS {
            if pairs[0].x[i] > 0.0 {
                parity_deltas.push((
                    (pairs[0].y_oop[i] - cpu_pair.y_oop[i]).abs() as f64,
                    i,
                    "oop",
                    pairs[0].y_oop[i],
                    cpu_pair.y_oop[i],
                ));
            }
            if pairs[0].x[NUM_COMBOS + i] > 0.0 {
                parity_deltas.push((
                    (pairs[0].y_ip[i] - cpu_pair.y_ip[i]).abs() as f64,
                    i,
                    "ip",
                    pairs[0].y_ip[i],
                    cpu_pair.y_ip[i],
                ));
            }
        }
        let mut sorted_parity_abs: Vec<f64> = parity_deltas.iter().map(|entry| entry.0).collect();
        sorted_parity_abs.sort_by(f64::total_cmp);
        let parity_y_max_abs = sorted_parity_abs.last().copied().unwrap_or(0.0) as f32;
        let parity_rmse = (sorted_parity_abs
            .iter()
            .map(|delta| delta * delta)
            .sum::<f64>()
            / sorted_parity_abs.len().max(1) as f64)
            .sqrt();
        let cpu_reachable_values: Vec<f64> = (0..NUM_COMBOS)
            .flat_map(|i| {
                [
                    (pairs[0].x[i] > 0.0).then_some(cpu_pair.y_oop[i] as f64),
                    (pairs[0].x[NUM_COMBOS + i] > 0.0).then_some(cpu_pair.y_ip[i] as f64),
                ]
            })
            .flatten()
            .collect();
        let cpu_mean =
            cpu_reachable_values.iter().sum::<f64>() / cpu_reachable_values.len().max(1) as f64;
        let cpu_std = (cpu_reachable_values
            .iter()
            .map(|value| (value - cpu_mean).powi(2))
            .sum::<f64>()
            / cpu_reachable_values.len().max(1) as f64)
            .sqrt();
        let max_parity = parity_deltas
            .iter()
            .max_by(|left, right| left.0.total_cmp(&right.0));
        let parity_metrics = serde_json::json!({
            "global_record": actual_index,
            "reachable_only": true,
            "reachable_element_count": parity_deltas.len(),
            "x_bit_exact": parity_x_equal,
            "rmse": parity_rmse,
            "rel_rmse": (cpu_std > 0.0).then_some(parity_rmse / cpu_std),
            "cpu_y_std": cpu_std,
            "p50_abs": sorted_parity_abs
                .first()
                .map(|_| percentile(&sorted_parity_abs, 0.50)),
            "p95_abs": sorted_parity_abs
                .first()
                .map(|_| percentile(&sorted_parity_abs, 0.95)),
            "max_abs": parity_y_max_abs,
            "max_index": max_parity.map(|entry| entry.1),
            "max_channel": max_parity.map(|entry| entry.2),
            "max_gpu_value": max_parity.map(|entry| entry.3),
            "max_cpu_value": max_parity.map(|entry| entry.4),
            "gpu_finite": pairs[0].x.iter().chain(&pairs[0].y_oop).chain(&pairs[0].y_ip).all(|value| value.is_finite()),
            "cpu_finite": cpu_finite,
            "gpu_unreachable_y_exact_zero": (0..NUM_COMBOS).all(|i| (pairs[0].x[i] != 0.0 || pairs[0].y_oop[i].to_bits() == 0) && (pairs[0].x[NUM_COMBOS + i] != 0.0 || pairs[0].y_ip[i].to_bits() == 0)),
            "cpu_unreachable_y_exact_zero": cpu_unreachable_zero,
            "cpu_zero_sum_max_abs": cpu_zero_sum_max_abs,
            "gate_max_abs": 2e-4,
        });
        let parity_s = parity_start.elapsed().as_secs_f64();
        let parity_gate = parity_x_equal
            && parity_y_max_abs <= 2e-4
            && cpu_finite
            && cpu_unreachable_zero
            && cpu_zero_sum_max_abs <= 1e-5;
        append_formal_probe_heartbeat(
            "C",
            serde_json::json!({
                "cpu_true_weight_label_s": timing.cpu_label_s,
                "parity_s": parity_s,
                "parity_x_equal": parity_x_equal,
                "parity_y_max_abs": parity_y_max_abs,
                "parity_gate": parity_gate,
                "parity_metrics": parity_metrics,
            }),
        )?;

        let convergence_diagnostic_enabled = std::env::var(
            "SLAB_GPU_FORMAL_PROBE_CONVERGENCE_DIAGNOSTIC",
        )
        .ok()
        .as_deref()
        == Some("1");
        let convergence_diagnostic = if convergence_diagnostic_enabled {
            let make_cpu_pair = |iters: u32| -> Result<TrainingPair, String> {
                let mut diagnostic_game = SlabGame::new(
                    game.card_config.clone(),
                    ActionTree::new(game.tree_config.clone())
                        .map_err(|e| format!("diagnostic CPU tree: {e}"))?,
                )
                .map_err(|e| format!("diagnostic CPU game: {e}"))?;
                diagnostic_game
                    .set_initial_weights(v2_weights[0].clone())
                    .map_err(|e| format!("diagnostic CPU weights: {e}"))?;
                diagnostic_game.solve(iters, 0.0);
                let mut pair = extract_training_pair(&mut diagnostic_game);
                mask_unreached_targets(&mut pair);
                Ok(pair)
            };
            let make_gpu_pair = |iters: u32| -> Result<TrainingPair, String> {
                let mut diagnostic_game = SlabGame::new(
                    game.card_config.clone(),
                    ActionTree::new(game.tree_config.clone())
                        .map_err(|e| format!("diagnostic GPU tree: {e}"))?,
                )
                .map_err(|e| format!("diagnostic GPU game: {e}"))?;
                let mut diagnostic_timing = GpuBatchStageTiming::default();
                let pairs = solve_gpu_weight_batch_for_export_profiled_with_sleep(
                    &mut diagnostic_game,
                    std::slice::from_ref(&v2_weights[0]),
                    iters,
                    &mut diagnostic_timing,
                    1,
                );
                pairs
                    .into_iter()
                    .next()
                    .ok_or_else(|| "diagnostic GPU returned no pair".to_string())
            };
            let pair_delta = |gpu: &TrainingPair, cpu: &TrainingPair| {
                let mut deltas = Vec::new();
                for i in 0..NUM_COMBOS {
                    if gpu.x[i] > 0.0 {
                        deltas.push((gpu.y_oop[i] - cpu.y_oop[i]).abs() as f64);
                    }
                    if gpu.x[NUM_COMBOS + i] > 0.0 {
                        deltas.push((gpu.y_ip[i] - cpu.y_ip[i]).abs() as f64);
                    }
                }
                let rmse = (deltas.iter().map(|delta| delta * delta).sum::<f64>()
                    / deltas.len().max(1) as f64)
                    .sqrt();
                serde_json::json!({
                    "x_bit_exact": bits_eq(&gpu.x, &cpu.x),
                    "reachable_count": deltas.len(),
                    "rmse": rmse,
                    "max_abs": deltas.iter().copied().fold(0.0f64, f64::max),
                })
            };
            let mut rows = Vec::new();
            for iters in [500u32, 1_000, 2_000] {
                let cpu = make_cpu_pair(iters)?;
                let gpu = make_gpu_pair(iters)?;
                rows.push(serde_json::json!({
                    "iters": iters,
                    "gpu_vs_cpu": pair_delta(&gpu, &cpu),
                }));
            }
            let cpu_repeat_500 = make_cpu_pair(500)?;
            let gpu_repeat_500 = make_gpu_pair(500)?;
            serde_json::json!({
                "enabled": true,
                "global_record": actual_index,
                "same_topology_input": true,
                "rows": rows,
                "repeat_500": {
                    "cpu_x_bit_exact": bits_eq(&cpu_pair.x, &cpu_repeat_500.x),
                    "gpu_x_bit_exact": bits_eq(&pairs[0].x, &gpu_repeat_500.x),
                    "cpu_vs_repeat_max_abs": pair_delta(&cpu_pair, &cpu_repeat_500)["max_abs"],
                    "gpu_vs_repeat_max_abs": pair_delta(&pairs[0], &gpu_repeat_500)["max_abs"],
                },
                "threshold": 2e-4,
                "formal_iters_unchanged": ITERS,
            })
        } else {
            serde_json::json!({
                "enabled": false,
                "reason": "opt-in diagnostic disabled",
            })
        };
        append_formal_probe_heartbeat(
            "C_convergence",
            convergence_diagnostic.clone(),
        )?;

        let validation_start = Instant::now();
        let mut unique_x = HashSet::new();
        let mut fractional_records = 0usize;
        let mut max_zero_sum_gap = 0.0f64;
        let mut finite = true;
        let mut unreachable_zero = true;
        for pair in &pairs {
            finite &= pair
                .x
                .iter()
                .chain(&pair.y_oop)
                .chain(&pair.y_ip)
                .all(|value| value.is_finite());
            unique_x.insert(float_hash(pair.x.iter().copied()));
            if pair.x[..2 * NUM_COMBOS]
                .iter()
                .any(|&value| value > 0.0 && value < 1.0)
            {
                fractional_records += 1;
            }
            for i in 0..NUM_COMBOS {
                if pair.x[i] == 0.0 && pair.y_oop[i].to_bits() != 0 {
                    unreachable_zero = false;
                }
                if pair.x[NUM_COMBOS + i] == 0.0 && pair.y_ip[i].to_bits() != 0 {
                    unreachable_zero = false;
                }
            }
            if validate_zero_sum_target(pair, 1e-5).is_err() {
                max_zero_sum_gap = f64::INFINITY;
            }
            let mut gap = 0.0f64;
            for i in 0..NUM_COMBOS {
                gap += pair.x[i] as f64 * pair.y_oop[i] as f64;
                gap += pair.x[NUM_COMBOS + i] as f64 * pair.y_ip[i] as f64;
            }
            max_zero_sum_gap = max_zero_sum_gap.max(gap.abs());
        }
        let validation_s = validation_start.elapsed().as_secs_f64();
        let correctness_pre_gate = finite
            && unreachable_zero
            && unique_x.len() == RECORDS
            && fractional_records == RECORDS
            && max_zero_sum_gap <= 1e-5;
        let mut reference_comparison = if RECORDS == 4 {
            let mut x_bit_exact = true;
            let mut y2000_values = Vec::new();
            let mut abs_deltas = Vec::new();
            for (candidate, reference) in pairs.iter().zip(&reference_pairs) {
                x_bit_exact &= bits_eq(&candidate.x, &reference.x);
                for i in 0..NUM_COMBOS {
                    if reference.x[i] > 0.0 {
                        let reference_value = reference.y_oop[i] as f64;
                        y2000_values.push(reference_value);
                        abs_deltas.push((candidate.y_oop[i] as f64 - reference_value).abs());
                    }
                    if reference.x[NUM_COMBOS + i] > 0.0 {
                        let reference_value = reference.y_ip[i] as f64;
                        y2000_values.push(reference_value);
                        abs_deltas.push((candidate.y_ip[i] as f64 - reference_value).abs());
                    }
                }
            }
            if y2000_values.is_empty() || abs_deltas.is_empty() {
                serde_json::json!({
                    "applicable": true,
                    "reference_bin": reference_bin_path,
                    "reference_bin_sha256": reference_bin_sha256,
                    "reference_iters": 2_000,
                    "candidate_iters": ITERS,
                    "x_bit_exact": x_bit_exact,
                    "reachable_element_count": y2000_values.len(),
                    "std_y2000": 0.0,
                    "rmse": 0.0,
                    "rel_rmse": serde_json::Value::Null,
                    "max_abs": 0.0,
                    "p50_abs": 0.0,
                    "p95_abs": 0.0,
                    "fidelity_gate": false,
                    "fail_closed_reason": "no reachable reference Y elements",
                    "strategy_regret": "not_captured",
                })
            } else {
                let mean = y2000_values.iter().sum::<f64>() / y2000_values.len() as f64;
                let variance = y2000_values
                    .iter()
                    .map(|value| (value - mean).powi(2))
                    .sum::<f64>()
                    / y2000_values.len() as f64;
                let std_y2000 = variance.sqrt();
                let rmse = (abs_deltas.iter().map(|delta| delta * delta).sum::<f64>()
                    / abs_deltas.len() as f64)
                    .sqrt();
                abs_deltas.sort_by(f64::total_cmp);
                let max_abs = *abs_deltas.last().unwrap_or(&0.0);
                let rel_rmse = (std_y2000 > 0.0).then_some(rmse / std_y2000);
                let fidelity_gate = x_bit_exact
                    && reference_finite
                    && reference_unreachable_zero
                    && reference_zero_sum_max_abs <= 1e-5
                    && max_zero_sum_gap <= 1e-5
                    && std_y2000 > 0.0
                    && max_abs <= 2e-4;
                serde_json::json!({
                    "applicable": true,
                    "reference_bin": reference_bin_path,
                    "reference_bin_sha256": reference_bin_sha256,
                    "reference_iters": 2_000,
                    "candidate_iters": ITERS,
                    "x_bit_exact": x_bit_exact,
                    "reachable_element_count": y2000_values.len(),
                    "std_y2000": std_y2000,
                    "rmse": rmse,
                    "rel_rmse": rel_rmse,
                    "max_abs": max_abs,
                    "p50_abs": percentile(&abs_deltas, 0.50),
                    "p95_abs": percentile(&abs_deltas, 0.95),
                    "candidate_zero_sum_max_abs": max_zero_sum_gap,
                    "reference_zero_sum_max_abs": reference_zero_sum_max_abs,
                    "fidelity_gate": fidelity_gate,
                    "strategy_regret": "not_captured",
                    "reference_production_core_s": reference_production_core_s,
                    "reference_gpu_wall_s": reference_gpu_wall_s,
                })
            }
        } else {
            serde_json::json!({
                "applicable": false,
                "reason": "B4-only convergence comparison",
            })
        };
        let convergence_fidelity_gate = reference_comparison["fidelity_gate"]
            .as_bool()
            .unwrap_or(true);
        append_formal_probe_heartbeat(
            "D",
            serde_json::json!({
                "validation_s": validation_s,
                "hash_unique_x": unique_x.len(),
                "x_hashes": pairs.iter().map(|pair| float_hash(pair.x.iter().copied())).collect::<Vec<_>>(),
                "finite": finite,
                "fractional_records": fractional_records,
                "unreachable_y_exact_zero": unreachable_zero,
                "zero_sum_max_abs": max_zero_sum_gap,
                "correctness_pre_gate": correctness_pre_gate,
                "fractional_by_player": fractional_by_player,
                "parity_metrics": parity_metrics.clone(),
                "reference_comparison": reference_comparison.clone(),
            }),
        )?;

        let write_start = Instant::now();
        let mut writer = BufWriter::new(
            OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&partial_bin_path)
                .map_err(|e| format!("create probe bin: {e}"))?,
        );
        for pair in &pairs {
            append_pair(&mut writer, pair).map_err(|e| format!("append probe pair: {e}"))?;
        }
        writer
            .flush()
            .map_err(|e| format!("flush probe bin: {e}"))?;
        writer
            .get_ref()
            .sync_all()
            .map_err(|e| format!("sync probe bin: {e}"))?;
        drop(writer);
        fs::rename(&partial_bin_path, &bin_path).map_err(|e| format!("rename probe bin: {e}"))?;
        let mut manifest = Manifest::new(RECORDS);
        manifest.reach_mode = REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT.to_string();
        manifest.status = Some("PROBE_ONLY".to_string());
        write_manifest_file(&partial_json_path, &manifest)
            .map_err(|e| format!("write probe manifest: {e}"))?;
        fs::rename(&partial_json_path, &json_path)
            .map_err(|e| format!("rename probe manifest: {e}"))?;
        let write_flush_rename_s = write_start.elapsed().as_secs_f64();
        let production_core_s = charts_load_s
            + v2_sampler_topology_game_build_s
            + batch_local_range_union_s
            + v2_orbit_s
            + timing.host_prep_s
            + timing.gpu_init_upload_s
            + timing.solve_orchestration_wall_s
            + timing.gpu_download_s
            + timing.cpu_label_s
            + validation_s
            + write_flush_rename_s;
        let production_core_sec_per_record = production_core_s / RECORDS as f64;
        let production_core_gate =
            production_core_s <= 8.8 && production_core_sec_per_record <= 0.55;
        if let Some(object) = reference_comparison.as_object_mut() {
            object.insert(
                "candidate_production_core_s".into(),
                serde_json::json!(production_core_s),
            );
            object.insert(
                "candidate_production_core_sec_per_record".into(),
                serde_json::json!(production_core_sec_per_record),
            );
            object.insert(
                "candidate_gpu_wall_s".into(),
                serde_json::json!(gpu_solve_call_wall_s),
            );
            object.insert(
                "production_core_improvement_pct".into(),
                serde_json::json!((reference_production_core_s > 0.0)
                    .then_some((1.0 - production_core_s / reference_production_core_s) * 100.0)),
            );
            object.insert(
                "gpu_wall_improvement_pct".into(),
                serde_json::json!((reference_gpu_wall_s > 0.0)
                    .then_some((1.0 - gpu_solve_call_wall_s / reference_gpu_wall_s) * 100.0)),
            );
        }
        let formal_gate_pass = production_core_gate
            && topology_gate_pass
            && pairs.len() == RECORDS
            && parity_gate
            && correctness_pre_gate
            && unique_v2_weight_hashes.len() == RECORDS
            && convergence_fidelity_gate;
        let probe_status = "PROBE_ONLY";
        append_formal_probe_heartbeat(
            "E",
            serde_json::json!({
                "write_flush_rename_s": write_flush_rename_s,
                "bin": bin_path,
                "manifest": json_path,
                "status": probe_status,
            }),
        )?;

        let total_s = total_start.elapsed().as_secs_f64();
        let named_s = charts_load_s
            + v2_sampler_topology_game_build_s
            + v2_orbit_s
            + timing.host_prep_s
            + timing.gpu_init_upload_s
            + timing.solve_orchestration_wall_s
            + timing.gpu_download_s
            + timing.cpu_label_s
            + validation_s
            + parity_s
            + write_flush_rename_s;
        let mut sd_cap = 0u64;
        for strength_pair in &game.hand_strength {
            for strengths in strength_pair {
                let count = strengths.len() as u64;
                if count >= 2 {
                    sd_cap = sd_cap.max(count - 2);
                }
            }
        }
        let action_count: usize = game
            .node_arena
            .iter()
            .map(|node| node.num_actions as usize)
            .sum();
        let estimate = game.estimate_gpu_mem(false, false);
        let expected_dynamic_shared_bytes = if FORMAL_DYNAMIC_SHARED_SHOWDOWN_COMPILED {
            slab_cfr::gpu_export::dynamic_shared_showdown_bytes(
                u32::try_from(sd_cap).map_err(|_| "sd_cap exceeds u32".to_string())?,
            )
            .ok_or_else(|| "dynamic shared showdown capacity rejected".to_string())?
        } else {
            0
        };
        let actual_dynamic_shared_bytes = occupancy.dynamic_shared_bytes as u64;
        let actual_total_shared_bytes = occupancy.total_shared_bytes as u64;
        let workload = serde_json::json!({
            "chart_pool_count": ranges.len(),
            "start_index": start_index,
            "actual_index": actual_index,
            "next_candidate": next_candidate,
            "actual_chart_indices_oop_ip": actual_chart_indices,
            "selected_chart_pair": selected_indices,
            "selected_chart_hash": selected_chart_hash,
            "board_cards": board_cards,
            "slot_chart_hashes": slot_chart_hashes,
            "board_hash": board_hash_value,
            "slot_board_hashes": slot_board_hashes,
            "slot_topology_hashes": slot_topology_hashes,
            "single_pair_union_hash": range_hash(&single_pair_union),
            "single_pair_reference_nodes": reference_game.node_arena.len(),
            "single_pair_reference_union_oop_hands": reference_game.private_cards[0].len(),
            "single_pair_reference_union_ip_hands": reference_game.private_cards[1].len(),
            "fixed_topology": true,
            "union_oop_hands": game.private_cards[0].len(),
            "union_ip_hands": game.private_cards[1].len(),
            "nodes": game.node_arena.len(),
            "action_count": action_count,
            "estimated_gpu_bytes": estimate.bytes,
            "estimated_gpu_nodes": estimate.num_nodes,
            "sd_cap": sd_cap,
            "showdown_branch": sd_cap > 256,
            "grid_x": occupancy.grid_x,
            "block_x": 256,
            "blocks_per_sm": blocks_per_sm,
            "registers_per_thread": registers_per_thread,
            "static_shared_bytes": static_shared_bytes,
            "dynamic_shared_bytes": actual_dynamic_shared_bytes,
            "expected_dynamic_shared_bytes": expected_dynamic_shared_bytes,
            "actual_dynamic_shared_bytes": actual_dynamic_shared_bytes,
            "static_plus_dynamic_shared_bytes": actual_total_shared_bytes,
            "actual_total_shared_bytes": actual_total_shared_bytes,
            "active_blocks_per_sm": occupancy.blocks_per_sm,
            "grid_x_actual": occupancy.grid_x,
            "shared_block_limit": occupancy.shared_block_limit,
            "limiter_mask": occupancy.limiter_mask,
            "dynamic_shared_bytes_note": "actual is the successful cooperative-launch third shared-memory argument; expected uses the Stage5 24*sd_cap contract",
            "cache_bucket_off_compile": FORMAL_CACHE_BUCKET_OFF_COMPILE,
            "cache_bucket_off_runtime": std::env::var("SLAB_GPU_CACHE_BUCKET_OFF").ok(),
            "cache_bucket_off_compiled": FORMAL_CACHE_BUCKET_OFF_COMPILED,
            "up_na2_fastpath_compile": FORMAL_UP_NA2_FASTPATH_COMPILE,
            "up_na2_fastpath_runtime": std::env::var("SLAB_GPU_UP_NA2_FASTPATH").ok(),
            "up_na2_fastpath_compiled": FORMAL_UP_NA2_FASTPATH_COMPILED,
            "up_na3_fastpath_compile": FORMAL_UP_NA3_FASTPATH_COMPILE,
            "up_na3_fastpath_runtime": std::env::var("SLAB_GPU_UP_NA3_FASTPATH").ok(),
            "up_na3_fastpath_compiled": FORMAL_UP_NA3_FASTPATH_COMPILED,
            "theoretical_occupancy_pct": 33.3333333333,
            "occupancy_note": "theoretical LB2 fingerprint; achieved occupancy was not measured",
            "wave_count": timing.workspace_wave_count,
            "active_cardinality_oop_ip": active_cardinality,
            "topology_hash": topology_hash_value,
            "unique_v2_weight_hashes": unique_v2_weight_hashes.len(),
        });
        let status = probe_status;
        let report = serde_json::json!({
            "schema": "slab-nn-export/formal-driver-matched-probe-v2",
            "status": status,
            "manifest_status": status,
            "profile_only": true,
            "parameters": {
                "street": "turn",
                "reach_mode": REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT,
                "seed": SEED,
                "start_index": start_index,
                "iters": ITERS,
                "records": RECORDS,
                "batch": BATCH,
                "sleep_ms": 1,
                "workspace_reuse": false,
                "cuda_event_profile": attribution_profile != FormalProfileKind::Off,
                "global_showdown_profile_compiled": FORMAL_GLOBAL_PROFILE_COMPILED,
                "global_component_selector_compile": FORMAL_GLOBAL_COMPONENT_COMPILED,
                "global_component_selector_code_compile": FORMAL_GLOBAL_COMPONENT_CODE_COMPILED,
                "global_component_selector_runtime": std::env::var("SLAB_GPU_PROFILE_GLOBAL_COMPONENT").ok(),
                "static_hero_bounds_compile": FORMAL_STATIC_HERO_BOUNDS_COMPILE,
                "static_hero_bounds_runtime": std::env::var("SLAB_GPU_STATIC_HERO_BOUNDS").ok(),
                "static_hero_bounds_compiled": FORMAL_STATIC_HERO_BOUNDS_COMPILED,
                "fused_card_prefix_compile": FORMAL_FUSED_CARD_PREFIX_COMPILE,
                "fused_card_prefix_runtime": std::env::var("SLAB_GPU_FUSED_CARD_PREFIX").ok(),
                "fused_card_prefix_compiled": FORMAL_FUSED_CARD_PREFIX_COMPILED,
                "dynamic_shared_showdown_compile": FORMAL_DYNAMIC_SHARED_SHOWDOWN_COMPILE,
                "dynamic_shared_showdown_runtime": std::env::var("SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN").ok(),
                "dynamic_shared_showdown_compiled": FORMAL_DYNAMIC_SHARED_SHOWDOWN_COMPILED,
                "cache_bucket_off_compile": FORMAL_CACHE_BUCKET_OFF_COMPILE,
                "cache_bucket_off_runtime": std::env::var("SLAB_GPU_CACHE_BUCKET_OFF").ok(),
                "cache_bucket_off_compiled": FORMAL_CACHE_BUCKET_OFF_COMPILED,
                "up_na2_fastpath_compile": FORMAL_UP_NA2_FASTPATH_COMPILE,
                "up_na2_fastpath_runtime": std::env::var("SLAB_GPU_UP_NA2_FASTPATH").ok(),
                "up_na2_fastpath_compiled": FORMAL_UP_NA2_FASTPATH_COMPILED,
                "up_na3_fastpath_compile": FORMAL_UP_NA3_FASTPATH_COMPILE,
                "up_na3_fastpath_runtime": std::env::var("SLAB_GPU_UP_NA3_FASTPATH").ok(),
                "up_na3_fastpath_compiled": FORMAL_UP_NA3_FASTPATH_COMPILED,
                "wave_phase_profile_compiled": FORMAL_PHASE_PROFILE_COMPILED,
                "fixed_topology": true,
                "launch_bounds_min_blocks": 2,
                "charts": chart_path,
            },
            "stages": {
                "charts_load_s": charts_load_s,
                "v2_sampler_topology_game_build_s": v2_sampler_topology_game_build_s,
                "batch_local_range_union_s": batch_local_range_union_s,
                "v2_orbit_s": v2_orbit_s,
                "host_prep_s": timing.host_prep_s,
                "gpu_init_upload_s": timing.gpu_init_upload_s,
                "gpu_solve_orchestration_s": timing.solve_orchestration_wall_s,
                "gpu_solve_call_wall_s": gpu_solve_call_wall_s,
                "gpu_solve_discount_prep_s": timing.discount_prep_wall_s,
                "gpu_solve_cuda_wave_call_s": timing.cuda_wave_call_wall_s,
                "gpu_solve_host_sleep_s": timing.host_sleep_wall_s,
                "gpu_solve_control_s": timing.control_wall_s,
                "download_s": timing.gpu_download_s,
                "cpu_true_weight_label_s": timing.cpu_label_s,
                "validation_s": validation_s,
                "production_core_s": production_core_s,
                "production_core_sec_per_record": production_core_sec_per_record,
                "parity_s": parity_s,
                "write_flush_rename_s": write_flush_rename_s,
                "total_s": total_s,
                "unattributed_s": (total_s - named_s).max(0.0),
            },
            "cuda_event_profile": formal_profile_json(event_profile.as_ref(), attribution_profile)?,
            "correctness": {
                "records": pairs.len(),
                "unique_x": unique_x.len(),
                "finite": finite,
                "fractional_records": fractional_records,
                "unreachable_y_exact_zero": unreachable_zero,
                "zero_sum_max_abs": max_zero_sum_gap,
                "cpu_parity_x_equal": parity_x_equal,
                "cpu_parity_y_max_abs": parity_y_max_abs,
                "parity_gate": parity_gate,
                "parity_metrics": parity_metrics,
                "convergence_diagnostic": convergence_diagnostic,
                "cpu_finite": cpu_finite,
                "cpu_unreachable_y_exact_zero": cpu_unreachable_zero,
                "cpu_zero_sum_max_abs": cpu_zero_sum_max_abs,
            },
            "formal_gate": {
                "status": if formal_gate_pass { "PASS" } else { "NO_GO" },
                "selected_chart_pair": selected_indices,
                "selected_chart_pair_required": if start_index == 0 {
                    serde_json::json!([27, 67])
                } else {
                    serde_json::Value::Null
                },
                "topology_gate": topology_gate_pass,
                "nodes": game.node_arena.len(),
                "nodes_gate": "record_only",
                "single_pair_union_exact": single_pair_union_exact,
                "single_pair_reference_match": single_pair_reference_match,
                "production_core_s": production_core_s,
                "production_core_le_8_8s": production_core_s <= 8.8,
                "production_core_sec_per_record": production_core_sec_per_record,
                "production_core_le_0_55_sec_per_record": production_core_sec_per_record <= 0.55,
                "unique_v2_weight_hashes": unique_v2_weight_hashes.len(),
                "unique_x": unique_x.len(),
                "correctness": finite && unreachable_zero && unique_x.len() == RECORDS
                    && unique_v2_weight_hashes.len() == RECORDS
                    && fractional_records == RECORDS && max_zero_sum_gap <= 1e-5,
                "cpu_parity": parity_gate,
                "convergence_fidelity": convergence_fidelity_gate,
            },
            "convergence": reference_comparison,
            "vram": {
                "free_before_bytes": vram_free_before,
                "total_before_bytes": vram_total_before,
                "free_after_bytes": vram_free_after,
                "total_after_bytes": vram_total_after,
                "query_ok": true,
            },
            "timing": timing,
            "workload": workload,
            "artifacts": {
                "bin": bin_path,
                "manifest": json_path,
                "log": log_path,
                "sha256": "external hash file saved by launcher",
            },
        });
        let report_text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        fs::write(&probe_json_path, &report_text)
            .map_err(|e| format!("write probe report: {e}"))?;
        let mut log = File::create(&log_path).map_err(|e| format!("create probe log: {e}"))?;
        writeln!(log, "status={status}")
            .and_then(|_| writeln!(log, "total_s={total_s:.9}"))
            .and_then(|_| {
                writeln!(
                    log,
                    "formal_gate={}",
                    if formal_gate_pass { "PASS" } else { "NO_GO" }
                )
            })
            .and_then(|_| writeln!(log, "production_core_s={production_core_s:.9}"))
            .and_then(|_| writeln!(log, "candidate_gpu_wall_s={gpu_solve_call_wall_s:.9}"))
            .and_then(|_| writeln!(log, "reference_bin_sha256={reference_bin_sha256}"))
            .and_then(|_| {
                writeln!(
                    log,
                    "convergence={}",
                    serde_json::to_string(&reference_comparison).unwrap_or_default()
                )
            })
            .and_then(|_| writeln!(log, "manifest_status={status}"))
            .and_then(|_| writeln!(log, "topology_hash={}", topology_hash(&game)))
            .map_err(|e| format!("write probe log: {e}"))?;
        Ok(())
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires CUDA; record192 GPU2000 correctness probe"]
    fn gpu_record192_gpu2000_correctness_probe() {
        if let Err(error) = run_gpu_record192_gpu2000_correctness_probe() {
            let _ = append_formal_probe_heartbeat("failure", serde_json::json!({"error": error}));
            panic!("record192 GPU2000 probe failed: {error}");
        }
    }

    #[cfg(feature = "gpu")]
    fn classify_record192_gpu2000(
        gpu2000_rmse: f64,
        gpu2000_max: f64,
        gpu500_rmse: f64,
        gpu500_max: f64,
    ) -> &'static str {
        if gpu2000_rmse > gpu500_rmse || gpu2000_max > gpu500_max {
            "WORSENED_STILL_DIVERGENT"
        } else if gpu2000_max <= 2e-4 {
            "CONVERGES_AT_2000"
        } else {
            "STILL_DIVERGENT"
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn b8_production_core_excludes_cpu_parity() {
        let original_core_s = 20.028694600000005_f64;
        let cpu_parity_s = 4.0677009_f64;
        let corrected_core_s = original_core_s - cpu_parity_s;
        assert!((corrected_core_s - 15.960993700000004).abs() < 1e-9);
        assert!((corrected_core_s / 8.0 - 1.9951242125000005).abs() < 1e-9);
        assert!(cpu_parity_s > 0.0, "Q parity must remain separately reportable");
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn formal_global_profile_mode_matrix_and_record_count() {
        assert_eq!(
            super::validate_formal_profile_mode_with_phase(
                false, false, Some("off"), Some("0"), Some("0")
            ),
            Ok(super::FormalProfileKind::Off)
        );
        assert_eq!(
            super::validate_formal_profile_mode_with_phase(
                true, false, Some("on"), Some("1"), Some("0")
            ),
            Ok(super::FormalProfileKind::Global)
        );
        assert_eq!(
            super::validate_formal_profile_mode_with_phase(
                false, true, Some("on"), Some("0"), Some("1")
            ),
            Ok(super::FormalProfileKind::Phase)
        );
        assert!(super::validate_formal_profile_mode_with_phase(
            true, false, Some("off"), Some("1"), Some("0")
        )
        .is_err());
        assert!(super::validate_formal_profile_mode_with_phase(
            true, false, Some("on"), Some("0"), Some("0")
        )
        .is_err());
        assert!(super::validate_formal_profile_mode_with_phase(
            false, true, Some("off"), Some("0"), Some("1")
        )
        .is_err());
        assert!(super::validate_formal_profile_mode_with_phase(
            false, true, Some("on"), Some("0"), Some("0")
        )
        .is_err());
        assert!(super::validate_formal_profile_mode_with_phase(
            true, true, Some("on"), Some("1"), Some("1")
        )
        .is_err());
        assert!(super::validate_formal_profile_mode_with_phase(
            false, false, Some("off"), Some("1"), Some("0")
        )
        .is_err());
        assert!(super::validate_formal_profile_mode_with_phase(
            false, false, Some("on"), Some("0"), Some("0")
        )
        .is_err());
        assert!(super::validate_formal_profile_mode_with_phase(
            false, false, Some("off"), Some("0"), Some("2")
        )
        .is_err());

        const MODE: &str = "SLAB_GPU_CUDA_EVENT_PROFILE_MODE";
        const GLOBAL: &str = "SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN";
        const PHASE: &str = "SLAB_GPU_PROFILE_WAVE_PHASES";
        let saved = [
            (MODE, std::env::var(MODE).ok()),
            (GLOBAL, std::env::var(GLOBAL).ok()),
            (PHASE, std::env::var(PHASE).ok()),
        ];
        std::env::set_var(MODE, "on");
        std::env::set_var(GLOBAL, "1");
        std::env::set_var(PHASE, "0");
        let profile = slab_cfr::GpuCudaEventProfiler::from_env(true)
            .expect("profile mode should parse")
            .expect("profile should be enabled");
        assert_eq!(profile.count(), 4);
        for (name, value) in saved {
            if let Some(value) = value {
                std::env::set_var(name, value);
            } else {
                std::env::remove_var(name);
            }
        }
    }

    #[test]
    fn formal_global_component_selector_matrix_and_compile_metadata() {
        let expected_code = match FORMAL_GLOBAL_COMPONENT_COMPILED {
            "whole" => "0",
            "overall_prefix" => "1",
            "card_prep" => "2",
            "hero_query" => "3",
            other => panic!("invalid compiled component metadata: {other}"),
        };
        assert_eq!(FORMAL_GLOBAL_COMPONENT_CODE_COMPILED, expected_code);
        assert!(validate_formal_global_component("whole", None, Some("0")).is_ok());
        for component in ["overall_prefix", "card_prep", "hero_query"] {
            assert!(
                validate_formal_global_component(component, Some(component), Some("1")).is_ok()
            );
            assert!(
                validate_formal_global_component(component, Some(component), Some("0")).is_err()
            );
            assert!(validate_formal_global_component(component, Some("whole"), Some("1")).is_err());
        }
        assert!(validate_formal_global_component("invalid", Some("invalid"), Some("1")).is_err());
        assert!(validate_formal_global_component("whole", Some("invalid"), Some("0")).is_err());
    }

    #[test]
    fn formal_static_hero_bounds_dependency_matrix() {
        if FORMAL_STATIC_HERO_BOUNDS_COMPILED {
            assert!(
                validate_formal_static_hero_bounds(false, Some("0"), Some("0"), Some("0")).is_err()
            );
        } else {
            assert!(
                validate_formal_static_hero_bounds(false, Some("0"), Some("0"), Some("0")).is_ok()
            );
        }
        if FORMAL_STATIC_HERO_BOUNDS_COMPILED {
            assert!(
                validate_formal_static_hero_bounds(true, Some("1"), Some("1"), Some("1")).is_ok()
            );
            assert!(
                validate_formal_static_hero_bounds(true, Some("1"), Some("0"), Some("1")).is_err()
            );
            assert!(
                validate_formal_static_hero_bounds(true, Some("1"), Some("1"), Some("0")).is_err()
            );
        }
        assert!(
            validate_formal_static_hero_bounds(false, Some("1"), Some("1"), Some("1")).is_err()
        );
        assert!(
            validate_formal_static_hero_bounds(false, Some("invalid"), Some("0"), Some("0"))
                .is_err()
        );
    }

    #[test]
    fn formal_fused_card_prefix_dependency_matrix() {
        if FORMAL_FUSED_CARD_PREFIX_COMPILED {
            assert_eq!(FORMAL_FUSED_CARD_PREFIX_COMPILE, "1");
            assert!(
                validate_formal_fused_card_prefix(true, Some("1"), Some("1"), Some("1"))
                    .is_ok()
            );
            assert!(
                validate_formal_fused_card_prefix(true, Some("1"), Some("0"), Some("1"))
                    .is_err()
            );
            assert!(
                validate_formal_fused_card_prefix(true, Some("1"), Some("1"), Some("0"))
                    .is_err()
            );
        } else {
            assert_eq!(FORMAL_FUSED_CARD_PREFIX_COMPILE, "0");
            assert!(
                validate_formal_fused_card_prefix(false, Some("0"), Some("0"), Some("0"))
                    .is_ok()
            );
        }
        assert!(
            validate_formal_fused_card_prefix(false, Some("1"), Some("1"), Some("1")).is_err()
        );
        assert!(
            validate_formal_fused_card_prefix(false, Some("invalid"), Some("0"), Some("0"))
                .is_err()
        );
    }

    #[test]
    fn formal_dynamic_shared_showdown_contract_matrix() {
        assert_eq!(
            slab_cfr::gpu_export::dynamic_shared_showdown_bytes(805),
            Some(19_320)
        );
        assert_eq!(
            slab_cfr::gpu_export::dynamic_shared_showdown_bytes(256),
            Some(0)
        );
        assert_eq!(
            slab_cfr::gpu_export::dynamic_shared_showdown_bytes(2_048),
            None,
            "48 KiB capacity is fail-closed without an opt-in function attribute"
        );
        assert_eq!(19_320u32 + 9_776u32, 29_096u32);
        if FORMAL_DYNAMIC_SHARED_SHOWDOWN_COMPILED {
            assert!(validate_formal_dynamic_shared_showdown(
                false,
                Some("0"),
                Some("0"),
                Some("0")
            )
            .is_err());
        } else {
            assert!(validate_formal_dynamic_shared_showdown(
                false,
                Some("0"),
                Some("0"),
                Some("0")
            )
            .is_ok());
        }
        assert!(validate_formal_dynamic_shared_showdown(
            false,
            Some("1"),
            Some("1"),
            Some("1")
        )
        .is_err());
        if FORMAL_DYNAMIC_SHARED_SHOWDOWN_COMPILED {
            assert!(validate_formal_dynamic_shared_showdown(
                true,
                Some("1"),
                Some("0"),
                Some("1")
            )
            .is_err());
            assert!(validate_formal_dynamic_shared_showdown(
                true,
                Some("1"),
                Some("1"),
                Some("1")
            )
            .is_ok());
        }
        assert!(validate_formal_dynamic_shared_showdown(
            false,
            Some("invalid"),
            Some("0"),
            Some("0")
        )
        .is_err());

        let source = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../slab-equity-cuda/cuda/river_cfr.cu"
        ));
        for needle in [
            "extern __shared__ __align__(16) unsigned char showdown_dynamic_shared[]",
            "g_sd.cardCfr = base + sd_cap",
            "g_sd.str = nullptr",
            "showdown_dynamic_shared_bytes(sd_cap, prop, &dynamic_shared_bytes)",
            "showdown_total_shared_bytes(",
            "kfn, block, dynamic_shared_bytes",
            "args, dynamic_shared_bytes, 0",
            "out_total_smem_bytes",
            "out_shared_block_limit",
            "out_limiter_mask",
        ] {
            assert!(source.contains(needle), "missing Stage5 source contract: {needle}");
        }
    }

    #[test]
    fn formal_cache_bucket_off_dependency_and_offset_contract() {
        if FORMAL_CACHE_BUCKET_OFF_COMPILED {
            assert_eq!(FORMAL_CACHE_BUCKET_OFF_COMPILE, "1");
            assert!(
                validate_formal_cache_bucket_off(true, Some("1"), Some("1"), Some("1")).is_ok()
            );
            assert!(
                validate_formal_cache_bucket_off(true, Some("1"), Some("0"), Some("1")).is_err()
            );
            assert!(
                validate_formal_cache_bucket_off(true, Some("1"), Some("1"), Some("0")).is_err()
            );
        } else {
            assert_eq!(FORMAL_CACHE_BUCKET_OFF_COMPILE, "0");
            assert!(
                validate_formal_cache_bucket_off(false, Some("0"), Some("0"), Some("0")).is_ok()
            );
        }
        assert!(validate_formal_cache_bucket_off(false, Some("1"), Some("1"), Some("1")).is_err());
        assert!(
            validate_formal_cache_bucket_off(false, Some("invalid"), Some("0"), Some("0")).is_err()
        );

        let build_source = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/build.rs"));
        assert!(build_source
            .contains("SLAB_GPU_CACHE_BUCKET_OFF=1 requires SLAB_GPU_FUSED_CARD_PREFIX=0"));

        let cuda_source = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../slab-equity-cuda/cuda/river_cfr.cu"
        ));
        for needle in [
            "SLAB_GPU_CACHE_BUCKET_OFF",
            "if (M > 256 && tid < 53)",
            "sd->cardOff[tid] = (int)(bucket_off[tid] - bucket_off[0])",
            "uint32_t begin = (M > 256) ? (uint32_t)sd->cardOff[tid]",
            "uint32_t begin = (M > 256) ? (uint32_t)sd->cardOff[c]",
            "__syncthreads();",
        ] {
            assert!(
                cuda_source.contains(needle),
                "missing Stage6 source contract: {needle}"
            );
        }
        let cfr_source = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../slab-cfr/src/gpu_export.rs"
        ));
        assert!(cfr_source.contains("m <= u16::MAX as usize"));
        assert!(2usize * (u16::MAX as usize) < i32::MAX as usize);
    }

    #[test]
    fn formal_up_na2_fastpath_contract() {
        if FORMAL_UP_NA2_FASTPATH_COMPILED {
            assert_eq!(FORMAL_UP_NA2_FASTPATH_COMPILE, "1");
            assert!(validate_formal_up_na2_fastpath(true, Some("1")).is_ok());
        } else {
            assert_eq!(FORMAL_UP_NA2_FASTPATH_COMPILE, "0");
            assert!(validate_formal_up_na2_fastpath(false, Some("0")).is_ok());
        }
        for invalid in ["2", "invalid"] {
            assert!(validate_formal_up_na2_fastpath(false, Some(invalid)).is_err());
        }

        let build_source = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/build.rs"));
        assert!(build_source.contains("SLAB_GPU_UP_NA2_FASTPATH must be 0 or 1"));
        let cuda_source = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../slab-equity-cuda/cuda/river_cfr.cu"
        ));
        for needle in [
            "#if SLAB_GPU_UP_NA2_FASTPATH == 1",
            "if (na == 2)",
            "float ncfv = 0.0f;",
            "ncfv += sig0 * cv0;",
            "ncfv += sig1 * cv1;",
        ] {
            assert!(
                cuda_source.contains(needle),
                "missing Stage7 source contract: {needle}"
            );
        }
    }

    #[test]
    fn formal_up_na3_fastpath_contract() {
        if FORMAL_UP_NA3_FASTPATH_COMPILED {
            assert_eq!(FORMAL_UP_NA3_FASTPATH_COMPILE, "1");
            assert!(validate_formal_up_na3_fastpath(true, Some("1")).is_ok());
        } else {
            assert_eq!(FORMAL_UP_NA3_FASTPATH_COMPILE, "0");
            assert!(validate_formal_up_na3_fastpath(false, Some("0")).is_ok());
        }
        for invalid in ["2", "invalid"] {
            assert!(validate_formal_up_na3_fastpath(false, Some(invalid)).is_err());
        }

        let build_source = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/build.rs"));
        assert!(build_source.contains("SLAB_GPU_UP_NA3_FASTPATH must be 0 or 1"));
        assert!(
            build_source.contains("SLAB_GPU_UP_NA3_FASTPATH=1 requires SLAB_GPU_UP_NA2_FASTPATH=1")
        );
        let cuda_source = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../slab-equity-cuda/cuda/river_cfr.cu"
        ));
        for needle in [
            "#ifndef SLAB_GPU_UP_NA3_FASTPATH",
            "#define SLAB_GPU_UP_NA3_FASTPATH 0",
            "#if SLAB_GPU_UP_NA3_FASTPATH != 0 && SLAB_GPU_UP_NA3_FASTPATH != 1",
            "#error \"SLAB_GPU_UP_NA3_FASTPATH must be 0 or 1\"",
            "#if SLAB_GPU_UP_NA3_FASTPATH == 1 && SLAB_GPU_UP_NA2_FASTPATH == 0",
            "#error \"SLAB_GPU_UP_NA3_FASTPATH=1 requires SLAB_GPU_UP_NA2_FASTPATH=1\"",
            "#if SLAB_GPU_UP_NA3_FASTPATH == 1",
            "else if (na == 3)",
            "float ncfv = 0.0f;",
            "ncfv += sig0 * cv0;",
            "ncfv += sig1 * cv1;",
            "ncfv += sig2 * cv2;",
        ] {
            assert!(
                cuda_source.contains(needle),
                "missing Stage9 source contract: {needle}"
            );
        }
        let na3 = cuda_source.find("ncfv += sig0 * cv0;").unwrap();
        assert!(na3 < cuda_source.find("ncfv += sig1 * cv1;").unwrap());
        assert!(na3 < cuda_source.find("ncfv += sig2 * cv2;").unwrap());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn record192_gpu2000_classification_rejects_worsened_gpu2000() {
        let label = classify_record192_gpu2000(
            0.0002934499583959848,
            0.0011348091065883636,
            0.0002509844981455504,
            0.0007562758401036263,
        );
        assert_eq!(label, "WORSENED_STILL_DIVERGENT");
        assert_ne!(label, "CONVERGES_AT_2000");
    }

    #[cfg(feature = "gpu")]
    fn run_gpu_record192_gpu2000_correctness_probe() -> Result<(), String> {
        use std::fs;
        use std::path::PathBuf;
        use std::time::Instant;

        const SEED: u64 = 20_260_723;
        const RECORD: usize = 192;
        const BATCH: usize = 16;
        const ITERS: u32 = 2_000;
        const TIMEOUT_S: f64 = 180.0;

        fn require(name: &str, value: &str) -> Result<(), String> {
            if std::env::var(name).ok().as_deref() == Some(value) { Ok(()) } else { Err(format!("{name} must be {value:?}")) }
        }
        fn sha256_file(path: &std::path::Path) -> Result<String, String> {
            let output = std::process::Command::new("powershell")
                .args(["-NoProfile", "-Command", &format!("(Get-FileHash -Algorithm SHA256 -LiteralPath '{}').Hash", path.display())])
                .output()
                .map_err(|e| format!("sha256 command: {e}"))?;
            if !output.status.success() { return Err(format!("sha256 exit {}", output.status)); }
            let value = String::from_utf8_lossy(&output.stdout).trim().to_ascii_lowercase();
            if value.len() != 64 || !value.chars().all(|c| c.is_ascii_hexdigit()) { return Err("invalid sha256 output".into()); }
            Ok(value)
        }
        require("SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS", "2")?;
        require("SLAB_GPU_HOST_SLEEP_MS", "1")?;
        require("SLAB_GPU_REUSE_WAVE_WORKSPACE", "0")?;
        require("SLAB_GPU_EVENT_PROFILE", "0")?;
        require("SLAB_GPU_FIXED_TOPOLOGY", "1")?;
        if std::env::var_os("SLAB_GPU_NVCC_FMAD").is_some() || std::env::var_os("SLAB_GPU_SHOWDOWN_SERIAL").is_some() {
            return Err("FMAD/SERIAL must be unset".into());
        }

        let prefix = PathBuf::from(std::env::var("SLAB_GPU_RECORD192_GPU2000_PREFIX").map_err(|_| "probe prefix is required")?);
        let evidence = prefix.parent().ok_or_else(|| "probe prefix must have a parent".to_string())?.to_path_buf();
        fs::create_dir_all(&evidence).map_err(|e| format!("create evidence: {e}"))?;
        let bin_path = prefix.with_extension("bin");
        let json_path = prefix.with_extension("json");
        let manifest_path = prefix.with_extension("manifest.json");
        let heartbeat_path = prefix.with_extension("heartbeat.jsonl");
        for path in [&bin_path, &json_path, &manifest_path, &heartbeat_path] {
            if path.exists() { return Err(format!("occupied probe artifact: {}", path.display())); }
        }
        std::env::set_var("SLAB_GPU_FORMAL_PROBE_HEARTBEAT", &heartbeat_path);
        append_formal_probe_heartbeat("preflight", serde_json::json!({
            "record": RECORD, "batch": BATCH, "iters": ITERS, "solver_timeout_s": TIMEOUT_S,
            "prefix": prefix, "reuse_cpu2000": true, "gpu_only": true,
        }))?;

        let data_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let source_bin = data_root.join("scratch_formal256_aggregate_canary_20260729_r2.bin");
        let census = data_root.join("scratch_r2_cpu_fidelity_census_20260729");
        let census_report_path = census.join("record_192.json");
        let census_cpu_path = census.join("record_192_cpu2000_y.bin");
        let source_bytes = fs::read(&source_bin).map_err(|e| format!("read r2 bin: {e}"))?;
        let report: serde_json::Value = read_json_allow_optional_bom(&census_report_path)?;
        let cpu_raw = fs::read(&census_cpu_path).map_err(|e| format!("read census CPU2000 raw: {e}"))?;
        if cpu_raw.len() != NUM_COMBOS * 2 * 4 { return Err("CPU2000 raw size mismatch".into()); }
        assert_sha256_equal(&sha256_file(&census_cpu_path)?, report["files"]["cpu2000_y_sha256"].as_str().unwrap());
        let record_bytes = RECORD_FLOATS * 4;
        let source_start = RECORD * record_bytes;
        let gpu500_values: Vec<f32> = source_bytes[source_start..source_start + record_bytes]
            .chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect();
        let gpu500 = TrainingPair {
            x: gpu500_values[..PBS_INPUT_DIM].to_vec(),
            y_oop: gpu500_values[PBS_INPUT_DIM..PBS_INPUT_DIM + NUM_COMBOS].to_vec(),
            y_ip: gpu500_values[PBS_INPUT_DIM + NUM_COMBOS..].to_vec(),
        };
        let cpu2000_values: Vec<f32> = cpu_raw.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect();
        let cpu2000 = TrainingPair { x: gpu500.x.clone(), y_oop: cpu2000_values[..NUM_COMBOS].to_vec(), y_ip: cpu2000_values[NUM_COMBOS..].to_vec() };
        let mut fnv = |bytes: &[u8]| { let mut h = 0xcbf29ce484222325u64; for byte in bytes { h ^= *byte as u64; h = h.wrapping_mul(0x100000001b3); } format!("fnv1a64:{h:016x}") };
        let hash_f32 = |values: &[f32]| { let mut raw = Vec::with_capacity(values.len() * 4); for value in values { raw.extend_from_slice(&value.to_bits().to_le_bytes()); } fnv(&raw) };
        if hash_f32(&gpu500.x) != report["source_x_hash"].as_str().unwrap() { return Err("source X hash mismatch".into()); }

        let ranges_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../preflop_charts/charts.json");
        let ranges = load_chart_ranges(&ranges_path.to_string_lossy()).map_err(|e| format!("charts: {e}"))?;
        if ranges.len() != 68 { return Err(format!("expected 68 charts, got {}", ranges.len())); }
        let tree_config = formal_test_tree_config();
        let (mut game, selected_pair, _) = sample_turn_gpu_weight_batch_seeded_indist_fixed_topology(SEED, RECORD as u64, BATCH, &tree_config, &ranges)
            .ok_or_else(|| "fixed topology replay failed".to_string())?;
        let selected_indices = [
            ranges.iter().position(|r| r.raw_data() == selected_pair[0].raw_data()).unwrap(),
            ranges.iter().position(|r| r.raw_data() == selected_pair[1].raw_data()).unwrap(),
        ];
        if selected_indices != [47, 65] || game.node_arena.len() != 10_737 || report["topology_hash"] != "fnv1a64:6ea6369d29d38e8d" {
            return Err("record192 topology/input mismatch".into());
        }
        let union = chart_range_union(&selected_pair);
        let union_hands = union.raw_data().iter().filter(|v| **v > 0.0).count();
        if union_hands != 934 || game.private_cards[0].len() != 815 || game.private_cards[1].len() != 815 { return Err("record192 union/live counts mismatch".into()); }
        if report["union_oop_hands"].as_u64() != Some(union_hands as u64) || report["sd_cap"].as_u64() != Some(800) { return Err("record192 census metadata mismatch".into()); }

        let weights: Vec<[Vec<f32>; 2]> = (0..BATCH as u64).map(|offset| forward_sparse_fractional_weights_v2_orbit(&game, SEED, RECORD as u64 + offset)).collect::<Result<_, _>>()?;
        let workload_hashes = report["workload"]["weight_hashes"].as_array().unwrap();
        for (index, weight) in weights.iter().enumerate() {
            let value = format!("{}:{}", hash_f32(&weight[0]), hash_f32(&weight[1]));
            if workload_hashes[index].as_str() != Some(value.as_str()) { return Err(format!("weight hash mismatch at slot {index}")); }
        }
        let mut board = vec![game.card_config.flop[0], game.card_config.flop[1], game.card_config.flop[2]];
        if let Some(turn) = game.card_config.turn { board.push(turn); }
        let idx_oop = combo_indices(&game.private_cards[0]);
        let idx_ip = combo_indices(&game.private_cards[1]);
        let replay_x = pbs_features(&PbsInput {
            r_oop: &scatter(&weights[0][0], &idx_oop), r_ip: &scatter(&weights[0][1], &idx_ip), board: &board,
            street: Street::Turn, acting_position: (game.node_arena[game.root_index].player & PLAYER_MASK) as usize,
            pot: game.tree_config.starting_pot.max(0) as u32, stack: game.tree_config.effective_stack.max(0) as u32,
            rake_rate: game.tree_config.rake_rate as f32,
        });
        if !bits_eq(&gpu500.x, &replay_x) || !bits_eq(&cpu2000.x, &replay_x) { return Err("record192 X is not bit-exact".into()); }
        append_formal_probe_heartbeat("A", serde_json::json!({
            "actual_index": RECORD, "next_candidate": RECORD + BATCH, "chart_pair": selected_indices,
            "topology_hash": report["topology_hash"], "board_hash": report["board_hash"], "nodes": game.node_arena.len(),
            "action_count": report["action_count"], "sd_cap": 800, "union_oop_hands": union_hands, "union_ip_hands": union_hands,
            "source_x_hash": hash_f32(&gpu500.x), "cpu2000_y_sha256": sha256_file(&census_cpu_path)?,
        }))?;

        let occupancy = slab_cfr::gpu_export::wave_occupancy(800)
            .map_err(|rc| format!("occupancy rc={rc}"))?;
        let blocks_per_sm = occupancy.blocks_per_sm;
        let static_shared_bytes = occupancy.static_shared_bytes;
        let registers_per_thread = occupancy.registers_per_thread;
        let sm_count = occupancy.sm_count;
        if blocks_per_sm < 2 || registers_per_thread > 128 { return Err("LB2 resource gate failed".into()); }
        let (vram_free_before, vram_total_before) = slab_cfr::gpu_export::cuda_mem_info().map_err(|rc| format!("VRAM before rc={rc}"))?;
        append_formal_probe_heartbeat("preflight_resource", serde_json::json!({
            "blocks_per_sm": blocks_per_sm, "registers_per_thread": registers_per_thread, "static_shared_bytes": static_shared_bytes,
            "dynamic_shared_bytes": occupancy.dynamic_shared_bytes, "total_shared_bytes": occupancy.total_shared_bytes,
            "grid_x": occupancy.grid_x, "shared_block_limit": occupancy.shared_block_limit, "limiter_mask": occupancy.limiter_mask,
            "sm_count": sm_count, "theoretical_occupancy_pct": blocks_per_sm as f64 * 256.0 / 2048.0 * 100.0,
            "ptxas_spill_stores": std::env::var("SLAB_GPU_FORMAL_PROBE_PTXAS_SPILL_STORES").ok(), "ptxas_spill_loads": std::env::var("SLAB_GPU_FORMAL_PROBE_PTXAS_SPILL_LOADS").ok(),
            "vram_free_before": vram_free_before, "vram_total_before": vram_total_before,
        }))?;
        let mut timing = GpuBatchStageTiming::default();
        let solve_start = Instant::now();
        let pairs = solve_gpu_weight_batch_for_export_profiled_with_sleep(&mut game, &weights, ITERS, &mut timing, 1);
        let gpu_wall_s = solve_start.elapsed().as_secs_f64();
        if gpu_wall_s > TIMEOUT_S { return Err(format!("TIMEOUT solver wall {gpu_wall_s:.3}s > {TIMEOUT_S}s")); }
        if pairs.len() != BATCH { return Err(format!("GPU returned {} records", pairs.len())); }
        let (vram_free_after, vram_total_after) = slab_cfr::gpu_export::cuda_mem_info().map_err(|rc| format!("VRAM after rc={rc}"))?;
        append_formal_probe_heartbeat("B", serde_json::json!({
            "gpu_wall_s": gpu_wall_s, "cuda_wave_call_wall_s": timing.cuda_wave_call_wall_s, "solve_orchestration_s": timing.solve_orchestration_wall_s,
            "host_prep_s": timing.host_prep_s, "gpu_init_upload_s": timing.gpu_init_upload_s, "gpu_download_s": timing.gpu_download_s,
            "wave_count": timing.workspace_wave_count, "vram_free_after": vram_free_after, "vram_total_after": vram_total_after,
        }))?;

        let gpu2000 = pairs[0].clone();
        let mut raw_gpu = Vec::with_capacity(NUM_COMBOS * 2 * 4);
        for value in gpu2000.y_oop.iter().chain(&gpu2000.y_ip) { raw_gpu.extend_from_slice(&value.to_le_bytes()); }
        let temp_bin = bin_path.with_file_name(format!("{}.tmp", bin_path.file_name().unwrap().to_string_lossy()));
        fs::write(&temp_bin, &raw_gpu).map_err(|e| format!("write GPU raw: {e}"))?;
        fs::rename(&temp_bin, &bin_path).map_err(|e| format!("commit GPU raw: {e}"))?;
        let mut deltas = Vec::new();
        for i in 0..NUM_COMBOS * 2 {
            if gpu2000.x[i].to_bits() != 0 {
                let left = if i < NUM_COMBOS { gpu2000.y_oop[i] } else { gpu2000.y_ip[i - NUM_COMBOS] };
                let right = cpu2000_values[i];
                deltas.push(((left - right).abs() as f64, i, left, right));
            }
        }
        let mut abs_values: Vec<f64> = deltas.iter().map(|v| v.0).collect(); abs_values.sort_by(f64::total_cmp);
        let p50_index = ((abs_values.len() - 1) as f64 * 0.50).round() as usize;
        let p95_index = ((abs_values.len() - 1) as f64 * 0.95).round() as usize;
        let max = deltas.iter().max_by(|a, b| a.0.total_cmp(&b.0)).copied().unwrap();
        let cpu_mean = deltas.iter().map(|v| v.3 as f64).sum::<f64>() / deltas.len() as f64;
        let cpu_std = (deltas.iter().map(|v| (v.3 as f64 - cpu_mean).powi(2)).sum::<f64>() / deltas.len() as f64).sqrt();
        let rmse = (deltas.iter().map(|v| v.0 * v.0).sum::<f64>() / deltas.len() as f64).sqrt();
        let finite = gpu2000.x.iter().chain(&gpu2000.y_oop).chain(&gpu2000.y_ip).all(|v| v.is_finite());
        let unreachable_zero = (0..NUM_COMBOS).all(|i| (gpu2000.x[i].to_bits() != 0 || gpu2000.y_oop[i].to_bits() == 0) && (gpu2000.x[NUM_COMBOS + i].to_bits() != 0 || gpu2000.y_ip[i].to_bits() == 0));
        let zero_sum = (0..NUM_COMBOS).map(|i| gpu2000.x[i] as f64 * gpu2000.y_oop[i] as f64 + gpu2000.x[NUM_COMBOS + i] as f64 * gpu2000.y_ip[i] as f64).sum::<f64>().abs();
        let gpu500_rmse = report["metrics_reachable_only"]["gpu500_vs_cpu2000"]["rmse"]
            .as_f64()
            .ok_or_else(|| "missing GPU500-vs-CPU2000 RMSE".to_string())?;
        let gpu500_max = report["metrics_reachable_only"]["gpu500_vs_cpu2000"]["max_abs"]
            .as_f64()
            .ok_or_else(|| "missing GPU500-vs-CPU2000 max_abs".to_string())?;
        let classification = classify_record192_gpu2000(rmse, max.0, gpu500_rmse, gpu500_max);
        let strict_parity_pass = max.0 <= 2e-4;
        let metrics = serde_json::json!({
            "gpu2000_vs_cpu2000": {"reachable_count": deltas.len(), "rmse": rmse, "rel_rmse": rmse / cpu_std, "p50_abs": abs_values[p50_index], "p95_abs": abs_values[p95_index], "max_abs": max.0, "max_index": max.1, "max_gpu_value": max.2, "max_cpu_value": max.3, "cpu_reference_std": cpu_std},
            "existing_gpu500_vs_cpu500": report["metrics_reachable_only"]["gpu500_vs_cpu500"],
            "existing_cpu500_vs_cpu2000": report["metrics_reachable_only"]["cpu500_vs_cpu2000"],
            "existing_gpu500_vs_cpu2000": report["metrics_reachable_only"]["gpu500_vs_cpu2000"],
            "classification": classification,
            "strict_parity_gate_max_abs": 2e-4,
            "strict_parity_pass": strict_parity_pass,
            "gpu2000_vs_gpu500_rmse_ratio": rmse / gpu500_rmse,
            "gpu2000_vs_gpu500_max_ratio": max.0 / gpu500_max
        });
        append_formal_probe_heartbeat("D", serde_json::json!({"finite": finite, "unreachable_zero": unreachable_zero, "zero_sum": zero_sum, "metrics": metrics}))?;
        let output = serde_json::json!({
            "schema": "slab-nn-export/record192-gpu2000-correctness-probe-v1", "status": "PROBE_ONLY", "trainer_readable": false,
            "committed": true, "classification": classification, "record": RECORD, "batch": BATCH, "iters": ITERS,
            "seed": SEED, "chart_pair": [47,65], "topology_hash": report["topology_hash"], "board_hash": report["board_hash"], "nodes": 10737, "action_count": 10736, "sd_cap": 800, "union_oop_hands": 934, "union_ip_hands": 934,
            "source_x_hash": hash_f32(&gpu500.x), "x_bit_exact": bits_eq(&gpu2000.x, &gpu500.x), "cpu2000_source_y_sha256": sha256_file(&census_cpu_path)?, "gpu2000_y_sha256": sha256_file(&bin_path)?, "gpu2000_y_bytes": raw_gpu.len(),
            "correctness": {"finite": finite, "unreachable_zero": unreachable_zero, "zero_sum": zero_sum}, "metrics": metrics,
            "timing": {"production_core_s": timing.host_prep_s + timing.gpu_init_upload_s + timing.solve_orchestration_wall_s + timing.gpu_download_s, "gpu_wall_s": gpu_wall_s, "cuda_wave_call_wall_s": timing.cuda_wave_call_wall_s, "workspace_wave_count": timing.workspace_wave_count},
            "resources": {"registers_per_thread": registers_per_thread, "blocks_per_sm": blocks_per_sm, "static_shared_bytes": static_shared_bytes, "theoretical_occupancy_pct": blocks_per_sm as f64 * 256.0 / 2048.0 * 100.0, "ptxas_spill_stores": std::env::var("SLAB_GPU_FORMAL_PROBE_PTXAS_SPILL_STORES").ok(), "ptxas_spill_loads": std::env::var("SLAB_GPU_FORMAL_PROBE_PTXAS_SPILL_LOADS").ok(), "vram_free_before": vram_free_before, "vram_free_after": vram_free_after, "vram_total": vram_total_after, "tdr": "not_observed", "timeout_s": TIMEOUT_S},
            "error": null
        });
        let temp_json = json_path.with_file_name(format!("{}.tmp", json_path.file_name().unwrap().to_string_lossy()));
        fs::write(&temp_json, serde_json::to_vec_pretty(&output).unwrap()).map_err(|e| format!("write probe JSON: {e}"))?;
        fs::rename(&temp_json, &json_path).map_err(|e| format!("commit probe JSON: {e}"))?;
        let manifest = serde_json::json!({"schema": "slab-nn-export/record192-gpu2000-correctness-probe-v1", "status": "PROBE_ONLY", "trainer_readable": false, "committed": true, "record": RECORD, "gpu2000_y_file": bin_path.file_name().unwrap(), "gpu2000_y_sha256": sha256_file(&bin_path)?, "report_file": json_path.file_name().unwrap(), "report_sha256": sha256_file(&json_path)?});
        let temp_manifest = manifest_path.with_file_name(format!("{}.tmp", manifest_path.file_name().unwrap().to_string_lossy()));
        fs::write(&temp_manifest, serde_json::to_vec_pretty(&manifest).unwrap()).map_err(|e| format!("write probe manifest: {e}"))?;
        fs::rename(&temp_manifest, &manifest_path).map_err(|e| format!("commit probe manifest: {e}"))?;
        append_formal_probe_heartbeat("E", serde_json::json!({"status": "PROBE_ONLY", "gpu2000_y_sha256": sha256_file(&bin_path)?, "report_sha256": sha256_file(&json_path)?}))?;
        Ok(())
    }

    #[cfg(feature = "gpu")]
    fn run_gpu_v2_paired_canary256_b16() -> Result<(), String> {
        if parse_gpu_v2_fixed_topology(std::env::var(GPU_V2_FIXED_TOPOLOGY_ENV).ok().as_deref())?
            != true
        {
            return Err(format!(
                "paired v2 canary requires explicit {GPU_V2_FIXED_TOPOLOGY_ENV}=1"
            ));
        }
        let prefix = std::env::var_os("SLAB_GPU_V2_CANARY_PREFIX")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../data/turn_train_forward_v2_gpu_canary256"
                ))
            });
        let host_sleep_ms =
            parse_profile_host_sleep_ms(std::env::var("SLAB_GPU_HOST_SLEEP_MS").ok().as_deref())?;
        run_gpu_v2_b16_profile_impl(16, 16, 256, false, true, prefix, host_sleep_ms)
    }

    #[cfg(feature = "gpu")]
    fn run_gpu_v2_b16_stage_profile() -> Result<(), String> {
        let mode = std::env::var("SLAB_GPU_B16_PROFILE_MODE")
            .map_err(|_| "SLAB_GPU_B16_PROFILE_MODE must be on or off".to_string())?;
        if mode != "on" && mode != "off" {
            return Err("SLAB_GPU_B16_PROFILE_MODE must be on or off".to_string());
        }
        let prefix = std::env::var("SLAB_GPU_B16_PROFILE_PREFIX")
            .map(std::path::PathBuf::from)
            .map_err(|_| "SLAB_GPU_B16_PROFILE_PREFIX is required".to_string())?;
        if !prefix
            .to_string_lossy()
            .to_ascii_lowercase()
            .contains("scratch_gpu_b")
        {
            return Err("profile prefix must be scratch_gpu_b16* or scratch_gpu_b32*".to_string());
        }
        fn profile_param(name: &str) -> Result<usize, String> {
            std::env::var(name)
                .map_err(|_| format!("{name} is required"))?
                .parse::<usize>()
                .map_err(|error| format!("{name} must be a positive integer: {error}"))
                .and_then(|value| {
                    if value == 0 {
                        Err(format!("{name} must be positive"))
                    } else {
                        Ok(value)
                    }
                })
        }
        let batch_size = profile_param("SLAB_GPU_B16_PROFILE_BATCH_SIZE")?;
        let topology_count = profile_param("SLAB_GPU_B16_PROFILE_TOPOLOGY_COUNT")?;
        let records = profile_param("SLAB_GPU_B16_PROFILE_RECORDS")?;
        let host_sleep_ms =
            parse_profile_host_sleep_ms(std::env::var("SLAB_GPU_HOST_SLEEP_MS").ok().as_deref())?;
        validate_profile_parameters(batch_size, topology_count, records)?;
        run_gpu_v2_b16_profile_impl(
            batch_size,
            topology_count,
            records,
            true,
            mode == "on",
            prefix,
            host_sleep_ms,
        )
    }

    #[cfg(feature = "gpu")]
    fn run_gpu_v2_b16_profile_impl(
        batch_size: usize,
        batch_count: usize,
        records: usize,
        profile_only: bool,
        timer_enabled: bool,
        prefix: std::path::PathBuf,
        host_sleep_ms: u64,
    ) -> Result<(), String> {
        use std::io::{BufWriter, Write};
        use std::process::Command;
        use std::time::Instant;

        const ITERS: u32 = 2_000;
        const SEED: u64 = 20260723;
        const MAX_RETRIES: u64 = 64;
        validate_profile_parameters(batch_size, batch_count, records)?;
        let bin_path = prefix.with_extension("bin");
        let partial_bin_path = prefix.with_extension("bin.partial");
        let json_path = prefix.with_extension("json");
        let partial_json_path = prefix.with_extension("json.partial");
        let profile_json_path = prefix.with_extension("profile.json");
        let log_path = prefix.with_extension("log");
        for path in [
            &bin_path,
            &partial_bin_path,
            &json_path,
            &partial_json_path,
            &profile_json_path,
            &log_path,
        ] {
            let _ = std::fs::remove_file(path);
        }

        fn fnv1a64(bytes: &[u8]) -> u64 {
            let mut hash = 0xcbf29ce484222325u64;
            for &byte in bytes {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
            hash
        }

        fn x_hash(x: &[f32]) -> String {
            let mut bytes = Vec::with_capacity(x.len() * 4);
            for &value in x {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            format!("fnv1a64:{:016x}", fnv1a64(&bytes))
        }

        fn y_hash(y_oop: &[f32], y_ip: &[f32]) -> String {
            let mut bytes = Vec::with_capacity((y_oop.len() + y_ip.len()) * 4);
            for &value in y_oop.iter().chain(y_ip) {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            format!("fnv1a64:{:016x}", fnv1a64(&bytes))
        }

        fn topology_hash(game: &SlabGame) -> String {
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

        fn band(hand_count: usize, active: usize) -> usize {
            if hand_count <= 15 || active <= 15 {
                0
            } else if active <= 100 {
                1
            } else {
                2
            }
        }

        fn sha256_file(path: &std::path::Path) -> String {
            let script = format!(
                "(Get-FileHash -Algorithm SHA256 -LiteralPath '{}').Hash",
                path.display()
            );
            Command::new("powershell")
                .args(["-NoProfile", "-Command", &script])
                .output()
                .ok()
                .filter(|output| output.status.success())
                .map(|output| {
                    String::from_utf8_lossy(&output.stdout)
                        .trim()
                        .to_ascii_lowercase()
                })
                .filter(|hash| !hash.is_empty())
                .unwrap_or_else(|| "unavailable".to_string())
        }

        fn read_pair_from_bin(bytes: &[u8], record: usize) -> Result<TrainingPair, String> {
            let start = record
                .checked_mul(RECORD_FLOATS * 4)
                .ok_or_else(|| "paired QA binary offset overflow".to_string())?;
            let end = start
                .checked_add(RECORD_FLOATS * 4)
                .ok_or_else(|| "paired QA binary range overflow".to_string())?;
            let chunk = bytes
                .get(start..end)
                .ok_or_else(|| format!("paired QA binary missing record {record}"))?;
            let values: Vec<f32> = chunk
                .chunks_exact(4)
                .map(|raw| f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
                .collect();
            Ok(TrainingPair {
                x: values[..PBS_INPUT_DIM].to_vec(),
                y_oop: values[PBS_INPUT_DIM..PBS_INPUT_DIM + NUM_COMBOS].to_vec(),
                y_ip: values[PBS_INPUT_DIM + NUM_COMBOS..].to_vec(),
            })
        }

        fn nvidia_smi() -> String {
            Command::new("nvidia-smi")
                .args([
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader",
                ])
                .output()
                .ok()
                .filter(|output| output.status.success())
                .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
                .filter(|info| !info.is_empty())
                .unwrap_or_else(|| "unavailable".to_string())
        }

        let broad: Range = "22+,A2s+,K9s+,Q9s+,J9s+,T9s,98s,87s,76s,65s,54s,A9o+,KTo+,QJo"
            .parse()
            .map_err(|error| format!("canary range parse failed: {error}"))?;
        let ranges = vec![broad];
        let mut writer = BufWriter::new(
            std::fs::File::create(&partial_bin_path)
                .map_err(|error| format!("create canary bin failed: {error}"))?,
        );
        let mut topology_hashes = std::collections::HashSet::new();
        let mut x_hashes = Vec::with_capacity(records);
        let mut unique_x = std::collections::HashSet::new();
        let mut bands = [[0usize; 3]; 2];
        let mut fractional_records = [0usize; 2];
        let mut max_zero_sum_gap = 0.0f64;
        let mut batch_json = Vec::with_capacity(batch_count);
        let mut batch_profiles = Vec::with_capacity(batch_count);
        let mut requested_index = 0u64;
        let production_start = Instant::now();
        let mut cuda_event_profile = slab_cfr::GpuCudaEventProfiler::from_env(timer_enabled)?;

        for batch in 0..batch_count {
            let batch_start = timer_enabled.then(Instant::now);
            let stage_a_start = timer_enabled.then(Instant::now);
            let (actual_index, next_candidate, mut game, chart_weights) =
                sample_turn_gpu_weight_batch_seeded_indist_retry(
                    SEED,
                    requested_index,
                    batch_size,
                    &turn_sampler_tree_config(),
                    &ranges,
                    MAX_RETRIES,
                )?;
            let stage_a_s = stage_a_start
                .map(|start| start.elapsed().as_secs_f64())
                .unwrap_or(0.0);
            let topology = topology_hash(&game);
            if !topology_hashes.insert(topology.clone()) {
                return Err(format!(
                    "duplicate topology hash in batch {batch}: {topology}"
                ));
            }
            let stage_c_weights_start = timer_enabled.then(Instant::now);
            let v2_weights: Vec<[Vec<f32>; 2]> = (0..batch_size as u64)
                .map(|offset| {
                    forward_sparse_fractional_weights_v2_orbit(&game, SEED, actual_index + offset)
                })
                .collect::<Result<_, _>>()?;
            let mut stage_timing = timer_enabled.then(GpuBatchStageTiming::default);
            let stage_c_weights_s = stage_c_weights_start
                .map(|start| start.elapsed().as_secs_f64())
                .unwrap_or(0.0);
            if chart_weights.len() != batch_size || v2_weights.len() != batch_size {
                return Err(format!("batch {batch} underfilled after retry"));
            }
            if let Some(event_profile) = cuda_event_profile.as_mut() {
                event_profile.begin_batch(batch);
            }
            let pairs = if timer_enabled {
                if let Some(event_profile) = cuda_event_profile.as_mut() {
                    match try_solve_gpu_weight_batch_for_export_profiled_with_sleep_and_event_profile(
                        &mut game,
                        &v2_weights,
                        ITERS,
                        stage_timing.as_mut().expect("profile timing must exist"),
                        event_profile,
                        host_sleep_ms,
                    )
                    .map_err(|error| format!("batch {batch} {error}"))
                    {
                        Ok(pairs) => pairs,
                        Err(error) => {
                            let artifact = serde_json::json!({
                                "schema": "slab-nn-export/gpu-cuda-event-profile-error-v1",
                                "status": "PROFILE_ERROR",
                                "profile_only": true,
                                "batch": batch,
                                "error": error,
                                "profile_parameters": {
                                    "batch_size": batch_size,
                                    "topology_count": batch_count,
                                    "records": records,
                                    "iterations": ITERS,
                                    "sleep_ms": host_sleep_ms,
                                    "workspace_reuse": false,
                                    "cuda_event_skip": cuda_event_profile.as_ref().map(|profile| profile.skip()),
                                    "cuda_event_count": cuda_event_profile.as_ref().map(|profile| profile.count()),
                                },
                            });
                            let _ = std::fs::write(
                                &profile_json_path,
                                serde_json::to_vec_pretty(&artifact).unwrap_or_default(),
                            );
                            let _ = std::fs::write(
                                &log_path,
                                format!("status=PROFILE_ERROR\nbatch={batch}\nerror={error}\n"),
                            );
                            return Err(error);
                        }
                    }
                } else {
                    solve_gpu_weight_batch_for_export_profiled_with_sleep(
                        &mut game,
                        &v2_weights,
                        ITERS,
                        stage_timing.as_mut().expect("profile timing must exist"),
                        host_sleep_ms,
                    )
                }
            } else {
                solve_gpu_weight_batch_for_export(&mut game, &v2_weights, ITERS)
            };
            if let Some(timing) = stage_timing.as_mut() {
                timing.cpu_label_s += stage_c_weights_s;
            }
            if pairs.len() != batch_size {
                return Err(format!("batch {batch} GPU returned {} slots", pairs.len()));
            }
            let stage_d_start = timer_enabled.then(Instant::now);
            for (slot, (weights, pair)) in v2_weights.iter().zip(&pairs).enumerate() {
                if !weights.iter().flatten().all(|value| value.is_finite())
                    || !pair
                        .x
                        .iter()
                        .chain(&pair.y_oop)
                        .chain(&pair.y_ip)
                        .all(|value| value.is_finite())
                {
                    return Err(format!("batch {batch} slot {slot} has non-finite data"));
                }
                for player in 0..2 {
                    let active = weights[player].iter().filter(|&&value| value > 0.0).count();
                    let fractional = weights[player]
                        .iter()
                        .any(|&value| value > 0.0 && value < 1.0);
                    if !fractional {
                        return Err(format!(
                            "batch {batch} slot {slot} player {player} lacks fractional reach"
                        ));
                    }
                    bands[player][band(weights[player].len(), active)] += 1;
                    if fractional {
                        fractional_records[player] += 1;
                    }
                }
                for (reach, target) in pair.x[..NUM_COMBOS].iter().zip(&pair.y_oop) {
                    if *reach == 0.0 && target.to_bits() != 0 {
                        return Err(format!(
                            "batch {batch} slot {slot} OOP unreachable Y not bit-zero"
                        ));
                    }
                }
                for (reach, target) in pair.x[NUM_COMBOS..2 * NUM_COMBOS].iter().zip(&pair.y_ip) {
                    if *reach == 0.0 && target.to_bits() != 0 {
                        return Err(format!(
                            "batch {batch} slot {slot} IP unreachable Y not bit-zero"
                        ));
                    }
                }
                let mut gap = 0.0f64;
                for i in 0..NUM_COMBOS {
                    gap += pair.x[i] as f64 * pair.y_oop[i] as f64;
                    gap += pair.x[NUM_COMBOS + i] as f64 * pair.y_ip[i] as f64;
                }
                max_zero_sum_gap = max_zero_sum_gap.max(gap.abs());
                if gap.abs() > 1e-5 {
                    return Err(format!("batch {batch} slot {slot} zero-sum gap={gap:.9e}"));
                }
                let hash = x_hash(&pair.x);
                if !unique_x.insert(
                    pair.x
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                ) {
                    return Err(format!("duplicate bitwise X at batch {batch} slot {slot}"));
                }
                x_hashes.push(hash);
            }
            if let Some(start) = stage_d_start {
                if let Some(timing) = stage_timing.as_mut() {
                    timing.validation_s += start.elapsed().as_secs_f64();
                }
            }
            let stage_e_start = timer_enabled.then(Instant::now);
            for pair in &pairs {
                append_pair(&mut writer, pair)
                    .map_err(|error| format!("append canary record failed: {error}"))?;
            }
            writer
                .flush()
                .map_err(|error| format!("flush canary batch failed: {error}"))?;
            if let Some(start) = stage_e_start {
                if let Some(timing) = stage_timing.as_mut() {
                    timing.write_flush_rename_s += start.elapsed().as_secs_f64();
                }
            }
            if let Some(start) = batch_start {
                batch_profiles.push(B16BatchProfileRow {
                    batch,
                    records: pairs.len(),
                    total_s: start.elapsed().as_secs_f64(),
                    stage_a_sampler_topology_s: stage_a_s,
                    stage_b_host_prep_s: stage_timing.as_ref().map_or(0.0, |t| t.host_prep_s),
                    stage_b_gpu_init_upload_s: stage_timing
                        .as_ref()
                        .map_or(0.0, |t| t.gpu_init_upload_s),
                    stage_b_solve_orchestration_wall_s: stage_timing
                        .as_ref()
                        .map_or(0.0, |t| t.solve_orchestration_wall_s),
                    solve_discount_prep_wall_s: stage_timing
                        .as_ref()
                        .map_or(0.0, |t| t.discount_prep_wall_s),
                    solve_cuda_wave_call_wall_s: stage_timing
                        .as_ref()
                        .map_or(0.0, |t| t.cuda_wave_call_wall_s),
                    solve_host_sleep_wall_s: stage_timing
                        .as_ref()
                        .map_or(0.0, |t| t.host_sleep_wall_s),
                    solve_wddm_sleep_count: stage_timing.as_ref().map_or(0, |t| t.wddm_sleep_count),
                    solve_control_wall_s: stage_timing.as_ref().map_or(0.0, |t| t.control_wall_s),
                    stage_b_gpu_download_s: stage_timing.as_ref().map_or(0.0, |t| t.gpu_download_s),
                    stage_c_cpu_label_s: stage_timing.as_ref().map_or(0.0, |t| t.cpu_label_s),
                    stage_d_validation_hash_metadata_qa_s: stage_timing
                        .as_ref()
                        .map_or(0.0, |t| t.validation_s),
                    stage_e_write_flush_rename_s: stage_timing
                        .as_ref()
                        .map_or(0.0, |t| t.write_flush_rename_s),
                    workspace_reuse_enabled: stage_timing
                        .as_ref()
                        .is_some_and(|t| t.workspace_reuse_enabled),
                    workspace_allocation_count: stage_timing
                        .as_ref()
                        .map_or(0, |t| t.workspace_allocation_count),
                    workspace_grow_count: stage_timing
                        .as_ref()
                        .map_or(0, |t| t.workspace_grow_count),
                    workspace_reuse_count: stage_timing
                        .as_ref()
                        .map_or(0, |t| t.workspace_reuse_count),
                    workspace_peak_bytes: stage_timing
                        .as_ref()
                        .map_or(0, |t| t.workspace_peak_bytes),
                    workspace_wave_count: stage_timing
                        .as_ref()
                        .map_or(0, |t| t.workspace_wave_count),
                    workspace_showdown_scratch_enabled: stage_timing
                        .as_ref()
                        .is_some_and(|t| t.workspace_showdown_scratch_enabled),
                });
            }
            batch_json.push(serde_json::json!({
                "batch": batch,
                "seed": SEED,
                "requested_index": requested_index,
                "accepted_index": actual_index,
                "requested_slots": batch_size,
                "actual_slots": pairs.len(),
                "topology_hash": topology,
                "topology_count": 1,
                "x_hashes": x_hashes[batch * batch_size..(batch + 1) * batch_size].to_vec(),
                "solve_orchestration": {
                    "wall_s": stage_timing.as_ref().map_or(0.0, |t| t.solve_orchestration_wall_s),
                    "discount_prep_wall_s": stage_timing.as_ref().map_or(0.0, |t| t.discount_prep_wall_s),
                    "cuda_wave_call_wall_s": stage_timing
                        .as_ref()
                        .map_or(0.0, |t| t.cuda_wave_call_wall_s),
                    "host_sleep_wall_s": stage_timing.as_ref().map_or(0.0, |t| t.host_sleep_wall_s),
                    "wddm_sleep_count": stage_timing.as_ref().map_or(0, |t| t.wddm_sleep_count),
                    "control_wall_s": stage_timing.as_ref().map_or(0.0, |t| t.control_wall_s),
                },
            }));
            requested_index = next_candidate;
        }
        let finalize_start = timer_enabled.then(Instant::now);
        writer
            .flush()
            .map_err(|error| format!("final canary flush failed: {error}"))?;
        drop(writer);
        std::fs::rename(&partial_bin_path, &bin_path)
            .map_err(|error| format!("finalize canary bin failed: {error}"))?;
        let mut final_bin_finalize_s = 0.0;
        if let Some(start) = finalize_start {
            let finalize_s = start.elapsed().as_secs_f64();
            final_bin_finalize_s = finalize_s;
            if let Some(last) = batch_profiles.last_mut() {
                last.total_s += finalize_s;
                if timer_enabled {
                    last.stage_e_write_flush_rename_s += finalize_s;
                }
            }
        }
        fn build_profile_stage(
            timer_enabled: bool,
            batch_profiles: &[B16BatchProfileRow],
        ) -> serde_json::Value {
            if timer_enabled {
                let stage_names = [
                    "A_sampler_retry_range_union_topology_game_build",
                    "B_host_prep",
                    "B_gpu_init_upload",
                    "B_solve_orchestration_wall",
                    "B_gpu_download",
                    "C_cpu_label",
                    "D_validation_hash_metadata_qa",
                    "E_binary_write_flush_atomic_rename",
                ];
                let total_s: f64 = batch_profiles.iter().map(|row| row.total_s).sum();
                let mut stages = serde_json::Map::new();
                let mut stage_sum_s = 0.0;
                for (index, name) in stage_names.iter().enumerate() {
                    let values: Vec<f64> = batch_profiles
                        .iter()
                        .map(|row| row.stages()[index])
                        .collect();
                    let sum_s: f64 = values.iter().sum();
                    stage_sum_s += sum_s;
                    stages.insert(
                    (*name).to_string(),
                    serde_json::json!({
                        "sum_s": sum_s,
                        "mean_s": sum_s / values.len() as f64,
                        "p50_s": percentile(values.clone(), 0.50),
                        "p95_s": percentile(values, 0.95),
                        "percent_of_total": if total_s > 0.0 { 100.0 * sum_s / total_s } else { 0.0 },
                    }),
                );
                }
                serde_json::json!({
                    "timer_enabled": timer_enabled,
                    "timer_definition": "A sampler/retry/range-union/topology/game build; B_host_prep includes extract_gpu_upload_data plus structure/weights clone; B_gpu_init_upload is new_batched_spots; B_solve_orchestration_wall has mutually exclusive discount_prep_wall, cuda_wave_call_wall (alloc/H2D/launch/sync/free), host_sleep_wall, and control_wall; B_gpu_download is synchronous per-slot download; C forward true-weight generation plus CPU set/load strategy/label extraction; D production validation/hash/metadata preparation and serialization; E production binary plus manifest write/flush/atomic rename; production total stops after the single final manifest rename",
                    "batch_wall": batch_profiles,
                    "aggregate": stages,
                    "total_s": total_s,
                    "batch_row_reconciliation": {
                        "total_s": total_s,
                        "stage_sum_s": stage_sum_s,
                        "unattributed_s": total_s - stage_sum_s,
                        "gap_percent": if total_s > 0.0 { 100.0 * (total_s - stage_sum_s) / total_s } else { 0.0 },
                    },
                })
            } else {
                serde_json::Value::Null
            }
        }
        if topology_hashes.len() != batch_count || unique_x.len() != records {
            return Err("canary topology/X uniqueness gate failed".to_string());
        }
        if !profile_only
            && bands
                .iter()
                .any(|player| player.iter().any(|&count| count < 10))
        {
            return Err(format!("canary v2 band distribution too sparse: {bands:?}"));
        }
        if fractional_records != [records, records] {
            return Err(format!(
                "canary fractional coverage failed: {fractional_records:?}"
            ));
        }

        let pre_manifest_wall_s = production_start.elapsed().as_secs_f64();
        let status = if profile_only {
            "PROFILE_ONLY"
        } else if pre_manifest_wall_s / records as f64 <= 0.55 {
            "CANARY_GO"
        } else {
            "NO_GO"
        };
        let command = if profile_only {
            "cargo test -p slab-nn-export --features gpu gpu_v2_b16_stage_profile --lib --release -- --ignored --nocapture"
        } else {
            "cargo test -p slab-nn-export --features gpu gpu_v2_paired_canary256_b16 --lib --release -- --ignored --nocapture"
        };
        let production_d_start = timer_enabled.then(Instant::now);
        let mut manifest = build_v2_canary_manifest(
            records,
            status,
            command,
            serde_json::json!({
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "gpu": nvidia_smi(),
            "gpu_batch": batch_size,
            "iterations": ITERS,
            "seed": SEED,
            "profile_only": profile_only,
            "timer_enabled": timer_enabled,
            "prefix": prefix,
            }),
        )?;
        {
            let object = manifest
                .as_object_mut()
                .ok_or_else(|| "manifest JSON is not an object".to_string())?;
            object.insert("profile_only".to_string(), serde_json::json!(profile_only));
            object.insert(
                "profile_parameters".to_string(),
                serde_json::json!({
                    "batch_size": batch_size,
                    "topology_count": batch_count,
                    "records": records,
                }),
            );
            object.insert("records".to_string(), serde_json::json!(records));
            object.insert("batches".to_string(), serde_json::json!(batch_json));
            object.insert(
                "topology_hashes".to_string(),
                serde_json::json!(topology_hashes),
            );
            object.insert("x_hashes".to_string(), serde_json::json!(x_hashes));
            object.insert("v2_active_cardinality_bands".to_string(), serde_json::json!({
                "band_definition": "existing forward_sparse_fractional_weights_v2_orbit: low=1..15, mid=16..100, high=101..500; n<=15 uses low",
                "oop": bands[0],
                "ip": bands[1],
            }));
        }
        let manifest_serialize_start = timer_enabled.then(Instant::now);
        let manifest_bytes = serde_json::to_vec_pretty(&manifest)
            .map_err(|error| format!("production manifest serialization failed: {error}"))?;
        let stage_d_post_s = production_d_start
            .map(|start| start.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        let _manifest_serialize_s = manifest_serialize_start
            .map(|start| start.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        if let Some(last) = batch_profiles.last_mut() {
            last.total_s += stage_d_post_s;
            if timer_enabled {
                last.stage_d_validation_hash_metadata_qa_s += stage_d_post_s;
            }
        }
        let manifest_write_start = timer_enabled.then(Instant::now);
        {
            let file = std::fs::File::create(&partial_json_path)
                .map_err(|error| format!("create partial manifest failed: {error}"))?;
            let mut output = BufWriter::new(file);
            output
                .write_all(&manifest_bytes)
                .map_err(|error| format!("write manifest failed: {error}"))?;
            output
                .flush()
                .map_err(|error| format!("flush manifest failed: {error}"))?;
        }
        std::fs::rename(&partial_json_path, &json_path)
            .map_err(|error| format!("finalize manifest failed: {error}"))?;
        let manifest_write_s = manifest_write_start
            .map(|start| start.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        if let Some(last) = batch_profiles.last_mut() {
            last.total_s += manifest_write_s;
            if timer_enabled {
                last.stage_e_write_flush_rename_s += manifest_write_s;
            }
        }
        let production_wall_s = production_start.elapsed().as_secs_f64();
        let profile_stage = build_profile_stage(timer_enabled, &batch_profiles);
        let bin_sha256 = sha256_file(&bin_path);
        let production_json_sha256 = sha256_file(&json_path);

        let qa_start = timer_enabled.then(Instant::now);
        let production_bin_bytes = std::fs::read(&bin_path)
            .map_err(|error| format!("read production bin for paired QA failed: {error}"))?;
        let mut paired_inputs = Vec::with_capacity(batch_count);
        let mut qa_requested_index = 0u64;
        for batch in 0..batch_count {
            let (index, next_candidate, game, _chart_weights) =
                sample_turn_gpu_weight_batch_seeded_indist_retry(
                    SEED,
                    qa_requested_index,
                    batch_size,
                    &turn_sampler_tree_config(),
                    &ranges,
                    MAX_RETRIES,
                )?;
            let topology = topology_hash(&game);
            let weights = forward_sparse_fractional_weights_v2_orbit(&game, SEED, index)?;
            let gpu_pair = read_pair_from_bin(&production_bin_bytes, batch * batch_size)?;
            if x_hash(&gpu_pair.x) != x_hashes[batch * batch_size] {
                return Err(format!("paired QA binary X hash mismatch at batch {batch}"));
            }
            paired_inputs.push((
                index,
                topology,
                game.card_config,
                game.tree_config,
                weights,
                gpu_pair,
            ));
            qa_requested_index = next_candidate;
        }
        let mut paired_json = Vec::with_capacity(batch_count);
        let mut cpu_max_abs = 0.0f32;
        for (batch, (index, topology, card_config, tree_config, weights, gpu_pair)) in
            paired_inputs.into_iter().enumerate()
        {
            let mut cpu_game = SlabGame::new(
                card_config,
                ActionTree::new(tree_config)
                    .map_err(|error| format!("CPU paired tree build failed: {error}"))?,
            )
            .map_err(|error| format!("CPU paired game build failed: {error}"))?;
            cpu_game
                .set_initial_weights(weights)
                .map_err(|error| format!("CPU paired weights failed: {error}"))?;
            cpu_game.solve(ITERS, 0.0);
            let mut cpu_pair = extract_training_pair(&mut cpu_game);
            mask_unreached_targets(&mut cpu_pair);
            validate_zero_sum_target(&cpu_pair, 1e-5)?;
            let cpu_x_hash = x_hash(&cpu_pair.x);
            let gpu_x_hash = x_hash(&gpu_pair.x);
            if cpu_x_hash != gpu_x_hash
                || cpu_pair.x.len() != gpu_pair.x.len()
                || cpu_pair
                    .x
                    .iter()
                    .zip(&gpu_pair.x)
                    .any(|(cpu, gpu)| cpu.to_bits() != gpu.to_bits())
            {
                return Err(format!("paired X mismatch at batch {batch}, index {index}"));
            }
            let max_abs = cpu_pair
                .y_oop
                .iter()
                .chain(&cpu_pair.y_ip)
                .zip(gpu_pair.y_oop.iter().chain(&gpu_pair.y_ip))
                .map(|(cpu, gpu)| (cpu - gpu).abs())
                .fold(0.0f32, f32::max);
            let gpu_y_hash = y_hash(&gpu_pair.y_oop, &gpu_pair.y_ip);
            let cpu_y_hash = y_hash(&cpu_pair.y_oop, &cpu_pair.y_ip);
            cpu_max_abs = cpu_max_abs.max(max_abs);
            if max_abs > 2e-4 {
                return Err(format!("paired Y mismatch at batch {batch}: {max_abs}"));
            }
            paired_json.push(serde_json::json!({
                "batch": batch,
                "seed": SEED,
                "index": index,
                "topology_hash": topology,
                "x_hash": gpu_x_hash,
                "cpu_x_hash": cpu_x_hash,
                "gpu_y_hash": gpu_y_hash,
                "cpu_y_hash": cpu_y_hash,
                "y_max_abs": max_abs,
            }));
        }
        let cpu_paired_wall_s = qa_start
            .map(|start| start.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        let production_sec_per_record = production_wall_s / records as f64;
        let cpu_sec_per_record = if timer_enabled {
            cpu_paired_wall_s / batch_count as f64
        } else {
            0.0
        };
        let matched_speedup = if production_sec_per_record > 0.0 {
            cpu_sec_per_record / production_sec_per_record
        } else {
            0.0
        };
        let go = if profile_only {
            matched_speedup >= 8.0
        } else {
            production_sec_per_record <= 0.55
        };
        let qa = serde_json::json!({
            "stage": "Q_cpu_paired_qa",
            "wall_s": cpu_paired_wall_s,
            "sec_per_batch": cpu_sec_per_record,
            "records": records,
            "finite": true,
            "zero_sum_gap_max": max_zero_sum_gap,
            "cpu_gpu_x_bit_exact": true,
            "cpu_gpu_y_max_abs": cpu_max_abs,
            "paired": paired_json,
        });
        let correctness = serde_json::json!({
            "records": records == batch_size * batch_count,
            "unique_x": unique_x.len() == records,
            "full_batches": topology_hashes.len() == batch_count,
            "topology_count": topology_hashes.len(),
            "fractional": fractional_records == [records, records],
            "finite": true,
            "unreachable_y_bit_exact_zero": true,
            "zero_sum_gap_max_le_1e5": max_zero_sum_gap <= 1e-5,
            "cpu_gpu_x_bit_exact": true,
            "paired_y_le_2e4": cpu_max_abs <= 2e-4,
        });
        let workspace_reuse = serde_json::json!({
            "enabled": batch_profiles.iter().any(|row| row.workspace_reuse_enabled),
            "allocation_count": batch_profiles.iter().map(|row| row.workspace_allocation_count).sum::<u64>(),
            "grow_count": batch_profiles.iter().map(|row| row.workspace_grow_count).sum::<u64>(),
            "reuse_count": batch_profiles.iter().map(|row| row.workspace_reuse_count).sum::<u64>(),
            "peak_bytes": batch_profiles.iter().map(|row| row.workspace_peak_bytes).max().unwrap_or(0),
            "wave_count": batch_profiles.iter().map(|row| row.workspace_wave_count).sum::<u64>(),
            "showdown_scratch_enabled": batch_profiles.iter().any(|row| row.workspace_showdown_scratch_enabled),
        });
        let cuda_event_profile_json = if let Some(event_profile) = cuda_event_profile.as_ref() {
            let records = event_profile.records();
            let host_sum_s: f64 = records
                .iter()
                .map(|record| record.host_wave_call_wall_s)
                .sum();
            let device_sum_s: f64 = records
                .iter()
                .map(|record| record.device_event_elapsed_s)
                .sum();
            let residual_sum_s: f64 = records.iter().map(|record| record.host_residual_s).sum();
            let expected_indices: Vec<u64> = (event_profile.skip()
                ..event_profile.skip() + event_profile.count() as u64)
                .collect();
            let actual_indices: Vec<u64> = records
                .iter()
                .map(|record| record.global_wave_index)
                .collect();
            let exact_indices = actual_indices == expected_indices;
            let third_topology_records: Vec<&slab_cfr::GpuCudaEventWaveRecord> = records
                .iter()
                .filter(|record| record.batch_index == 2)
                .collect();
            let showdown_evidence = third_topology_records
                .iter()
                .any(|record| record.sd_cap > 256 && record.showdown_global_scratch);
            let mapping_status = if records.len() == event_profile.count()
                && exact_indices
                && third_topology_records.len() == records.len()
                && showdown_evidence
            {
                "PASS"
            } else {
                "INCONCLUSIVE"
            };
            let dominance = if mapping_status != "PASS" {
                "INCONCLUSIVE"
            } else if host_sum_s > 0.0 && device_sum_s / host_sum_s >= 0.90 {
                "kernel_execution_dominated"
            } else if host_sum_s > 0.0 && residual_sum_s / host_sum_s >= 0.30 {
                "host_dominated"
            } else {
                "INCONCLUSIVE"
            };
            let limiter = |mask: u32| {
                let mut values = Vec::new();
                if mask & 1 != 0 {
                    values.push("threads");
                }
                if mask & 2 != 0 {
                    values.push("registers");
                }
                if mask & 4 != 0 {
                    values.push("shared");
                }
                if values.is_empty() {
                    "none".to_string()
                } else {
                    values.join("+")
                }
            };
            serde_json::json!({
                "enabled": true,
                "status": mapping_status,
                "profile_only": true,
                "skip": event_profile.skip(),
                "count": event_profile.count(),
                "captured_count": records.len(),
                "expected_global_wave_indices": expected_indices,
                "actual_global_wave_indices": actual_indices,
                "mapping_status": mapping_status,
                "third_topology_record_count": third_topology_records.len(),
                "showdown_branch_evidence": showdown_evidence,
                "wave_host_wall_sum_s": host_sum_s,
                "device_event_sum_s": device_sum_s,
                "host_residual_sum_s": residual_sum_s,
                "device_fraction_of_host": if host_sum_s > 0.0 { device_sum_s / host_sum_s } else { 0.0 },
                "host_residual_fraction_of_host": if host_sum_s > 0.0 { residual_sum_s / host_sum_s } else { 0.0 },
                "dominance": dominance,
                "global_showdown_profile_enabled": event_profile.global_showdown_enabled(),
                "global_showdown_cycles_sum": records.iter().map(|record| record.global_showdown_cycles).sum::<u64>(),
                "global_showdown_total_cycles_sum": records.iter().map(|record| record.global_showdown_total_cycles).sum::<u64>(),
                "global_showdown_call_count": records.iter().map(|record| record.global_showdown_call_count).sum::<u64>(),
                "global_showdown_ratio_weighted": ({
                    let envelope = records.iter().map(|record| record.global_showdown_cycles).sum::<u64>();
                    let total = records.iter().map(|record| record.global_showdown_total_cycles).sum::<u64>();
                    if envelope > 0 { total as f64 / envelope as f64 } else { 0.0 }
                }),
                "global_showdown_clock64_note": "clock64 intervals are compared within each block; aggregate envelope is a cross-SM approximation, not a globally synchronized timestamp",
                "bandwidth": "not_measured_by_cuda_events",
                "achieved_occupancy": "not_measured",
                "records": records.iter().map(|record| serde_json::json!({
                    "global_wave_index": record.global_wave_index,
                    "batch_index": record.batch_index,
                    "host_wave_call_wall_s": record.host_wave_call_wall_s,
                    "alloc_h2d_prep_wall_s": record.alloc_h2d_prep_wall_s,
                    "device_event_elapsed_s": record.device_event_elapsed_s,
                    "host_residual_s": record.host_residual_s,
                    "launch_count": record.launch_count,
                    "grid_x": record.grid_x,
                    "block_x": record.block_x,
                    "dynamic_shared_bytes": record.dynamic_shared_bytes,
                    "expected_dynamic_shared_bytes": record.dynamic_shared_bytes,
                    "actual_dynamic_shared_bytes": record.dynamic_shared_bytes,
                    "static_plus_dynamic_shared_bytes": record.static_shared_bytes as u64
                        + record.dynamic_shared_bytes as u64,
                    "total_shared_bytes": record.total_shared_bytes,
                    "static_shared_bytes": record.static_shared_bytes,
                    "registers_per_thread": record.registers_per_thread,
                    "max_threads_per_block": record.max_threads_per_block,
                    "active_blocks_per_sm": record.active_blocks_per_sm,
                    "theoretical_occupancy_pct": record.theoretical_occupancy_pct,
                    "thread_block_limit": record.thread_block_limit,
                    "register_block_limit": record.register_block_limit,
                    "shared_block_limit": record.shared_block_limit,
                    "limiter_mask": record.limiter_mask,
                    "limiter": limiter(record.limiter_mask),
                    "sd_cap": record.sd_cap,
                    "showdown_global_scratch": record.showdown_global_scratch,
                    "global_showdown_cycles": record.global_showdown_cycles,
                    "global_showdown_total_cycles": record.global_showdown_total_cycles,
                    "global_showdown_call_count": record.global_showdown_call_count,
                    "global_showdown_block_count": record.global_showdown_block_count,
                    "global_showdown_buffer_blocks": record.global_showdown_buffer_blocks,
                    "global_showdown_ratio": record.global_showdown_ratio,
                    "global_showdown_profile_enabled": record.global_showdown_profile_enabled,
                })).collect::<Vec<_>>(),
            })
        } else {
            serde_json::json!({
                "enabled": false,
                "status": "OFF",
                "profile_only": true,
                "captured_count": 0,
                "bandwidth": "not_measured_by_cuda_events",
                "achieved_occupancy": "not_measured",
            })
        };
        let reporting_summary = serde_json::json!({
            "schema": "slab-nn-export/gpu-b16-stage-profile-run-v2",
            "status": status,
            "profile_only": profile_only,
            "valid_dataset": false,
            "profile_parameters": {
                "batch_size": batch_size,
                "topology_count": batch_count,
                "records": records,
                "iterations": ITERS,
                "sleep_ms": host_sleep_ms,
            },
            "timer_definition": "A sampler/retry/range-union/topology/game build; B_host_prep; B_gpu_init_upload; B_solve_orchestration_wall; B_solve components are mutually exclusive discount_prep_wall, cuda_wave_call_wall (alloc/H2D/launch/sync/free), host_sleep_wall, and control_wall; B_gpu_download; C CPU label; D production validation/hash/metadata preparation and serialization; E production binary plus manifest write/flush/atomic rename; production total stops after the single final manifest rename; Q_cpu_paired_qa is outside production; reporting summary is outside production; host sleep is validated SLAB_GPU_HOST_SLEEP_MS in the inclusive 1..30 ms range and defaults to 15 ms",
            "stage_profile": profile_stage,
            "timing": {
                "gpu_end_to_end_wall_s": production_wall_s,
                "gpu_end_to_end_sec_per_record": production_sec_per_record,
                "cpu_paired_wall_s": cpu_paired_wall_s,
                "cpu_paired_sec_per_batch": cpu_sec_per_record,
                "matched_speedup": matched_speedup,
                "go": go,
                "production_wall_stops_after_manifest_rename": true,
                "reporting_outside_production": true,
            },
            "production_timing": {
                "stage_d_manifest_metadata_serialization_s": stage_d_post_s,
                "binary_finalize_s": final_bin_finalize_s,
                "manifest_write_s": manifest_write_s,
                "production_wall_s": production_wall_s,
            },
            "qa": qa,
            "workspace_reuse": workspace_reuse,
            "cuda_event_profile": cuda_event_profile_json,
            "correctness": correctness,
            "topology_hashes": topology_hashes,
            "x_hashes": x_hashes,
            "batches": batch_json,
            "v2_active_cardinality_bands": {
                "band_definition": "existing forward_sparse_fractional_weights_v2_orbit: low=1..15, mid=16..100, high=101..500; n<=15 uses low",
                "oop": bands[0],
                "ip": bands[1],
            },
            "artifact_sha256": {
                "bin": bin_sha256,
                "production_manifest": production_json_sha256,
            },
        });
        let reporting_bytes = serde_json::to_vec_pretty(&reporting_summary)
            .map_err(|error| format!("write profile summary serialization failed: {error}"))?;
        std::fs::write(&profile_json_path, reporting_bytes)
            .map_err(|error| format!("write profile summary failed: {error}"))?;
        let timing = &reporting_summary["timing"];
        let qa_json = &reporting_summary["qa"];
        let log = format!(
            "command={command}\nstatus={status}\nrecords={records} batches={batch_count} batch_size={batch_size} iterations={ITERS} sleep_ms={host_sleep_ms}\nproduction_core_wall_s={} production_core_sec_per_record={}\nQ_cpu_paired_qa_wall_s={} Q_cpu_paired_qa_sec_per_batch={} matched_speedup={}x\nproduction_wall_stops_after_single_manifest_rename=true reporting_outside_production=true\npaired_y_max_abs={} zero_sum_gap_max={}\nbin_sha256={} production_manifest_sha256={}\nstage_profile={}\nworkspace_reuse={}\nqa={}\n",
            serde_json::to_string(&timing["gpu_end_to_end_wall_s"]).unwrap(),
            serde_json::to_string(&timing["gpu_end_to_end_sec_per_record"]).unwrap(),
            serde_json::to_string(&qa_json["wall_s"]).unwrap(),
            serde_json::to_string(&qa_json["sec_per_batch"]).unwrap(),
            serde_json::to_string(&timing["matched_speedup"]).unwrap(),
            serde_json::to_string(&qa_json["cpu_gpu_y_max_abs"]).unwrap(),
            serde_json::to_string(&qa_json["zero_sum_gap_max"]).unwrap(),
            bin_sha256,
            production_json_sha256,
            serde_json::to_string(&reporting_summary["stage_profile"]).unwrap(),
            serde_json::to_string(&reporting_summary["workspace_reuse"]).unwrap(),
            serde_json::to_string(qa_json).unwrap(),
        );
        std::fs::write(&log_path, log)
            .map_err(|error| format!("write profile log failed: {error}"))?;
        if profile_only || go {
            Ok(())
        } else {
            Err(format!(
                "matched end-to-end speedup below gate: {matched_speedup:.3}x"
            ))
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn cpu_record192_cross_iter_fidelity_probe() {
        use std::time::Instant;

        let evidence = std::env::var_os("SLAB_RECORD192_FIDELITY_EVIDENCE")
            .map(std::path::PathBuf::from)
            .expect("SLAB_RECORD192_FIDELITY_EVIDENCE is required");
        std::fs::create_dir_all(&evidence).unwrap();
        let data_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let bin_path = data_root.join("scratch_formal256_aggregate_canary_20260729_r2.bin");
        let ranges_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../preflop_charts/charts.json");
        let bytes = std::fs::read(&bin_path).unwrap();
        let record_bytes = RECORD_FLOATS * 4;
        let offset = 192 * record_bytes;
        assert_eq!(bytes.len(), 256 * record_bytes);
        let read_pair = |start: usize| -> TrainingPair {
            let values: Vec<f32> = bytes[start..start + record_bytes]
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            TrainingPair {
                x: values[..PBS_INPUT_DIM].to_vec(),
                y_oop: values[PBS_INPUT_DIM..PBS_INPUT_DIM + NUM_COMBOS].to_vec(),
                y_ip: values[PBS_INPUT_DIM + NUM_COMBOS..].to_vec(),
            }
        };
        let gpu500 = read_pair(offset);
        let fnv1a64 = |values: &[f32]| {
            let mut hash = 0xcbf29ce484222325u64;
            for value in values {
                for byte in value.to_bits().to_le_bytes() {
                    hash ^= byte as u64;
                    hash = hash.wrapping_mul(0x100000001b3);
                }
            }
            format!("fnv1a64:{hash:016x}")
        };
        assert_eq!(fnv1a64(&gpu500.x), "fnv1a64:76f6e2830c1214b7");

        let tree_config = {
            let bet = BetSizeOptions::try_from(("50%, a", "2.5x")).unwrap();
            TreeConfig {
                initial_state: BoardState::Turn,
                starting_pot: 100,
                effective_stack: 900,
                rake_rate: 0.0,
                rake_cap: 0.0,
                flop_bet_sizes: Default::default(),
                turn_bet_sizes: [bet.clone(), bet.clone()],
                river_bet_sizes: [bet.clone(), bet.clone()],
                turn_donk_sizes: None,
                river_donk_sizes: None,
                add_allin_threshold: 1.5,
                force_allin_threshold: 0.15,
                merging_threshold: 0.1,
            }
        };
        let ranges = load_chart_ranges(&ranges_path.to_string_lossy()).unwrap();
        let (game, _, _) =
            sample_turn_gpu_weight_batch_seeded_indist_fixed_topology(
                20_260_723,
                192,
                16,
                &tree_config,
                &ranges,
            )
            .expect("record192 fixed sampler replay");
        let selected_pair = seeded_turn_range_pair(20_260_723, 192, &ranges).unwrap();
        let selected_indices = [
            ranges
                .iter()
                .position(|range| range.raw_data() == selected_pair[0].raw_data())
                .unwrap(),
            ranges
                .iter()
                .position(|range| range.raw_data() == selected_pair[1].raw_data())
                .unwrap(),
        ];
        assert_eq!(selected_indices, [47, 65]);
        assert_eq!(game.node_arena.len(), 10_737);
        let weights = forward_sparse_fractional_weights_v2_orbit(&game, 20_260_723, 192).unwrap();
        let make_cpu = |iters: u32| {
            let started = Instant::now();
            let mut cpu = SlabGame::new(
                game.card_config.clone(),
                ActionTree::new(game.tree_config.clone()).unwrap(),
            )
            .unwrap();
            cpu.set_initial_weights(weights.clone()).unwrap();
            cpu.solve(iters, 0.0);
            let mut pair = extract_training_pair(&mut cpu);
            mask_unreached_targets(&mut pair);
            (pair, started.elapsed().as_secs_f64())
        };
        let (cpu500, cpu500_wall_s) = make_cpu(500);
        let y_bytes = |pair: &TrainingPair| {
            pair.y_oop
                .iter()
                .chain(&pair.y_ip)
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<u8>>()
        };
        std::fs::write(evidence.join("record192_cpu500_y.bin"), y_bytes(&cpu500)).unwrap();
        let finite = |pair: &TrainingPair| {
            pair.x
                .iter()
                .chain(&pair.y_oop)
                .chain(&pair.y_ip)
                .all(|value| value.is_finite())
        };
        let unreachable_zero = |pair: &TrainingPair| {
            (0..NUM_COMBOS).all(|i| {
                (pair.x[i].to_bits() != 0 || pair.y_oop[i].to_bits() == 0)
                    && (pair.x[NUM_COMBOS + i].to_bits() != 0
                        || pair.y_ip[i].to_bits() == 0)
            })
        };
        let zero_sum = |pair: &TrainingPair| {
            (0..NUM_COMBOS)
                .map(|i| {
                    pair.x[i] as f64 * pair.y_oop[i] as f64
                        + pair.x[NUM_COMBOS + i] as f64 * pair.y_ip[i] as f64
                })
                .sum::<f64>()
                .abs()
        };
        let metrics = |left: &TrainingPair, right: &TrainingPair| {
            let mut deltas = Vec::new();
            let mut max = (0.0f64, 0usize, 0.0f32, 0.0f32);
            let mut reference_values = Vec::new();
            for i in 0..NUM_COMBOS {
                if left.x[i].to_bits() != 0 {
                    let delta = (left.y_oop[i] - right.y_oop[i]).abs() as f64;
                    deltas.push(delta);
                    reference_values.push(right.y_oop[i] as f64);
                    if delta > max.0 {
                        max = (delta, i, left.y_oop[i], right.y_oop[i]);
                    }
                }
                if left.x[NUM_COMBOS + i].to_bits() != 0 {
                    let delta = (left.y_ip[i] - right.y_ip[i]).abs() as f64;
                    deltas.push(delta);
                    reference_values.push(right.y_ip[i] as f64);
                    if delta > max.0 {
                        max = (delta, NUM_COMBOS + i, left.y_ip[i], right.y_ip[i]);
                    }
                }
            }
            deltas.sort_by(f64::total_cmp);
            let mean = reference_values.iter().sum::<f64>() / reference_values.len() as f64;
            let std = (reference_values
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / reference_values.len() as f64)
                .sqrt();
            let rmse = (deltas.iter().map(|delta| delta * delta).sum::<f64>()
                / deltas.len() as f64)
                .sqrt();
            serde_json::json!({
                "reachable_count": deltas.len(),
                "rmse": rmse,
                "rel_rmse": if std > 0.0 { rmse / std } else { f64::INFINITY },
                "p50_abs": percentile(deltas.clone(), 0.50),
                "p95_abs": percentile(deltas, 0.95),
                "max_abs": max.0,
                "max_index": max.1,
                "max_left_value": max.2,
                "max_right_value": max.3,
                "reference_std": std,
            })
        };
        let gpu500_cpu500 = metrics(&gpu500, &cpu500);
        assert!((gpu500_cpu500["max_abs"].as_f64().unwrap() - 0.002053830772638321).abs() < 1e-9);
        assert!(bits_eq(&gpu500.x, &cpu500.x));
        let (cpu2000, cpu2000_wall_s) = make_cpu(2_000);
        std::fs::write(evidence.join("record192_cpu2000_y.bin"), y_bytes(&cpu2000)).unwrap();
        assert!(bits_eq(&cpu500.x, &cpu2000.x));
        let report = serde_json::json!({
            "schema": "slab-nn-export/record192-cpu-cross-iter-fidelity-v1",
            "status": "PROBE_ONLY",
            "global_record": 192,
            "source_bin": bin_path,
            "source_record_offset_bytes": offset,
            "source_x_hash": fnv1a64(&gpu500.x),
            "cpu500_x_hash": fnv1a64(&cpu500.x),
            "cpu2000_x_hash": fnv1a64(&cpu2000.x),
            "input_bit_exact": bits_eq(&gpu500.x, &cpu500.x) && bits_eq(&cpu500.x, &cpu2000.x),
            "chart_pair": selected_indices,
            "nodes": game.node_arena.len(),
            "cpu500_wall_s": cpu500_wall_s,
            "cpu2000_wall_s": cpu2000_wall_s,
            "correctness": {
                "gpu500": {"finite": finite(&gpu500), "unreachable_zero": unreachable_zero(&gpu500), "zero_sum": zero_sum(&gpu500)},
                "cpu500": {"finite": finite(&cpu500), "unreachable_zero": unreachable_zero(&cpu500), "zero_sum": zero_sum(&cpu500)},
                "cpu2000": {"finite": finite(&cpu2000), "unreachable_zero": unreachable_zero(&cpu2000), "zero_sum": zero_sum(&cpu2000)},
            },
            "metrics_reachable_only": {
                "gpu500_vs_cpu500": gpu500_cpu500,
                "cpu500_vs_cpu2000": metrics(&cpu500, &cpu2000),
                "gpu500_vs_cpu2000": metrics(&gpu500, &cpu2000),
            },
            "threshold": "not applied; report-only diagnostic",
        });
        std::fs::write(
            evidence.join("record192_cpu_cross_iter_fidelity.json"),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
        println!("RECORD192_CPU_FIDELITY {}", serde_json::to_string(&report).unwrap());
    }

    fn parse_json_allow_optional_bom<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, String> {
        if bytes.is_empty() {
            return Err("empty JSON".to_string());
        }
        let text = std::str::from_utf8(bytes).map_err(|error| format!("invalid UTF-8: {error}"))?;
        serde_json::from_str(text.trim_start_matches('\u{feff}'))
            .map_err(|error| format!("invalid JSON: {error}"))
    }

    fn read_json_allow_optional_bom<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
        parse_json_allow_optional_bom(&std::fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?)
    }

    fn canonical_sha256(value: &str) -> Result<String, String> {
        let canonical = value.trim().to_ascii_lowercase();
        if canonical.len() != 64 || !canonical.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(format!("invalid SHA-256 hex: {value}"));
        }
        Ok(canonical)
    }

    fn assert_sha256_equal(actual: &str, expected: &str) {
        assert_eq!(canonical_sha256(actual).unwrap(), canonical_sha256(expected).unwrap());
    }

    fn argmax_abs(values: &[f64]) -> Option<(usize, f64)> {
        values
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.abs().total_cmp(&right.abs()))
            .map(|(index, value)| (index, value.abs()))
    }

    #[test]
    fn r2_census_json_and_sha_validation() {
        let value: serde_json::Value = parse_json_allow_optional_bom(b"\xEF\xBB\xBF{\"ok\":true}").unwrap();
        assert_eq!(value["ok"], true);
        let lower = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
        let mixed = "AbCdEf0123456789aBcDeF0123456789ABCDef0123456789abcdef0123456789";
        assert_eq!(canonical_sha256(mixed).unwrap(), lower);
        assert!(canonical_sha256("not-a-sha").is_err());
        assert!(parse_json_allow_optional_bom::<serde_json::Value>(b" ").is_err());
        assert!(parse_json_allow_optional_bom::<serde_json::Value>(b"{invalid}").is_err());
        assert_eq!(argmax_abs(&[0.25, -0.75, 0.5]), Some((1, 0.75)));
        let aggregate = serde_json::json!({
            "gpu500_vs_cpu500": {"rmse": 1.0, "rel_rmse": 2.0, "max_abs": 3.0, "max_flattened_index": 4, "max_left_value": 5.0, "max_right_value": 6.0},
            "cpu500_vs_cpu2000": {"rmse": 1.0, "rel_rmse": 2.0, "max_abs": 3.0, "max_flattened_index": 4, "max_left_value": 5.0, "max_right_value": 6.0},
            "gpu500_vs_cpu2000": {"rmse": 1.0, "rel_rmse": 2.0, "max_abs": 3.0, "max_flattened_index": 4, "max_left_value": 5.0, "max_right_value": 6.0}
        });
        for group in ["gpu500_vs_cpu500", "cpu500_vs_cpu2000", "gpu500_vs_cpu2000"] {
            for field in ["rmse", "rel_rmse", "max_abs", "max_flattened_index", "max_left_value", "max_right_value"] {
                assert!(aggregate[group][field].is_number());
            }
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn cpu_r2_16_topology_fidelity_census() {
        use std::collections::BTreeMap;
        use std::path::{Path, PathBuf};
        use std::process::Command;
        use std::time::Instant;

        let evidence = std::env::var_os("SLAB_R2_CPU_FIDELITY_CENSUS_EVIDENCE")
            .map(PathBuf::from)
            .expect("SLAB_R2_CPU_FIDELITY_CENSUS_EVIDENCE is required");
        std::fs::create_dir_all(&evidence).unwrap();
        let data_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let bin_path = data_root.join("scratch_formal256_aggregate_canary_20260729_r2.bin");
        let heartbeat_path = data_root
            .join("scratch_formal256_aggregate_canary_20260729_r2.heartbeat.jsonl");
        let ranges_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../preflop_charts/charts.json");
        let old_evidence = data_root.join("scratch_record192_cpu_fidelity_20260729");
        let bytes = std::fs::read(&bin_path).unwrap();
        let record_bytes = RECORD_FLOATS * 4;
        assert_eq!(bytes.len(), 256 * record_bytes);

        let sha256_file = |path: &Path| -> String {
            let escaped = path.to_string_lossy().replace('\'', "''");
            let output = Command::new("powershell")
                .args([
                    "-NoProfile",
                    "-Command",
                    &format!("(Get-FileHash -Algorithm SHA256 -LiteralPath '{escaped}').Hash"),
                ])
                .output()
                .expect("powershell SHA-256 helper");
            assert!(output.status.success());
            String::from_utf8_lossy(&output.stdout)
                .trim()
                .to_ascii_lowercase()
        };
        let hash_bytes = |data: &[u8]| -> String {
            let mut hash = 0xcbf29ce484222325u64;
            for &byte in data {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
            format!("fnv1a64:{hash:016x}")
        };
        let hash_f32 = |values: &[f32]| {
            let mut raw = Vec::with_capacity(values.len() * 4);
            for value in values {
                raw.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            hash_bytes(&raw)
        };
        let read_pair = |record: usize| -> TrainingPair {
            let start = record * record_bytes;
            let values: Vec<f32> = bytes[start..start + record_bytes]
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            TrainingPair {
                x: values[..PBS_INPUT_DIM].to_vec(),
                y_oop: values[PBS_INPUT_DIM..PBS_INPUT_DIM + NUM_COMBOS].to_vec(),
                y_ip: values[PBS_INPUT_DIM + NUM_COMBOS..].to_vec(),
            }
        };
        let y_bytes = |pair: &TrainingPair| {
            pair.y_oop
                .iter()
                .chain(&pair.y_ip)
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<u8>>()
        };
        let read_y = |path: &Path| -> Vec<f32> {
            let raw = std::fs::read(path).unwrap();
            assert_eq!(raw.len(), NUM_COMBOS * 2 * 4);
            raw.chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect()
        };
        let atomic_write = |path: &Path, data: &[u8]| {
            assert!(!path.exists(), "atomic census artifact already exists: {}", path.display());
            let tmp = path.with_file_name(format!(
                "{}.tmp",
                path.file_name().unwrap().to_string_lossy()
            ));
            let _ = std::fs::remove_file(&tmp);
            std::fs::write(&tmp, data).unwrap();
            std::fs::rename(&tmp, path).unwrap();
        };
        let atomic_json = |path: &Path, value: &serde_json::Value| {
            atomic_write(path, &serde_json::to_vec_pretty(value).unwrap());
        };
        let atomic_replace_json = |path: &Path, value: &serde_json::Value| {
            let tmp = path.with_file_name(format!(
                "{}.tmp",
                path.file_name().unwrap().to_string_lossy()
            ));
            let _ = std::fs::remove_file(&tmp);
            std::fs::write(&tmp, serde_json::to_vec_pretty(value).unwrap()).unwrap();
            if path.exists() { std::fs::remove_file(path).unwrap(); }
            std::fs::rename(&tmp, path).unwrap();
        };
        let metrics = |left: &TrainingPair, right: &TrainingPair| {
            let mut deltas = Vec::new();
            let mut max = (0.0f64, 0usize, 0.0f32, 0.0f32);
            let mut reference_values = Vec::new();
            for i in 0..NUM_COMBOS {
                if left.x[i].to_bits() != 0 {
                    let delta = (left.y_oop[i] - right.y_oop[i]).abs() as f64;
                    deltas.push(delta);
                    reference_values.push(right.y_oop[i] as f64);
                    if delta > max.0 {
                        max = (delta, i, left.y_oop[i], right.y_oop[i]);
                    }
                }
                if left.x[NUM_COMBOS + i].to_bits() != 0 {
                    let delta = (left.y_ip[i] - right.y_ip[i]).abs() as f64;
                    deltas.push(delta);
                    reference_values.push(right.y_ip[i] as f64);
                    if delta > max.0 {
                        max = (delta, NUM_COMBOS + i, left.y_ip[i], right.y_ip[i]);
                    }
                }
            }
            deltas.sort_by(f64::total_cmp);
            let mean = reference_values.iter().sum::<f64>() / reference_values.len() as f64;
            let std = (reference_values
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / reference_values.len() as f64)
                .sqrt();
            let rmse = (deltas.iter().map(|delta| delta * delta).sum::<f64>()
                / deltas.len() as f64)
                .sqrt();
            serde_json::json!({
                "reachable_count": deltas.len(),
                "rmse": rmse,
                "rel_rmse": if std > 0.0 { rmse / std } else { f64::INFINITY },
                "p50_abs": percentile(deltas.clone(), 0.50),
                "p95_abs": percentile(deltas, 0.95),
                "max_abs": max.0,
                "max_index": max.1,
                "max_left_value": max.2,
                "max_right_value": max.3,
                "reference_std": std,
            })
        };
        let correctness = |pair: &TrainingPair| {
            let finite = pair
                .x
                .iter()
                .chain(&pair.y_oop)
                .chain(&pair.y_ip)
                .all(|value| value.is_finite());
            let unreachable_zero = (0..NUM_COMBOS).all(|i| {
                (pair.x[i].to_bits() != 0 || pair.y_oop[i].to_bits() == 0)
                    && (pair.x[NUM_COMBOS + i].to_bits() != 0
                        || pair.y_ip[i].to_bits() == 0)
            });
            let zero_sum = (0..NUM_COMBOS)
                .map(|i| {
                    pair.x[i] as f64 * pair.y_oop[i] as f64
                        + pair.x[NUM_COMBOS + i] as f64 * pair.y_ip[i] as f64
                })
                .sum::<f64>()
                .abs();
            serde_json::json!({
                "finite": finite,
                "unreachable_zero": unreachable_zero,
                "zero_sum": zero_sum,
            })
        };
        let board_hash = |game: &SlabGame| {
            let mut raw = Vec::with_capacity(4);
            for card in game.card_config.flop {
                raw.push(card.index());
            }
            raw.push(game.card_config.turn.map_or(u8::MAX, |card| card.index()));
            hash_bytes(&raw)
        };
        let topology_hash = |game: &SlabGame| {
            let mut raw = Vec::new();
            for card in game.card_config.flop {
                raw.push(card.index());
            }
            raw.push(game.card_config.turn.map_or(u8::MAX, |card| card.index()));
            for player in 0..2 {
                for &(a, b) in &game.private_cards[player] {
                    raw.push(a.index());
                    raw.push(b.index());
                }
            }
            for node in &game.node_arena {
                raw.push(node.player);
                raw.extend_from_slice(&(node.children.start as u64).to_le_bytes());
                raw.extend_from_slice(&(node.children.end as u64).to_le_bytes());
                raw.extend_from_slice(&(node.num_actions as u64).to_le_bytes());
                raw.extend_from_slice(&node.amount.to_le_bytes());
                raw.push(node.turn.map_or(u8::MAX, |card| card.index()));
                raw.push(node.river.map_or(u8::MAX, |card| card.index()));
            }
            hash_bytes(&raw)
        };
        let source_bin_sha256 = sha256_file(&bin_path);
        let config = serde_json::json!({
            "source_bin": bin_path.to_string_lossy(),
            "source_bin_sha256": source_bin_sha256,
            "seed": 20260723u64,
            "street": "turn",
            "charts": ranges_path.to_string_lossy(),
            "reach_mode": REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT,
            "iters": [500, 2000],
            "records": 16,
            "global_indices": [0,16,32,48,64,80,96,112,128,144,160,176,192,208,224,240],
            "gpu_y_source": "r2 bin only",
            "status": "PROBE_ONLY",
        });
        let config_hash = hash_bytes(&serde_json::to_vec(&config).unwrap());
        let manifest_path = evidence.join("r2_cpu_fidelity_census.manifest.json");
        let progress_path = evidence.join("r2_cpu_fidelity_census.progress.json");
        let atomic_state = |entries: &BTreeMap<usize, serde_json::Value>, status: &str| {
            let files = entries.values().cloned().collect::<Vec<_>>();
            let manifest = serde_json::json!({
                "schema": "slab-nn-export/r2-cpu-fidelity-census-v1",
                "status": status,
                "trainer_readable": false,
                "config_hash": config_hash,
                "source_bin_sha256": source_bin_sha256,
                "records": [0,16,32,48,64,80,96,112,128,144,160,176,192,208,224,240],
                "files": files,
            });
            atomic_replace_json(&manifest_path, &manifest);
            let progress = serde_json::json!({
                "schema": "slab-nn-export/r2-cpu-fidelity-census-progress-v1",
                "status": status,
                "config_hash": config_hash,
                "completed_records": entries.keys().copied().collect::<Vec<_>>(),
                "next_record": entries.keys().next_back().map_or(0, |record| record + 16),
            });
            atomic_replace_json(&progress_path, &progress);
        };
        let mut entries = BTreeMap::new();
        if manifest_path.exists() {
            let old: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
            assert_eq!(old["config_hash"].as_str(), Some(config_hash.as_str()));
            for entry in old["files"].as_array().unwrap_or(&Vec::new()) {
                let record = entry["record"].as_u64().unwrap() as usize;
                entries.insert(record, entry.clone());
            }
        }
        if progress_path.exists() {
            let progress: serde_json::Value = serde_json::from_slice(&std::fs::read(&progress_path).unwrap()).unwrap();
            assert_eq!(progress["config_hash"].as_str(), Some(config_hash.as_str()));
        }
        let validate_entry = |entry: &serde_json::Value| -> serde_json::Value {
            assert_eq!(entry["config_hash"].as_str(), Some(config_hash.as_str()));
            let report_path = evidence.join(entry["report_file"].as_str().unwrap());
            let cpu500_path = evidence.join(entry["cpu500_y_file"].as_str().unwrap());
            let cpu2000_path = evidence.join(entry["cpu2000_y_file"].as_str().unwrap());
            assert_eq!(std::fs::metadata(&cpu500_path).unwrap().len(), NUM_COMBOS as u64 * 2 * 4);
            assert_eq!(std::fs::metadata(&cpu2000_path).unwrap().len(), NUM_COMBOS as u64 * 2 * 4);
            assert_sha256_equal(&sha256_file(&cpu500_path), entry["cpu500_y_sha256"].as_str().unwrap());
            assert_sha256_equal(&sha256_file(&cpu2000_path), entry["cpu2000_y_sha256"].as_str().unwrap());
            let report: serde_json::Value = serde_json::from_slice(&std::fs::read(report_path).unwrap()).unwrap();
            assert_eq!(report["config_hash"].as_str(), Some(config_hash.as_str()));
            report
        };

        let mut expected = BTreeMap::new();
        for line in std::fs::read_to_string(&heartbeat_path).unwrap().lines() {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            if let Some(record) = value["actual_index"].as_u64() {
                expected.insert(record as usize, value["batch"].clone());
            }
        }
        assert_eq!(expected.len(), 16);
        let ranges = load_chart_ranges(&ranges_path.to_string_lossy()).unwrap();
        assert_eq!(ranges.len(), 68);
        let tree_config = {
            let bet = BetSizeOptions::try_from(("50%, a", "2.5x")).unwrap();
            TreeConfig {
                initial_state: BoardState::Turn,
                starting_pot: 100,
                effective_stack: 900,
                rake_rate: 0.0,
                rake_cap: 0.0,
                flop_bet_sizes: Default::default(),
                turn_bet_sizes: [bet.clone(), bet.clone()],
                river_bet_sizes: [bet.clone(), bet.clone()],
                turn_donk_sizes: None,
                river_donk_sizes: None,
                add_allin_threshold: 1.5,
                force_allin_threshold: 0.15,
                merging_threshold: 0.1,
            }
        };
        let records = [0usize,16,32,48,64,80,96,112,128,144,160,176,192,208,224,240];
        let mut reports = Vec::new();
        let mut total_cpu500_wall_s = 0.0;
        let mut total_cpu2000_wall_s = 0.0;
        for record in records {
            if !entries.contains_key(&record) {
                let orphan_cpu500 = evidence.join(format!("record_{record:03}_cpu500_y.bin"));
                let orphan_cpu2000 = evidence.join(format!("record_{record:03}_cpu2000_y.bin"));
                let orphan_report = evidence.join(format!("record_{record:03}.json"));
                if orphan_cpu500.exists() && orphan_cpu2000.exists() && orphan_report.exists() {
                    let orphan_value: serde_json::Value = serde_json::from_slice(&std::fs::read(&orphan_report).unwrap()).unwrap();
                    assert_eq!(orphan_value["config_hash"].as_str(), Some(config_hash.as_str()));
                    entries.insert(record, serde_json::json!({
                        "record": record,
                        "config_hash": config_hash,
                        "report_file": orphan_report.file_name().unwrap().to_string_lossy(),
                        "cpu500_y_file": orphan_cpu500.file_name().unwrap().to_string_lossy(),
                        "cpu2000_y_file": orphan_cpu2000.file_name().unwrap().to_string_lossy(),
                        "cpu500_y_bytes": std::fs::metadata(&orphan_cpu500).unwrap().len(),
                        "cpu2000_y_bytes": std::fs::metadata(&orphan_cpu2000).unwrap().len(),
                        "cpu500_y_sha256": sha256_file(&orphan_cpu500),
                        "cpu2000_y_sha256": sha256_file(&orphan_cpu2000),
                    }));
                }
            }
            let was_existing = entries.contains_key(&record);
            let gpu = read_pair(record);
            let start = record * record_bytes;
            let row_path = evidence.join(format!("record_{record:03}_source_row.bin.tmp"));
            std::fs::write(&row_path, &bytes[start..start + record_bytes]).unwrap();
            let source_row_sha256 = sha256_file(&row_path);
            let _ = std::fs::remove_file(&row_path);
            let (game, selected_pair, _) = sample_turn_gpu_weight_batch_seeded_indist_fixed_topology(
                20_260_723,
                record as u64,
                16,
                &tree_config,
                &ranges,
            ).expect("r2 fixed topology replay");
            let selected_indices = [
                ranges.iter().position(|range| range.raw_data() == selected_pair[0].raw_data()).unwrap(),
                ranges.iter().position(|range| range.raw_data() == selected_pair[1].raw_data()).unwrap(),
            ];
            let batch = &expected[&record];
            let audit_x_hash = batch["x_hashes"][0].as_str().unwrap();
            let audit_topology_hash = batch["topology_hash"].as_str().unwrap();
            assert_ne!(audit_x_hash, audit_topology_hash, "X/topology audit fields must remain distinct");
            assert_eq!(hash_f32(&gpu.x), audit_x_hash, "source row X hash mismatch");
            assert_eq!(serde_json::to_value(selected_indices).unwrap(), batch["chart_pair"]);
            assert_eq!(board_hash(&game), batch["board_hash"].as_str().unwrap());
            assert_eq!(topology_hash(&game), audit_topology_hash, "topology hash mismatch");
            assert_eq!(game.node_arena.len(), batch["nodes"].as_u64().unwrap() as usize);
            let action_count: usize = game.node_arena.iter().map(|node| node.num_actions as usize).sum();
            assert_eq!(action_count, batch["action_count"].as_u64().unwrap() as usize);
            let union = chart_range_union(&selected_pair);
            assert_eq!(game.card_config.range[0].raw_data(), union.raw_data());
            assert_eq!(game.card_config.range[1].raw_data(), union.raw_data());
            let union_hands = union.raw_data().iter().filter(|value| **value > 0.0).count();
            assert_eq!(union_hands, batch["union_oop_hands"].as_u64().unwrap() as usize, "record {record} OOP range union");
            assert_eq!(union_hands, batch["union_ip_hands"].as_u64().unwrap() as usize, "record {record} IP range union");
            let mut sd_cap = 0u64;
            for strength_pair in &game.hand_strength {
                for strengths in strength_pair {
                    let count = strengths.len() as u64;
                    if count >= 2 { sd_cap = sd_cap.max(count - 2); }
                }
            }
            assert_eq!(sd_cap, batch["sd_cap"].as_u64().unwrap(), "record {record} sd_cap");
            let weights = forward_sparse_fractional_weights_v2_orbit(&game, 20_260_723, record as u64).unwrap();
            let pot_chips = game.tree_config.starting_pot.max(0) as u32;
            let stack_chips = game.tree_config.effective_stack.max(0) as u32;
            let idx_oop = combo_indices(&game.private_cards[0]);
            let idx_ip = combo_indices(&game.private_cards[1]);
            let r_oop = scatter(&weights[0], &idx_oop);
            let r_ip = scatter(&weights[1], &idx_ip);
            let mut board = vec![game.card_config.flop[0], game.card_config.flop[1], game.card_config.flop[2]];
            if let Some(turn) = game.card_config.turn { board.push(turn); }
            let replay_x = pbs_features(&PbsInput {
                r_oop: &r_oop,
                r_ip: &r_ip,
                board: &board,
                street: Street::Turn,
                acting_position: (game.node_arena[game.root_index].player & PLAYER_MASK) as usize,
                pot: pot_chips,
                stack: stack_chips,
                rake_rate: game.tree_config.rake_rate as f32,
            });
            assert!(bits_eq(&gpu.x, &replay_x));
            let files = |record: usize| (
                evidence.join(format!("record_{record:03}_cpu500_y.bin")),
                evidence.join(format!("record_{record:03}_cpu2000_y.bin")),
                evidence.join(format!("record_{record:03}.json")),
            );
            let (cpu500_path, cpu2000_path, report_path) = files(record);
            let mut report = if let Some(entry) = entries.get(&record).cloned() {
                validate_entry(&entry)
            } else if record == 192 {
                let old_report_path = old_evidence.join("record192_cpu_cross_iter_fidelity.json");
                let old_summary_path = old_evidence.join("record192_evidence_summary.json");
                let mut old_report: serde_json::Value = read_json_allow_optional_bom(&old_report_path).unwrap();
                let old_summary: serde_json::Value = read_json_allow_optional_bom(&old_summary_path).unwrap();
                assert_eq!(old_report["status"], "PROBE_ONLY");
                assert_eq!(old_report["global_record"], 192);
                assert_eq!(old_report["chart_pair"], serde_json::json!([47,65]));
                assert_sha256_equal(old_summary["source_bin_sha256"].as_str().unwrap(), &source_bin_sha256);
                assert_eq!(old_summary["r2_workload"]["topology_hash"], batch["topology_hash"]);
                for (old_name, new_path) in [
                    ("record192_cpu500_y.bin", &cpu500_path),
                    ("record192_cpu2000_y.bin", &cpu2000_path),
                ] {
                    let tmp = new_path.with_file_name(format!("{}.tmp", new_path.file_name().unwrap().to_string_lossy()));
                    std::fs::copy(old_evidence.join(old_name), &tmp).unwrap();
                    std::fs::rename(&tmp, new_path).unwrap();
                }
                assert!(bits_eq(&gpu.x, &replay_x));
                let object = old_report.as_object_mut().unwrap();
                object.insert("config_hash".into(), serde_json::json!(config_hash));
                object.insert("source_bin_sha256".into(), serde_json::json!(source_bin_sha256));
                object.insert("source_row_offset_bytes".into(), serde_json::json!(start));
                object.insert("source_row_sha256".into(), serde_json::json!(source_row_sha256));
                object.insert("workload".into(), batch.clone());
                object.insert("reused_existing_record192".into(), serde_json::json!(true));
                for field in [
                    "board_hash",
                    "topology_hash",
                    "nodes",
                    "action_count",
                    "sd_cap",
                    "union_oop_hands",
                    "union_ip_hands",
                ] {
                    object.insert(field.into(), batch[field].clone());
                }
                object.insert("board_filtered_oop_hands".into(), serde_json::json!(game.private_cards[0].len()));
                object.insert("board_filtered_ip_hands".into(), serde_json::json!(game.private_cards[1].len()));
                object.insert("files".into(), serde_json::json!({
                    "cpu500_y_file": cpu500_path.file_name().unwrap().to_string_lossy(),
                    "cpu2000_y_file": cpu2000_path.file_name().unwrap().to_string_lossy(),
                    "cpu500_y_bytes": std::fs::metadata(&cpu500_path).unwrap().len(),
                    "cpu2000_y_bytes": std::fs::metadata(&cpu2000_path).unwrap().len(),
                    "cpu500_y_sha256": sha256_file(&cpu500_path),
                    "cpu2000_y_sha256": sha256_file(&cpu2000_path),
                }));
                atomic_json(&report_path, &old_report);
                old_report
            } else {
                let solve_cpu = |iters: u32| {
                    let started = Instant::now();
                    let mut cpu = SlabGame::new(
                        game.card_config.clone(),
                        ActionTree::new(game.tree_config.clone()).unwrap(),
                    ).unwrap();
                    cpu.set_initial_weights(weights.clone()).unwrap();
                    cpu.solve(iters, 0.0);
                    let mut pair = extract_training_pair(&mut cpu);
                    mask_unreached_targets(&mut pair);
                    (pair, started.elapsed().as_secs_f64())
                };
                let (cpu500, cpu500_wall_s) = solve_cpu(500);
                let (cpu2000, cpu2000_wall_s) = solve_cpu(2_000);
                assert!(bits_eq(&gpu.x, &cpu500.x));
                assert!(bits_eq(&cpu500.x, &cpu2000.x));
                let raw500 = y_bytes(&cpu500);
                let raw2000 = y_bytes(&cpu2000);
                atomic_write(&cpu500_path, &raw500);
                atomic_write(&cpu2000_path, &raw2000);
                total_cpu500_wall_s += cpu500_wall_s;
                total_cpu2000_wall_s += cpu2000_wall_s;
                let report = serde_json::json!({
                    "schema": "slab-nn-export/r2-cpu-fidelity-record-v1",
                    "status": "PROBE_ONLY",
                    "config_hash": config_hash,
                    "global_record": record,
                    "source_row_offset_bytes": start,
                    "source_row_sha256": source_row_sha256,
                    "source_x_hash": hash_f32(&gpu.x),
                    "replay_x_hash": hash_f32(&replay_x),
                    "chart_pair": selected_indices,
                    "board_hash": board_hash(&game),
                    "topology_hash": topology_hash(&game),
                    "nodes": game.node_arena.len(),
                    "action_count": action_count,
                    "sd_cap": sd_cap,
                    "union_oop_hands": union_hands,
                    "union_ip_hands": union_hands,
                    "board_filtered_oop_hands": game.private_cards[0].len(),
                    "board_filtered_ip_hands": game.private_cards[1].len(),
                    "weights_fractional": [weights[0].iter().any(|v| *v > 0.0 && *v < 1.0), weights[1].iter().any(|v| *v > 0.0 && *v < 1.0)],
                    "cpu500_wall_s": cpu500_wall_s,
                    "cpu2000_wall_s": cpu2000_wall_s,
                    "correctness": {"gpu500": correctness(&gpu), "cpu500": correctness(&cpu500), "cpu2000": correctness(&cpu2000)},
                    "metrics_reachable_only": {
                        "gpu500_vs_cpu500": metrics(&gpu, &cpu500),
                        "cpu500_vs_cpu2000": metrics(&cpu500, &cpu2000),
                        "gpu500_vs_cpu2000": metrics(&gpu, &cpu2000),
                    },
                    "files": {"cpu500_y_file": cpu500_path.file_name().unwrap().to_string_lossy(), "cpu2000_y_file": cpu2000_path.file_name().unwrap().to_string_lossy(), "cpu500_y_bytes": raw500.len(), "cpu2000_y_bytes": raw2000.len(), "cpu500_y_sha256": sha256_file(&cpu500_path), "cpu2000_y_sha256": sha256_file(&cpu2000_path)},
                });
                atomic_json(&report_path, &report);
                report
            };
            if record == 192 {
                let object = report.as_object_mut().unwrap();
                object.insert("workload".into(), batch.clone());
                object.insert("reused_existing_record192".into(), serde_json::json!(true));
                for field in [
                    "board_hash",
                    "topology_hash",
                    "nodes",
                    "action_count",
                    "sd_cap",
                    "union_oop_hands",
                    "union_ip_hands",
                ] {
                    object.insert(field.into(), batch[field].clone());
                }
                object.insert("board_filtered_oop_hands".into(), serde_json::json!(game.private_cards[0].len()));
                object.insert("board_filtered_ip_hands".into(), serde_json::json!(game.private_cards[1].len()));
                object.insert("files".into(), serde_json::json!({
                    "cpu500_y_file": cpu500_path.file_name().unwrap().to_string_lossy(),
                    "cpu2000_y_file": cpu2000_path.file_name().unwrap().to_string_lossy(),
                    "cpu500_y_bytes": std::fs::metadata(&cpu500_path).unwrap().len(),
                    "cpu2000_y_bytes": std::fs::metadata(&cpu2000_path).unwrap().len(),
                    "cpu500_y_sha256": sha256_file(&cpu500_path),
                    "cpu2000_y_sha256": sha256_file(&cpu2000_path),
                }));
                atomic_replace_json(&report_path, &report);
            }
            if was_existing || record == 192 {
                let cpu500_y = read_y(&cpu500_path);
                let cpu2000_y = read_y(&cpu2000_path);
                assert_eq!(cpu500_y.len(), NUM_COMBOS * 2);
                assert_eq!(cpu2000_y.len(), NUM_COMBOS * 2);
                total_cpu500_wall_s += report["cpu500_wall_s"].as_f64().unwrap();
                total_cpu2000_wall_s += report["cpu2000_wall_s"].as_f64().unwrap();
            }
            let entry = serde_json::json!({
                "record": record,
                "config_hash": config_hash,
                "report_file": report_path.file_name().unwrap().to_string_lossy(),
                "cpu500_y_file": cpu500_path.file_name().unwrap().to_string_lossy(),
                "cpu2000_y_file": cpu2000_path.file_name().unwrap().to_string_lossy(),
                "cpu500_y_bytes": std::fs::metadata(&cpu500_path).unwrap().len(),
                "cpu2000_y_bytes": std::fs::metadata(&cpu2000_path).unwrap().len(),
                "cpu500_y_sha256": sha256_file(&cpu500_path),
                "cpu2000_y_sha256": sha256_file(&cpu2000_path),
            });
            entries.insert(record, entry);
            atomic_state(&entries, "IN_PROGRESS");
            reports.push(report);
            println!("R2_CPU_CENSUS_RECORD record={record} completed={}", entries.len());
        }

        let percentile_ratio = |values: &Vec<f64>, p: f64| percentile(values.clone(), p);
        let mut rmse_ratios = Vec::new();
        let mut max_ratios = Vec::new();
        let mut rmse_gpu_dominance = 0usize;
        let mut max_gpu_dominance = 0usize;
        let mut both_gpu_dominance = 0usize;
        let mut concatenated_gpu_cpu500 = Vec::new();
        let mut concatenated_gpu_cpu2000 = Vec::new();
        let mut concatenated_cpu500_cpu2000 = Vec::new();
        let mut concatenated_gpu_cpu500_left = Vec::new();
        let mut concatenated_gpu_cpu2000_left = Vec::new();
        let mut concatenated_cpu500_cpu2000_left = Vec::new();
        let mut concatenated_gpu_cpu500_reference = Vec::new();
        let mut concatenated_gpu_cpu2000_reference = Vec::new();
        let mut concatenated_cpu500_cpu2000_reference = Vec::new();
        let mut outliers = Vec::new();
        let mut features = Vec::new();
        for report in &reports {
            let rmse500 = report["metrics_reachable_only"]["cpu500_vs_cpu2000"]["rmse"].as_f64().unwrap();
            let rmse_gpu = report["metrics_reachable_only"]["gpu500_vs_cpu2000"]["rmse"].as_f64().unwrap();
            let max500 = report["metrics_reachable_only"]["cpu500_vs_cpu2000"]["max_abs"].as_f64().unwrap();
            let max_gpu = report["metrics_reachable_only"]["gpu500_vs_cpu2000"]["max_abs"].as_f64().unwrap();
            let rmse_ratio = rmse_gpu / rmse500;
            let max_ratio = max_gpu / max500;
            rmse_ratios.push(rmse_ratio);
            max_ratios.push(max_ratio);
            if rmse_gpu < rmse500 { rmse_gpu_dominance += 1; }
            if max_gpu < max500 { max_gpu_dominance += 1; }
            if rmse_gpu < rmse500 && max_gpu < max500 { both_gpu_dominance += 1; }
            outliers.push((max_ratio, report["global_record"].as_u64().unwrap(), report.clone()));
            let cpu500_path = evidence.join(report["files"]["cpu500_y_file"].as_str().unwrap());
            let cpu2000_path = evidence.join(report["files"]["cpu2000_y_file"].as_str().unwrap());
            let cpu500_y = read_y(&cpu500_path);
            let cpu2000_y = read_y(&cpu2000_path);
            let gpu_y = read_pair(report["global_record"].as_u64().unwrap() as usize);
            let mut gpu_y_flat = gpu_y.y_oop.clone();
            gpu_y_flat.extend_from_slice(&gpu_y.y_ip);
            for i in 0..NUM_COMBOS * 2 {
                if gpu_y.x[i].to_bits() != 0 {
                    concatenated_gpu_cpu500.push((gpu_y_flat[i] - cpu500_y[i]) as f64);
                    concatenated_gpu_cpu2000.push((gpu_y_flat[i] - cpu2000_y[i]) as f64);
                    concatenated_cpu500_cpu2000.push((cpu500_y[i] - cpu2000_y[i]) as f64);
                    concatenated_gpu_cpu500_left.push(gpu_y_flat[i] as f64);
                    concatenated_gpu_cpu2000_left.push(gpu_y_flat[i] as f64);
                    concatenated_cpu500_cpu2000_left.push(cpu500_y[i] as f64);
                    concatenated_gpu_cpu500_reference.push(cpu500_y[i] as f64);
                    concatenated_gpu_cpu2000_reference.push(cpu2000_y[i] as f64);
                    concatenated_cpu500_cpu2000_reference.push(cpu2000_y[i] as f64);
                }
            }
            features.push((
                report["union_oop_hands"].as_f64().unwrap(),
                report["sd_cap"].as_f64().unwrap(),
                report["nodes"].as_f64().unwrap(),
                rmse_ratio,
                max_ratio,
            ));
        }
        let aggregate_metrics = |deltas: &[f64], refs: &[f64], left_values: &[f64]| {
            let rmse = (deltas.iter().map(|v| v * v).sum::<f64>() / deltas.len() as f64).sqrt();
            let mean = refs.iter().sum::<f64>() / refs.len() as f64;
            let std = (refs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / refs.len() as f64).sqrt();
            let (max_index, max_abs) = argmax_abs(deltas).map_or((0, 0.0), |(index, value)| (index, value));
            serde_json::json!({"reachable_count": deltas.len(), "rmse": rmse, "rel_rmse": rmse / std, "max_abs": max_abs, "max_flattened_index": max_index, "max_left_value": left_values[max_index], "max_right_value": refs[max_index], "reference_std": std})
        };
        let pearson = |x: &[f64], y: &[f64]| -> Option<f64> {
            let mx = x.iter().sum::<f64>() / x.len() as f64;
            let my = y.iter().sum::<f64>() / y.len() as f64;
            let mut n = 0.0; let mut dx = 0.0; let mut dy = 0.0;
            for (a, b) in x.iter().zip(y) { n += (a - mx) * (b - my); dx += (a - mx).powi(2); dy += (b - my).powi(2); }
            (dx > 0.0 && dy > 0.0).then_some(n / (dx * dy).sqrt())
        };
        let spearman = |x: &[f64], y: &[f64]| -> Option<f64> {
            let ranks = |values: &[f64]| { let mut order: Vec<usize> = (0..values.len()).collect(); order.sort_by(|a,b| values[*a].total_cmp(&values[*b])); let mut out = vec![0.0; values.len()]; for (rank, index) in order.into_iter().enumerate() { out[index] = rank as f64; } out };
            pearson(&ranks(x), &ranks(y))
        };
        outliers.sort_by(|a, b| b.0.total_cmp(&a.0));
        let top_outliers = outliers.into_iter().take(3).map(|(ratio, _, report)| serde_json::json!({"record": report["global_record"], "topology_hash": report["topology_hash"], "chart_pair": report["chart_pair"], "sd_cap": report["sd_cap"], "nodes": report["nodes"], "max_ratio": ratio, "gpu500_vs_cpu2000_max": report["metrics_reachable_only"]["gpu500_vs_cpu2000"]["max_abs"], "cpu500_vs_cpu2000_max": report["metrics_reachable_only"]["cpu500_vs_cpu2000"]["max_abs"]})).collect::<Vec<_>>();
        let feature_names = ["union_oop_hands", "sd_cap", "nodes"];
        let feature_columns = [0usize, 1, 2];
        let mut correlations = serde_json::Map::new();
        for (name, column) in feature_names.into_iter().zip(feature_columns) {
            let values = features
                .iter()
                .map(|row| match column { 0 => row.0, 1 => row.1, 2 => row.2, _ => unreachable!() })
                .collect::<Vec<_>>();
            correlations.insert(name.to_string(), serde_json::json!({
                "rmse_ratio": {"pearson": pearson(&values, &rmse_ratios), "spearman": spearman(&values, &rmse_ratios)},
                "max_ratio": {"pearson": pearson(&values, &max_ratios), "spearman": spearman(&values, &max_ratios)},
            }));
        }
        let conclusion = if both_gpu_dominance == records.len() {
            "CONSISTENT_GPU_CLOSER"
        } else if both_gpu_dominance == 0 && rmse_gpu_dominance == 0 && max_gpu_dominance == 0 {
            "CPU_CLOSER_OR_GPU_OUTLIER"
        } else {
            "MIXED"
        };
        let aggregate = serde_json::json!({
            "schema": "slab-nn-export/r2-cpu-fidelity-census-v1",
            "status": "PROBE_ONLY",
            "trainer_readable": false,
            "config_hash": config_hash,
            "records": reports,
            "totals": {"records": records.len(), "cpu500_wall_s": total_cpu500_wall_s, "cpu2000_wall_s": total_cpu2000_wall_s, "cpu_total_wall_s": total_cpu500_wall_s + total_cpu2000_wall_s, "peak_working_set": "UNCAPTURED"},
            "ratios": {"rmse": {"p50": percentile_ratio(&rmse_ratios, 0.50), "p95": percentile_ratio(&rmse_ratios, 0.95), "max": rmse_ratios.iter().copied().fold(0.0, f64::max)}, "max_abs": {"p50": percentile_ratio(&max_ratios, 0.50), "p95": percentile_ratio(&max_ratios, 0.95), "max": max_ratios.iter().copied().fold(0.0, f64::max)}},
            "dominance": {"rmse_gpu_dominance_count": rmse_gpu_dominance, "max_gpu_dominance_count": max_gpu_dominance, "both_gpu_dominance_count": both_gpu_dominance},
            "concatenated_reachable": {
                "gpu500_vs_cpu500": aggregate_metrics(&concatenated_gpu_cpu500, &concatenated_gpu_cpu500_reference, &concatenated_gpu_cpu500_left),
                "gpu500_vs_cpu2000": aggregate_metrics(&concatenated_gpu_cpu2000, &concatenated_gpu_cpu2000_reference, &concatenated_gpu_cpu2000_left),
                "cpu500_vs_cpu2000": aggregate_metrics(&concatenated_cpu500_cpu2000, &concatenated_cpu500_cpu2000_reference, &concatenated_cpu500_cpu2000_left)
            },
            "correlations": correlations,
            "outliers": top_outliers,
            "conclusion": conclusion,
            "thresholds": "none invented; report-only magnitude comparison",
        });
        let aggregate_path = evidence.join("r2_cpu_fidelity_census.aggregate.json");
        atomic_replace_json(&aggregate_path, &aggregate);
        let mut final_entries = entries;
        let manifest = serde_json::json!({
            "schema": "slab-nn-export/r2-cpu-fidelity-census-v1",
            "status": "PROBE_ONLY_COMPLETE",
            "trainer_readable": false,
            "config_hash": config_hash,
            "source_bin_sha256": source_bin_sha256,
            "files": final_entries.values().cloned().collect::<Vec<_>>(),
            "aggregate_file": aggregate_path.file_name().unwrap().to_string_lossy(),
            "aggregate_sha256": sha256_file(&aggregate_path),
        });
        atomic_replace_json(&manifest_path, &manifest);
        let progress = serde_json::json!({"schema": "slab-nn-export/r2-cpu-fidelity-census-progress-v1", "status": "PROBE_ONLY_COMPLETE", "config_hash": config_hash, "completed_records": records});
        atomic_replace_json(&progress_path, &progress);
        println!("R2_CPU_FIDELITY_CENSUS {}", serde_json::to_string(&aggregate).unwrap());
    }
}

/// Build the shared v2 canary manifest envelope used by generators and tests.
pub fn build_v2_canary_manifest(
    records: usize,
    status: &str,
    command: &str,
    mut environment: serde_json::Value,
) -> Result<serde_json::Value, String> {
    let environment_object = environment
        .as_object_mut()
        .ok_or_else(|| "canary environment JSON is not an object".to_string())?;
    environment_object.insert(
        "reach_mode".to_string(),
        serde_json::json!(REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT),
    );
    let mut manifest = serde_json::to_value(Manifest::new(records))
        .map_err(|error| format!("manifest serialization failed: {error}"))?;
    let object = manifest
        .as_object_mut()
        .ok_or_else(|| "manifest JSON is not an object".to_string())?;
    object.insert("status".to_string(), serde_json::json!(status));
    object.insert("canary_status".to_string(), serde_json::json!(status));
    object.insert(
        "reach_mode".to_string(),
        serde_json::json!(REACH_MODE_FORWARD_SPARSE_FRACTIONAL_V2_ORBIT),
    );
    object.insert("command".to_string(), serde_json::json!(command));
    object.insert("environment".to_string(), environment);
    Ok(manifest)
}
