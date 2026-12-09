//! Tier B —— DDLS(Depth-Limited Solving / 街道邊界截斷)邊界機制(`tier-b` feature)。
//!
//! 🔒 **加性鐵律**:本模組以 `#[cfg(feature = "tier-b")]` 隔離,**絕不修改** locked oracle
//! (`solve_recursive` / `evaluate_terminal` / `cfvalue_recursive` / `best_cfv_recursive` / `river_cfr.cu`)。
//! feature off(預設)→ 不編入 → 20 CPU + 6 GPU oracle gate 路徑逐位元不變。
//!
//! ## 本模組提供的「邊界機制」(M-B2 骨架,已可單測)
//! **主路徑 option (b) — river-root 截斷(用戶 2026-06-16 拍板,對齊 M-B1 exporter):**
//! - [`DdlsConfig`]:截斷設定(turn / river 邊界)。
//! - [`is_river_root_boundary`]:判別 **river-root 決策節點**邊界(prev_action=`Chance`、`river.is_some()`、
//!   非 chance/terminal);終端排除順帶處理 H4 all-in showdown(免 `prev_player` 守衛)。
//! - [`river_root_pbs`]:river-root(5 牌、`Street::River`)組 2920 維 PBS(復用 `slab_nn::pbs_features`)。
//! - [`cfvnet_river_boundary`]:邊界 splice —— PBS → `CfvNet::boundary_cfv` → **×pot 還原籌碼單位**
//!   (gate B + fork #2 定案);per-hand 直接對映,免再乘除 cf / 免對子節點求和。
//! - [`ddls_walk_eval`]:**mock-net 走樹評估骨架** —— 證截斷在 river-root 命中、river 下注子樹完全不進入
//!   ([`DdlsWalkStats::river_subtree_entries`] 恆 0)、splice 良構。**只驗 plumbing,非 DCFR+**(見下)。
//!
//! **主路徑為 option (b) river-root 截斷**(設計 §3.2.2 早期草擬之 option (a) chance-node 邊界因 M-B1 未訓 chance-summed 標籤而未採用,相關死碼已移除)。
//!
//! ## 待整合(M-B2 核心,非本骨架範圍)
//! 完整 `ddls_recursive`(option (b)):與 `solve_recursive` **並存**的**完整自我遞迴** DCFR+ 走樹,
//! 每處遞迴呼叫 `ddls_recursive` 自己(非 `solve_recursive`,否則截斷不傳播 → H2),只共用**無遞迴輔助**:
//! `evaluate_terminal`、regret-matching、chance 除數(44−dead,river chance 正常聚合)、
//! `simd::node_cfv_mac`(mul-then-add 非 FMA)、`chance_sum_with_iso`(f64 暫和 + 同構 swap 還原);
//! 在 [`is_river_root_boundary`] 為真的 river-root 以 [`cfvnet_river_boundary`] 取代整條 river 下注子樹遞迴。
//! [`ddls_walk_eval`] 已先行驗證「截斷命中位置 + 不進入 river 子樹 + splice 單位/良構」三項契約;
//! 待補的是 reach 逐層更新、regret/strategy 更新與 terminal/chance 的**正確**聚合(本骨架以佔位計數取代)。
//! `truncate_*` 全 false 時須與 `solve_recursive` **逐位元相等(TB-1)**;需訓練好的 `CfvNet` 才驗得了 TB-2
//! → 留待產出 `.onnx` 後做。
//!
//! ## ✅ 設計決策定案(2026-06-16,**用戶拍板 option (b) river-root 截斷**)
//! 對抗審查 `wf_abdea105` 曾揭兩項與 M-B1 exporter 的不一致;用戶選 option (b),兩項皆已消解:
//! 1. **NN 角色 / 邊界位置 → 採 option (b) river-root**(對齊 M-B1 exporter):
//!    截斷邊界**不**設在發牌前 chance 節點,而設在**河牌發牌後的 river-root 決策節點**
//!    (5 牌、`Street::River`、prev_action=`Chance`)—— 正是 `slab-nn-export` 訓練的 spot。
//!    主路徑機制:[`is_river_root_boundary`] / [`river_root_pbs`] / [`cfvnet_river_boundary`] / [`ddls_walk_eval`]。
//!    chance-summing-over-river 交由**外層 river chance 節點**正常聚合(復用 oracle 44-divisor + 同構)→
//!    NN 只需輸出**單一 river-root CFV**(M-B1 已訓的),無需 chance-summed 標籤。
//! 2. **CfvOutput 單位 → 已定案於 option (b) 邊界內換算**:`CfvOutput` 為 pot-normalised(訓練 ÷pot),
//!    [`cfvnet_river_boundary`] 內 **×river-root pot 還原為籌碼單位**後回傳 → `ddls_recursive` 可直接逐手寫入
//!    `result`(gate B:免再乘除 cf、免對子節點求和;單位已對齊)。「直接寫入」指對映直接,單位換算在邊界函式內完成。
//!
//! **H4(all-in 自動發牌)在 option (b) 免 prev_player 守衛**:all-in 線的 river-root 是**終端 showdown**
//! (無 river 下注)→ 由 [`is_river_root_boundary`] 的**終端排除**自動濾除;僅策略性 turn 行動後的 river-root
//! (決策節點)命中 NN,all-in 鏈仍走到終端由 locked `evaluate_terminal` 精確評估(符合 H4 設計意圖)。
//!
//! ## ✅ §M10 PBS reach 語意定案(2026-06-17,三源碼交叉印證;對抗審查 `wf_dc3b4d6f` 第 3 叉路結案)
//! 餵 [`river_root_pbs`] / [`cfvnet_river_boundary`] 的 `r_oop`/`r_ip` **= 各玩家到該 river-root 的「forward reach
//! (前向到達權重)」** = `該玩家(turn 層)range 權重 × 沿途自己策略機率連乘`,**未正規化**、且**該 river 牌阻擋的
//! combo 歸 0**。三處鐵證:① exporter manifest 明定 `reach: "unnormalized_initial_weights"`、X reach =
//! `scatter(initial_weights)`(`slab-nn-export/src/lib.rs`);② [`pbs_features`] 對 reach **原樣 copy、零正規化**;
//! ③ 故 NN 學的是 `CFV(river-root | 雙方未正規化 range 權重)`。
//!
//! **明確排除**(整合時最易誤傳):**不可**餵 `solve_recursive` 的 `cfreach`(那是**對手側 counterfactual** 且
//! 機會節點已 ÷44 → 錯玩家、錯正規化);**不可**只傳 turn-root range(漏策略連乘 → 忽略「如何走到此 river」)。
//!
//! **結構性結論**:`ddls_recursive` 必須**額外維護雙方 forward reach**(DeepStack PBS 式),與核心 CFR 用的
//! 單一 `cfreach` **並行但分離** —— 在 player 節點把該玩家策略 σ 乘進其 forward reach 傳子、對手 reach 不變;
//! 截斷**關**時這兩條 reach 算了不用(只要核心算術順序不動 → **TB-1 逐位元**仍成立)。river-root splice 時把雙方
//! forward reach scatter→1326(river 阻擋 combo 歸 0,對齊 exporter 5-board 過濾)餵 NN,輸出 gather 回 `result`。
//!
//! **一個量級子問題(已決,flag 給 TB-2)**:訓練 range ~均勻 (0,1];部署 forward-reach = range×∏σ 量級偏小 →
//! 可能 OOD。**第一個 TB-2 採「原始 forward-reach」(理論正確 belief,DeepStack 式)**;若可剝削度因量級 OOD 惡化,
//! 再 (a) 逐玩家正規化 或 (b) 用部署式 reach 分佈重訓。[`ddls_walk_eval`] 骨架仍原樣傳 root reach 為**佔位**
//! (真傳播在 `ddls_recursive` 補)。

use slab_core::game::GameNode; // is_terminal/is_chance/player/regrets 等 trait 方法(ddls_recursive 用)
use slab_core::{
    combo_index, Action, Card, HoleCards, Street, NUM_COMBOS, PLAYER_CHANCE_FLAG, PLAYER_IP,
    PLAYER_MASK, PLAYER_OOP, PLAYER_TERMINAL_FLAG,
};
use slab_nn::{pbs_features, CfvNet, CfvOutput, PbsInput, PBS_INPUT_DIM};
use slab_tree::action_tree::ActionTree;

use crate::game::SlabGame;
use crate::node::SlabNode;
// tier-b `ddls_recursive` 共用的 oracle 無遞迴輔助(pub(crate);邏輯與 oracle 完全相同 → 無鎖無壓縮下逐位元一致)。
// DDLS 解採非壓縮、無鎖路徑 → 不需 `regret_matching_compressed_into` / `overwrite_locked_columns`。
use crate::solver::{
    chance_sum_with_iso, evaluate_terminal, regret_matching_into, DiscountParams, EvalData, Scratch,
};

/// DDLS 截斷設定。`truncate_*` 皆 false ⇒ 無邊界 ⇒ 退化為完整求解(TB-1 逐位元前提)。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DdlsConfig {
    /// 在 **turn-deal** chance 邊界截斷(flop-initial 求解:flop 動作後、發 turn 前查 NN)。
    pub truncate_at_turn: bool,
    /// 在 **river-deal** chance 邊界截斷(turn-initial 求解:turn 動作後、發 river 前查 NN)。
    pub truncate_at_river: bool,
}

impl DdlsConfig {
    /// DDLS@NextStreet:turn 與 river 邊界皆截(最省記憶體,設計書 §1.5)。
    /// 註:**turn-initial 樹中 `truncate_at_turn` 無命中**(樹中不含 turn-deal chance 節點)→ 實效僅 river-deal;
    /// flop-initial 樹則兩者皆可命中。同一 config 在兩種起始下行為**非對稱**(由樹結構決定)。
    pub fn next_street() -> Self {
        Self {
            truncate_at_turn: true,
            truncate_at_river: true,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// option (b) 主路徑 —— river-root 截斷(用戶 2026-06-16 拍板,對齊 M-B1 exporter)
// ─────────────────────────────────────────────────────────────────────────────

/// 【M-B2 主路徑】判別 **river-root 截斷邊界**(option (b))。
///
/// 邊界 = 河牌發牌後的 **river-root 決策節點**(5 牌、`Street::River`),直接對應 M-B1 exporter 訓練的
/// river-root spot;chance-summing-over-river 交由外層 river chance 節點正常聚合(復用 oracle 44-divisor + 同構)。
///
/// 條件:① **決策節點**(非 chance、非 terminal);② `prev_action == Chance(_)`(街道根標記,
/// 排除 river 內較深決策節點);③ `river.is_some()`(排除 turn-root)。
///
/// **H4(all-in 自動發牌)免守衛**:all-in 線的 river-root 是**終端 showdown**(無 river 下注)→ 由 ①
/// 終端排除自動濾除;僅策略性 turn 行動後的 river-root(決策節點)命中。`truncate_at_river == false` → 恆 false。
#[inline]
pub fn is_river_root_boundary(node: &SlabNode, cfg: &DdlsConfig) -> bool {
    if !cfg.truncate_at_river {
        return false;
    }
    // ① 決策節點:排除 chance 與 terminal(後者順帶濾掉 H4 all-in showdown river-root)。
    if node.player & (PLAYER_CHANCE_FLAG | PLAYER_TERMINAL_FLAG) != 0 {
        return false;
    }
    // ②③ river-root:剛由河牌發牌進入(prev_action==Chance)且 river 已發(排除 turn-root)。
    matches!(node.prev_action, Action::Chance(_)) && node.river.is_some()
}

/// Turn 發出後第一個策略決策節點的 option (b) 邊界。
#[inline]
pub fn is_turn_root_boundary(node: &SlabNode, cfg: &DdlsConfig) -> bool {
    if !cfg.truncate_at_turn || node.turn.is_none() || node.river.is_some() {
        return false;
    }
    if node.player & (PLAYER_CHANCE_FLAG | PLAYER_TERMINAL_FLAG) != 0 {
        return false;
    }
    matches!(node.prev_action, Action::Chance(_))
}

/// Turn-root pot in chip units, matching the river-root scale convention.
#[inline]
fn turn_root_pot(game: &SlabGame, node: &SlabNode) -> f32 {
    let amt = node.amount.max(0);
    (game.tree_config.starting_pot + 2 * amt).max(0) as f32
}

/// Scatter local forward reach to canonical 1326, zeroing combos blocked by turn.
fn scatter_reach_turn_blocked(reach: &[f32], cards: &[(Card, Card)], turn: Card) -> Vec<f32> {
    assert_eq!(reach.len(), cards.len(), "turn scatter reach/cards length");
    let mut out = vec![0.0f32; NUM_COMBOS];
    for (&weight, &(a, b)) in reach.iter().zip(cards.iter()) {
        if a != turn && b != turn {
            out[combo_index(HoleCards::new(a, b).expect("private_cards combo"))] = weight;
        }
    }
    out
}

/// Build the Turn-Net PBS from local game hands and forward reach.
pub fn turn_root_pbs(game: &SlabGame, node: &SlabNode, r_oop: &[f32], r_ip: &[f32]) -> Vec<f32> {
    debug_assert!(is_turn_root_boundary(
        node,
        &DdlsConfig {
            truncate_at_turn: true,
            truncate_at_river: false
        }
    ));
    let turn = node.turn.expect("turn-root turn");
    let r_oop_1326 =
        scatter_reach_turn_blocked(r_oop, &game.private_cards[PLAYER_OOP as usize], turn);
    let r_ip_1326 = scatter_reach_turn_blocked(r_ip, &game.private_cards[PLAYER_IP as usize], turn);
    let cc = &game.card_config;
    let board = [cc.flop[0], cc.flop[1], cc.flop[2], turn];
    let amt = node.amount.max(0);
    let pot = (game.tree_config.starting_pot + 2 * amt).max(0) as u32;
    let stack = (game.tree_config.effective_stack - amt).max(0) as u32;
    pbs_features(&PbsInput {
        r_oop: &r_oop_1326,
        r_ip: &r_ip_1326,
        board: &board,
        street: Street::Turn,
        acting_position: PLAYER_OOP as usize,
        pot,
        stack,
        rake_rate: game.tree_config.rake_rate as f32,
    })
}

/// Gather a Turn-Net canonical CFV back to local hands; turn-blocked hands are zero.
fn gather_turn_boundary_cfv_into(
    dst: &mut [f32],
    out: &CfvOutput,
    player: usize,
    node: &SlabNode,
    pot: f32,
    game: &SlabGame,
) {
    let turn = node.turn.expect("turn-root turn");
    let cfv = if player == PLAYER_OOP as usize {
        &out.cfv_oop
    } else {
        &out.cfv_ip
    };
    for (h, &(a, b)) in game.private_cards[player].iter().enumerate() {
        dst[h] = if a == turn || b == turn {
            0.0
        } else {
            cfv[combo_index(HoleCards::new(a, b).expect("private_cards combo"))] * pot
        };
    }
}

/// river-root(5 牌)PBS 向量(option (b))。board = flop(3)+turn+river,`street = Street::River`。
///
/// turn/river 取**節點自帶**(`build_tree_recursive` 在 river-deal 子設 `turn=parent_turn`、`river=Some(card)`);
/// pot/stack 由 `tree_config` + `node.amount`(每方累積下注差額)推導。
///
/// **acting_position 鏡像 exporter**:取 `node.player & PLAYER_MASK`(= `slab-nn-export` 在 root 的同式),
/// 而非寫死 OOP —— 保證**訓練側與推論側逐欄位同源**。river-root 由 `action_tree`(river chance 後第一決策節點)
/// 保證恒為 OOP(故 `debug_assert` 守此不變量,兼防未來樹變體漂移)。
///
/// ⚠️ **reach 前置條件(呼叫端必守;§M10 仍未定案)**:`r_oop`/`r_ip` 須為 **river-root 的玩家 range(belief)**
/// —— 即 exporter 訓練時所用的 `initial_weights` 語意(該 river 子博弈的雙方範圍)。
/// **不可**直接傳 turn-root range,也**不可**傳 chance 節點 ÷44 後的 cfreach(兩者皆非 NN 訓練分佈 → OOD、系統性錯估)。
/// 真 `ddls_recursive` 須把 range 逐層**傳播/更新**到 river-root 再餵入;本骨架 [`ddls_walk_eval`] 原樣傳 root reach
/// 為**佔位**(僅在字面 root 正確)。PBS reach 究竟是 range 抑或正規化 cfreach,屬設計書 §M10「PBS reach 定義未定」,
/// 與 fork #1/#2 不同、**尚未定案**。
pub fn river_root_pbs(game: &SlabGame, node: &SlabNode, r_oop: &[f32], r_ip: &[f32]) -> Vec<f32> {
    assert_eq!(r_oop.len(), NUM_COMBOS, "river_root_pbs OOP reach length");
    assert_eq!(r_ip.len(), NUM_COMBOS, "river_root_pbs IP reach length");
    debug_assert!(
        node.turn.is_some() && node.river.is_some(),
        "river_root_pbs 僅限 river-root(turn/river 皆已發);誤用於未發 river 節點會少推一張牌 → street 靜默編錯"
    );
    let cc = &game.card_config;
    let board = vec![
        cc.flop[0],
        cc.flop[1],
        cc.flop[2],
        node.turn.expect("river-root turn 已發"),
        node.river.expect("river-root river 已發"),
    ];
    // acting_position:鏡像 exporter 的 `node.player & PLAYER_MASK`(訓練/推論同源);river-root 恒 OOP。
    let acting_position = (node.player & PLAYER_MASK) as usize;
    debug_assert_eq!(
        acting_position, PLAYER_OOP as usize,
        "river-root 應恒為 OOP 先行(action_tree 保證);非 OOP ⇒ 樹結構或誤用"
    );
    // node.amount = 自初始籌碼計的每方累積下注差額(由 action_tree 界定 ≤ effective_stack → 無溢位)→ pot 加 2×、stack 減 1×。
    // .max(0):防禦性(amount 恒 ≥ 0;river_root_pbs 與 cfvnet_river_boundary 同式 → pot 一致)。
    let amt = node.amount.max(0);
    let pot = (game.tree_config.starting_pot + 2 * amt).max(0) as u32;
    let stack = (game.tree_config.effective_stack - amt).max(0) as u32;
    pbs_features(&PbsInput {
        r_oop,
        r_ip,
        board: &board,
        street: Street::River,
        acting_position,
        pot,
        stack,
        rake_rate: game.tree_config.rake_rate as f32,
    })
}

/// river-root 邊界 splice(option (b)):PBS → `CfvNet` → **×river-root pot 還原為籌碼單位** CFV。
///
/// **gate B + fork #2 定案(僅後置)**:`CfvOutput` 訓練側為 pot-normalised(÷pot);此處 **×river-root pot 還原**
/// 為 oracle 籌碼單位 → 回傳值可由 `ddls_recursive` **逐手直接寫入 `result`**(免再乘除 cf、免對子節點求和;
/// 單位已對齊)。「直接寫入/單位已對齊」**只**解後置聚合與單位契約。
///
/// ⚠️ **前置 reach 契約另需呼叫端自負(§M10,尚未定案)**:`r_oop`/`r_ip` 須為 river-root 玩家 range
/// (見 [`river_root_pbs`])——**非** ÷44 後的 cfreach。gate B 不涵蓋此前置;傳錯 reach → PBS OOD、靜默錯估。
///
/// ⚠️ **pot 慣例前提**:`pot = starting_pot + 2×node.amount` 是 deployment river-root 的實際 pot;**×pot 還原僅在
/// NN 訓練於「`starting_pot` = 該值的 river(子)博弈」時成立**(exporter ÷ `starting_pot`,見 `slab-nn-export`)。
/// 訓練取樣須涵蓋 deployment 會遇到的 river-root pot 分佈,否則尺度系統性偏差(目前無 runtime 斷言可驗,屬訓練分佈責任)。
pub fn cfvnet_river_boundary(
    game: &SlabGame,
    node: &SlabNode,
    r_oop: &[f32],
    r_ip: &[f32],
    net: &dyn CfvNet,
) -> CfvOutput {
    let pbs = river_root_pbs(game, node, r_oop, r_ip);
    // 快速失敗:PBS 維度須與 NN input_dim 一致(否則延遲到 ort 推論才 shape-mismatch panic,難定位)。
    debug_assert_eq!(
        pbs.len(),
        slab_nn::PBS_INPUT_DIM,
        "PBS 維度({})須 == NN input_dim {}",
        pbs.len(),
        slab_nn::PBS_INPUT_DIM
    );
    let mut out = net.boundary_cfv(&pbs);
    validate_cfv_output(&out, "river boundary");
    // ×pot 還原(fork #2):pot-normalised → chip-unit。pot 與 river_root_pbs 同式(同一 river-root)。
    let amt = node.amount.max(0);
    let pot = (game.tree_config.starting_pot + 2 * amt).max(0) as f32;
    for v in out.cfv_oop.iter_mut() {
        *v *= pot;
    }
    for v in out.cfv_ip.iter_mut() {
        *v *= pot;
    }
    validate_cfv_output(&out, "river boundary scaled");
    out
}

/// [`ddls_walk_eval`] 的走樹統計(供斷言 plumbing 與截斷不變量)。
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DdlsWalkStats {
    /// river-root 邊界命中次數(option (b);`truncate_at_river=true` 的 turn 樹應 ≥1)。
    pub river_boundaries: usize,
    /// 終端節點訪數(含 all-in showdown river-root)。
    pub terminals: usize,
    /// chance 節點訪數(含 river chance 節點本身,其 `river.is_none()`)。
    pub chance_nodes: usize,
    /// 決策節點訪數(不含被截斷的 river-root)。
    pub decision_nodes: usize,
    /// **截斷不變量**:走樹中**穿越**(即將遞迴其子)的 `river.is_some()` 節點**個數**
    /// (per-node 計數,非 per-child;N 個動作的 river-root 仍只 +1)。
    /// `truncate_at_river=true` 時應**恆 0**(= 任何 river 下注節點都未被穿越 → river 子樹完全未進入);> 0 = 截斷失效。
    pub river_subtree_entries: usize,
}

/// **DDLS 走樹評估骨架(option (b),mock-net)** —— M-B2 核心 `ddls_recursive` 的結構前置。
///
/// 本骨架**只證 plumbing 與截斷不變量,不做競賽級 DCFR+**:
/// - ✅ 截斷在 **river-root** 命中、river 下注子樹**完全不進入**([`DdlsWalkStats::river_subtree_entries`] 恆 0)。
/// - ✅ 邊界 splice 產**良構 + 籌碼單位**(×pot)CFV(`debug_assert` 良構)。
/// - ⏳ **非本骨架**:terminal showdown(locked `evaluate_terminal`)、regret-matching、chance `chance_sum_with_iso`
///   的**正確**聚合 —— 全留待 `.onnx` 產出後整合(TB-1 逐位元 / TB-2)。故本走樹**不**計算/回傳 CFV 數值。
///
/// reach(`r_oop`/`r_ip`)沿樹**原樣傳遞**(骨架佔位;真 `ddls_recursive` 須以策略 / cf-除數逐層更新 reach)。
/// 呼叫端通常傳 root reach(`game.initial_weights[0/1]`)。
pub fn ddls_walk_eval(
    game: &SlabGame,
    net: &dyn CfvNet,
    cfg: &DdlsConfig,
    r_oop: &[f32],
    r_ip: &[f32],
) -> DdlsWalkStats {
    let mut stats = DdlsWalkStats::default();
    ddls_walk_node(game, net, cfg, game.root_index, r_oop, r_ip, &mut stats);
    stats
}

/// [`ddls_walk_eval`] 的內部遞迴。
fn ddls_walk_node(
    game: &SlabGame,
    net: &dyn CfvNet,
    cfg: &DdlsConfig,
    node_idx: usize,
    r_oop: &[f32],
    r_ip: &[f32],
    stats: &mut DdlsWalkStats,
) {
    let node = &game.node_arena[node_idx];

    // 截斷:river-root 邊界 → NN splice(驗良構)→ **不再遞迴**(整條 river 下注子樹被截掉)。
    if is_river_root_boundary(node, cfg) {
        stats.river_boundaries += 1;
        let out = cfvnet_river_boundary(game, node, r_oop, r_ip, net);
        validate_cfv_output(&out, "ddls_walk river boundary");
        return;
    }

    // 終端(佔位:真值需 locked evaluate_terminal)。all-in showdown river-root 走此分支(非邊界)。
    if node.player & PLAYER_TERMINAL_FLAG != 0 {
        stats.terminals += 1;
        return;
    }

    // 走到這 = 要遞迴此節點的子。**截斷不變量**:river 必未發(strategic river-root 已在上面截斷)。
    //   river.is_some() 還能走到這 ⇒ 截斷失效(進入了 river 下注子樹)→ 計數(應恆 0)。
    if node.river.is_some() {
        stats.river_subtree_entries += 1;
    }

    if node.player & PLAYER_CHANCE_FLAG != 0 {
        stats.chance_nodes += 1;
    } else {
        stats.decision_nodes += 1;
    }

    // chance / decision 子遞迴。骨架佔位:不做策略/cf 聚合(真 ddls_recursive 補)。
    for c in node.children.clone() {
        ddls_walk_node(game, net, cfg, c, r_oop, r_ip, stats);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ddls_recursive —— M-B2 核心:與 `solve_recursive` 並存的**完整自我遞迴 DCFR+**,
// 在 river-root 邊界以 CFVnet splice 取代整條 river 下注子樹。
//
// 🔒 **與 oracle 的關係**:本函式**不呼叫** `solve_recursive`(否則截斷不傳播),而是**鏡像**其
// 非鎖、非壓縮路徑,並**共用** oracle 的無遞迴輔助(`evaluate_terminal` / `regret_matching_into` /
// `chance_sum_with_iso` / `simd::node_cfv_*`,皆 pub(crate),邏輯與 oracle 完全相同)。
// → `cfg` 全 false 時與 `solve_recursive` **逐位元相等(TB-1)**。
//
// **與 oracle 的刻意差異(皆不影響無截斷逐位元性)**:
// - **chance 子遞迴走序列**(非 rayon par_chunks_mut):`chance_sum_with_iso` 以固定序 f64 聚合 →
//   序列/平行**逐位元相同**;序列免 CellVec 跨緒 + local-scratch,結構更簡。
// - **不支援節點鎖定 / int16 壓縮**(DDLS 解為全新解、無 UI 鎖):`debug_assert` 守此前提 →
//   免依賴 private 的 `overwrite_locked_columns` / 壓縮路徑。oracle 在無鎖無壓縮下本就走相同分支。
//
// **forward reach(§M10,②b 已實作)**:`r_oop`/`r_ip` = 雙方到本節點的前向到達權重(per-player
// private_cards 順序),在邊界餵 NN(見 [`ddls_river_root_splice`])。**決策節點**:acting player
// (`node.player()`)的 reach × 其**純**策略 σ[a] 傳入子,對手 reach 原樣;chance / 單動作節點 reach 不變
// (σ=1 或不改 belief)。只影響 TB-2(截斷開);TB-1 截斷關 → 邊界不觸發 → reach 永不被讀 →
// regrets/strategy 逐位元不變(hero 分支 regret-matching 上移亦不改 σ:本節點 regrets 子遞迴期間不變)。
// ─────────────────────────────────────────────────────────────────────────────

/// river-root pot(籌碼單位 = `starting_pot + 2×node.amount`)。供 ×pot 還原 NN 的 pot-normalised CFV(fork #2)。
fn river_root_pot(game: &SlabGame, node: &SlabNode) -> f32 {
    let amt = node.amount.max(0);
    (game.tree_config.starting_pot + 2 * amt).max(0) as f32
}

/// river-root 邊界 NN **輸入**:forward reach → scatter 1326(river 阻擋歸 0)→ [`river_root_pbs`]。
/// 與 NN 呼叫分離,使 chance fanout 可把多 river-root 邊界的 PBS 收集成批次(見 chance 分支)。
fn boundary_pbs_scattered(
    game: &SlabGame,
    node: &SlabNode,
    r_oop: &[f32],
    r_ip: &[f32],
    d: &EvalData,
) -> Vec<f32> {
    let river = node
        .river
        .expect("river-root river 已發(is_river_root_boundary 保證)");
    let blocked = [node.turn, Some(river)]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    let r_oop_1326 = scatter_reach_blocked(r_oop, &d.private_cards[PLAYER_OOP as usize], &blocked);
    let r_ip_1326 = scatter_reach_blocked(r_ip, &d.private_cards[PLAYER_IP as usize], &blocked);
    river_root_pbs(game, node, &r_oop_1326, &r_ip_1326)
}

fn validate_cfv_output(out: &CfvOutput, context: &str) {
    assert_eq!(out.cfv_oop.len(), NUM_COMBOS, "{context}: cfv_oop length");
    assert_eq!(out.cfv_ip.len(), NUM_COMBOS, "{context}: cfv_ip length");
    assert!(
        out.cfv_oop.iter().all(|v| v.is_finite()),
        "{context}: cfv_oop contains NaN/Inf"
    );
    assert!(
        out.cfv_ip.iter().all(|v| v.is_finite()),
        "{context}: cfv_ip contains NaN/Inf"
    );
}

fn validate_cfv_batch(outs: &[CfvOutput], n: usize, context: &str) {
    assert_eq!(outs.len(), n, "{context}: output count");
    for out in outs {
        validate_cfv_output(out, context);
    }
}

/// NN **原始**(pot-normalised)`CfvOutput` → **×pot 還原籌碼單位 + gather** 回 `dst`
/// (per private_cards[player] 順序;river 阻擋手 = 0)。單筆 splice 與批次分發共用此後置。
fn gather_boundary_cfv_into(
    dst: &mut [f32],
    out: &CfvOutput,
    player: usize,
    node: &SlabNode,
    pot: f32,
    d: &EvalData,
) {
    let river = node.river.expect("river-root river 已發");
    let blocked = [node.turn, Some(river)]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    let cfv = if player == PLAYER_OOP as usize {
        &out.cfv_oop
    } else {
        &out.cfv_ip
    };
    // flop-initial river boundary 同時排除已發 turn 與 river。
    for (h, &(a, b)) in d.private_cards[player].iter().enumerate() {
        dst[h] = if blocked.contains(&a) || blocked.contains(&b) {
            0.0
        } else {
            cfv[combo_index(HoleCards::new(a, b).expect("private_cards combo 必相異"))] * pot
        };
    }
}

/// O(H0 + H1) exact disjoint combination count Z_sub at a boundary node.
fn boundary_num_combinations(
    game: &SlabGame,
    r_oop: &[f32],
    r_ip: &[f32],
    blocked: &[Card],
) -> f64 {
    debug_assert_eq!(r_oop.len(), game.private_cards[PLAYER_OOP as usize].len());
    debug_assert_eq!(r_ip.len(), game.private_cards[PLAYER_IP as usize].len());
    let mut sum_ip = 0.0f64;
    let mut card_ip = [0.0f64; 52];
    for (j, &(c1, c2)) in game.private_cards[PLAYER_IP as usize].iter().enumerate() {
        if blocked.contains(&c1) || blocked.contains(&c2) {
            continue;
        }
        let w = r_ip[j] as f64;
        if w > 0.0 {
            sum_ip += w;
            card_ip[c1.index() as usize] += w;
            card_ip[c2.index() as usize] += w;
        }
    }
    if sum_ip <= 0.0 {
        return 0.0;
    }
    let same_oop = &game.same_hand_index[PLAYER_OOP as usize];
    let mut total = 0.0f64;
    for (i, &(c1, c2)) in game.private_cards[PLAYER_OOP as usize].iter().enumerate() {
        if blocked.contains(&c1) || blocked.contains(&c2) {
            continue;
        }
        let w0 = r_oop[i] as f64;
        if w0 <= 0.0 {
            continue;
        }
        let si = same_oop[i];
        let same_w = if si == u16::MAX {
            0.0
        } else {
            r_ip[si as usize] as f64
        };
        let valid_ip =
            sum_ip + same_w - card_ip[c1.index() as usize] - card_ip[c2.index() as usize];
        if valid_ip > 0.0 {
            total += w0 * valid_ip;
        }
    }
    total
}

/// Scaling ratio Z_sub / Z_root reconciling subgame pot-normalized CFV (÷ Z_sub) with parent CFV (÷ Z_root).
fn boundary_z_scale(game: &SlabGame, r_oop: &[f32], r_ip: &[f32], blocked: &[Card]) -> f32 {
    let root_z = if game.bunching_num_combinations > 0.0 {
        game.bunching_num_combinations
    } else {
        game.num_combinations
    };
    if root_z <= 0.0 {
        return 0.0;
    }
    let sub_z = boundary_num_combinations(game, r_oop, r_ip, blocked);
    if sub_z <= 0.0 {
        0.0
    } else {
        (sub_z / root_z) as f32
    }
}

/// Ensure every unblocked hero hand in the root range has strictly positive reach when querying
/// a boundary CFV oracle/network, while leaving the opponent's reach 100% untouched.
/// Returns `None` iff the opponent has zero unblocked reach (in which case hero CFV is identically 0).
fn boundary_hero_floored_reach(
    game: &SlabGame,
    player: usize,
    r_oop: &[f32],
    r_ip: &[f32],
    blocked: &[Card],
) -> Option<(Vec<f32>, Vec<f32>)> {
    let opp = player ^ 1;
    let (r_hero, r_opp) = if player == PLAYER_OOP as usize {
        (r_oop, r_ip)
    } else {
        (r_ip, r_oop)
    };
    let opp_has_reach = game.private_cards[opp]
        .iter()
        .enumerate()
        .any(|(j, &(a, b))| !blocked.contains(&a) && !blocked.contains(&b) && r_opp[j] > 0.0);
    if !opp_has_reach {
        return None;
    }
    let init_hero = &game.initial_weights[player];
    let mut hero_sum = 0.0f64;
    let mut active_cnt = 0usize;
    for (h, &(a, b)) in game.private_cards[player].iter().enumerate() {
        if blocked.contains(&a) || blocked.contains(&b) || init_hero[h] <= 0.0 {
            continue;
        }
        active_cnt += 1;
        if r_hero[h] > 0.0 {
            hero_sum += r_hero[h] as f64;
        }
    }
    if active_cnt == 0 {
        return None;
    }
    let mut tilde_hero = vec![0.0f32; r_hero.len()];
    if hero_sum > 0.0 {
        let eps = ((1e-4 * (hero_sum / active_cnt as f64)) as f32).max(1e-7);
        for (h, &(a, b)) in game.private_cards[player].iter().enumerate() {
            if !blocked.contains(&a) && !blocked.contains(&b) && init_hero[h] > 0.0 {
                tilde_hero[h] = r_hero[h].max(eps);
            }
        }
    } else {
        // Hero put 0% reach on this line while opponent has positive reach: fall back to root range
        // on hero side so Z_sub > 0 and Z_sub cancels between oracle/net (÷ Z_sub) and boundary_z_scale (× Z_sub / Z_root).
        for (h, &(a, b)) in game.private_cards[player].iter().enumerate() {
            if !blocked.contains(&a) && !blocked.contains(&b) && init_hero[h] > 0.0 {
                tilde_hero[h] = init_hero[h];
            }
        }
    }
    if player == PLAYER_OOP as usize {
        Some((tilde_hero, r_ip.to_vec()))
    } else {
        Some((r_oop.to_vec(), tilde_hero))
    }
}

/// river-root 邊界 splice(**單筆**):PBS → `CfvNet`(原始)→ ×pot×(Z_sub/Z_root) + gather 回 `result`。
/// chance fanout 對多 river-root 邊界改走 [`CfvNet::boundary_cfv_batch`] 批次(見 chance 分支),
/// 與此單筆**逐位元等價**(同 PBS、同 net、×pot/gather 共用 helper)。
#[allow(clippy::too_many_arguments)]
fn ddls_river_root_splice(
    result: &mut [f32],
    game: &SlabGame,
    node: &SlabNode,
    player: usize,
    r_oop: &[f32],
    r_ip: &[f32],
    d: &EvalData,
    net: &dyn CfvNet,
    floor_hero: bool,
) {
    let blocked: [Card; 2] = match (node.turn, node.river) {
        (Some(t), Some(r)) => [t, r],
        _ => panic!("river-root node missing turn/river"),
    };
    let floored;
    let (eff_oop, eff_ip) = if floor_hero {
        let Some((to, ti)) = boundary_hero_floored_reach(game, player, r_oop, r_ip, &blocked)
        else {
            result.fill(0.0);
            return;
        };
        floored = (to, ti);
        (floored.0.as_slice(), floored.1.as_slice())
    } else {
        (r_oop, r_ip)
    };
    let z_scale = boundary_z_scale(game, eff_oop, eff_ip, &blocked);
    if z_scale == 0.0 {
        result.fill(0.0);
        return;
    }
    let pbs = boundary_pbs_scattered(game, node, eff_oop, eff_ip, d);
    let out = net.boundary_cfv(&pbs);
    validate_cfv_output(&out, "river boundary");
    gather_boundary_cfv_into(
        result,
        &out,
        player,
        node,
        river_root_pot(game, node) * z_scale,
        d,
    );
}

#[allow(clippy::too_many_arguments)]
fn ddls_turn_root_splice(
    result: &mut [f32],
    game: &SlabGame,
    node: &SlabNode,
    player: usize,
    r_oop: &[f32],
    r_ip: &[f32],
    _d: &EvalData,
    net: &dyn CfvNet,
    floor_hero: bool,
) {
    let turn = node.turn.expect("turn-root turn");
    let blocked = [turn];
    let floored;
    let (eff_oop, eff_ip) = if floor_hero {
        let Some((to, ti)) = boundary_hero_floored_reach(game, player, r_oop, r_ip, &blocked)
        else {
            result.fill(0.0);
            return;
        };
        floored = (to, ti);
        (floored.0.as_slice(), floored.1.as_slice())
    } else {
        (r_oop, r_ip)
    };
    let z_scale = boundary_z_scale(game, eff_oop, eff_ip, &blocked);
    if z_scale == 0.0 {
        result.fill(0.0);
        return;
    }
    let pbs = turn_root_pbs(game, node, eff_oop, eff_ip);
    let out = net.boundary_cfv(&pbs);
    validate_cfv_output(&out, "turn boundary");
    gather_turn_boundary_cfv_into(
        result,
        &out,
        player,
        node,
        turn_root_pot(game, node) * z_scale,
        game,
    );
}

/// forward reach(private_cards 順序)→ 1326 canonical,且**含 `river` 的 combo 歸 0**
/// (對齊 exporter 5-board 過濾:訓練時 river 子博弈的 private_cards 已排除 river 阻擋手)。
fn scatter_reach_blocked(reach: &[f32], cards: &[(Card, Card)], blocked: &[Card]) -> Vec<f32> {
    // 防上游傳入長度不符的 reach 被 zip 靜默截斷(否則部分 combo reach 悄悄歸 0、PBS 失真)。
    assert_eq!(
        reach.len(),
        cards.len(),
        "reach 長度須 == private_cards[player] 手數"
    );
    let mut out = vec![0.0f32; NUM_COMBOS];
    for (&w, &(a, b)) in reach.iter().zip(cards.iter()) {
        if !blocked.contains(&a) && !blocked.contains(&b) {
            out[combo_index(HoleCards::new(a, b).expect("private_cards combo 必相異"))] = w;
        }
    }
    out
}

/// 【M-B2 主路徑】DDLS 自我遞迴 DCFR+ 一次走樹(見模組區段註)。
#[allow(clippy::too_many_arguments)]
fn ddls_recursive(
    result: &mut [f32],
    game: &SlabGame,
    node_idx: usize,
    player: usize,
    cfreach: &[f32],
    r_oop: &[f32],
    r_ip: &[f32],
    params: &DiscountParams,
    d: &EvalData,
    cfg: &DdlsConfig,
    turn_net: &dyn CfvNet,
    river_net: &dyn CfvNet,
    scratch: &mut [Scratch],
) {
    let node = &game.node_arena[node_idx];

    // 截斷:river-root 邊界 → NN splice → **不遞迴**(整條 river 下注子樹被截掉)。
    if is_turn_root_boundary(node, cfg) {
        ddls_turn_root_splice(result, game, node, player, r_oop, r_ip, d, turn_net, true);
        return;
    }
    if is_river_root_boundary(node, cfg) {
        ddls_river_root_splice(result, game, node, player, r_oop, r_ip, d, river_net, true);
        return;
    }

    // 終端(共用 locked oracle `evaluate_terminal`)。all-in showdown river-root 走此分支(非邊界)。
    if node.is_terminal() {
        evaluate_terminal(result, node, player, cfreach, d);
        return;
    }

    // DDLS 解前提:無鎖、無壓縮(否則需 oracle 的鎖定/壓縮分支)。
    debug_assert!(d.locked.is_empty(), "ddls_recursive 不支援節點鎖定");
    debug_assert!(!d.compression, "ddls_recursive 不支援 int16 壓縮");

    let is_chance = node.is_chance();
    let num_actions = node.num_actions;
    let children = node.children.clone();
    let num_hands = result.len();

    // 單動作直接遞迴(σ=1 → forward reach 不變)。
    if num_actions == 1 && !is_chance {
        ddls_recursive(
            result,
            game,
            children.start,
            player,
            cfreach,
            r_oop,
            r_ip,
            params,
            d,
            cfg,
            turn_net,
            river_net,
            scratch,
        );
        return;
    }

    let (head, tail) = scratch.split_at_mut(1);
    let frame = &mut head[0];
    frame.cfv.clear();
    frame.cfv.resize(num_actions * num_hands, 0.0);

    if is_chance {
        // 機會節點:cf 除數(共用 oracle 常式)+ 子遞迴 + chance_sum_with_iso 聚合。
        // **批次化**:river chance 的子多為 river-root 邊界 → 收集其 PBS 一次 `boundary_cfv_batch`
        // 取代逐子單筆 NN,攤平 per-call overhead;非邊界子(終端/較深)正常遞迴。與逐筆**逐位元等價**。
        let cf = ((if node.turn.is_none() { 45 } else { 44 }) - d.bunching_dead) as f32;
        frame.strat.clear();
        frame.strat.extend(cfreach.iter().map(|&x| x / cf));
        let mut batch_pbs: Vec<f32> = Vec::new();
        let mut batch_actions: Vec<(usize, f32)> = Vec::new();
        let mut turn_batch_pbs: Vec<f32> = Vec::new();
        let mut turn_batch_actions: Vec<(usize, f32)> = Vec::new();
        {
            let cfv = &mut frame.cfv; // 與 frame.strat 為不相交欄位 → 同時借用無衝突。
            let strat: &[f32] = &frame.strat;
            for a in 0..num_actions {
                let child = children.start + a;
                if is_turn_root_boundary(&game.node_arena[child], cfg) {
                    let node_child = &game.node_arena[child];
                    let blocked = [node_child.turn.expect("turn-root turn")];
                    if let Some((to, ti)) =
                        boundary_hero_floored_reach(game, player, r_oop, r_ip, &blocked)
                    {
                        let z_scale = boundary_z_scale(game, &to, &ti, &blocked);
                        if z_scale > 0.0 {
                            turn_batch_pbs.extend_from_slice(&turn_root_pbs(
                                game, node_child, &to, &ti,
                            ));
                            turn_batch_actions.push((a, z_scale));
                        }
                    }
                } else if is_river_root_boundary(&game.node_arena[child], cfg) {
                    let node_child = &game.node_arena[child];
                    let blocked = [
                        node_child.turn.expect("river-root turn"),
                        node_child.river.expect("river-root river"),
                    ];
                    if let Some((to, ti)) =
                        boundary_hero_floored_reach(game, player, r_oop, r_ip, &blocked)
                    {
                        let z_scale = boundary_z_scale(game, &to, &ti, &blocked);
                        if z_scale > 0.0 {
                            batch_pbs.extend_from_slice(&boundary_pbs_scattered(
                                game, node_child, &to, &ti, d,
                            ));
                            batch_actions.push((a, z_scale));
                        }
                    }
                } else {
                    // 非邊界子(終端 / 較深):cfreach = ÷cf 後整條 strat(同 oracle);forward reach 原樣傳下
                    // (chance 牌不改 belief;river 阻擋於邊界處理)。
                    let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
                    ddls_recursive(
                        &mut cfv[lo..hi],
                        game,
                        child,
                        player,
                        strat,
                        r_oop,
                        r_ip,
                        params,
                        d,
                        cfg,
                        turn_net,
                        river_net,
                        tail,
                    );
                }
            }
        }
        // 批次 NN → 分發(×pot + gather)到各邊界子的 cfv slot。
        if !batch_actions.is_empty() {
            assert_eq!(
                batch_pbs.len(),
                batch_actions.len() * PBS_INPUT_DIM,
                "river batch PBS count"
            );
            let outs = river_net.boundary_cfv_batch(&batch_pbs, batch_actions.len());
            validate_cfv_batch(&outs, batch_actions.len(), "river batch");
            for (i, &(a, z_scale)) in batch_actions.iter().enumerate() {
                let node_child = &game.node_arena[children.start + a];
                let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
                gather_boundary_cfv_into(
                    &mut frame.cfv[lo..hi],
                    &outs[i],
                    player,
                    node_child,
                    river_root_pot(game, node_child),
                    d,
                );
                // ⚠️ cf + Z_sub/Z_root 尺度修正:NN 邊界值以 Z_sub 正規化;parent tree 以 Z_root 與 cf 正規化。
                let factor = z_scale / cf;
                for v in frame.cfv[lo..hi].iter_mut() {
                    *v *= factor;
                }
            }
        }
        if !turn_batch_actions.is_empty() {
            assert_eq!(
                turn_batch_pbs.len(),
                turn_batch_actions.len() * PBS_INPUT_DIM,
                "turn batch PBS count"
            );
            let outs = turn_net.boundary_cfv_batch(&turn_batch_pbs, turn_batch_actions.len());
            validate_cfv_batch(&outs, turn_batch_actions.len(), "turn batch");
            for (i, &(a, z_scale)) in turn_batch_actions.iter().enumerate() {
                let node_child = &game.node_arena[children.start + a];
                let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
                gather_turn_boundary_cfv_into(
                    &mut frame.cfv[lo..hi],
                    &outs[i],
                    player,
                    node_child,
                    turn_root_pot(game, node_child),
                    game,
                );
                let factor = z_scale / cf;
                for v in frame.cfv[lo..hi].iter_mut() {
                    *v *= factor;
                }
            }
        }
        chance_sum_with_iso(result, frame, node, player, num_hands, num_actions, d);
        return;
    }

    if node.player() == player {
        // 英雄節點(共用 oracle 路徑;無鎖無壓縮)。
        // ②b §M10:regret-matching **上移到子遞迴前**(本節點 regrets 子遞迴期間不變 → frame.strat
        // 與「移後計算」逐位元相同;提早取得 σ 僅為 forward-reach 傳播)。
        regret_matching_into(
            &mut frame.strat,
            &mut frame.denom,
            node.regrets(),
            num_actions,
        );
        // forward reach:acting(= 英雄)reach × σ[a] 傳入子,對手 reach 原樣(§M10)。
        let acting = node.player();
        let r_acting = if acting == PLAYER_OOP as usize {
            r_oop
        } else {
            r_ip
        };
        for a in 0..num_actions {
            let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
            let base = a * num_hands;
            let child_acting: Vec<f32> = (0..num_hands)
                .map(|h| r_acting[h] * frame.strat[base + h])
                .collect();
            let (cro, cri) = if acting == PLAYER_OOP as usize {
                (child_acting.as_slice(), r_ip)
            } else {
                (r_oop, child_acting.as_slice())
            };
            ddls_recursive(
                &mut frame.cfv[lo..hi],
                game,
                children.start + a,
                player,
                cfreach,
                cro,
                cri,
                params,
                d,
                cfg,
                turn_net,
                river_net,
                tail,
            );
        }
        // node CFV = Σ_a σ[a]·cfv[a](共用 oracle SIMD)。
        crate::simd::node_cfv_mac(
            &mut result[..num_hands],
            &frame.strat,
            &frame.cfv,
            num_actions,
        );
        // DCFR+ 累積更新(f32 路徑,逐字鏡像 oracle solver.rs:765-790)。
        let gamma = params.gamma_t;
        {
            let cum = node.strategy.as_mut_slice();
            for i in 0..cum.len() {
                cum[i] = cum[i] * gamma + frame.strat[i];
            }
        }
        let (alpha, beta) = (params.alpha_t, params.beta_t);
        {
            let cum = node.regrets.as_mut_slice();
            for i in 0..cum.len() {
                let coef = if cum[i] >= 0.0 { alpha } else { beta };
                cum[i] = cum[i] * coef + frame.cfv[i];
            }
            for a in 0..num_actions {
                let base = a * num_hands;
                for h in 0..num_hands {
                    cum[base + h] -= result[h];
                }
            }
        }
    } else {
        // 對手節點(共用 oracle 路徑;無鎖):策略乘進 reach,遞迴後加總,不更新累積量。
        regret_matching_into(
            &mut frame.strat,
            &mut frame.denom,
            node.regrets(),
            num_actions,
        );
        let row_size = cfreach.len();
        // ②b §M10:對手(= acting)forward reach 需 **純** σ → 於 cfreach 乘入前快照。
        let acting = node.player();
        let r_acting = if acting == PLAYER_OOP as usize {
            r_oop
        } else {
            r_ip
        };
        let pure_sigma = frame.strat.clone();
        // oracle:σ ← σ × cfreach(= 子 cfreach)—— 原樣不動。
        for a in 0..num_actions {
            let base = a * row_size;
            for h in 0..row_size {
                frame.strat[base + h] *= cfreach[h];
            }
        }
        for a in 0..num_actions {
            let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
            let (rlo, rhi) = (a * row_size, (a + 1) * row_size);
            // forward reach:對手 reach × 純 σ[a];英雄 reach 原樣。
            // ⚠️ 用 row_size(= acting 對手手數),非 num_hands(= 英雄手數):OOP/IP range 手數常不同,
            // 誤用 num_hands 會越界 panic(num_hands>row_size)或截斷 reach(num_hands<row_size)。
            let child_acting: Vec<f32> = (0..row_size)
                .map(|h| r_acting[h] * pure_sigma[a * row_size + h])
                .collect();
            let (cro, cri) = if acting == PLAYER_OOP as usize {
                (child_acting.as_slice(), r_ip)
            } else {
                (r_oop, child_acting.as_slice())
            };
            ddls_recursive(
                &mut frame.cfv[lo..hi],
                game,
                children.start + a,
                player,
                &frame.strat[rlo..rhi],
                cro,
                cri,
                params,
                d,
                cfg,
                turn_net,
                river_net,
                tail,
            );
        }
        crate::simd::node_cfv_sum(&mut result[..num_hands], &frame.cfv, num_actions);
    }
}

/// DDLS 固定迭代求解(與 [`SlabGame::run_iterations`] 對應,但走 [`ddls_recursive`] + CFVnet 邊界)。
///
/// `cfg` 全 false ⇒ 無截斷 ⇒ 與 `run_iterations` **逐位元相等(TB-1)**。副作用 = 樹上累積策略/遺憾更新;
/// 收尾平均策略仍用既有 [`SlabGame::finalize`]。**前提**:非壓縮、無鎖(`debug_assert` 於 `ddls_recursive`)。
pub fn ddls_run_iterations(
    game: &mut SlabGame,
    net: &dyn CfvNet,
    cfg: &DdlsConfig,
    num_iterations: u32,
) {
    assert!(
        !game.turn_subtrees_truncated(),
        "ddls_run_iterations requires a full arena; use ddls_run_iterations_flop"
    );
    ddls_run_iterations_core(game, net, net, cfg, num_iterations);
}

pub fn ddls_run_iterations_flop(
    game: &mut SlabGame,
    turn_net: &dyn CfvNet,
    river_net: &dyn CfvNet,
    cfg: &DdlsConfig,
    num_iterations: u32,
) {
    if game.turn_subtrees_truncated() {
        assert!(
            cfg.truncate_at_turn,
            "ddls_run_iterations_flop truncated arena requires cfg.truncate_at_turn=true"
        );
    }
    ddls_run_iterations_core(game, turn_net, river_net, cfg, num_iterations);
}

fn ddls_run_iterations_core(
    game: &mut SlabGame,
    turn_net: &dyn CfvNet,
    river_net: &dyn CfvNet,
    cfg: &DdlsConfig,
    num_iterations: u32,
) {
    let mut pool = vec![Scratch::default(); game.max_solve_depth + 1];
    for t in 0..num_iterations {
        // 折扣模式須鏡像 oracle solve_iteration:hs_dcfr_n=Some 時走 HS-DCFR,否則固定 DCFR+。
        // (否則啟用 HS-DCFR 後 ddls 與 run_iterations 折扣係數不同 → 破 TB-1 逐位元契約。)
        let params = match game.hs_dcfr_n {
            Some(n) => DiscountParams::new_hs_g(t, n, game.hs_gamma0),
            None => DiscountParams::new(t),
        };
        for player in 0..2usize {
            let num_hands = game.private_cards[player].len();
            let d = game.eval_data();
            let cfreach = &game.initial_weights[player ^ 1];
            // 根 forward reach = 雙方 range(initial_weights);沿樹傳播見 ddls_recursive(②b)。
            let r_oop = &game.initial_weights[PLAYER_OOP as usize];
            let r_ip = &game.initial_weights[PLAYER_IP as usize];
            let root = game.root_index;
            let mut result = vec![0.0f32; num_hands];
            ddls_recursive(
                &mut result,
                game,
                root,
                player,
                cfreach,
                r_oop,
                r_ip,
                &params,
                &d,
                cfg,
                turn_net,
                river_net,
                &mut pool,
            );
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// M-B2c 起手:bootstrap value pass —— 以**平均策略**(非 regret-matching)+ NN river 邊界算
// root per-hand CFV。即「方案 B」的 turn-root 標籤(用 river-net 當 river 邊界解出的 turn 值)。
// 結構鏡像 `ddls_recursive` 但 ① 決策節點用 σ̄(平均策略)取代 regret-matching;② **不**累積
// regret/strategy(純讀值、不改 `node.strategy`)。forward reach / chance / terminal / splice 與
// `ddls_recursive` 共用同邏輯 → 餵 NN 的 reach 一致。**不碰 oracle。**
// ─────────────────────────────────────────────────────────────────────────────

/// 平均策略正規化(就地,逐字鏡像 solver.rs 私有 `normalized_strategy`:per-hand denom、denom=0 → 均勻)。
/// solver.rs 的 `normalized_strategy_into` 為 module-private → 此處於 ddls 模組內等價重寫供 value pass。
fn avg_strategy_local_into(out: &mut Vec<f32>, node: &SlabNode, num_actions: usize) {
    let strategy = node.strategy();
    let row_size = strategy.len() / num_actions;
    out.clear();
    out.resize(strategy.len(), 0.0);
    let mut denom = vec![0.0f32; row_size];
    for a in 0..num_actions {
        let base = a * row_size;
        for h in 0..row_size {
            denom[h] += strategy[base + h];
        }
    }
    let default = 1.0 / num_actions as f32;
    for a in 0..num_actions {
        let base = a * row_size;
        for h in 0..row_size {
            let de = denom[h];
            out[base + h] = if de > 0.0 {
                strategy[base + h] / de
            } else {
                default
            };
        }
    }
}

/// bootstrap value pass 遞迴(見區段註)。`ddls_recursive` 的 value-only + 平均策略變體;**不改 game**。
#[allow(clippy::too_many_arguments)]
fn ddls_avg_cfv_recursive(
    result: &mut [f32],
    game: &SlabGame,
    node_idx: usize,
    player: usize,
    cfreach: &[f32],
    r_oop: &[f32],
    r_ip: &[f32],
    d: &EvalData,
    cfg: &DdlsConfig,
    turn_net: &dyn CfvNet,
    river_net: &dyn CfvNet,
    scratch: &mut [Scratch],
) {
    let node = &game.node_arena[node_idx];

    if is_turn_root_boundary(node, cfg) {
        ddls_turn_root_splice(result, game, node, player, r_oop, r_ip, d, turn_net, false);
        return;
    }
    if is_river_root_boundary(node, cfg) {
        ddls_river_root_splice(result, game, node, player, r_oop, r_ip, d, river_net, false);
        return;
    }
    if node.is_terminal() {
        evaluate_terminal(result, node, player, cfreach, d);
        return;
    }
    debug_assert!(d.locked.is_empty(), "ddls_avg_cfv_recursive 不支援節點鎖定");
    debug_assert!(!d.compression, "ddls_avg_cfv_recursive 不支援 int16 壓縮");

    let is_chance = node.is_chance();
    let num_actions = node.num_actions;
    let children = node.children.clone();
    let num_hands = result.len();

    if num_actions == 1 && !is_chance {
        ddls_avg_cfv_recursive(
            result,
            game,
            children.start,
            player,
            cfreach,
            r_oop,
            r_ip,
            d,
            cfg,
            turn_net,
            river_net,
            scratch,
        );
        return;
    }

    let (head, tail) = scratch.split_at_mut(1);
    let frame = &mut head[0];
    frame.cfv.clear();
    frame.cfv.resize(num_actions * num_hands, 0.0);

    if is_chance {
        // 與 ddls_recursive chance 分支同邏輯(value-only;含 river-root 批次 NN splice)。
        let cf = ((if node.turn.is_none() { 45 } else { 44 }) - d.bunching_dead) as f32;
        frame.strat.clear();
        frame.strat.extend(cfreach.iter().map(|&x| x / cf));
        let mut batch_pbs: Vec<f32> = Vec::new();
        let mut batch_actions: Vec<usize> = Vec::new();
        let mut turn_batch_pbs: Vec<f32> = Vec::new();
        let mut turn_batch_actions: Vec<usize> = Vec::new();
        {
            let cfv = &mut frame.cfv;
            let strat: &[f32] = &frame.strat;
            for a in 0..num_actions {
                let child = children.start + a;
                if is_turn_root_boundary(&game.node_arena[child], cfg) {
                    turn_batch_pbs.extend_from_slice(&turn_root_pbs(
                        game,
                        &game.node_arena[child],
                        r_oop,
                        r_ip,
                    ));
                    turn_batch_actions.push(a);
                } else if is_river_root_boundary(&game.node_arena[child], cfg) {
                    batch_pbs.extend_from_slice(&boundary_pbs_scattered(
                        game,
                        &game.node_arena[child],
                        r_oop,
                        r_ip,
                        d,
                    ));
                    batch_actions.push(a);
                } else {
                    let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
                    ddls_avg_cfv_recursive(
                        &mut cfv[lo..hi],
                        game,
                        child,
                        player,
                        strat,
                        r_oop,
                        r_ip,
                        d,
                        cfg,
                        turn_net,
                        river_net,
                        tail,
                    );
                }
            }
        }
        if !batch_actions.is_empty() {
            assert_eq!(
                batch_pbs.len(),
                batch_actions.len() * PBS_INPUT_DIM,
                "avg river batch PBS count"
            );
            let outs = river_net.boundary_cfv_batch(&batch_pbs, batch_actions.len());
            validate_cfv_batch(&outs, batch_actions.len(), "avg river batch");
            for (i, &a) in batch_actions.iter().enumerate() {
                let node_child = &game.node_arena[children.start + a];
                let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
                let blocked = [
                    node_child.turn.expect("avg river-root turn"),
                    node_child.river.expect("avg river-root river"),
                ];
                let z_scale = boundary_z_scale(game, r_oop, r_ip, &blocked);
                gather_boundary_cfv_into(
                    &mut frame.cfv[lo..hi],
                    &outs[i],
                    player,
                    node_child,
                    river_root_pot(game, node_child),
                    d,
                );
                // ⚠️ cf 尺度修正:NN 邊界值 = **全 reach** 河根 CFV;非邊界子經 `cfreach/cf` 回傳已 ÷cf,
                // 邊界須同除 cf 才與之同尺度供 chance_sum(否則 ~cf× 過大;對策略 scale-invariant 故 TB-2 隱形)。
                let factor = z_scale / cf;
                for v in frame.cfv[lo..hi].iter_mut() {
                    *v *= factor;
                }
            }
        }
        if !turn_batch_actions.is_empty() {
            assert_eq!(
                turn_batch_pbs.len(),
                turn_batch_actions.len() * PBS_INPUT_DIM,
                "avg turn batch PBS count"
            );
            let outs = turn_net.boundary_cfv_batch(&turn_batch_pbs, turn_batch_actions.len());
            validate_cfv_batch(&outs, turn_batch_actions.len(), "avg turn batch");
            for (i, &a) in turn_batch_actions.iter().enumerate() {
                let node_child = &game.node_arena[children.start + a];
                let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
                let turn = node_child.turn.expect("avg turn-root turn");
                let z_scale = boundary_z_scale(game, r_oop, r_ip, &[turn]);
                gather_turn_boundary_cfv_into(
                    &mut frame.cfv[lo..hi],
                    &outs[i],
                    player,
                    node_child,
                    turn_root_pot(game, node_child),
                    game,
                );
                let factor = z_scale / cf;
                for v in frame.cfv[lo..hi].iter_mut() {
                    *v *= factor;
                }
            }
        }
        chance_sum_with_iso(result, frame, node, player, num_hands, num_actions, d);
        return;
    }

    if node.player() == player {
        // 英雄節點:平均策略 σ̄(取代 regret-matching);node CFV = Σ σ̄[a]·cfv[a];**不**累積。
        avg_strategy_local_into(&mut frame.strat, node, num_actions);
        let acting = node.player();
        let r_acting = if acting == PLAYER_OOP as usize {
            r_oop
        } else {
            r_ip
        };
        for a in 0..num_actions {
            let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
            let base = a * num_hands;
            let child_acting: Vec<f32> = (0..num_hands)
                .map(|h| r_acting[h] * frame.strat[base + h])
                .collect();
            let (cro, cri) = if acting == PLAYER_OOP as usize {
                (child_acting.as_slice(), r_ip)
            } else {
                (r_oop, child_acting.as_slice())
            };
            ddls_avg_cfv_recursive(
                &mut frame.cfv[lo..hi],
                game,
                children.start + a,
                player,
                cfreach,
                cro,
                cri,
                d,
                cfg,
                turn_net,
                river_net,
                tail,
            );
        }
        crate::simd::node_cfv_mac(
            &mut result[..num_hands],
            &frame.strat,
            &frame.cfv,
            num_actions,
        );
    } else {
        // 對手節點:σ̄ 乘進 cfreach(子 cfreach);forward reach × 純 σ̄;node CFV = Σ cfv[a];**不**累積。
        avg_strategy_local_into(&mut frame.strat, node, num_actions);
        let row_size = cfreach.len();
        let acting = node.player();
        let r_acting = if acting == PLAYER_OOP as usize {
            r_oop
        } else {
            r_ip
        };
        let pure_sigma = frame.strat.clone();
        for a in 0..num_actions {
            let base = a * row_size;
            for h in 0..row_size {
                frame.strat[base + h] *= cfreach[h];
            }
        }
        for a in 0..num_actions {
            let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
            let (rlo, rhi) = (a * row_size, (a + 1) * row_size);
            let child_acting: Vec<f32> = (0..row_size)
                .map(|h| r_acting[h] * pure_sigma[a * row_size + h])
                .collect();
            let (cro, cri) = if acting == PLAYER_OOP as usize {
                (child_acting.as_slice(), r_ip)
            } else {
                (r_oop, child_acting.as_slice())
            };
            ddls_avg_cfv_recursive(
                &mut frame.cfv[lo..hi],
                game,
                children.start + a,
                player,
                &frame.strat[rlo..rhi],
                cro,
                cri,
                d,
                cfg,
                turn_net,
                river_net,
                tail,
            );
        }
        crate::simd::node_cfv_sum(&mut result[..num_hands], &frame.cfv, num_actions);
    }
}

/// **bootstrap turn-root 標籤(方案 B)**:`ddls_run_iterations` 解後,以平均策略 + NN river 邊界算
/// root per-hand CFV。純讀(不改 game);呼叫前須先跑 `ddls_run_iterations` 累積 σ̄_ddls。
pub fn ddls_bootstrap_root_cfv(
    game: &SlabGame,
    net: &dyn CfvNet,
    cfg: &DdlsConfig,
    player: usize,
) -> Vec<f32> {
    assert!(
        !game.turn_subtrees_truncated(),
        "ddls_bootstrap_root_cfv requires a full arena; use ddls_bootstrap_root_cfv_flop"
    );
    ddls_bootstrap_root_cfv_core(game, net, net, cfg, player)
}

pub fn ddls_bootstrap_root_cfv_flop(
    game: &SlabGame,
    turn_net: &dyn CfvNet,
    river_net: &dyn CfvNet,
    cfg: &DdlsConfig,
    player: usize,
) -> Vec<f32> {
    if game.turn_subtrees_truncated() {
        assert!(
            cfg.truncate_at_turn,
            "ddls_bootstrap_root_cfv_flop truncated arena requires cfg.truncate_at_turn=true"
        );
    }
    ddls_bootstrap_root_cfv_core(game, turn_net, river_net, cfg, player)
}

fn ddls_bootstrap_root_cfv_core(
    game: &SlabGame,
    turn_net: &dyn CfvNet,
    river_net: &dyn CfvNet,
    cfg: &DdlsConfig,
    player: usize,
) -> Vec<f32> {
    let num_hands = game.private_cards[player].len();
    let d = game.eval_data();
    let cfreach = &game.initial_weights[player ^ 1];
    let r_oop = &game.initial_weights[PLAYER_OOP as usize];
    let r_ip = &game.initial_weights[PLAYER_IP as usize];
    let mut pool = vec![Scratch::default(); game.max_solve_depth + 1];
    let mut result = vec![0.0f32; num_hands];
    ddls_avg_cfv_recursive(
        &mut result,
        game,
        game.root_index,
        player,
        cfreach,
        r_oop,
        r_ip,
        &d,
        cfg,
        turn_net,
        river_net,
        &mut pool,
    );
    result
}

// ───────── ReBeL Phase 0 de-risk:on-distribution river 訓練資料 harvest ─────────
// river-root 鎖定後 river 子樹**無**邊界(river 後無更多街)→ value pass(truncate off)永不呼叫 net;
// harvest 用此 no-op 佔位(被呼叫即 bug)。
struct HarvestNoNet;
impl CfvNet for HarvestNoNet {
    fn boundary_cfv(&self, _pbs: &[f32]) -> CfvOutput {
        CfvOutput {
            cfv_oop: vec![0.0; NUM_COMBOS],
            cfv_ip: vec![0.0; NUM_COMBOS],
        }
    }
}

/// per `private_cards[player]` 序 CFV → scatter 1326(÷pot;river 阻擋手歸 0),對齊 exporter 訓練標籤
/// convention(river-initial 的 private_cards 本就無 river-阻擋手 → 1326 對應位 = 0)。
fn scatter_cfv_blocked(
    cfv_ph: &[f32],
    cards: &[(Card, Card)],
    blocked: &[Card],
    pot: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; NUM_COMBOS];
    for (h, &(a, b)) in cards.iter().enumerate() {
        if blocked.contains(&a) || blocked.contains(&b) {
            continue;
        }
        out[combo_index(HoleCards::new(a, b).expect("private_cards combo 必相異"))] =
            cfv_ph[h] / pot;
    }
    out
}

/// **ReBeL Phase 0 de-risk**:在**已精確解出**(`run_iterations` + `finalize`)的 turn-initial 賽局上,
/// 枚舉每個 river-root 邊界,蒐集 on-distribution 訓練對 `(forward-reach PBS[2920], cfv_oop[1326]÷pot,
/// cfv_ip[1326]÷pot)`。**forward reach = range × ∏σ̄_turn = 部署實際 belief 分佈**(取代 offline
/// chart/random 取樣)→ 驗 ReBeL「訓練分佈 ≡ 部署分佈」是否修掉 IP reach-OOD 牆。
/// CFV 由現有 [`ddls_avg_cfv_recursive`] **rooted 於該 river-root**(truncate off → 精確解 river 子樹)算,
/// 復用已證 value pass、不另解、不碰 oracle。
pub fn ddls_harvest_river_roots(game: &SlabGame) -> Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let d = game.eval_data();
    let mut out = Vec::new();
    let mut pool = vec![Scratch::default(); game.max_solve_depth + 1];
    let r_oop = game.initial_weights[PLAYER_OOP as usize].clone();
    let r_ip = game.initial_weights[PLAYER_IP as usize].clone();
    harvest_walk(
        game,
        game.root_index,
        &r_oop,
        &r_ip,
        &d,
        &mut pool,
        &mut out,
    );
    out
}

/// [`ddls_harvest_river_roots`] 的內部遞迴:沿樹**前向**傳 reach(決策節點 acting × σ̄、對手不變;
/// chance 不變;§M10),於每個 river-root 記錄 (PBS, 雙方 CFV)。
#[allow(clippy::too_many_arguments)]
fn harvest_walk(
    game: &SlabGame,
    node_idx: usize,
    r_oop: &[f32],
    r_ip: &[f32],
    d: &EvalData,
    pool: &mut [Scratch],
    out: &mut Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
) {
    let node = &game.node_arena[node_idx];
    let on = DdlsConfig {
        truncate_at_turn: false,
        truncate_at_river: true,
    };
    if is_river_root_boundary(node, &on) {
        let pbs = boundary_pbs_scattered(game, node, r_oop, r_ip, d);
        let pot = river_root_pot(game, node);
        let off = DdlsConfig {
            truncate_at_turn: false,
            truncate_at_river: false,
        };
        let no_net = HarvestNoNet;
        let no = d.private_cards[PLAYER_OOP as usize].len();
        let ni = d.private_cards[PLAYER_IP as usize].len();
        // CFV rooted 於 river-root:player=OOP → hero 節點(cfreach=對手 IP reach);player=IP → 對手節點。
        let mut cfv_oop = vec![0.0f32; no];
        ddls_avg_cfv_recursive(
            &mut cfv_oop,
            game,
            node_idx,
            PLAYER_OOP as usize,
            r_ip,
            r_oop,
            r_ip,
            d,
            &off,
            &no_net,
            &no_net,
            pool,
        );
        let mut cfv_ip = vec![0.0f32; ni];
        ddls_avg_cfv_recursive(
            &mut cfv_ip,
            game,
            node_idx,
            PLAYER_IP as usize,
            r_oop,
            r_oop,
            r_ip,
            d,
            &off,
            &no_net,
            &no_net,
            pool,
        );
        let river = node.river.expect("river-root river 已發");
        let blocked = [node.turn, Some(river)]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        let y_oop = scatter_cfv_blocked(
            &cfv_oop,
            &d.private_cards[PLAYER_OOP as usize],
            &blocked,
            pot,
        );
        let y_ip =
            scatter_cfv_blocked(&cfv_ip, &d.private_cards[PLAYER_IP as usize], &blocked, pot);
        out.push((pbs, y_oop, y_ip));
        return;
    }
    if node.is_terminal() {
        return;
    }
    if node.is_chance() {
        for c in node.children.clone() {
            harvest_walk(game, c, r_oop, r_ip, d, pool, out);
        }
        return;
    }
    // 決策:acting player 的 reach × σ̄ 傳入子,對手 reach 不變(§M10 forward reach)。
    let acting = node.player();
    let na = node.num_actions;
    let mut strat = Vec::new();
    avg_strategy_local_into(&mut strat, node, na);
    let r_acting = if acting == PLAYER_OOP as usize {
        r_oop
    } else {
        r_ip
    };
    let nh = r_acting.len();
    let children = node.children.clone();
    for a in 0..na {
        let child_acting: Vec<f32> = (0..nh).map(|h| r_acting[h] * strat[a * nh + h]).collect();
        let (cro, cri): (&[f32], &[f32]) = if acting == PLAYER_OOP as usize {
            (&child_acting, r_ip)
        } else {
            (r_oop, &child_acting)
        };
        harvest_walk(game, children.start + a, cro, cri, d, pool, out);
    }
}

// ───────── ReBeL Phase 1b':belief 更新(self-play 的 range 動態演化)─────────
// 兩個純函式:不碰 SlabGame 狀態,只算 range 向量。對照 harvest_walk 的決策節點傳播(r_acting × σ[a])
// + chance 傳播(不變,但發牌後含該牌的手被阻擋)。

/// **動作觀測 belief 更新**:acting player 取樣了動作 `action_idx`。
/// `new_range[acting][h] = old_range[acting][h] × σ̄[action_idx][h]`(然後正規化);
/// `new_range[opponent] = old_range[opponent]`(不變)。
///
/// - `strat`: row-major `[action][hand]`(同 `SlabGame::strategy()`)。
/// - `action_idx`: 取樣的動作索引(0..num_actions)。
/// - `nh`: 手牌數(= range/hand 數)。
/// 回傳 `[acting_new, opponent_old]`(已正規化 acting;opponent 原樣返回,呼叫端決定是否正規化)。
pub fn belief_update_action(
    acting_range: &[f32],
    opponent_range: &[f32],
    strat: &[f32],
    action_idx: usize,
    nh: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut new_acting = vec![0.0f32; nh];
    let mut sum = 0.0f32;
    for h in 0..nh {
        new_acting[h] = acting_range[h] * strat[action_idx * nh + h];
        sum += new_acting[h];
    }
    // 正規化(防 sum=0:全零 range → 均勻 fallback,理論上不該發生在合法 range)
    if sum > 0.0 {
        for v in new_acting.iter_mut() {
            *v /= sum;
        }
    } else {
        let u = 1.0 / nh as f32;
        new_acting.fill(u);
    }
    (new_acting, opponent_range.to_vec())
}

/// 依 acting range 對每手平均策略加權後，取樣一個公開動作。
///
/// `sample` 為 `[0, 1]` 的均勻樣本；range 不必已正規化，總權重只影響比例。
/// 無有效機率時回傳動作 0，讓呼叫端可在合法樹上安全退化。
pub fn sample_action_by_reach(
    reach: &[f32],
    strategy: &[f32],
    num_actions: usize,
    sample: f32,
) -> usize {
    assert!(num_actions > 0, "至少須有一個動作");
    let num_hands = reach.len();
    assert_eq!(
        strategy.len(),
        num_actions * num_hands,
        "策略長度須 = num_actions × reach 長度"
    );
    let action_mass = |action: usize| {
        (0..num_hands)
            .map(|hand| reach[hand] * strategy[action * num_hands + hand])
            .sum::<f32>()
    };
    let total: f32 = (0..num_actions).map(action_mass).sum();
    if !total.is_finite() || total <= 0.0 {
        return 0;
    }
    let target = sample.clamp(0.0, 1.0) * total;
    let mut cumulative = 0.0;
    for action in 0..num_actions {
        cumulative += action_mass(action);
        if target < cumulative {
            return action;
        }
    }
    num_actions - 1
}

/// **機會觀測 belief 更新**:chance 發了牌 `card`。
/// 兩方 range 中**含 `card` 的手歸零**(被阻擋),其餘不變,然後各自正規化。
/// - `hands`: `private_cards[player]` = `Vec<(Card, Card)>`,與 range 一一對應。
pub fn belief_update_chance(
    range_oop: &[f32],
    range_ip: &[f32],
    hands_oop: &[(Card, Card)],
    hands_ip: &[(Card, Card)],
    card: Card,
) -> (Vec<f32>, Vec<f32>) {
    fn block_and_norm(range: &[f32], hands: &[(Card, Card)], card: Card) -> Vec<f32> {
        let mut out = vec![0.0f32; range.len()];
        let mut sum = 0.0f32;
        for (h, &(a, b)) in hands.iter().enumerate() {
            if a == card || b == card {
                continue; // 阻擋
            }
            out[h] = range[h];
            sum += out[h];
        }
        if sum > 0.0 {
            for v in out.iter_mut() {
                *v /= sum;
            }
        }
        out
    }
    (
        block_and_norm(range_oop, hands_oop, card),
        block_and_norm(range_ip, hands_ip, card),
    )
}

/// (B) TB-2 量測輔助:把所有 **turn 決策節點**(player 節點、`river.is_none()` ⇒ river-root 及其下不含)
/// 標記為鎖定,mask = 累積策略 per-hand 有觸及(sum>0)的手。**不改 `node.strategy`**:重解時
/// [`overwrite_locked_columns`] 讀累積的正規化(= 平均策略),恰為 DDLS 解出的 turn 平均策略 σ̄_ddls。
/// 未觸及手(sum=0)留未鎖(reach≈0、不影響可剝削度)。前提:非壓縮(`debug_assert`)。
fn lock_turn_decision_nodes(game: &mut SlabGame) {
    debug_assert!(!game.compression_enabled, "TB-2 鎖定重解僅非壓縮");
    // 無條件乾淨重置(TB-2 前提 = 全新 turn 樹;防殘留 UI 鎖〔曾鎖 river 等非 turn 節點〕污染重解)。
    game.locked_nodes = vec![false; game.node_arena.len()];
    game.locked_hand_masks.clear();
    for idx in 0..game.node_arena.len() {
        let node = &game.node_arena[idx];
        // turn 決策節點:非 chance/terminal 且 river 未發(river-root 及更深 river.is_some())。
        if node.is_terminal() || node.is_chance() || node.river.is_some() {
            continue;
        }
        let player = node.player();
        let num_actions = node.num_actions;
        let num_hands = game.private_cards[player].len();
        let cum = node.strategy();
        let mut mask = vec![false; num_hands];
        let mut any = false;
        for (h, m) in mask.iter_mut().enumerate() {
            let sum: f32 = (0..num_actions).map(|a| cum[a * num_hands + h]).sum();
            if sum > 0.0 {
                *m = true;
                any = true;
            }
        }
        if any {
            game.locked_nodes[idx] = true;
            game.locked_hand_masks.insert(idx, mask);
        }
    }
}

/// TB-2 exploitability measurements after locking the trunk and resolving deeper streets.
#[derive(Debug, Clone, Copy)]
pub struct Tb2Exploitability {
    /// True unconstrained full-game exploitability (hero best-responds across locked trunk nodes too).
    pub unconstrained: f32,
    /// Diagnostic constrained exploitability with trunk nodes left locked during best-response.
    pub locked_residual: f32,
}

fn resolve_and_measure_tb2(game: &mut SlabGame, resolve_iters: u32) -> Tb2Exploitability {
    game.reset_for_resolve().expect("reset_for_resolve(非壓縮)");
    game.run_iterations(resolve_iters);
    game.finalize();
    let locked_residual = game.compute_exploitability();
    let saved_locked = std::mem::take(&mut game.locked_nodes);
    let saved_masks = std::mem::take(&mut game.locked_hand_masks);
    let unconstrained = game.compute_exploitability();
    game.locked_nodes = saved_locked;
    game.locked_hand_masks = saved_masks;
    Tb2Exploitability {
        unconstrained,
        locked_residual,
    }
}

/// 【⑤ TB-2 權威量測（明細）】同 [`ddls_tb2_locked_resolve_exploitability`]，但同時回傳無約束全樹可剝削度與鎖定後重解殘差。
pub fn ddls_tb2_locked_resolve_exploitability_detail(
    game: &mut SlabGame,
    net: &dyn CfvNet,
    cfg: &DdlsConfig,
    ddls_iters: u32,
    resolve_iters: u32,
) -> Tb2Exploitability {
    ddls_run_iterations(game, net, cfg, ddls_iters);
    lock_turn_decision_nodes(game);
    // 防假 GO:若無 turn 節點被鎖(如 ddls_iters 太小 → turn 累積全 0),reset+重解會退化成純精確解,
    // 量到 ~= expl_exact 卻與 NN 無關。此守門使該退化在 API 層即 panic,而非靜默回傳假 GO。
    assert!(
        game.locked_node_count() > 0,
        "TB-2:無 turn 決策節點被鎖定(ddls_iters={ddls_iters} 太小?)→ 退化成純精確重解 = 假 GO"
    );
    resolve_and_measure_tb2(game, resolve_iters)
}

/// 【⑤ TB-2 權威量測】把 DDLS(NN 邊界)解出的 **turn 平均策略鎖定** → **river 子樹精確重解** →
/// 暫時解除節點鎖定並計算無約束全樹 [`compute_exploitability`](SlabGame::compute_exploitability)。
/// 回 σ̄_ddls(turn)+ 精確(river) 的**真實全樹可剝削度**(籌碼;÷ 起始 pot 得尺度無關 go/no-go,設計書 §6 ≤ 2% pot)。
pub fn ddls_tb2_locked_resolve_exploitability(
    game: &mut SlabGame,
    net: &dyn CfvNet,
    cfg: &DdlsConfig,
    ddls_iters: u32,
    resolve_iters: u32,
) -> f32 {
    ddls_tb2_locked_resolve_exploitability_detail(game, net, cfg, ddls_iters, resolve_iters)
        .unconstrained
}

/// Lock all flop decision nodes (`!terminal && !chance && turn.is_none()`) after DDLS iterations.
fn lock_flop_decision_nodes(game: &mut SlabGame) {
    debug_assert!(!game.compression_enabled, "Flop TB-2 鎖定重解僅非壓縮");
    game.locked_nodes = vec![false; game.node_arena.len()];
    game.locked_hand_masks.clear();
    for idx in 0..game.node_arena.len() {
        let node = &game.node_arena[idx];
        if node.is_terminal() || node.is_chance() || node.turn.is_some() {
            continue;
        }
        let player = node.player();
        let num_actions = node.num_actions;
        let num_hands = game.private_cards[player].len();
        let cum = node.strategy();
        let mut mask = vec![false; num_hands];
        let mut any = false;
        for (h, m) in mask.iter_mut().enumerate() {
            let sum: f32 = (0..num_actions).map(|a| cum[a * num_hands + h]).sum();
            if sum > 0.0 {
                *m = true;
                any = true;
            }
        }
        if any {
            game.locked_nodes[idx] = true;
            game.locked_hand_masks.insert(idx, mask);
        }
    }
}

/// Flop TB-2 (detail): solve flop DDLS (turn-root boundary) -> lock flop decision nodes -> exact turn+river resolve -> unconstrained & locked-residual exploitability.
pub fn ddls_tb2_flop_locked_resolve_exploitability_detail(
    game: &mut SlabGame,
    turn_net: &dyn CfvNet,
    cfg: &DdlsConfig,
    ddls_iters: u32,
    resolve_iters: u32,
) -> Tb2Exploitability {
    assert!(
        cfg.truncate_at_turn && !cfg.truncate_at_river,
        "ddls_tb2_flop_locked_resolve_exploitability requires truncate_at_turn=true && truncate_at_river=false"
    );
    struct UnreachableRiverNet;
    impl CfvNet for UnreachableRiverNet {
        fn boundary_cfv(&self, _pbs: &[f32]) -> CfvOutput {
            unreachable!("river boundary must not be queried when truncate_at_river=false")
        }
    }
    ddls_run_iterations_flop(game, turn_net, &UnreachableRiverNet, cfg, ddls_iters);
    lock_flop_decision_nodes(game);
    assert!(
        game.locked_node_count() > 0,
        "Flop TB-2: 無 flop 決策節點被鎖定(ddls_iters={ddls_iters} 太小?)"
    );
    resolve_and_measure_tb2(game, resolve_iters)
}

/// Flop TB-2: solve flop DDLS (turn-root boundary) -> lock flop decision nodes -> exact turn+river resolve -> unconstrained exploitability.
pub fn ddls_tb2_flop_locked_resolve_exploitability(
    game: &mut SlabGame,
    turn_net: &dyn CfvNet,
    cfg: &DdlsConfig,
    ddls_iters: u32,
    resolve_iters: u32,
) -> f32 {
    ddls_tb2_flop_locked_resolve_exploitability_detail(
        game,
        turn_net,
        cfg,
        ddls_iters,
        resolve_iters,
    )
    .unconstrained
}

fn snapshot_and_splice_flop_strategies(
    dst: &mut SlabGame,
    dst_idx: usize,
    src: &SlabGame,
    src_idx: usize,
    saved: &mut Vec<(usize, Vec<f32>)>,
) {
    let dst_node = &dst.node_arena[dst_idx];
    let src_node = &src.node_arena[src_idx];
    assert_eq!(dst_node.is_terminal(), src_node.is_terminal(), "flop node terminal mismatch");
    assert_eq!(dst_node.is_chance(), src_node.is_chance(), "flop node chance mismatch");
    assert_eq!(dst_node.turn.is_some(), src_node.turn.is_some(), "flop node turn boundary mismatch");
    if dst_node.is_terminal() || dst_node.turn.is_some() {
        return;
    }
    let num_actions = dst_node.num_actions;
    assert_eq!(num_actions, src_node.num_actions, "flop node num_actions mismatch");
    let dst_children = dst_node.children.clone();
    let src_children = src_node.children.clone();
    assert_eq!(dst_children.len(), src_children.len(), "flop node children len mismatch");

    if !dst_node.is_chance() {
        let orig = dst_node.strategy().to_vec();
        let mut norm = Vec::new();
        avg_strategy_local_into(&mut norm, src_node, num_actions);
        assert_eq!(orig.len(), norm.len(), "flop node strategy len mismatch");
        saved.push((dst_idx, orig));
        dst.node_arena[dst_idx].strategy.as_mut_slice().copy_from_slice(&norm);
    }

    for (dc, sc) in dst_children.zip(src_children) {
        snapshot_and_splice_flop_strategies(dst, dc, src, sc, saved);
    }
}

/// Flop TB-2 (exact continuation): solve turn-truncated flop DDLS -> temporarily splice flop strategies
/// into an already-solved exact full game -> compute unconstrained exploitability -> restore original flop strategies.
pub fn ddls_tb2_flop_exact_continuation_exploitability(
    exact: &mut SlabGame,
    turn_net: &dyn CfvNet,
    cfg: &DdlsConfig,
    ddls_iters: u32,
) -> (f32, Vec<f32>, usize) {
    assert!(!exact.compression_enabled, "Flop exact-continuation TB-2 requires uncompressed arena");
    assert!(!exact.turn_subtrees_truncated(), "exact must be a full flop game");
    assert_eq!(exact.locked_node_count(), 0, "exact must have no locked nodes");
    assert!(
        cfg.truncate_at_turn && !cfg.truncate_at_river,
        "ddls_tb2_flop_exact_continuation_exploitability requires truncate_at_turn=true && truncate_at_river=false"
    );
    struct UnreachableRiverNet;
    impl CfvNet for UnreachableRiverNet {
        fn boundary_cfv(&self, _pbs: &[f32]) -> CfvOutput {
            unreachable!("river boundary must not be queried when truncate_at_river=false")
        }
    }

    let mut ddls = SlabGame::new_ddls_flop_truncated(
        exact.card_config.clone(),
        ActionTree::new(exact.tree_config.clone()).unwrap(),
    )
    .expect("build turn-truncated flop DDLS arena");
    if ddls.initial_weights != exact.initial_weights {
        ddls.set_initial_weights(exact.initial_weights.clone())
            .expect("sync initial_weights to truncated DDLS arena");
    }
    ddls_run_iterations_flop(&mut ddls, turn_net, &UnreachableRiverNet, cfg, ddls_iters);
    let s_ddls = ddls.root_average_strategy();

    let mut saved = Vec::new();
    snapshot_and_splice_flop_strategies(exact, exact.root_index, &ddls, ddls.root_index, &mut saved);
    let flop_nodes = saved.len();
    assert!(flop_nodes > 0, "Flop TB-2: no flop decision nodes spliced");

    let expl = exact.compute_exploitability();

    for (idx, orig) in saved {
        exact.node_arena[idx].strategy.as_mut_slice().copy_from_slice(&orig);
    }

    (expl, s_ddls, flop_nodes)
}

#[cfg(test)]
mod tests {
    use super::*; // 含 NUM_COMBOS / Action / PLAYER_* / Street(父模組已匯入)
    use crate::{CardConfig, SlabGame};
    use slab_core::{Card, Range, Rank, Suit};
    use slab_nn::PBS_INPUT_DIM;
    use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
    use slab_tree::bet_size::BetSizeOptions;
    use std::panic::AssertUnwindSafe;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    #[cfg(feature = "inference")]
    use std::sync::{atomic::AtomicBool, Mutex};

    #[cfg(feature = "inference")]
    fn onnx_path_from_env() -> Option<String> {
        let raw = std::env::var("SLAB_CFVNET_ONNX").ok()?;
        let direct = std::path::Path::new(&raw);
        if direct.is_absolute() || direct.exists() {
            return Some(raw);
        }

        // cargo test 的 CWD 是 crate；讓 data/... 也能從 solver-lab 根目錄指定。
        let workspace_relative = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(direct);
        if workspace_relative.exists() {
            Some(workspace_relative.to_string_lossy().into_owned())
        } else {
            Some(raw)
        }
    }

    /// mock CfvNet:回 pot-normalised 全 0(證 splice plumbing,不需訓練網路)。
    struct ZeroNet;
    impl CfvNet for ZeroNet {
        fn boundary_cfv(&self, pbs: &[f32]) -> CfvOutput {
            // mock 也驗 PBS 維度 → 讓 boundary_pbs/splice 維度錯在測試即曝露(非靜默忽略)。
            assert_eq!(pbs.len(), PBS_INPUT_DIM, "mock 驗 PBS 維度");
            CfvOutput {
                cfv_oop: vec![0.0; NUM_COMBOS],
                cfv_ip: vec![0.0; NUM_COMBOS],
            }
        }
    }

    struct CountingNet {
        calls: Arc<AtomicUsize>,
        batch_calls: Arc<AtomicUsize>,
    }

    impl CfvNet for CountingNet {
        fn boundary_cfv(&self, pbs: &[f32]) -> CfvOutput {
            assert_eq!(pbs.len(), PBS_INPUT_DIM);
            self.calls.fetch_add(1, Ordering::Relaxed);
            CfvOutput {
                cfv_oop: vec![0.0; NUM_COMBOS],
                cfv_ip: vec![0.0; NUM_COMBOS],
            }
        }

        fn boundary_cfv_batch(&self, pbs: &[f32], n: usize) -> Vec<CfvOutput> {
            assert_eq!(pbs.len(), n * PBS_INPUT_DIM);
            self.batch_calls.fetch_add(1, Ordering::Relaxed);
            (0..n)
                .map(|i| self.boundary_cfv(&pbs[i * PBS_INPUT_DIM..(i + 1) * PBS_INPUT_DIM]))
                .collect()
        }
    }

    #[cfg(feature = "inference")]
    struct CountingOnnxNet {
        inner: slab_nn::OnnxCfvNet,
        single_calls: Arc<AtomicUsize>,
        batch_calls: Arc<AtomicUsize>,
        batch_samples: Arc<AtomicUsize>,
        capture_armed: Arc<AtomicBool>,
        captured: Arc<Mutex<Option<(ReachBatchStats, ReachBatchStats)>>>,
    }

    #[cfg(feature = "inference")]
    #[derive(Clone, Debug)]
    struct ReachBatchStats {
        sum_min: f32,
        sum_median: f32,
        sum_max: f32,
        nonzero_min: usize,
        nonzero_median: usize,
        nonzero_max: usize,
        fractional_count_min: usize,
        fractional_count_median: usize,
        fractional_count_max: usize,
        positive_min: f32,
        positive_max: f32,
    }

    #[cfg(feature = "inference")]
    fn capture_reach_stats(values: &[f32], n: usize, offset: usize) -> ReachBatchStats {
        let mut sums = Vec::with_capacity(n);
        let mut nonzeros = Vec::with_capacity(n);
        let mut fractional = Vec::with_capacity(n);
        let mut positives = Vec::new();
        for row in values.chunks_exact(PBS_INPUT_DIM).take(n) {
            let reach = &row[offset..offset + NUM_COMBOS];
            sums.push(reach.iter().sum::<f32>());
            nonzeros.push(reach.iter().filter(|&&v| v.abs() > 1e-7).count());
            fractional.push(
                reach
                    .iter()
                    .filter(|&&v| v > 1e-7 && v < 1.0 - 1e-7)
                    .count(),
            );
            positives.extend(reach.iter().copied().filter(|&v| v > 1e-7));
        }
        sums.sort_by(f32::total_cmp);
        nonzeros.sort_unstable();
        fractional.sort_unstable();
        let mid = n / 2;
        ReachBatchStats {
            sum_min: sums[0],
            sum_median: sums[mid],
            sum_max: sums[n - 1],
            nonzero_min: nonzeros[0],
            nonzero_median: nonzeros[mid],
            nonzero_max: nonzeros[n - 1],
            fractional_count_min: fractional[0],
            fractional_count_median: fractional[mid],
            fractional_count_max: fractional[n - 1],
            positive_min: positives.iter().copied().fold(f32::INFINITY, f32::min),
            positive_max: positives.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        }
    }

    #[cfg(feature = "inference")]
    fn median_stats_key(prefix: &str, player: &str, s: &ReachBatchStats) -> String {
        format!(
            "{prefix}_reach_sum_{player}_min={:.6} {prefix}_reach_sum_{player}_median={:.6} {prefix}_reach_sum_{player}_max={:.6} {prefix}_reach_nonzero_{player}_min={} {prefix}_reach_nonzero_{player}_median={} {prefix}_reach_nonzero_{player}_max={} {prefix}_reach_fractional_{player}_min={} {prefix}_reach_fractional_{player}_median={} {prefix}_reach_fractional_{player}_max={} {prefix}_reach_positive_{player}_min={:.6} {prefix}_reach_positive_{player}_max={:.6}",
            s.sum_min, s.sum_median, s.sum_max,
            s.nonzero_min, s.nonzero_median, s.nonzero_max,
            s.fractional_count_min, s.fractional_count_median, s.fractional_count_max,
            s.positive_min, s.positive_max,
        )
    }

    #[cfg(feature = "inference")]
    impl CfvNet for CountingOnnxNet {
        fn boundary_cfv(&self, pbs: &[f32]) -> CfvOutput {
            self.single_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.boundary_cfv(pbs)
        }

        fn boundary_cfv_batch(&self, pbs: &[f32], n: usize) -> Vec<CfvOutput> {
            self.batch_calls.fetch_add(1, Ordering::Relaxed);
            self.batch_samples.fetch_add(n, Ordering::Relaxed);
            if self.capture_armed.swap(false, Ordering::Relaxed) {
                assert_eq!(n, 49, "TB-5 capture batch 須為 49 samples");
                let oop = capture_reach_stats(pbs, n, 0);
                let ip = capture_reach_stats(pbs, n, NUM_COMBOS);
                let mut captured = self.captured.lock().unwrap();
                *captured = Some((oop, ip));
            }
            self.inner.boundary_cfv_batch(pbs, n)
        }
    }

    struct MalformedNet {
        nan: bool,
        short: bool,
        calls: Arc<AtomicUsize>,
    }

    impl CfvNet for MalformedNet {
        fn boundary_cfv(&self, _pbs: &[f32]) -> CfvOutput {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let len = if self.short {
                NUM_COMBOS - 1
            } else {
                NUM_COMBOS
            };
            let value = if self.nan { f32::NAN } else { 1.0 };
            CfvOutput {
                cfv_oop: vec![value; len],
                cfv_ip: vec![value; len],
            }
        }
    }

    fn tb3_e3_flop_game() -> SlabGame {
        let card_config = CardConfig {
            range: [
                "QQ,99,AQs,KQs".parse::<Range>().unwrap(),
                "QQ,99,AQs,KQs".parse::<Range>().unwrap(),
            ],
            flop: [
                Card::new(Rank::Queen, Suit::Hearts),
                Card::new(Rank::Eight, Suit::Diamonds),
                Card::new(Rank::Three, Suit::Clubs),
            ],
            turn: None,
            river: None,
        };
        let bet = BetSizeOptions::try_from(("75%", "")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::Flop,
            starting_pot: 60,
            effective_stack: 200,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: [bet.clone(), bet.clone()],
            turn_bet_sizes: [bet.clone(), bet.clone()],
            river_bet_sizes: [bet.clone(), bet.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 0.0,
            force_allin_threshold: 0.0,
            merging_threshold: 0.1,
        };
        SlabGame::new(card_config, ActionTree::new(config).unwrap()).unwrap()
    }

    fn tb4_e3_flop_truncated_game() -> SlabGame {
        let full = tb3_e3_flop_game();
        SlabGame::new_ddls_flop_truncated(full.card_config, full.action_root).unwrap()
    }

    #[cfg(feature = "inference")]
    #[test]
    #[ignore = "TB-5 formal profile probe:需 cfvnet_turn.onnx"]
    fn tb5_e3_truncated_onnx_profile_probe() {
        let path = std::env::var("SLAB_TURN_CFVNET_ONNX")
            .or_else(|_| std::env::var("SLAB_CFVNET_ONNX"))
            .expect("需設定 SLAB_TURN_CFVNET_ONNX 或 SLAB_CFVNET_ONNX");
        let iters = std::env::var("SLAB_TB5_ITERS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(1);
        assert!(iters > 0, "SLAB_TB5_ITERS 必須 > 0");

        let load_start = std::time::Instant::now();
        let turn_net = CountingOnnxNet {
            inner: slab_nn::OnnxCfvNet::from_file(&path).expect("載入 Turn-Net ONNX"),
            single_calls: Arc::new(AtomicUsize::new(0)),
            batch_calls: Arc::new(AtomicUsize::new(0)),
            batch_samples: Arc::new(AtomicUsize::new(0)),
            capture_armed: Arc::new(AtomicBool::new(true)),
            captured: Arc::new(Mutex::new(None)),
        };
        let load_s = load_start.elapsed().as_secs_f64();
        let river_calls = Arc::new(AtomicUsize::new(0));
        let river_batches = Arc::new(AtomicUsize::new(0));
        let river_net = CountingNet {
            calls: river_calls.clone(),
            batch_calls: river_batches.clone(),
        };
        let mut game = tb4_e3_flop_truncated_game();
        let cfg = DdlsConfig {
            truncate_at_turn: true,
            truncate_at_river: false,
        };

        let run_start = std::time::Instant::now();
        ddls_run_iterations_flop(&mut game, &turn_net, &river_net, &cfg, iters);
        let run_s = run_start.elapsed().as_secs_f64();
        let run_reach = turn_net
            .captured
            .lock()
            .unwrap()
            .clone()
            .expect("run 首個 turn batch capture");
        turn_net.captured.lock().unwrap().take();
        turn_net.capture_armed.store(true, Ordering::Relaxed);

        let profile_start = std::time::Instant::now();
        let oop =
            ddls_bootstrap_root_cfv_flop(&game, &turn_net, &river_net, &cfg, PLAYER_OOP as usize);
        let ip =
            ddls_bootstrap_root_cfv_flop(&game, &turn_net, &river_net, &cfg, PLAYER_IP as usize);
        let profile_s = profile_start.elapsed().as_secs_f64();
        let profile_reach = turn_net
            .captured
            .lock()
            .unwrap()
            .clone()
            .expect("profile 首個 turn batch capture");
        let scalar = |values: &[f32], weights: &[f32]| {
            values
                .iter()
                .zip(weights)
                .map(|(v, w)| *v * *w)
                .sum::<f32>()
        };
        let oop_value = scalar(&oop, &game.initial_weights[PLAYER_OOP as usize]);
        let ip_value = scalar(&ip, &game.initial_weights[PLAYER_IP as usize]);
        let pot = game.tree_config.starting_pot as f32;
        let zero_sum_gap = oop_value + ip_value;
        let root = game.root_average_strategy();
        let hands = game.private_cards[PLAYER_OOP as usize].len();
        let root_freqs: Vec<f32> = (0..game.node_arena[game.root_index].num_actions)
            .map(|a| {
                root[a * hands..(a + 1) * hands]
                    .iter()
                    .zip(&game.initial_weights[PLAYER_OOP as usize])
                    .map(|(s, w)| s * w)
                    .sum::<f32>()
                    / game.initial_weights[PLAYER_OOP as usize]
                        .iter()
                        .sum::<f32>()
            })
            .collect();
        let finite = [load_s, run_s, profile_s].into_iter().all(f64::is_finite)
            && [oop_value, ip_value, zero_sum_gap]
                .into_iter()
                .all(f32::is_finite)
            && root_freqs.iter().all(|v| v.is_finite())
            && oop.iter().chain(&ip).all(|v| v.is_finite());
        assert!(finite, "TB-5 profile 數值必須 finite");
        assert!(!root_freqs.is_empty() && root_freqs.iter().all(|v| *v >= 0.0 && *v <= 1.0));
        assert!(zero_sum_gap.is_finite());
        assert_eq!(
            river_calls.load(Ordering::Relaxed),
            0,
            "river ZeroNet wrapper 不應被呼叫"
        );
        assert_eq!(
            river_batches.load(Ordering::Relaxed),
            0,
            "river batch 不應被呼叫"
        );
        eprintln!(
            "TB5_PROFILE load_s={load_s:.6} run_s={run_s:.6} profile_s={profile_s:.6} iters={iters} nodes={} arena_bytes={} turn_single_calls={} turn_batch_calls={} turn_batch_samples={} root_freqs={:?} oop_value={oop_value:.6} ip_value={ip_value:.6} zero_sum_gap={zero_sum_gap:.6} oop_value_per_pot={:.6} ip_value_per_pot={:.6} zero_sum_gap_per_pot={:.6} {} {} {} {}",
            game.node_arena.len(),
            game.memory_usage(),
            turn_net.single_calls.load(Ordering::Relaxed),
            turn_net.batch_calls.load(Ordering::Relaxed),
            turn_net.batch_samples.load(Ordering::Relaxed),
            root_freqs,
            oop_value / pot,
            ip_value / pot,
            zero_sum_gap / pot,
            median_stats_key("run", "oop", &run_reach.0),
            median_stats_key("run", "ip", &run_reach.1),
            median_stats_key("profile", "oop", &profile_reach.0),
            median_stats_key("profile", "ip", &profile_reach.1),
        );
    }

    fn tiny_turn_game() -> SlabGame {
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
            river: None,
        };
        let bet = BetSizeOptions::try_from(("60%, a", "2.5x")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::Turn,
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
        SlabGame::new(card_config, ActionTree::new(config).unwrap()).unwrap()
    }

    // ── option (b) river-root 截斷主路徑 ──────────────────────────────────────

    /// mock CfvNet:回 pot-normalised 常數 `c`(供驗 ×pot 換算)。
    struct ConstNet(f32);
    impl CfvNet for ConstNet {
        fn boundary_cfv(&self, pbs: &[f32]) -> CfvOutput {
            assert_eq!(pbs.len(), PBS_INPUT_DIM, "mock 驗 PBS 維度");
            CfvOutput {
                cfv_oop: vec![self.0; NUM_COMBOS],
                cfv_ip: vec![self.0; NUM_COMBOS],
            }
        }
    }

    /// 合成 river-root 節點(turn=Qc、river=Ah,與 tiny_turn_game flop Td9d6h 不衝突)。
    fn river_root_node(player: u8, prev: Action, amount: i32) -> SlabNode {
        let mut n = SlabNode {
            player,
            ..Default::default()
        };
        n.prev_action = prev;
        n.turn = Some(Card::new(Rank::Queen, Suit::Clubs));
        n.river = Some(Card::new(Rank::Ace, Suit::Hearts));
        n.amount = amount;
        n
    }

    #[test]
    fn river_root_boundary_detection() {
        let river = Card::new(Rank::Ace, Suit::Hearts);
        let turn = Card::new(Rank::Queen, Suit::Clubs);
        let on = DdlsConfig {
            truncate_at_turn: false,
            truncate_at_river: true,
        };
        let off = DdlsConfig::default();

        // 策略性 river-root(決策、prev=Chance(river)、river 已發)→ 邊界。
        let rr = river_root_node(PLAYER_OOP, Action::Chance(river), 0);
        assert!(is_river_root_boundary(&rr, &on));
        assert!(!is_river_root_boundary(&rr, &off), "truncate 關 → 非邊界");

        // truncate_at_turn-only 不啟用 river 截斷(option (b) 只看 truncate_at_river)。
        let turn_only = DdlsConfig {
            truncate_at_turn: true,
            truncate_at_river: false,
        };
        assert!(!is_river_root_boundary(&rr, &turn_only));

        // turn-root(prev=Chance(turn)、river 未發)→ 非 river-root 邊界。
        let mut tr = river_root_node(PLAYER_OOP, Action::Chance(turn), 0);
        tr.river = None;
        assert!(!is_river_root_boundary(&tr, &on));

        // all-in showdown river-root(終端)→ 終端排除(H4 免守衛)。
        let term = river_root_node(
            slab_core::PLAYER_TERMINAL_FLAG | PLAYER_OOP,
            Action::Chance(river),
            0,
        );
        assert!(
            !is_river_root_boundary(&term, &on),
            "all-in showdown river-root 非邊界(H4)"
        );

        // river chance 節點(chance、river 未發)→ 非邊界(chance 排除)。
        let mut rc = river_root_node(PLAYER_CHANCE_FLAG | PLAYER_OOP, Action::Chance(turn), 0);
        rc.river = None;
        assert!(!is_river_root_boundary(&rc, &on));

        // river 內較深決策(prev≠Chance)→ 非街道根 → 非邊界。
        let deep = river_root_node(PLAYER_IP, Action::Bet(60), 60);
        assert!(
            !is_river_root_boundary(&deep, &on),
            "river 內較深決策非 river-root"
        );

        // 病態:chance 旗標 + prev=Chance + river 已發(架構上不存在 → river chance 節點 river 必未發;
        //   但驗 chance 守衛優先短路,即使 prev/river 同時成立也排除)。
        let chance_with_river =
            river_root_node(PLAYER_CHANCE_FLAG | PLAYER_OOP, Action::Chance(river), 0);
        assert!(
            !is_river_root_boundary(&chance_with_river, &on),
            "chance 旗標優先排除(即使 prev=Chance、river 已發)"
        );
    }

    #[test]
    fn tb2_turn_root_boundary_detection() {
        let turn = Card::new(Rank::Queen, Suit::Clubs);
        let on = DdlsConfig {
            truncate_at_turn: true,
            truncate_at_river: false,
        };
        let off = DdlsConfig::default();

        let mut root = river_root_node(PLAYER_OOP, Action::Chance(turn), 30);
        root.river = None;
        assert!(is_turn_root_boundary(&root, &on));
        assert!(!is_turn_root_boundary(&root, &off));

        let mut chance = river_root_node(PLAYER_CHANCE_FLAG | PLAYER_OOP, Action::Chance(turn), 30);
        chance.river = None;
        chance.player |= PLAYER_CHANCE_FLAG;
        assert!(!is_turn_root_boundary(&chance, &on));
        let mut terminal =
            river_root_node(PLAYER_TERMINAL_FLAG | PLAYER_OOP, Action::Chance(turn), 30);
        terminal.river = None;
        terminal.player |= PLAYER_TERMINAL_FLAG;
        assert!(!is_turn_root_boundary(&terminal, &on));
        let mut all_in = river_root_node(PLAYER_OOP, Action::Chance(turn), 30);
        all_in.river = None;
        all_in.prev_action = Action::AllIn(200);
        assert!(!is_turn_root_boundary(&all_in, &on));
        let river = river_root_node(PLAYER_OOP, Action::Chance(turn), 30);
        assert!(!is_turn_root_boundary(&river, &on));
    }

    #[test]
    fn tb2_turn_root_pbs_and_gather_map_sentinel_values() {
        let game = tiny_turn_game();
        let turn = game.card_config.turn.unwrap();
        let mut node = river_root_node(PLAYER_OOP, Action::Chance(turn), 30);
        node.river = None;
        let oop_reach: Vec<f32> = (0..game.private_cards[0].len())
            .map(|i| 1000.0 + i as f32)
            .collect();
        let ip_reach: Vec<f32> = (0..game.private_cards[1].len())
            .map(|i| 2000.0 + i as f32)
            .collect();
        let pbs = turn_root_pbs(&game, &node, &oop_reach, &ip_reach);
        assert_eq!(pbs.len(), PBS_INPUT_DIM);
        let board = &pbs[2652..2912];
        for (slot, card) in game.card_config.flop.iter().enumerate() {
            let row = &board[slot * 52..(slot + 1) * 52];
            assert_eq!(row[card.index() as usize], 1.0);
            assert_eq!(row.iter().filter(|&&v| v != 0.0).count(), 1);
        }
        let turn_row = &board[3 * 52..4 * 52];
        assert_eq!(turn_row[turn.index() as usize], 1.0);
        assert_eq!(turn_row.iter().filter(|&&v| v != 0.0).count(), 1);
        assert!(board[4 * 52..5 * 52].iter().all(|&v| v == 0.0));
        assert_eq!(&pbs[2912..2915], &[0.0, 1.0, 0.0]);
        for (i, &(a, b)) in game.private_cards[0].iter().enumerate() {
            let k = combo_index(HoleCards::new(a, b).unwrap());
            assert_eq!(
                pbs[k],
                if a == turn || b == turn {
                    0.0
                } else {
                    oop_reach[i]
                }
            );
        }
        for (i, &(a, b)) in game.private_cards[1].iter().enumerate() {
            let k = combo_index(HoleCards::new(a, b).unwrap());
            assert_eq!(
                pbs[NUM_COMBOS + k],
                if a == turn || b == turn {
                    0.0
                } else {
                    ip_reach[i]
                }
            );
        }
        let mut out = CfvOutput {
            cfv_oop: vec![0.0; NUM_COMBOS],
            cfv_ip: vec![0.0; NUM_COMBOS],
        };
        for (k, v) in out.cfv_oop.iter_mut().enumerate() {
            *v = 3000.0 + k as f32;
        }
        for (k, v) in out.cfv_ip.iter_mut().enumerate() {
            *v = 7000.0 + k as f32;
        }
        let expected_pot = 160.0f32;
        assert_eq!(turn_root_pot(&game, &node), expected_pot);
        let mut gathered = vec![f32::NAN; game.private_cards[0].len()];
        gather_turn_boundary_cfv_into(
            &mut gathered,
            &out,
            PLAYER_OOP as usize,
            &node,
            expected_pot,
            &game,
        );
        for (i, &(a, b)) in game.private_cards[0].iter().enumerate() {
            let k = combo_index(HoleCards::new(a, b).unwrap());
            assert_eq!(
                gathered[i],
                if a == turn || b == turn {
                    0.0
                } else {
                    (3000.0 + k as f32) * expected_pot
                }
            );
        }
        let mut gathered_ip = vec![f32::NAN; game.private_cards[1].len()];
        gather_turn_boundary_cfv_into(
            &mut gathered_ip,
            &out,
            PLAYER_IP as usize,
            &node,
            expected_pot,
            &game,
        );
        for (i, &(a, b)) in game.private_cards[1].iter().enumerate() {
            let k = combo_index(HoleCards::new(a, b).unwrap());
            assert_eq!(
                gathered_ip[i],
                if a == turn || b == turn {
                    0.0
                } else {
                    (7000.0 + k as f32) * expected_pot
                }
            );
        }
    }

    #[test]
    fn tb3_flop_runtime_routes_boundary_batches_by_street() {
        let turn_calls = Arc::new(AtomicUsize::new(0));
        let turn_batches = Arc::new(AtomicUsize::new(0));
        let river_calls = Arc::new(AtomicUsize::new(0));
        let river_batches = Arc::new(AtomicUsize::new(0));
        let turn_net = CountingNet {
            calls: turn_calls.clone(),
            batch_calls: turn_batches.clone(),
        };
        let river_net = CountingNet {
            calls: river_calls.clone(),
            batch_calls: river_batches.clone(),
        };

        let mut turn_only = tb3_e3_flop_game();
        ddls_run_iterations_flop(
            &mut turn_only,
            &turn_net,
            &river_net,
            &DdlsConfig {
                truncate_at_turn: true,
                truncate_at_river: false,
            },
            2,
        );
        assert!(turn_batches.load(Ordering::Relaxed) > 0);
        assert!(turn_calls.load(Ordering::Relaxed) > 0);
        assert_eq!(river_batches.load(Ordering::Relaxed), 0);
        assert_eq!(river_calls.load(Ordering::Relaxed), 0);
        assert!(turn_only
            .node_arena
            .iter()
            .flat_map(|n| n.strategy())
            .all(|v| v.is_finite()));

        let turn_calls = Arc::new(AtomicUsize::new(0));
        let turn_batches = Arc::new(AtomicUsize::new(0));
        let river_calls = Arc::new(AtomicUsize::new(0));
        let river_batches = Arc::new(AtomicUsize::new(0));
        let turn_net = CountingNet {
            calls: turn_calls.clone(),
            batch_calls: turn_batches.clone(),
        };
        let river_net = CountingNet {
            calls: river_calls.clone(),
            batch_calls: river_batches.clone(),
        };
        let avg_game = tb3_e3_flop_game();
        let d = avg_game.eval_data();
        let mut avg_result = vec![0.0; avg_game.private_cards[0].len()];
        let mut scratch = vec![Scratch::default(); avg_game.max_solve_depth + 1];
        let avg_cfg = DdlsConfig {
            truncate_at_turn: true,
            truncate_at_river: false,
        };
        ddls_avg_cfv_recursive(
            &mut avg_result,
            &avg_game,
            avg_game.root_index,
            PLAYER_OOP as usize,
            &avg_game.initial_weights[PLAYER_IP as usize],
            &avg_game.initial_weights[PLAYER_OOP as usize],
            &avg_game.initial_weights[PLAYER_IP as usize],
            &d,
            &avg_cfg,
            &turn_net,
            &river_net,
            &mut scratch,
        );
        assert!(turn_batches.load(Ordering::Relaxed) > 0);
        assert!(turn_calls.load(Ordering::Relaxed) > 0);
        assert_eq!(river_batches.load(Ordering::Relaxed), 0);
        assert_eq!(river_calls.load(Ordering::Relaxed), 0);
        assert!(avg_result.iter().all(|v| v.is_finite()));

        let turn_calls = Arc::new(AtomicUsize::new(0));
        let turn_batches = Arc::new(AtomicUsize::new(0));
        let river_calls = Arc::new(AtomicUsize::new(0));
        let river_batches = Arc::new(AtomicUsize::new(0));
        let turn_net = CountingNet {
            calls: turn_calls.clone(),
            batch_calls: turn_batches.clone(),
        };
        let river_net = CountingNet {
            calls: river_calls.clone(),
            batch_calls: river_batches.clone(),
        };
        let mut river_only = tb3_e3_flop_game();
        ddls_run_iterations_flop(
            &mut river_only,
            &turn_net,
            &river_net,
            &DdlsConfig {
                truncate_at_turn: false,
                truncate_at_river: true,
            },
            2,
        );
        assert_eq!(turn_batches.load(Ordering::Relaxed), 0);
        assert_eq!(turn_calls.load(Ordering::Relaxed), 0);
        assert!(river_batches.load(Ordering::Relaxed) > 0);
        assert!(river_calls.load(Ordering::Relaxed) > 0);
        assert!(river_only
            .node_arena
            .iter()
            .flat_map(|n| n.strategy())
            .all(|v| v.is_finite()));
    }

    #[test]
    fn tb4_truncated_flop_retains_only_turn_boundaries_and_reduces_memory() {
        let full = tb3_e3_flop_game();
        let full_nodes = full.node_arena.len();
        let full_memory = full.memory_usage();
        let truncated = tb4_e3_flop_truncated_game();
        let truncated_nodes = truncated.node_arena.len();
        let truncated_memory = truncated.memory_usage();
        assert!(truncated_nodes < full_nodes);
        assert!(truncated_memory < full_memory);
        let mut boundaries = 0usize;
        for node in &truncated.node_arena {
            if node.turn.is_some()
                && node.river.is_none()
                && matches!(node.prev_action, Action::Chance(_))
            {
                assert!(!node.is_terminal() && !node.is_chance());
                assert!(node.children.is_empty());
                assert_eq!(node.num_actions, 0);
                boundaries += 1;
            }
            assert!(
                node.river.is_none(),
                "truncated flop arena must contain no river node"
            );
        }
        assert!(boundaries > 0);
        eprintln!(
            "[TB-4] full nodes={full_nodes} truncated nodes={truncated_nodes} reduction={:.2}% full_mem={} truncated_mem={} reduction={:.2}%",
            100.0 * (full_nodes - truncated_nodes) as f64 / full_nodes as f64,
            full_memory,
            truncated_memory,
            100.0 * (full_memory - truncated_memory) as f64 / full_memory as f64,
        );
    }

    #[test]
    fn tb4_truncated_ddls_turn_net_runs_finite_and_full_apis_fail_fast() {
        let mut game = tb4_e3_flop_truncated_game();
        let calls = Arc::new(AtomicUsize::new(0));
        let batches = Arc::new(AtomicUsize::new(0));
        let net = CountingNet {
            calls: calls.clone(),
            batch_calls: batches.clone(),
        };
        ddls_run_iterations_flop(
            &mut game,
            &net,
            &net,
            &DdlsConfig {
                truncate_at_turn: true,
                truncate_at_river: false,
            },
            2,
        );
        assert!(calls.load(Ordering::Relaxed) > 0);
        assert!(batches.load(Ordering::Relaxed) > 0);
        assert!(game
            .node_arena
            .iter()
            .flat_map(|n| n.strategy())
            .all(|v| v.is_finite()));

        let mut full = tb3_e3_flop_game();
        assert!(std::panic::catch_unwind(AssertUnwindSafe(|| full.run_iterations(1))).is_ok());
        let mut truncated = tb4_e3_flop_truncated_game();
        assert!(
            std::panic::catch_unwind(AssertUnwindSafe(|| truncated.run_iterations(1))).is_err()
        );
        let panic = std::panic::catch_unwind(AssertUnwindSafe(|| truncated.solve_iteration(1)))
            .expect_err("truncated solve_iteration must fail fast");
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(
            message.contains("SlabGame::solve_iteration is unavailable on a turn-truncated arena"),
            "unexpected solve_iteration guard panic: {message}"
        );
        assert!(std::panic::catch_unwind(AssertUnwindSafe(|| truncated.finalize())).is_err());
        assert!(
            std::panic::catch_unwind(AssertUnwindSafe(|| truncated.compute_exploitability()))
                .is_err()
        );
        assert!(std::panic::catch_unwind(
            AssertUnwindSafe(|| truncated.expected_value_per_hand(0))
        )
        .is_err());
        assert!(std::panic::catch_unwind(AssertUnwindSafe(|| truncated.current_ev())).is_err());
        assert!(
            std::panic::catch_unwind(AssertUnwindSafe(|| truncated.expected_values(0))).is_err()
        );
        assert!(
            std::panic::catch_unwind(AssertUnwindSafe(|| truncated.reset_for_resolve())).is_err()
        );
        assert!(
            std::panic::catch_unwind(AssertUnwindSafe(|| ddls_run_iterations(
                &mut truncated,
                &ZeroNet,
                &DdlsConfig::default(),
                1
            )))
            .is_err()
        );
        let mut truncated = tb4_e3_flop_truncated_game();
        assert!(
            std::panic::catch_unwind(AssertUnwindSafe(|| ddls_run_iterations_flop(
                &mut truncated,
                &ZeroNet,
                &ZeroNet,
                &DdlsConfig::default(),
                1,
            )))
            .is_err()
        );
    }

    #[test]
    fn tb3_flop_river_only_blocks_turn_and_river_in_shared_helpers() {
        let game = tb3_e3_flop_game();
        let d = game.eval_data();
        let node = river_root_node(
            PLAYER_OOP,
            Action::Chance(Card::new(Rank::Ace, Suit::Hearts)),
            30,
        );
        let turn = node.turn.unwrap();
        let river = node.river.unwrap();
        let reach = vec![1.0f32; d.private_cards[PLAYER_OOP as usize].len()];
        let scattered = boundary_pbs_scattered(&game, &node, &reach, &reach, &d);
        for (i, &(a, b)) in d.private_cards[PLAYER_OOP as usize].iter().enumerate() {
            let combo = combo_index(HoleCards::new(a, b).unwrap());
            let expected = if a == turn || b == turn || a == river || b == river {
                0.0
            } else {
                1.0
            };
            assert_eq!(scattered[combo], expected, "PBS blocked mapping combo {i}");
        }
        let out = CfvOutput {
            cfv_oop: vec![7.0; NUM_COMBOS],
            cfv_ip: vec![11.0; NUM_COMBOS],
        };
        let mut gathered = vec![0.0; d.private_cards[PLAYER_OOP as usize].len()];
        gather_boundary_cfv_into(&mut gathered, &out, PLAYER_OOP as usize, &node, 1.0, &d);
        for (i, &(a, b)) in d.private_cards[PLAYER_OOP as usize].iter().enumerate() {
            assert_eq!(
                gathered[i],
                if a == turn || b == turn || a == river || b == river {
                    0.0
                } else {
                    7.0
                }
            );
        }
    }

    #[test]
    fn tb3_bootstrap_flop_routes_distinct_turn_and_river_nets() {
        let turn_calls = Arc::new(AtomicUsize::new(0));
        let river_calls = Arc::new(AtomicUsize::new(0));
        let turn_batches = Arc::new(AtomicUsize::new(0));
        let river_batches = Arc::new(AtomicUsize::new(0));
        let turn_net = CountingNet {
            calls: turn_calls.clone(),
            batch_calls: turn_batches.clone(),
        };
        let river_net = CountingNet {
            calls: river_calls.clone(),
            batch_calls: river_batches.clone(),
        };
        let game = tb3_e3_flop_game();
        let result = ddls_bootstrap_root_cfv_flop(
            &game,
            &turn_net,
            &river_net,
            &DdlsConfig {
                truncate_at_turn: true,
                truncate_at_river: false,
            },
            PLAYER_OOP as usize,
        );
        assert!(result.iter().all(|v| v.is_finite()));
        assert!(turn_calls.load(Ordering::Relaxed) > 0);
        assert_eq!(river_calls.load(Ordering::Relaxed), 0);
        assert_eq!(river_batches.load(Ordering::Relaxed), 0);

        let turn_calls = Arc::new(AtomicUsize::new(0));
        let river_calls = Arc::new(AtomicUsize::new(0));
        let turn_net = CountingNet {
            calls: turn_calls.clone(),
            batch_calls: Arc::new(AtomicUsize::new(0)),
        };
        let river_net = CountingNet {
            calls: river_calls.clone(),
            batch_calls: Arc::new(AtomicUsize::new(0)),
        };
        let game = tb3_e3_flop_game();
        let result = ddls_bootstrap_root_cfv_flop(
            &game,
            &turn_net,
            &river_net,
            &DdlsConfig {
                truncate_at_turn: false,
                truncate_at_river: true,
            },
            PLAYER_OOP as usize,
        );
        assert!(result.iter().all(|v| v.is_finite()));
        assert_eq!(turn_calls.load(Ordering::Relaxed), 0);
        assert!(river_calls.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn tb3_boundary_output_contract_panics_on_short() {
        let game = tiny_turn_game();
        let node = river_root_node(
            PLAYER_OOP,
            Action::Chance(Card::new(Rank::Ace, Suit::Hearts)),
            30,
        );
        let r_oop = game.initial_weights[PLAYER_OOP as usize].clone();
        let r_ip = game.initial_weights[PLAYER_IP as usize].clone();
        let d = game.eval_data();
        let calls = Arc::new(AtomicUsize::new(0));
        let panic = std::panic::catch_unwind(AssertUnwindSafe(|| {
            ddls_river_root_splice(
                &mut vec![0.0; game.private_cards[0].len()],
                &game,
                &node,
                0,
                &r_oop,
                &r_ip,
                &d,
                &MalformedNet {
                    nan: false,
                    short: true,
                    calls: calls.clone(),
                },
                false,
            )
        }));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        let msg = panic.unwrap_err();
        assert!(msg
            .downcast_ref::<String>()
            .is_some_and(|s| s.contains("river boundary: cfv_oop length")));
    }

    #[test]
    fn tb3_boundary_output_contract_panics_on_nan() {
        let game = tiny_turn_game();
        let node = river_root_node(
            PLAYER_OOP,
            Action::Chance(Card::new(Rank::Ace, Suit::Hearts)),
            30,
        );
        let r_oop = game.initial_weights[PLAYER_OOP as usize].clone();
        let r_ip = game.initial_weights[PLAYER_IP as usize].clone();
        let d = game.eval_data();
        let calls = Arc::new(AtomicUsize::new(0));
        let panic = std::panic::catch_unwind(AssertUnwindSafe(|| {
            ddls_river_root_splice(
                &mut vec![0.0; game.private_cards[0].len()],
                &game,
                &node,
                0,
                &r_oop,
                &r_ip,
                &d,
                &MalformedNet {
                    nan: true,
                    short: false,
                    calls: calls.clone(),
                },
                false,
            )
        }));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        let msg = panic.unwrap_err();
        assert!(msg
            .downcast_ref::<String>()
            .is_some_and(|s| s.contains("river boundary: cfv_oop contains NaN/Inf")));
    }

    #[test]
    fn public_pbs_rejects_mismatched_canonical_reach() {
        let game = tiny_turn_game();
        let node = river_root_node(
            PLAYER_OOP,
            Action::Chance(Card::new(Rank::Ace, Suit::Hearts)),
            0,
        );
        let bad = vec![1.0; NUM_COMBOS - 1];
        let panic =
            std::panic::catch_unwind(AssertUnwindSafe(|| river_root_pbs(&game, &node, &bad, &bad)));
        let msg = panic.unwrap_err();
        assert!(msg
            .downcast_ref::<String>()
            .is_some_and(|s| s.contains("river_root_pbs OOP reach length")));
    }

    #[test]
    fn cfvnet_river_boundary_applies_pot() {
        let game = tiny_turn_game(); // starting_pot=100
        let r = vec![0.25f32; NUM_COMBOS];
        // amount=30 → river-root pot = 100 + 2×30 = 160。ConstNet(0.01) pot-norm → ×160 = 1.6 chip-unit。
        let node = river_root_node(
            PLAYER_OOP,
            Action::Chance(Card::new(Rank::Ace, Suit::Hearts)),
            30,
        );

        let pbs = river_root_pbs(&game, &node, &r, &r);
        assert_eq!(
            pbs.len(),
            PBS_INPUT_DIM,
            "river-root PBS 須 {PBS_INPUT_DIM} 維(5 牌 river)"
        );

        let out = cfvnet_river_boundary(&game, &node, &r, &r, &ConstNet(0.01));
        assert!(out.is_well_formed());
        let expect = 0.01f32 * 160.0; // ×pot 還原
                                      // 驗**全 1326 欄**皆 ×pot(ConstNet 均勻 → 每欄應 == expect;防未來只縮一段 index 的退化)。
        assert!(
            out.cfv_oop.iter().all(|&v| (v - expect).abs() < 1e-4),
            "OOP 全欄應 ×pot={expect};首欄={}",
            out.cfv_oop[0]
        );
        assert!(
            out.cfv_ip.iter().all(|&v| (v - expect).abs() < 1e-4),
            "IP 全欄應 ×pot={expect};首欄={}",
            out.cfv_ip[0]
        );
    }

    /// 走樹評估骨架:truncate_at_river=true → river-root 命中且 **river 下注子樹完全不進入**(截斷不變量);
    /// truncate 關 → 0 邊界、走完整 river 子樹(invariant 計數 > 0)。
    #[test]
    fn ddls_walk_truncates_at_river_root() {
        let game = tiny_turn_game();
        let r = vec![0.25f32; NUM_COMBOS];

        let on = DdlsConfig {
            truncate_at_turn: false,
            truncate_at_river: true,
        };
        let s = ddls_walk_eval(&game, &ZeroNet, &on, &r, &r);
        assert!(s.river_boundaries > 0, "turn 樹應 ≥1 river-root 截斷");
        assert_eq!(
            s.river_subtree_entries, 0,
            "截斷不變量:river 下注子樹完全不進入"
        );
        assert!(s.chance_nodes > 0, "turn 樹含 ≥1 river chance 節點");
        assert!(s.decision_nodes > 0, "turn 街決策節點 > 0");

        let off = DdlsConfig::default();
        let s2 = ddls_walk_eval(&game, &ZeroNet, &off, &r, &r);
        assert_eq!(s2.river_boundaries, 0, "不截 → 0 邊界");
        assert!(s2.terminals > 0, "不截 → 走到終端 showdown");
        // 結構性下界(抗樹生成變動):on-config 每個 river-root 邊界都是非終端決策節點 →
        //   off-config 必被穿越並計數,且 off 另含 river 內較深決策節點 → entries ≥ boundaries > 0。
        assert!(
            s2.river_subtree_entries >= s.river_boundaries && s.river_boundaries > 0,
            "不截 → river 穿越數({})應 ≥ 截斷邊界數({})",
            s2.river_subtree_entries,
            s.river_boundaries
        );
    }

    /// **TB-1 逐位元 gate**:`ddls_run_iterations`(截斷**關**)必須與 oracle `run_iterations` 對**所有節點**的
    /// 累積 regrets/strategy **逐位元相等** —— 證 `ddls_recursive` 是 `solve_recursive` 的忠實鏡像
    /// (序列 chance、無鎖無壓縮路徑、forward-reach 側計算皆不擾動數值)。
    #[test]
    fn tb1_ddls_bit_identical_to_oracle_when_no_truncation() {
        let n_iters = 32u32;
        let mut g_oracle = tiny_turn_game();
        let mut g_ddls = tiny_turn_game();

        g_oracle.run_iterations(n_iters);
        ddls_run_iterations(&mut g_ddls, &ZeroNet, &DdlsConfig::default(), n_iters);

        assert_eq!(
            g_oracle.node_arena.len(),
            g_ddls.node_arena.len(),
            "節點數須相同"
        );
        let mut checked = 0usize;
        for (i, (no, nd)) in g_oracle
            .node_arena
            .iter()
            .zip(g_ddls.node_arena.iter())
            .enumerate()
        {
            let (ro, rd) = (no.regrets(), nd.regrets());
            assert_eq!(ro.len(), rd.len(), "節點 {i} regrets 長度不符");
            for (h, (a, b)) in ro.iter().zip(rd.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "節點 {i} regrets[{h}] 非逐位元相等:{a} vs {b}"
                );
            }
            let (so, sd) = (no.strategy(), nd.strategy());
            assert_eq!(so.len(), sd.len(), "節點 {i} strategy 長度不符");
            for (h, (a, b)) in so.iter().zip(sd.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "節點 {i} strategy[{h}] 非逐位元相等:{a} vs {b}"
                );
            }
            checked += 1;
        }
        assert!(checked > 0, "應比對 ≥1 節點");
    }

    /// turn 樹但 **OOP 與 IP range 手數不對稱**(AA=6 手 vs KK+,AQs+,KQs=多手)。
    /// M-B2c TB-1-flop: DDLS with both truncations disabled must match the
    /// existing e3 flop-initial shape element-for-element.
    #[test]
    fn tb1_flop_ddls_bit_identical_to_oracle_when_no_truncation() {
        fn e3_flop_game() -> SlabGame {
            let card_config = CardConfig {
                range: [
                    "QQ,99,AQs,KQs".parse::<Range>().unwrap(),
                    "QQ,99,AQs,KQs".parse::<Range>().unwrap(),
                ],
                flop: [
                    Card::new(Rank::Queen, Suit::Hearts),
                    Card::new(Rank::Eight, Suit::Diamonds),
                    Card::new(Rank::Three, Suit::Clubs),
                ],
                turn: None,
                river: None,
            };
            let bet = BetSizeOptions::try_from(("75%", "")).unwrap();
            let config = TreeConfig {
                initial_state: BoardState::Flop,
                starting_pot: 60,
                effective_stack: 200,
                rake_rate: 0.0,
                rake_cap: 0.0,
                flop_bet_sizes: [bet.clone(), bet.clone()],
                turn_bet_sizes: [bet.clone(), bet.clone()],
                river_bet_sizes: [bet.clone(), bet.clone()],
                turn_donk_sizes: None,
                river_donk_sizes: None,
                add_allin_threshold: 0.0,
                force_allin_threshold: 0.0,
                merging_threshold: 0.1,
            };
            SlabGame::new(card_config, ActionTree::new(config).unwrap()).unwrap()
        }

        let n_iters = 16u32;
        let mut g_oracle = e3_flop_game();
        let mut g_ddls = e3_flop_game();
        let mut g_flop_api = e3_flop_game();
        let cfg = DdlsConfig {
            truncate_at_turn: false,
            truncate_at_river: false,
        };

        g_oracle.run_iterations(n_iters);
        ddls_run_iterations(&mut g_ddls, &ZeroNet, &cfg, n_iters);
        ddls_run_iterations_flop(&mut g_flop_api, &ZeroNet, &ZeroNet, &cfg, n_iters);

        assert_eq!(g_oracle.node_arena.len(), g_ddls.node_arena.len());
        for (i, (oracle, ddls)) in g_oracle
            .node_arena
            .iter()
            .zip(&g_ddls.node_arena)
            .enumerate()
        {
            assert_eq!(
                oracle.regrets().len(),
                ddls.regrets().len(),
                "node {i} regrets shape"
            );
            assert_eq!(
                oracle.strategy().len(),
                ddls.strategy().len(),
                "node {i} strategy shape"
            );
            for (j, (a, b)) in oracle.regrets().iter().zip(ddls.regrets()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "node {i} regrets[{j}]");
            }
            for (j, (a, b)) in oracle.strategy().iter().zip(ddls.strategy()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "node {i} strategy[{j}]");
            }
        }
        assert_eq!(g_oracle.node_arena.len(), g_flop_api.node_arena.len());
        for (oracle, dual) in g_oracle.node_arena.iter().zip(&g_flop_api.node_arena) {
            assert_eq!(oracle.regrets().len(), dual.regrets().len());
            assert_eq!(oracle.strategy().len(), dual.strategy().len());
            for (a, b) in oracle.regrets().iter().zip(dual.regrets()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            for (a, b) in oracle.strategy().iter().zip(dual.strategy()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    fn asym_turn_game() -> SlabGame {
        let card_config = CardConfig {
            range: [
                "AA".parse::<Range>().unwrap(),
                "KK+,AQs+,KQs".parse::<Range>().unwrap(),
            ],
            flop: [
                Card::new(Rank::Ten, Suit::Diamonds),
                Card::new(Rank::Nine, Suit::Diamonds),
                Card::new(Rank::Six, Suit::Hearts),
            ],
            turn: Some(Card::new(Rank::Queen, Suit::Clubs)),
            river: None,
        };
        let bet = BetSizeOptions::try_from(("60%, a", "2.5x")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::Turn,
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
        SlabGame::new(card_config, ActionTree::new(config).unwrap()).unwrap()
    }

    /// **TB-1 不對稱 range 回歸 gate(防 opponent 分支 num_hands/row_size 混用)**:OOP 與 IP 手數不同時,
    /// `ddls_recursive` 對手分支若誤用 num_hands 迭代 forward reach,IP-hero pass 會在 OOP 對手節點越界 panic
    /// (num_hands>row_size)或截斷 reach。此測以不對稱 range 跑無截斷 `ddls_run_iterations`,並驗與 oracle
    /// **逐位元相等** —— 修正前必 panic / 不等,修正後通過。
    #[test]
    fn tb1_asym_ranges_ddls_bit_identical_to_oracle() {
        let n_iters = 16u32;
        let mut g_oracle = asym_turn_game();
        let mut g_ddls = asym_turn_game();
        // 前提:兩玩家手數確實不同(否則此測無意義)。
        assert_ne!(
            g_ddls.private_cards[PLAYER_OOP as usize].len(),
            g_ddls.private_cards[PLAYER_IP as usize].len(),
            "此回歸測試需 OOP/IP 手數不對稱"
        );
        g_oracle.run_iterations(n_iters);
        ddls_run_iterations(&mut g_ddls, &ZeroNet, &DdlsConfig::default(), n_iters);
        for (i, (no, nd)) in g_oracle
            .node_arena
            .iter()
            .zip(g_ddls.node_arena.iter())
            .enumerate()
        {
            for (h, (a, b)) in no.regrets().iter().zip(nd.regrets().iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "節點 {i} regrets[{h}] 非逐位元相等"
                );
            }
            for (h, (a, b)) in no.strategy().iter().zip(nd.strategy().iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "節點 {i} strategy[{h}] 非逐位元相等"
                );
            }
        }
    }

    /// **TB-B2 forward-reach 探針**:截斷**開**時,river-root 邊界餵 NN 的 OOP reach 必為 forward reach
    /// (= range × ∏ 自身策略 σ,river-blocked→0),**非** ②a 佔位的原樣 range。捕捉式 net 抓每個邊界 PBS 的
    /// reach 區段(`slab-nn` 佈局:OOP reach = `pbs[0..NUM_COMBOS]`,verbatim 無正規化),斷言:
    /// (a) 至少一邊界 reach-sum **嚴格 < range-sum** → 證 ×σ 已乘入(②a 原樣傳遞 == range → 此斷言失敗 = 判別點);
    /// (b) 全部邊界 reach-sum **∈ [0, range-sum]** → reach 單調不超 range(σ≤1 + river 阻擋只會縮小)。
    /// 1 迭代即足:player=0 pass 全節點 regrets=0 → 均勻 σ,turn-root(≥2 動作)的 ∏σ ≤ ½ → 嚴格縮小。
    #[test]
    fn tb_b2_forward_reach_multiplied_at_river_boundary() {
        use std::sync::Mutex;
        // 捕捉式 net:記錄每次邊界 PBS 的 OOP reach 區段加總(CfvNet: Send+Sync → 用 Mutex,非 RefCell)。
        struct CaptureNet {
            oop_sums: Mutex<Vec<f32>>,
        }
        impl CfvNet for CaptureNet {
            fn boundary_cfv(&self, pbs: &[f32]) -> CfvOutput {
                assert_eq!(pbs.len(), PBS_INPUT_DIM, "PBS 維度");
                let oop_sum: f32 = pbs[0..NUM_COMBOS].iter().sum();
                self.oop_sums.lock().unwrap().push(oop_sum);
                CfvOutput {
                    cfv_oop: vec![0.0; NUM_COMBOS],
                    cfv_ip: vec![0.0; NUM_COMBOS],
                }
            }
        }

        let mut game = tiny_turn_game();
        let range_sum: f32 = game.initial_weights[PLAYER_OOP as usize].iter().sum();
        assert!(range_sum > 0.0, "OOP range 非空");

        let net = CaptureNet {
            oop_sums: Mutex::new(Vec::new()),
        };
        let cfg = DdlsConfig {
            truncate_at_turn: false,
            truncate_at_river: true,
        };
        ddls_run_iterations(&mut game, &net, &cfg, 1);

        let sums = net.oop_sums.lock().unwrap().clone();
        assert!(
            !sums.is_empty(),
            "truncate_at_river 的 turn 樹至少命中 1 個 river-root 邊界"
        );
        let eps = 1e-3 * range_sum.max(1.0);
        // (a) ×σ 已乘入:至少一邊界嚴格 < range(②a 佔位會 == range → 失敗)。
        assert!(
            sums.iter().any(|&s| s < range_sum - eps),
            "無邊界 reach-sum < range-sum {range_sum} → ×σ 未乘入(疑回退 ②a):{sums:?}"
        );
        // (b) reach ∈ [0, range](σ≤1 + 阻擋單調縮小)。
        for (i, &s) in sums.iter().enumerate() {
            assert!(s >= 0.0, "邊界 {i} reach-sum 須非負:{s}");
            assert!(
                s <= range_sum + eps,
                "邊界 {i} reach-sum {s} 不應超 range-sum {range_sum}"
            );
        }
    }

    /// **TB-2 鎖定生效 gate(快,ZeroNet 免 NN)**:防「鎖定沒套用 → reset+重解退化成精確解 = 假 GO」。
    /// 證 [`lock_turn_decision_nodes`] 在 DDLS 解後鎖到 **≥1 turn 決策節點**,且鎖到的**全是** turn 決策
    /// 節點(`!terminal && !chance && river.is_none()`)—— river-root 及更深(`river.is_some()`)不鎖。
    #[test]
    fn tb_b2_lock_turn_nodes_applies() {
        let mut g = tiny_turn_game();
        let cfg = DdlsConfig {
            truncate_at_turn: false,
            truncate_at_river: true,
        };
        assert_eq!(g.locked_node_count(), 0, "解前無鎖");
        ddls_run_iterations(&mut g, &ZeroNet, &cfg, 16);
        lock_turn_decision_nodes(&mut g);
        let n_locked = g.locked_node_count();
        assert!(
            n_locked > 0,
            "lock_turn_decision_nodes 須鎖 ≥1 turn 決策節點(否則 TB-2 退化成精確解)"
        );
        // 鎖到的全是 turn 決策節點;river-root 及更深不可鎖。
        for idx in 0..g.node_arena.len() {
            if g.locked_nodes.get(idx).copied().unwrap_or(false) {
                let n = &g.node_arena[idx];
                assert!(
                    !n.is_terminal() && !n.is_chance() && n.river.is_none(),
                    "鎖定節點 {idx} 須為 turn 決策節點(非 chance/terminal、river 未發)"
                );
            }
        }
    }

    /// **④ onnx 端到端 smoke(`#[ignore]`,需 NN checkpoint)**:`SLAB_CFVNET_ONNX=<…cfvnet.onnx>` 載真
    /// `OnnxCfvNet` → 接 river DDLS 邊界跑 `ddls_run_iterations`(turn 樹、`truncate_at_river`)→ finalize,
    /// 斷言 root 平均策略**全有限**(真 net 穿線無 NaN/inf)。⚠️ 印出的 `compute_exploitability` 是
    /// **full-arena**(含未解 river 子樹 = 均勻)→ **非 TB-2 指標**;真 TB-2 截斷感知量測見 ⑤。
    #[cfg(feature = "inference")]
    #[test]
    #[ignore = "需 NN checkpoint:設 SLAB_CFVNET_ONNX=<path/cfvnet_1m.onnx> 再 --ignored"]
    fn tb_b2_onnx_net_runs_through_ddls() {
        let path = match onnx_path_from_env() {
            Some(p) => p,
            None => {
                eprintln!("[TB-B2 smoke] 跳過:未設 SLAB_CFVNET_ONNX");
                return;
            }
        };
        let net = slab_nn::OnnxCfvNet::from_file(&path).expect("載入 cfvnet onnx");
        let mut game = tiny_turn_game();
        let cfg = DdlsConfig {
            truncate_at_turn: false,
            truncate_at_river: true,
        };
        ddls_run_iterations(&mut game, &net, &cfg, 64);
        game.finalize();
        let strat = game.root_average_strategy();
        assert!(!strat.is_empty(), "root 平均策略非空");
        assert!(
            strat.iter().all(|x| x.is_finite()),
            "root 平均策略須全有限(真 net 無 NaN/inf)"
        );
        let full_arena_expl = game.compute_exploitability();
        assert!(
            full_arena_expl.is_finite(),
            "full-arena exploitability 須有限"
        );
        eprintln!(
            "[TB-B2 smoke] onnx={path} root_strat_len={} full-arena-expl(非 TB-2 指標)={full_arena_expl:.4}",
            strat.len()
        );
    }

    /// **⑤ TB-2 權威量測(`#[ignore]`,需 NN checkpoint)**:(B) 鎖 DDLS turn 平均策略 + river 精確重解
    /// + 全樹可剝削度,對使用者「對精確解的可剝削度」裁決。印 `expl_exact`(精確全解地板)、`expl_ddls`
    /// (σ̄_ddls(turn)+精確 river)、NN-gap、go/no-go(≤ 2% pot)。⚠️ `tiny_turn_game` 用固定 range,對
    /// 隨機-range 訓練的 net 屬 **OOD** → 數字反映「NN 品質 + OOD + trunk 迭代數」綜合,非純 NN 上限。
    #[cfg(feature = "inference")]
    #[test]
    #[ignore = "需 NN checkpoint:設 SLAB_CFVNET_ONNX=<path/cfvnet_1m.onnx> 再 --ignored"]
    fn tb_b2_locked_resolve_exploitability() {
        let path = match onnx_path_from_env() {
            Some(p) => p,
            None => {
                eprintln!("[TB-2] 跳過:未設 SLAB_CFVNET_ONNX");
                return;
            }
        };
        let net = slab_nn::OnnxCfvNet::from_file(&path).expect("載入 cfvnet onnx");
        let cfg = DdlsConfig {
            truncate_at_turn: false,
            truncate_at_river: true,
        };
        let pot = 100.0f32; // tiny_turn_game starting_pot

        // 基準:全樹精確解的可剝削度(收斂地板;DDLS 應 ≥ 此)。
        let mut exact = tiny_turn_game();
        exact.run_iterations(1500);
        exact.finalize();
        let expl_exact = exact.compute_exploitability();

        // DDLS(NN 邊界)→ 鎖 turn → 精確重解 river → 無約束全樹可剝削度。
        let mut g = tiny_turn_game();
        let tb2 = ddls_tb2_locked_resolve_exploitability_detail(&mut g, &net, &cfg, 300, 1000);
        let expl_ddls = tb2.unconstrained;

        // 防假 GO:鎖定須生效(否則退化成精確重解)+ 量 σ̄_ddls vs σ̄_exact 差異。
        // L1≈0 = 可疑(鎖失敗 / NN 完美再現精確解);L1>0 + expl 低 = 真結果(NN 導引 turn 仍近最優)。
        let locked = g.locked_node_count();
        assert!(
            locked > 0,
            "TB-2 鎖定須生效(locked_node_count>0);否則退化成精確重解 = 假 GO"
        );
        let (s_ddls, s_exact) = (g.root_average_strategy(), exact.root_average_strategy());
        let root_l1: f32 = s_ddls
            .iter()
            .zip(&s_exact)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / s_ddls.len().max(1) as f32;

        let pct_ddls = 100.0 * expl_ddls / pot;
        let pct_locked = 100.0 * tb2.locked_residual / pot;
        let pct_exact = 100.0 * expl_exact / pot;
        let pct_gap = 100.0 * (expl_ddls - expl_exact) / pot;
        eprintln!(
            "[TB-2] pot={pot} expl_exact={expl_exact:.4}({pct_exact:.3}%) \
             expl_ddls={expl_ddls:.4}({pct_ddls:.3}%) locked_res={:.4}({pct_locked:.3}%) NN-gap={pct_gap:.3}%",
            tb2.locked_residual
        );
        eprintln!(
            "[TB-2] locked_turn_nodes={locked} root-strat-L1(σ̄_ddls vs σ̄_exact)={root_l1:.5} \
             (≈0 ⇒ 鎖失敗或 NN 完美再現;>0 + 低 expl ⇒ 真:NN 導引 turn 仍近最優)"
        );
        eprintln!(
            "[TB-2] go/no-go(≤2% pot):{}",
            if pct_ddls <= 2.0 {
                "GO"
            } else {
                "NO-GO(NN 誤差過高 / range OOD / trunk 迭代不足)"
            }
        );
        assert!(
            expl_ddls.is_finite() && expl_ddls >= 0.0,
            "expl_ddls 須有限非負"
        );
    }

    /// **深 turn 樹建構器**(TB-3 de-risk 用):高 SPR + 多 bet size(turn `33%,75%,a` + `2.5x`)
    /// → turn 決策節點數量級↑、流形不再退化。`flop`/`turn`/`oop`/`ip`/`stack` 參數化以掃多 spot。
    fn deep_turn_game(oop: &str, ip: &str, flop: [Card; 3], turn: Card, stack: i32) -> SlabGame {
        let card_config = CardConfig {
            range: [oop.parse::<Range>().unwrap(), ip.parse::<Range>().unwrap()],
            flop,
            turn: Some(turn),
            river: None,
        };
        let turn_bet = BetSizeOptions::try_from(("33%, 75%, a", "2.5x")).unwrap();
        let river_bet = BetSizeOptions::try_from(("50%, a", "2.5x")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::Turn,
            starting_pot: 100,
            effective_stack: stack,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: Default::default(),
            turn_bet_sizes: [turn_bet.clone(), turn_bet.clone()],
            river_bet_sizes: [river_bet.clone(), river_bet.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        };
        SlabGame::new(card_config, ActionTree::new(config).unwrap()).unwrap()
    }

    /// 4 個風格不同的深 turn spot(濕連張 / 乾 A 高張 / 中張順面 / 極化乾面),
    /// 避免從單盤面或固定 range 形狀妄下定論。
    fn deep_turn_spots() -> Vec<(&'static str, SlabGame)> {
        use Rank::*;
        use Suit::*;
        let c = |r, s| Card::new(r, s);
        vec![
            (
                "A:Td9d6h-Qc",
                deep_turn_game(
                    "QQ+,AKs,AQs",
                    "KK+,AQs+,KQs,AKo",
                    [c(Ten, Diamonds), c(Nine, Diamonds), c(Six, Hearts)],
                    c(Queen, Clubs),
                    700,
                ),
            ),
            (
                "B:As7c2d-Kh(乾)",
                deep_turn_game(
                    "AA,KK,AKs,AKo,77",
                    "QQ-99,AQs,AJs,KQs",
                    [c(Ace, Spades), c(Seven, Clubs), c(Two, Diamonds)],
                    c(King, Hearts),
                    500,
                ),
            ),
            (
                "C:8h7h6s-2c(順面)",
                deep_turn_game(
                    "99-77,T9s,JTs,AKs",
                    "TT+,A9s+,98s,87s",
                    [c(Eight, Hearts), c(Seven, Hearts), c(Six, Spades)],
                    c(Two, Clubs),
                    800,
                ),
            ),
            (
                "D:Kd8c3h-7s(極化)",
                deep_turn_game(
                    "AA,KK,88,33,AKs,AKo,A5s-A4s,65s,54s",
                    "QQ-JJ,KQs,QJs,JTs,T9s,A5s-A2s,76s,65s",
                    [c(King, Diamonds), c(Eight, Clubs), c(Three, Hearts)],
                    c(Seven, Spades),
                    650,
                ),
            ),
        ]
    }

    /// **TB-3 de-risk 探針(步驟 1,`docs/TB-4-design-spike.md` §3.3)**:在 **3 個深 turn spot** 上跑
    /// 與 TB-2 相同的 locked-resolve harness,印 `expl_exact / expl_ddls / gap / L1 / 鎖定節點數`。
    /// **判讀**:跨兩個品質不同的 net(random-range rmse 0.68 vs in-dist 0.107)分別跑,
    /// 看 `expl_ddls−expl_exact` 與 `L1` 是否**隨網路品質分離**(深樹解飽和 ⇒ TB-4 有鑑別力);
    /// 若兩 net 在所有 spot 仍貼地板 ⇒ turn-initial 深度不足、需 flop-initial(M-B2 turn-splice,大工程)。
    /// 只**印診斷不 assert 門檻**(de-risk 性質;裁決靠跨 net × 多 spot 比對)。
    #[cfg(feature = "inference")]
    #[test]
    #[ignore = "TB-3 de-risk:設 SLAB_CFVNET_ONNX=<path/cfvnet.onnx> 再 --ignored --nocapture"]
    fn tb3_deep_turn_desaturation_probe() {
        let path = match onnx_path_from_env() {
            Some(p) => p,
            None => {
                eprintln!("[TB-3] 跳過:未設 SLAB_CFVNET_ONNX");
                return;
            }
        };
        let net = slab_nn::OnnxCfvNet::from_file(&path).expect("載入 cfvnet onnx");
        let cfg = DdlsConfig {
            truncate_at_turn: false,
            truncate_at_river: true,
        };
        let pot = 100.0f32;
        eprintln!("[TB-3] net={path}");
        for (label, _) in deep_turn_spots() {
            // 各 spot 各自建兩份(exact 基線 + ddls),避免狀態污染。
            let spots = deep_turn_spots();
            let mut exact = spots.into_iter().find(|(l, _)| *l == label).unwrap().1;
            let n_nodes = exact.node_arena.len();
            exact.run_iterations(1500);
            exact.finalize();
            let expl_exact = exact.compute_exploitability();

            let mut g = deep_turn_spots()
                .into_iter()
                .find(|(l, _)| *l == label)
                .unwrap()
                .1;
            let expl_ddls = ddls_tb2_locked_resolve_exploitability(&mut g, &net, &cfg, 300, 1000);

            let locked = g.locked_node_count();
            assert!(locked > 0, "TB-3 鎖定須生效");
            let (s_ddls, s_exact) = (g.root_average_strategy(), exact.root_average_strategy());
            let root_l1: f32 = s_ddls
                .iter()
                .zip(&s_exact)
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / s_ddls.len().max(1) as f32;

            let pct_ddls = 100.0 * expl_ddls / pot;
            let pct_gap = 100.0 * (expl_ddls - expl_exact) / pot;
            eprintln!(
                "[TB-3] spot={label} nodes={n_nodes} locked={locked} \
                 expl_exact={expl_exact:.4} expl_ddls={expl_ddls:.4}({pct_ddls:.3}%) \
                 gap={pct_gap:.3}% L1={root_l1:.4}"
            );
            assert!(expl_ddls.is_finite() && expl_ddls >= 0.0);
        }
        eprintln!(
            "[TB-3] 判讀:跨 net(0.68 vs 0.107)比 gap/L1 — 隨品質下降⇒深樹解飽和、TB-4 有鑑別力;\
             所有 spot 兩 net 都貼地板⇒turn-initial 深度不足、需 flop-initial(M-B2)"
        );
    }

    /// 相對 RMSE(value 空間):RMSE(pred,truth) / std(truth)。尺度無關,與 NN 訓練的相對 RMSE 同義。
    #[cfg(feature = "inference")]
    fn rel_rmse_value(pred: &[f32], truth: &[f32]) -> f32 {
        let n = truth.len().max(1) as f32;
        let mean = truth.iter().sum::<f32>() / n;
        let std = (truth.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n).sqrt();
        let mse = pred
            .iter()
            .zip(truth)
            .map(|(p, t)| (p - t) * (p - t))
            .sum::<f32>()
            / n;
        mse.sqrt() / std.max(1e-12)
    }

    /// S1 同權重診斷:拆出絕對誤差、S1 分母、純尺度校正後殘差與相關性。
    #[cfg(feature = "inference")]
    struct WeightedBoundaryDiag {
        s1: f32,
        rmse: f32,
        truth_std: f32,
        alpha: f32,
        scaled_s1: f32,
        corr: f32,
        pred_rms: f32,
        truth_rms: f32,
    }

    #[cfg(feature = "inference")]
    fn weighted_boundary_diag(pred: &[f32], truth: &[f32], w: &[f32]) -> WeightedBoundaryDiag {
        assert_eq!(pred.len(), truth.len(), "CFV 預測/真值長度須相同");
        assert_eq!(pred.len(), w.len(), "CFV/權重長度須相同");
        let sw = w.iter().sum::<f32>().max(1e-12);
        let (mut mp, mut mt) = (0.0f32, 0.0f32);
        for ((&p, &t), &wi) in pred.iter().zip(truth).zip(w) {
            mp += wi * p;
            mt += wi * t;
        }
        mp /= sw;
        mt /= sw;

        let (mut err_sq, mut truth_var, mut pred_var, mut cov, mut pred_sq, mut truth_sq, mut dot) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for ((&p, &t), &wi) in pred.iter().zip(truth).zip(w) {
            let (dp, dt) = (p - mp, t - mt);
            err_sq += wi * (p - t) * (p - t);
            truth_var += wi * dt * dt;
            pred_var += wi * dp * dp;
            cov += wi * dp * dt;
            pred_sq += wi * p * p;
            truth_sq += wi * t * t;
            dot += wi * p * t;
        }
        let rmse = (err_sq / sw).sqrt();
        let truth_std = (truth_var / sw).sqrt();
        let alpha = dot / pred_sq.max(1e-12);
        let scaled_rmse = (pred
            .iter()
            .zip(truth)
            .zip(w)
            .map(|((&p, &t), &wi)| wi * (alpha * p - t) * (alpha * p - t))
            .sum::<f32>()
            / sw)
            .sqrt();
        WeightedBoundaryDiag {
            s1: rmse / truth_std.max(1e-12),
            rmse,
            truth_std,
            alpha,
            scaled_s1: scaled_rmse / truth_std.max(1e-12),
            corr: cov / (pred_var.sqrt() * truth_var.sqrt()).max(1e-12),
            pred_rms: (pred_sq / sw).sqrt(),
            truth_rms: (truth_sq / sw).sqrt(),
        }
    }

    /// **E0 value-space de-risk 探針(M-B2 scoping spike §6 的修正版)**:設計書字面 E0(把 4 牌 turn-PBS
    /// 直接餵 river-net)是 **OOD-by-construction**(river-net 只見過 5 牌 board / street=River)→ 必給假
    /// NO-GO。改量 **TB-2 可剝削度的 value 對偶**:DDLS(NN river 邊界)解 turn → 鎖 turn 平均策略 → 精確
    /// 重解 river → 取 root per-hand CFV,對全樹精確解 root CFV 算 rel-RMSE。讀的都是**完全解出**的賽局
    /// (無未解 river 子樹、無 §M10 reach 歧義)。跨 in-dist(0.107)vs random(0.68)兩 net 跑:
    /// value rel-RMSE 隨 net 品質**分離** ⇒ NN 品質確實傳進 turn root value(M-B2 正訊號);
    /// 兩 net 都貼地板 ⇒ turn-initial 連 value 空間也飽和 ⇒ 無便宜 turn-initial 捷徑、真 de-risk 需 flop-initial。
    #[cfg(feature = "inference")]
    #[test]
    #[ignore = "E0 value de-risk:設 SLAB_CFVNET_ONNX=<path/cfvnet.onnx> 再 --ignored --nocapture"]
    fn e0_turn_root_value_rmse_probe() {
        let path = match onnx_path_from_env() {
            Some(p) => p,
            None => {
                eprintln!("[E0] 跳過:未設 SLAB_CFVNET_ONNX");
                return;
            }
        };
        let net = slab_nn::OnnxCfvNet::from_file(&path).expect("載入 cfvnet onnx");
        let cfg = DdlsConfig {
            truncate_at_turn: false,
            truncate_at_river: true,
        };
        eprintln!("[E0] net={path}");
        eprintln!(
            "[E0] 量:DDLS(NN river 邊界)turn 解→鎖 turn+精確重解 river 的 root per-hand CFV \
             vs 全樹精確解 root CFV 的 rel-RMSE(value 空間;TB-2 可剝削度的 value 對偶)"
        );
        for (label, _) in deep_turn_spots() {
            // exact 基線(全樹精確解)。
            let mut exact = deep_turn_spots()
                .into_iter()
                .find(|(l, _)| *l == label)
                .unwrap()
                .1;
            exact.run_iterations(1500);
            exact.finalize();
            let ev_exact: Vec<Vec<f32>> =
                (0..2).map(|p| exact.expected_value_per_hand(p)).collect();

            // DDLS(NN 邊界)→ 鎖 turn → 精確重解 river → root CFV(完全解出 → expected_value_per_hand 有效)。
            let mut g = deep_turn_spots()
                .into_iter()
                .find(|(l, _)| *l == label)
                .unwrap()
                .1;
            ddls_run_iterations(&mut g, &net, &cfg, 300);
            lock_turn_decision_nodes(&mut g);
            assert!(
                g.locked_node_count() > 0,
                "E0 鎖定須生效(否則退化成精確解 → 假地板)"
            );
            g.reset_for_resolve().expect("reset_for_resolve(非壓縮)");
            g.run_iterations(1000);
            g.finalize();
            let ev_ddls: Vec<Vec<f32>> = (0..2).map(|p| g.expected_value_per_hand(p)).collect();

            let r_oop = rel_rmse_value(&ev_ddls[0], &ev_exact[0]);
            let r_ip = rel_rmse_value(&ev_ddls[1], &ev_exact[1]);
            eprintln!(
                "[E0] spot={label} rel-RMSE(value): OOP={r_oop:.4} IP={r_ip:.4} avg={:.4}",
                0.5 * (r_oop + r_ip)
            );
        }
        eprintln!(
            "[E0] 判讀:跨 in-dist(0.107)vs random(0.68)兩 net 比 avg — 隨品質分離⇒NN 品質傳進 turn value、\
             M-B2 正訊號;兩 net 都貼地板⇒turn-initial value 空間亦飽和、無便宜捷徑、真 de-risk 須 flop-initial"
        );
    }

    /// **value pass 正確性 gate(M-B2c)**:`ddls_bootstrap_root_cfv` 在 **truncate 全關**(ZeroNet 永不
    /// 觸發)下,須等同 oracle `expected_value_per_hand`(同 = 平均策略全樹 root CFV)。隔離「value pass
    /// 寫對沒」與「邊界/metric 假象」。容差(非逐位元:chance 分支 oracle 走 rayon、本 pass 走序列,皆
    /// `chance_sum_with_iso` 固定序 f64 聚合 → 數值極近,允許 fp 末位差)。
    #[test]
    fn bootstrap_value_pass_untruncated_matches_oracle() {
        let mut g = tiny_turn_game();
        g.run_iterations(500);
        g.finalize();
        let off = DdlsConfig::default(); // truncate_at_turn=false, truncate_at_river=false
        let znet = ZeroNet;
        for p in 0..2 {
            let exact = g.expected_value_per_hand(p);
            let boot = ddls_bootstrap_root_cfv(&g, &znet, &off, p);
            assert_eq!(exact.len(), boot.len(), "長度須等");
            for (h, (a, b)) in exact.iter().zip(&boot).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-3 * (1.0 + a.abs()),
                    "value pass(truncate off)須等同 oracle:player={p} hand={h} exact={a} boot={b}"
                );
            }
        }
    }

    /// **E0b 乾淨 bootstrap de-risk(M-B2c 起手)= S1(river-net 邊界誤差)**:E0 的 value 數被 equilibrium
    /// 選擇(turn 策略不同)污染(rel-RMSE 3–50)。S1 改在**同一 σ̄_ddls turn 策略**下比兩種 river 邊界:
    /// `boot`(NN river,平均策略 value pass [`ddls_bootstrap_root_cfv`])vs `semi`(鎖同一 σ̄_ddls turn +
    /// **精確重解 river**)→ 差異純為 **river-net 當 turn-label 邊界的值誤差**(隔離 equilibrium 選擇)。
    /// **這是方案 A(精確標籤)vs 方案 B(bootstrap 標籤)的裁決數**:S1 小 ⇒ river-net 夠準 → 方案 B(~3週)
    /// 可行;S1 大 ⇒ 須方案 A(~8–10週)。跨 net 比:好網路(0.107)S1 應低於壞網路(0.68)。
    #[cfg(feature = "inference")]
    #[test]
    #[ignore = "E0b bootstrap de-risk:設 SLAB_CFVNET_ONNX=<path/cfvnet.onnx> 再 --ignored --nocapture"]
    fn e0b_bootstrap_river_net_boundary_error() {
        let path = match onnx_path_from_env() {
            Some(p) => p,
            None => {
                eprintln!("[E0b] 跳過:未設 SLAB_CFVNET_ONNX");
                return;
            }
        };
        let net = slab_nn::OnnxCfvNet::from_file(&path).expect("載入 cfvnet onnx");
        let cfg = DdlsConfig {
            truncate_at_turn: false,
            truncate_at_river: true,
        };
        eprintln!("[E0b] net={path}");
        eprintln!(
            "[E0b] 量 S1 = river-net 邊界誤差(同 σ̄_ddls turn 策略;NN river vs 精確重解 river 的 root CFV \
             rel-RMSE)→ 隔離 equilibrium 選擇,純測 river-net 當 turn-label 邊界夠不夠準(方案 B vs A 裁決數)"
        );
        for (label, _) in deep_turn_spots() {
            let mut g = deep_turn_spots()
                .into_iter()
                .find(|(l, _)| *l == label)
                .unwrap()
                .1;
            ddls_run_iterations(&mut g, &net, &cfg, 300);
            // bootstrap 標籤(NN river,平均策略)— 須在 lock/resolve 改動 game 之前讀。
            let boot: Vec<Vec<f32>> = (0..2)
                .map(|p| ddls_bootstrap_root_cfv(&g, &net, &cfg, p))
                .collect();
            // semi-exact:鎖同一 σ̄_ddls turn → 精確重解 river → root CFV(完全解出 → expected_value 有效)。
            lock_turn_decision_nodes(&mut g);
            assert!(g.locked_node_count() > 0, "E0b 鎖定須生效");
            g.reset_for_resolve().expect("reset_for_resolve(非壓縮)");
            g.run_iterations(1000);
            g.finalize();
            let semi: Vec<Vec<f32>> = (0..2).map(|p| g.expected_value_per_hand(p)).collect();

            // reach 權重 = root forward reach = 雙方 range(initial_weights;solve 不改)。零 reach/範圍外
            // 手牌 w≈0 → 不污染(NN 對其輸出未受約束、exact-river 正確歸零,unweighted 會被這些手灌爆)。
            let w_oop = g.initial_weights[0].clone();
            let w_ip = g.initial_weights[1].clone();
            let s_oop = rel_rmse_value(&boot[0], &semi[0]);
            let s_ip = rel_rmse_value(&boot[1], &semi[1]);
            let d_oop = weighted_boundary_diag(&boot[0], &semi[0], &w_oop);
            let d_ip = weighted_boundary_diag(&boot[1], &semi[1], &w_ip);
            let ws_oop = d_oop.s1;
            let ws_ip = d_ip.s1;
            eprintln!(
                "[E0b] spot={label} unweighted-avg={:.4} | reach-weighted S1: OOP={ws_oop:.4} \
                 IP={ws_ip:.4} avg={:.4}",
                0.5 * (s_oop + s_ip),
                0.5 * (ws_oop + ws_ip)
            );
            // 診斷:最佳純量 α(min‖α·boot − semi‖)校正後的殘差 rel-RMSE。
            // resid « 原值 ⇒ 純尺度錯位(NN 輸出整體 α× 偏掉,如 ×pot 基底錯 → 可修);resid 仍大 ⇒ 結構性 OOD。
            let scale_resid = |b: &[f32], s: &[f32]| -> (f32, f32) {
                let num: f32 = b.iter().zip(s).map(|(x, y)| x * y).sum();
                let den: f32 = b.iter().map(|x| x * x).sum::<f32>().max(1e-12);
                let alpha = num / den;
                let scaled: Vec<f32> = b.iter().map(|x| alpha * x).collect();
                (alpha, rel_rmse_value(&scaled, s))
            };
            let (a0, r0) = scale_resid(&boot[0], &semi[0]);
            let (a1, r1) = scale_resid(&boot[1], &semi[1]);
            let mag =
                |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
            // Pearson 相關:高 corr + α≈1 ⇒ 追得上(誤差是雜訊);低/負 corr ⇒ 結構性追不上(bug)。
            let corr = |b: &[f32], s: &[f32]| -> f32 {
                let n = b.len().max(1) as f32;
                let (mb, ms) = (b.iter().sum::<f32>() / n, s.iter().sum::<f32>() / n);
                let (mut cov, mut vb, mut vs) = (0.0f32, 0.0f32, 0.0f32);
                for (x, y) in b.iter().zip(s) {
                    cov += (x - mb) * (y - ms);
                    vb += (x - mb) * (x - mb);
                    vs += (y - ms) * (y - ms);
                }
                cov / (vb.sqrt() * vs.sqrt()).max(1e-12)
            };
            eprintln!(
                "[E0b]   診斷 OOP: α={a0:.3} resid={r0:.4} corr={:.3} rms(boot={:.3} semi={:.3}) | \
                 IP: α={a1:.3} resid={r1:.4} corr={:.3} rms(boot={:.3} semi={:.3})",
                corr(&boot[0], &semi[0]), mag(&boot[0]), mag(&semi[0]),
                corr(&boot[1], &semi[1]), mag(&boot[1]), mag(&semi[1])
            );
        }
        eprintln!(
            "[E0b] 判讀(看 reach-weighted avg):S1 小(<~0.3)⇒ river-net 當 turn-label 邊界夠準 → 方案 B\
             (bootstrap,~3週)可行;S1 大 ⇒ 須方案 A(精確 oracle 標籤,~8–10週)。跨 net:好網路 S1 應更低"
        );
    }

    /// **ReBeL Phase 0 de-risk 資料生成**：抽 N 個隨機 turn 賽局（隨機 board × 真實 range 池 × 隨機 SPR）
    /// → **精確解**（run_iterations+finalize）→ [`ddls_harvest_river_roots`] 收每個 river-root 的
    /// **on-distribution**(forward reach = range×∏σ̄_turn) 訓練對 → 寫 exporter 格式 `.bin/.json`。
    /// 訓此資料 + 跑 [`e0b_bootstrap_river_net_boundary_error`] 看 IP corr 是否轉正 = ReBeL 前提 go/no-go。
    /// 環境變數：`SLAB_PHASE0_GAMES`(預設 150)、`SLAB_PHASE0_ITERS`(預設 500)。
    #[ignore = "ReBeL Phase 0:設環境變數後 --ignored 生 data/river_train_ondist.{bin,json}"]
    #[test]
    fn phase0_harvest_ondist_river_data() {
        use rayon::prelude::*;
        use std::io::Write;
        // SplitMix64（小、決定性、per-game 獨立種子 → 與緒序無關）
        struct Sm(u64);
        impl Sm {
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
            fn f(&mut self) -> f64 {
                (self.next() >> 11) as f64 / (1u64 << 53) as f64
            }
        }
        let n_games: usize = std::env::var("SLAB_PHASE0_GAMES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(150);
        let iters: u32 = std::env::var("SLAB_PHASE0_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(500);
        // 真實 range 池（風格近 deep_turn_spots；保 test 與訓練同分佈）
        let ranges: &[(&str, &str)] = &[
            ("QQ+,AKs,AQs,AJs,KQs", "KK+,AQs+,KQs,AKo,QQ"),
            ("AA,KK,QQ,AKs,AKo,77", "QQ-99,AQs,AJs,KQs,JJ"),
            ("99-77,T9s,JTs,AKs,QJs", "TT+,A9s+,98s,87s,AQo"),
            ("AKs,AQs,KQs,AJs,KJs,QJs,JTs", "AA,KK,QQ,JJ,AKo,AQo"),
            ("TT-88,AQs,AJs,KQs,A5s", "AA-JJ,AKs,AQs,AKo"),
            ("A5s-A2s,KQo,QJs,JTs,T9s,98s", "AA,KK,AKs,AQs,KQs,JJ"),
        ];
        let all: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..n_games)
            .into_par_iter()
            .flat_map(|gi| {
                let mut rng = Sm(0x5EED_u64
                    .wrapping_add(gi as u64)
                    .wrapping_mul(0x2545_F491_4F6C_DD1D));
                // 隨機 4 張相異 board（flop3 + turn）
                let mut b = [0u8; 4];
                let mut k = 0;
                while k < 4 {
                    let c = (rng.next() % 52) as u8;
                    if !b[..k].contains(&c) {
                        b[k] = c;
                        k += 1;
                    }
                }
                let flop = [
                    Card::from_index(b[0]).unwrap(),
                    Card::from_index(b[1]).unwrap(),
                    Card::from_index(b[2]).unwrap(),
                ];
                let turn = Card::from_index(b[3]).unwrap();
                let (oop, ip) = ranges[(rng.next() as usize) % ranges.len()];
                // 隨機 SPR：stack ∈ [50, 800]（pot=100 → SPR 0.5–8）
                let stack = (50.0 + rng.f() * 750.0) as i32;
                let mut g = deep_turn_game(oop, ip, flop, turn, stack);
                g.run_iterations(iters);
                g.finalize();
                ddls_harvest_river_roots(&g)
            })
            .collect();
        let n = all.len();
        assert!(n > 0, "Phase0 harvest 須產 ≥1 樣本");
        let out = "C:/pokersolver/pokersolver/solver-lab/data/river_train_ondist";
        let f = std::fs::File::create(format!("{out}.bin")).expect("建 .bin");
        let mut w = std::io::BufWriter::new(f);
        for (x, yo, yi) in &all {
            for v in x.iter().chain(yo).chain(yi) {
                w.write_all(&v.to_le_bytes()).expect("寫 .bin");
            }
        }
        w.flush().expect("flush");
        let manifest = format!(
            "{{\"dtype\":\"f32\",\"byte_order\":\"little_endian\",\"record_floats\":5572,\
             \"num_samples\":{n},\"input_dim\":2920,\"output_dim\":1326,\"schema\":\"slab-nn-export/v1\"}}"
        );
        std::fs::write(format!("{out}.json"), manifest).expect("寫 .json");
        eprintln!(
            "[Phase0] {n} 個 on-dist river 樣本（{n_games} turn 賽局 × {iters} iters）→ {out}.bin"
        );
    }

    /// 真 turn 樹掃 `is_river_root_boundary`:turn-root(prev=None)非邊界;每個邊界皆「決策 + prev=Chance +
    /// 5 牌 river」;掃描計數與走樹命中數**交叉核對**(走樹會訪每個 river-root 邊界恰一次)。
    #[test]
    fn river_root_boundary_scan_on_real_turn_tree() {
        let game = tiny_turn_game();
        let on = DdlsConfig {
            truncate_at_turn: false,
            truncate_at_river: true,
        };

        // turn-root(prev_action=None)永不為 river-root 邊界(防條件誤放寬到 Action::None)。
        assert!(
            !is_river_root_boundary(&game.node_arena[game.root_index], &on),
            "turn-root(prev=None)非 river-root 邊界"
        );

        let mut n = 0usize;
        for node in &game.node_arena {
            if is_river_root_boundary(node, &on) {
                n += 1;
                assert!(
                    node.player & (PLAYER_CHANCE_FLAG | PLAYER_TERMINAL_FLAG) == 0,
                    "邊界須決策節點"
                );
                assert!(
                    matches!(node.prev_action, Action::Chance(_)),
                    "邊界須街道根(prev=Chance)"
                );
                assert!(
                    node.turn.is_some() && node.river.is_some(),
                    "邊界須 5 牌 river-root"
                );
            }
        }
        assert!(n > 0, "turn 樹應有 ≥1 river-root 邊界");

        // 交叉核對:走樹訪每個 river-root 邊界恰一次(較深 river 節點 prev≠Chance、river 後無 chance → 無漏無重)。
        let r = vec![0.25f32; NUM_COMBOS];
        let s = ddls_walk_eval(&game, &ZeroNet, &on, &r, &r);
        assert_eq!(
            s.river_boundaries, n,
            "走樹命中數({})應 == 掃描計數({n})",
            s.river_boundaries
        );
    }

    // ───────── ReBeL Phase 1a:river-only self-play 骨架 + throughput 基準 ─────────

    /// river-initial 子賽局(Phase 1 單街骨架用;對齊 exporter `river_tree_config`)。
    /// bet "50%, a" / 2.5x、無 donk、pot 100、stack=stack。
    fn river_initial_game(
        oop: &str,
        ip: &str,
        flop: [Card; 3],
        turn: Card,
        river: Card,
        stack: i32,
    ) -> SlabGame {
        let card_config = CardConfig {
            range: [oop.parse::<Range>().unwrap(), ip.parse::<Range>().unwrap()],
            flop,
            turn: Some(turn),
            river: Some(river),
        };
        let river_bet = BetSizeOptions::try_from(("50%, a", "2.5x")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::River,
            starting_pot: 100,
            effective_stack: stack,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: Default::default(),
            turn_bet_sizes: Default::default(),
            river_bet_sizes: [river_bet.clone(), river_bet.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        };
        SlabGame::new(card_config, ActionTree::new(config).unwrap()).unwrap()
    }

    /// **Phase 1a throughput 基準**:建 N 個 river-initial 子賽局(隨機 board × range 池 × SPR)
    /// → 各 CFR 解 T 迭代 → finalize → 取根 CFV。量「每秒幾個 PBS-solve」= Phase 1 可行性的第一個數。
    ///
    /// 判讀(設計書 §4.1):
    /// - ≥ 10 PBS/sec → throughput 可行,繼續 1b。
    /// - 1–10 → 邊際,需評估降樹深 / 縮 range / GPU CFR。
    /// - < 1 → 重新評估(可能慢到不切實際)。
    ///
    /// 環境變數:`SLAB_P1A_GAMES`(預設 100)、`SLAB_P1A_ITERS`(預設 500)。
    #[ignore = "ReBeL Phase 1a:throughput 基準(每秒 PBS-solve)"]
    #[test]
    fn p1a_river_self_play_throughput() {
        use rayon::prelude::*;
        use std::time::Instant;
        // SplitMix64(per-game 獨立種子 → rayon 緒序無關)
        struct Sm(u64);
        impl Sm {
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
            fn f(&mut self) -> f64 {
                (self.next() >> 11) as f64 / (1u64 << 53) as f64
            }
        }
        let n_games: usize = std::env::var("SLAB_P1A_GAMES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(100);
        let iters: u32 = std::env::var("SLAB_P1A_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(500);
        let ranges: &[(&str, &str)] = &[
            ("QQ+,AKs,AQs,AJs,KQs", "KK+,AQs+,KQs,AKo,QQ"),
            ("AA,KK,QQ,AKs,AKo,77", "QQ-99,AQs,AJs,KQs,JJ"),
            ("99-77,T9s,JTs,AKs,QJs", "TT+,A9s+,98s,87s,AQo"),
            ("AKs,AQs,KQs,AJs,KJs,QJs,JTs", "AA,KK,QQ,JJ,AKo,AQo"),
            ("TT-88,AQs,AJs,KQs,A5s", "AA-JJ,AKs,AQs,AKo"),
            ("A5s-A2s,KQo,QJs,JTs,T9s,98s", "AA,KK,AKs,AQs,KQs,JJ"),
        ];
        let t0 = Instant::now();
        let total_cfvs: usize = (0..n_games)
            .into_par_iter()
            .map(|gi| {
                let mut rng = Sm(0x5EED_u64
                    .wrapping_add(gi as u64)
                    .wrapping_mul(0x2545_F491_4F6C_DD1D));
                // 隨機 5 張相異 board
                let mut b = [0u8; 5];
                let mut k = 0;
                while k < 5 {
                    let c = (rng.next() % 52) as u8;
                    if !b[..k].contains(&c) {
                        b[k] = c;
                        k += 1;
                    }
                }
                let flop = [
                    Card::from_index(b[0]).unwrap(),
                    Card::from_index(b[1]).unwrap(),
                    Card::from_index(b[2]).unwrap(),
                ];
                let turn = Card::from_index(b[3]).unwrap();
                let river = Card::from_index(b[4]).unwrap();
                let (oop, ip) = ranges[(rng.next() as usize) % ranges.len()];
                let stack = (50.0 + rng.f() * 750.0) as i32;
                let mut g = river_initial_game(oop, ip, flop, turn, river, stack);
                let nnodes = g.node_arena.len();
                if gi == 0 {
                    eprintln!("[P1a] game0 節點數 = {nnodes}（river 樹大小,判是否需截斷）");
                }
                g.run_iterations(iters);
                g.finalize();
                let _ = g.expected_value_per_hand(0);
                let _ = g.expected_value_per_hand(1);
                1
            })
            .sum();
        let elapsed = t0.elapsed().as_secs_f64();
        let pbs_per_sec = total_cfvs as f64 / elapsed;
        eprintln!(
            "[P1a] {n_games} river 子賽局 × {iters} iters | {elapsed:.2}s | {pbs_per_sec:.1} PBS/s"
        );
        // 防退化斷言:必須產出 ≥1 個(流程通),throughput 數字供判讀(不在此 hard-assert 門檻)。
        assert!(total_cfvs > 0, "P1a 須跑 ≥1 子賽局");
    }

    /// **Phase 1.5 根因探針**:spot B 專屬 harvest(只 spot B 的 range/board/stack)。
    /// 目的:判斷 spot B 在 651k 退化的真因——樣本量不足 vs 更深問題。
    /// - 訓 spot B 專屬網 → E0b spot B → S1 低 = 樣本量問題(加量解);高 = 更深問題。
    /// 環境:`SLAB_P15_GAMES`(預設 300,spot B 專屬 → ~100k 樣本)。
    #[ignore = "Phase 1.5:spot B 專屬 harvest(根因探針)"]
    #[test]
    fn p15_spot_b_dedicated_harvest() {
        use rayon::prelude::*;
        use std::io::Write;
        use Rank::*;
        use Suit::*;
        let n_games: usize = std::env::var("SLAB_P15_GAMES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(300);
        let iters: u32 = std::env::var("SLAB_PHASE0_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(500);
        struct Sm(u64);
        impl Sm {
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
        }
        // spot B 固定 board:flop As 7c 2d,turn 隨機化(多樣 river-root)
        let flop = [
            Card::new(Ace, Spades),
            Card::new(Seven, Clubs),
            Card::new(Two, Diamonds),
        ];
        let flop_idx: Vec<u8> = flop.iter().map(|c| c.index()).collect();
        let all: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..n_games)
            .into_par_iter()
            .flat_map(|gi| {
                let mut rng = Sm(0xBEEFu64
                    .wrapping_add(gi as u64)
                    .wrapping_mul(0x100000001B3));
                let mut t = (rng.next() % 52) as u8;
                while flop_idx.contains(&t) {
                    t = (rng.next() % 52) as u8;
                }
                let turn = Card::from_index(t).unwrap();
                let mut g =
                    deep_turn_game("AA,KK,AKs,AKo,77", "QQ-99,AQs,AJs,KQs", flop, turn, 500);
                g.run_iterations(iters);
                g.finalize();
                ddls_harvest_river_roots(&g)
            })
            .collect();
        let n = all.len();
        assert!(n > 0, "P1.5 spot B harvest 須產 ≥1 樣本");
        let out_dir = "C:/pokersolver/pokersolver/solver-lab/data";
        std::fs::create_dir_all(out_dir).expect("建 data 目錄");
        let out = "C:/pokersolver/pokersolver/solver-lab/data/river_train_spotb";
        let f = std::fs::File::create(format!("{out}.bin")).expect("建 .bin");
        let mut w = std::io::BufWriter::new(f);
        for (x, yo, yi) in &all {
            for v in x.iter().chain(yo).chain(yi) {
                w.write_all(&v.to_le_bytes()).expect("寫 .bin");
            }
        }
        w.flush().expect("flush");
        let manifest = format!(
            "{{\"dtype\":\"f32\",\"byte_order\":\"little_endian\",\"record_floats\":5572,\
             \"num_samples\":{n},\"input_dim\":2920,\"output_dim\":1326,\"schema\":\"slab-nn-export/v1\"}}"
        );
        std::fs::write(format!("{out}.json"), manifest).expect("寫 .json");
        eprintln!(
            "[P1.5] {n} 個 spot B 專屬 river 樣本({n_games} games × {iters} iters)→ {out}.bin"
        );
    }

    /// **Phase 1.5 根因判讀**:只跑 spot B 的 S1(reach-weighted river-net 邊界誤差)。
    /// spot B 專網若仍高 S1,根因就不是資料量/分佈,而是 PBS/模型/指標語意更深層問題。
    #[cfg(feature = "inference")]
    #[test]
    #[ignore = "Phase 1.5:設 SLAB_CFVNET_ONNX=<data/cfvnet_spotb.onnx> 再 --ignored --nocapture"]
    fn p15_spot_b_boundary_error_probe() {
        let path = match onnx_path_from_env() {
            Some(p) => p,
            None => {
                eprintln!("[P1.5] 跳過:未設 SLAB_CFVNET_ONNX");
                return;
            }
        };
        let net = slab_nn::OnnxCfvNet::from_file(&path).expect("載入 cfvnet onnx");
        let cfg = DdlsConfig {
            truncate_at_turn: false,
            truncate_at_river: true,
        };
        let mut g = deep_turn_spots()
            .into_iter()
            .find(|(label, _)| label.starts_with("B:"))
            .expect("spot B")
            .1;
        ddls_run_iterations(&mut g, &net, &cfg, 300);
        let boot: Vec<Vec<f32>> = (0..2)
            .map(|p| ddls_bootstrap_root_cfv(&g, &net, &cfg, p))
            .collect();
        lock_turn_decision_nodes(&mut g);
        assert!(g.locked_node_count() > 0, "P1.5 鎖定須生效");
        g.reset_for_resolve().expect("reset_for_resolve(非壓縮)");
        g.run_iterations(1000);
        g.finalize();
        let semi: Vec<Vec<f32>> = (0..2).map(|p| g.expected_value_per_hand(p)).collect();
        let d_oop = weighted_boundary_diag(&boot[0], &semi[0], &g.initial_weights[0]);
        let d_ip = weighted_boundary_diag(&boot[1], &semi[1], &g.initial_weights[1]);
        let ws_oop = d_oop.s1;
        let ws_ip = d_ip.s1;
        eprintln!(
            "[P1.5] spot=B net={path} reach-weighted S1: OOP={ws_oop:.4} IP={ws_ip:.4} avg={:.4}",
            0.5 * (ws_oop + ws_ip)
        );
        eprintln!(
            "[P1.5] 加權診斷 OOP: abs-rmse={:.4} std={:.4} α={:.3} scaled-S1={:.4} corr={:.3} rms(boot={:.3} semi={:.3}) | IP: abs-rmse={:.4} std={:.4} α={:.3} scaled-S1={:.4} corr={:.3} rms(boot={:.3} semi={:.3})",
            d_oop.rmse,
            d_oop.truth_std,
            d_oop.alpha,
            d_oop.scaled_s1,
            d_oop.corr,
            d_oop.pred_rms,
            d_oop.truth_rms,
            d_ip.rmse,
            d_ip.truth_std,
            d_ip.alpha,
            d_ip.scaled_s1,
            d_ip.corr,
            d_ip.pred_rms,
            d_ip.truth_rms
        );
        assert!(ws_oop.is_finite() && ws_ip.is_finite(), "P1.5 S1 須有限");
    }

    /// **Phase 1.5b 公平模型比較**:固定同一個精確 turn 平均策略,只替換 river 邊界網路。
    /// 既有 P1.5 讓每個網路先導出自己的 σ̄_turn,故 `semi` 的標準差可能不同,S1 不可跨網路直比。
    #[cfg(feature = "inference")]
    #[test]
    #[ignore = "Phase 1.5b:設 SLAB_CFVNET_ONNX=<data/cfvnet.onnx> 再 --ignored --nocapture"]
    fn p15_spot_b_fixed_policy_boundary_error_probe() {
        let path = match onnx_path_from_env() {
            Some(p) => p,
            None => {
                eprintln!("[P1.5b] 跳過:未設 SLAB_CFVNET_ONNX");
                return;
            }
        };
        let net = slab_nn::OnnxCfvNet::from_file(&path).expect("載入 cfvnet onnx");
        let cfg = DdlsConfig {
            truncate_at_turn: false,
            truncate_at_river: true,
        };
        let mut g = deep_turn_spots()
            .into_iter()
            .find(|(label, _)| label.starts_with("B:"))
            .expect("spot B")
            .1;
        g.run_iterations(1000);
        g.finalize();
        let semi: Vec<Vec<f32>> = (0..2).map(|p| g.expected_value_per_hand(p)).collect();
        let boot: Vec<Vec<f32>> = (0..2)
            .map(|p| ddls_bootstrap_root_cfv(&g, &net, &cfg, p))
            .collect();
        let d_oop = weighted_boundary_diag(&boot[0], &semi[0], &g.initial_weights[0]);
        let d_ip = weighted_boundary_diag(&boot[1], &semi[1], &g.initial_weights[1]);
        eprintln!(
            "[P1.5b] fixed-exact-policy spot=B net={path} S1: OOP={:.4} IP={:.4} avg={:.4}",
            d_oop.s1,
            d_ip.s1,
            0.5 * (d_oop.s1 + d_ip.s1)
        );
        eprintln!(
            "[P1.5b] 加權診斷 OOP: abs-rmse={:.4} std={:.4} α={:.3} scaled-S1={:.4} corr={:.3} rms(boot={:.3} semi={:.3}) | IP: abs-rmse={:.4} std={:.4} α={:.3} scaled-S1={:.4} corr={:.3} rms(boot={:.3} semi={:.3})",
            d_oop.rmse,
            d_oop.truth_std,
            d_oop.alpha,
            d_oop.scaled_s1,
            d_oop.corr,
            d_oop.pred_rms,
            d_oop.truth_rms,
            d_ip.rmse,
            d_ip.truth_std,
            d_ip.alpha,
            d_ip.scaled_s1,
            d_ip.corr,
            d_ip.pred_rms,
            d_ip.truth_rms
        );
        assert!(
            d_oop.s1.is_finite() && d_ip.s1.is_finite(),
            "P1.5b S1 須有限"
        );
    }

    /// **Phase 1 v2 §6 go/no-go**:turn 樹節點數(self-play 是否有意義)。
    /// river 樹 = 21 節點(太小、退化成 harvest);若 turn 樹也 < 1000 → 跳 Phase 2 flop 樹。
    #[test]
    fn p1a_prime_turn_tree_size() {
        for (name, g) in deep_turn_spots() {
            eprintln!("[P1a'] {name}: turn 樹節點數 = {}", g.node_arena.len());
        }
        // 所有 spot 都要 > 1000 才值得 self-play(否則退化)。
        let all_big = deep_turn_spots()
            .iter()
            .all(|(_, g)| g.node_arena.len() > 1000);
        assert!(
            all_big,
            "turn 樹節點數應 > 1000,否則 self-play 退化(跳 Phase 2)"
        );
    }

    // ───────── Phase 1b':belief 更新 + 獨立 gate(對照精確展開)─────────

    /// **belief gate**:self-play 的逐步 belief 更新 == turn 樹沿同路徑的 forward reach。
    /// 做法:解一個 turn 賽局 → 在 root 取策略 → 對**每個動作 a**,比對
    ///   `belief_update_action(range, σ̄, a)` vs harvest_walk 的 forward reach(r_acting × σ̄[a])。
    /// 兩者必須**逐手相等**(acting 的 forward reach 就是 belief 更新後的 range;opponent 不變)。
    /// 這證明 belief 更新函式 == 已驗證的 harvest forward-reach 邏輯(設計書 §4.3 gate)。
    #[test]
    fn p1b_belief_action_matches_forward_reach() {
        let mut g = deep_turn_spots().remove(0).1; // spot A
        g.run_iterations(200);
        g.finalize();
        let d = g.eval_data();
        let nh_oop = d.private_cards[PLAYER_OOP as usize].len();
        let nh_ip = d.private_cards[PLAYER_IP as usize].len();
        let r_oop0 = g.initial_weights[PLAYER_OOP as usize].clone();
        let r_ip0 = g.initial_weights[PLAYER_IP as usize].clone();

        // root 節點的策略
        let root = &g.node_arena[g.root_index];
        let acting = root.player();
        assert_eq!(acting, PLAYER_OOP as usize, "turn-root acting = OOP");
        let na = root.num_actions;
        let mut strat = Vec::new();
        avg_strategy_local_into(&mut strat, root, na);
        // strat 是 [action][nh_oop](root acting = OOP)。正規化(avg_strategy_local 已正規化)。

        let r_acting0 = &r_oop0; // acting = OOP
        let r_opp0 = &r_ip0; // opponent = IP

        for a in 0..na {
            // (1) belief_update_action
            let (new_acting, new_opp) = belief_update_action(r_acting0, r_opp0, &strat, a, nh_oop);
            // (2) harvest_walk 的 forward reach:r_acting[h] × strat[a][h](未正規化)
            let mut fwd = vec![0.0f32; nh_oop];
            let mut sum = 0.0f32;
            for h in 0..nh_oop {
                fwd[h] = r_acting0[h] * strat[a * nh_oop + h];
                sum += fwd[h];
            }
            // harvest forward reach 未正規化;belief_update 正規化了 → 比「正規化後」應相等
            assert!(sum > 0.0, "動作 {a} 的 forward reach sum 應 > 0");
            for v in fwd.iter_mut() {
                *v /= sum;
            }
            for h in 0..nh_oop {
                assert!(
                    (new_acting[h] - fwd[h]).abs() < 1e-5,
                    "動作 {a} 手 {h}:belief({}) vs forward_reach({}) 不符",
                    new_acting[h],
                    fwd[h]
                );
            }
            // opponent 不變
            for h in 0..nh_ip {
                assert!(
                    (new_opp[h] - r_opp0[h]).abs() < 1e-6,
                    "opponent range 應不變"
                );
            }
        }
    }

    /// **belief gate(chance)**:發了一張牌 → 含該牌的手 range=0,其餘正規化。
    /// 用 spot A 的 private_cards 驗證:發一張已知在 OOP 某手裡的牌 → 那手歸零、總和守恆(正規化後=1)。
    #[test]
    fn p1b_belief_chance_blocks_correct_hands() {
        let g = deep_turn_spots().remove(0).1;
        let d = g.eval_data();
        let r_oop = g.initial_weights[PLAYER_OOP as usize].clone();
        let r_ip = g.initial_weights[PLAYER_IP as usize].clone();
        let hands_oop = &d.private_cards[PLAYER_OOP as usize];
        let hands_ip = &d.private_cards[PLAYER_IP as usize];

        // 取 OOP 第一手含的一張牌,當「發出的牌」
        let (ca, _cb) = hands_oop[0];
        let dealt = ca;
        let (new_oop, new_ip) = belief_update_chance(&r_oop, &r_ip, hands_oop, hands_ip, dealt);

        // (1) 含 dealt 的手 → 0
        for (h, &(a, b)) in hands_oop.iter().enumerate() {
            if a == dealt || b == dealt {
                assert_eq!(new_oop[h], 0.0, "含發牌的手 {h} 應歸零");
            }
        }
        // (2) 正規化 → 總和 = 1
        let sum_oop: f32 = new_oop.iter().sum();
        assert!(
            (sum_oop - 1.0).abs() < 1e-5,
            "chance 後 OOP range 總和應 = 1,實際 {sum_oop}"
        );
        let sum_ip: f32 = new_ip.iter().sum();
        assert!(
            (sum_ip - 1.0).abs() < 1e-5,
            "chance 後 IP range 總和應 = 1,實際 {sum_ip}"
        );
    }

    /// **Phase 1c' 前置驗證**:替換 reach(變形 range)後 re-solve 是否正常。
    /// 若 panic 或數值異常 → 1c' 的「真子賽局 + range 演化」路徑走不通。
    #[test]
    fn p1c_resolve_with_overwritten_weights() {
        let mut g = deep_turn_spots().remove(0).1; // spot A
        g.run_iterations(100);
        g.finalize();

        // 用 belief_update_action 造一個變形 range(取動作 0 → OOP range 極化)
        let d = g.eval_data();
        let nh_oop = d.private_cards[PLAYER_OOP as usize].len();
        let r_oop0 = g.initial_weights[PLAYER_OOP as usize].clone();
        let r_ip0 = g.initial_weights[PLAYER_IP as usize].clone();
        let root = &g.node_arena[g.root_index];
        let na = root.num_actions;
        let mut strat = Vec::new();
        avg_strategy_local_into(&mut strat, root, na);
        let (deformed_oop, deformed_ip) = belief_update_action(&r_oop0, &r_ip0, &strat, 0, nh_oop);

        // 替換 reach(同步重算 num_combinations) + reset_for_resolve + re-solve
        g.set_initial_weights([deformed_oop, deformed_ip])
            .expect("set_initial_weights 應成功");
        g.locked_nodes.clear();
        g.locked_hand_masks.clear();
        g.reset_for_resolve().expect("reset_for_resolve 應成功");
        g.run_iterations(100);
        g.finalize();

        // 驗證:re-solve 後根策略存在、可剝削度有限(非 NaN/inf)
        let expl = g.compute_exploitability();
        assert!(
            expl.is_finite() && expl >= 0.0,
            "re-solve 後可剝削度應有限 ≥0,實際 {expl}"
        );
        eprintln!("[P1c'] 覆寫 range re-solve:可剝削度 = {expl:.4}(有限 → 路徑可行)");
    }

    #[test]
    fn p1c_sample_action_by_reach_uses_marginal_policy() {
        let reach = [3.0, 1.0];
        let strategy = [1.0, 0.0, 0.0, 1.0];
        assert_eq!(sample_action_by_reach(&reach, &strategy, 2, 0.74), 0);
        assert_eq!(sample_action_by_reach(&reach, &strategy, 2, 0.76), 1);
    }

    fn p1c_sample_nonterminal_action(game: &SlabGame, strategy: &[f32], reach: &[f32]) -> usize {
        let root = &game.node_arena[game.root_index];
        let num_actions = root.num_actions;
        let num_hands = reach.len();
        let masses: Vec<f32> = (0..num_actions)
            .map(|action| {
                (0..num_hands)
                    .map(|hand| reach[hand] * strategy[action * num_hands + hand])
                    .sum()
            })
            .collect();
        let total: f32 = masses.iter().sum();
        let mut before = 0.0;
        for (action, &mass) in masses.iter().enumerate() {
            let child = &game.node_arena[root.children.start + action];
            if mass > 0.0 && !child.is_terminal() && !child.is_chance() {
                let sample = (before + 0.5 * mass) / total;
                let picked = sample_action_by_reach(reach, strategy, num_actions, sample);
                assert_eq!(picked, action, "取樣須落在選定的非終端動作區間");
                return picked;
            }
            before += mass;
        }
        panic!("此 spot 未找到有正機率的非終端下一步");
    }

    /// **Phase 1c' 正式 gate**:兩步 self-play 以完整 history 重建真正下游子賽局。
    ///
    /// 每步都先解 turn 樹並 harvest，依平均策略抽一個仍可繼續的動作更新 belief，
    /// 再用完整 `Action` history 重建。新根必與父樹該 child 的行動者/下注額相同，
    /// 因而排除「只換 range、仍從原 root 重解」的假 self-play。
    #[test]
    fn p1c_true_history_self_play_rebuilds_subgames() {
        let mut game = tiny_turn_game();
        let card_config = game.card_config.clone();
        let tree_config = game.tree_config.clone();
        let mut ranges = game.initial_weights.clone();
        let mut history = Vec::new();
        let mut harvested_samples = 0usize;

        for step in 0..2 {
            game.run_iterations(24);
            game.finalize();
            let harvested = ddls_harvest_river_roots(&game);
            assert!(
                !harvested.is_empty(),
                "step {step} 須 harvest 到 river-root PBS"
            );
            harvested_samples += harvested.len();

            let root = &game.node_arena[game.root_index];
            let acting = root.player();
            let strategy = game.root_average_strategy();
            let action_idx = p1c_sample_nonterminal_action(&game, &strategy, &ranges[acting]);
            let child = &game.node_arena[root.children.start + action_idx];
            let expected_player = child.player;
            let expected_amount = child.amount;
            let action = child.prev_action;

            let (acting_next, opponent_next) = belief_update_action(
                &ranges[acting],
                &ranges[acting ^ 1],
                &strategy,
                action_idx,
                ranges[acting].len(),
            );
            ranges = if acting == PLAYER_OOP as usize {
                [acting_next, opponent_next]
            } else {
                [opponent_next, acting_next]
            };
            assert!(
                (ranges[acting].iter().sum::<f32>() - 1.0).abs() < 1e-5,
                "step {step} 行動方 belief 應正規化"
            );

            history.push(action);
            let mut next = SlabGame::new_from_history(
                card_config.clone(),
                ActionTree::new(tree_config.clone()).unwrap(),
                &history,
            )
            .expect("完整 history 應可建真子賽局");
            next.set_initial_weights(ranges.clone())
                .expect("belief range 應可設入新子賽局");
            let next_root = &next.node_arena[next.root_index];
            assert_eq!(next.action_root.history(), history.as_slice());
            assert_eq!(
                next_root.player, expected_player,
                "step {step} 行動者須承接父樹"
            );
            assert_eq!(
                next_root.amount, expected_amount,
                "step {step} 底池下注額須承接父樹"
            );
            assert!(
                !next_root.is_terminal() && !next_root.is_chance(),
                "選定路徑須可繼續"
            );
            game = next;
        }

        assert_eq!(history.len(), 2, "須完成兩次真實動作推進");
        assert!(harvested_samples > 0, "多步 self-play 須產出訓練樣本");
        eprintln!(
            "[P1c'] true-history self-play:steps={} harvested river PBS={harvested_samples}",
            history.len()
        );
    }

    /// **Phase 1c' 批量 harvest**:輪替既有的乾窄 spot B、深樹、連張與極化 range pool，
    /// 每個 episode 都做「精確解 → harvest → 公開動作取樣 → belief → 真 history 子賽局重建」。
    /// 終端、river chance 或 all-in 後沒有 river-root label 都代表此條 turn 軌跡結束；
    /// 不跨街重建，river 仍只作 label 邊界。
    ///
    /// 環境變數：`SLAB_P1C_GAMES`(預設 12)、`SLAB_P1C_ITERS`(預設 300)、
    /// `SLAB_P1C_STEPS`(預設 3)、`SLAB_P1C_OUT`(輸出基底，預設
    /// `data/river_train_p1c_truehistory`)。
    #[ignore = "Phase 1c':真 history self-play 批量 harvest"]
    #[test]
    fn p1c_true_history_harvest() {
        use std::io::Write;

        struct Sm(u64);
        impl Sm {
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }

            fn unit(&mut self) -> f32 {
                (self.next() >> 40) as f32 / (1u32 << 24) as f32
            }
        }

        let n_games: usize = std::env::var("SLAB_P1C_GAMES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let iters: u32 = std::env::var("SLAB_P1C_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(300);
        let max_steps: usize = std::env::var("SLAB_P1C_STEPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(3);
        assert!(n_games > 0, "P1c' 至少須跑一個 episode");
        assert!(iters > 0, "P1c' 每個子賽局至少須跑一輪迭代");
        assert!(max_steps > 0, "P1c' 每個 episode 至少須 harvest 一步");

        let out = std::env::var("SLAB_P1C_OUT").unwrap_or_else(|_| {
            "C:/pokersolver/pokersolver/solver-lab/data/river_train_p1c_truehistory".to_owned()
        });
        if let Some(parent) = std::path::Path::new(&out).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).expect("建 P1c' 輸出目錄");
            }
        }

        let mut all = Vec::new();
        let mut harvested_steps = 0usize;
        let mut rebuilt_subgames = 0usize;

        for episode in 0..n_games {
            let spots = deep_turn_spots();
            let pool_len = spots.len();
            let (label, mut game) = spots
                .into_iter()
                .nth(episode % pool_len)
                .expect("deep_turn_spots 須含至少一個 range pool spot");
            let card_config = game.card_config.clone();
            let tree_config = game.tree_config.clone();
            let mut ranges = game.initial_weights.clone();
            let mut history = Vec::new();
            let mut rng = Sm(0x1C5E_EDu64
                .wrapping_add(episode as u64)
                .wrapping_mul(0x2545_F491_4F6C_DD1D));
            let mut episode_samples = 0usize;

            for _ in 0..max_steps {
                game.run_iterations(iters);
                game.finalize();
                let harvested = ddls_harvest_river_roots(&game);
                if harvested.is_empty() {
                    break;
                }
                harvested_steps += 1;
                episode_samples += harvested.len();
                all.extend(harvested);

                let root = &game.node_arena[game.root_index];
                let acting = root.player();
                let strategy = game.root_average_strategy();
                let action_idx = sample_action_by_reach(
                    &ranges[acting],
                    &strategy,
                    root.num_actions,
                    rng.unit(),
                );
                let child = &game.node_arena[root.children.start + action_idx];
                if child.is_terminal() || child.is_chance() {
                    break;
                }

                let action = child.prev_action;
                let (acting_next, opponent_next) = belief_update_action(
                    &ranges[acting],
                    &ranges[acting ^ 1],
                    &strategy,
                    action_idx,
                    ranges[acting].len(),
                );
                ranges = if acting == PLAYER_OOP as usize {
                    [acting_next, opponent_next]
                } else {
                    [opponent_next, acting_next]
                };
                history.push(action);

                let mut next = SlabGame::new_from_history(
                    card_config.clone(),
                    ActionTree::new(tree_config.clone()).unwrap(),
                    &history,
                )
                .expect("P1c' 完整 history 應可重建子賽局");
                next.set_initial_weights(ranges.clone())
                    .expect("P1c' belief range 應可設入子賽局");
                game = next;
                rebuilt_subgames += 1;
            }

            eprintln!(
                "[P1c'] episode={episode} spot={label} history_steps={} river PBS={episode_samples}",
                history.len()
            );
        }

        let n = all.len();
        assert!(n > 0, "P1c' 批量 harvest 須產出至少一筆樣本");
        let f = std::fs::File::create(format!("{out}.bin")).expect("建 P1c' .bin");
        let mut w = std::io::BufWriter::new(f);
        for (x, yo, yi) in &all {
            for v in x.iter().chain(yo).chain(yi) {
                w.write_all(&v.to_le_bytes()).expect("寫 P1c' .bin");
            }
        }
        w.flush().expect("flush P1c' .bin");
        let manifest = format!(
            "{{\"dtype\":\"f32\",\"byte_order\":\"little_endian\",\"record_floats\":5572,\
             \"num_samples\":{n},\"input_dim\":2920,\"output_dim\":1326,\"schema\":\"slab-nn-export/v1\"}}"
        );
        std::fs::write(format!("{out}.json"), manifest).expect("寫 P1c' .json");
        eprintln!(
            "[P1c'] {n} 個 true-history river 樣本（{n_games} episodes × {iters} iters，\
             harvested={harvested_steps} rebuilt={rebuilt_subgames}）→ {out}.bin"
        );
    }

    #[test]
    fn boundary_num_combinations_matches_bruteforce_disjoint_sum() {
        let game = tb3_e3_flop_game();
        let h0 = game.private_cards[0].len();
        let h1 = game.private_cards[1].len();
        let r_oop: Vec<f32> = (0..h0)
            .map(|i| if i % 5 == 0 { 0.0 } else { 0.1 + 0.17 * ((i % 7) as f32) })
            .collect();
        let r_ip: Vec<f32> = (0..h1)
            .map(|j| if j % 4 == 1 { 0.0 } else { 0.05 + 0.23 * ((j % 6) as f32) })
            .collect();

        let brute = |blocked: &[Card]| -> f64 {
            let mut acc = 0.0f64;
            for (i, &(a, b)) in game.private_cards[0].iter().enumerate() {
                if blocked.contains(&a) || blocked.contains(&b) {
                    continue;
                }
                let m0 = (1u64 << a.index()) | (1u64 << b.index());
                let w0 = r_oop[i] as f64;
                if w0 <= 0.0 {
                    continue;
                }
                for (j, &(c, d)) in game.private_cards[1].iter().enumerate() {
                    if blocked.contains(&c) || blocked.contains(&d) {
                        continue;
                    }
                    let m1 = (1u64 << c.index()) | (1u64 << d.index());
                    if (m0 & m1) == 0 {
                        acc += w0 * (r_ip[j] as f64);
                    }
                }
            }
            acc
        };

        let turn = Card::new(Rank::Ace, Suit::Hearts);
        let river = Card::new(Rank::Two, Suit::Spades);
        for blocked in [&[turn][..], &[turn, river][..], &[][..]] {
            let fast = boundary_num_combinations(&game, &r_oop, &r_ip, blocked);
            let exact = brute(blocked);
            let diff = (fast - exact).abs();
            assert!(
                diff <= 1e-6 * (1.0 + exact),
                "blocked={blocked:?}: fast={fast} != brute={exact} (diff={diff})"
            );
        }
    }

    #[test]
    fn tb2_flop_exact_turn_oracle_matches_full_flop_exploitability() {
        use rayon::prelude::*;

        struct ExactTurnOracleNet {
            template_tree: TreeConfig,
            iters: u32,
        }

        impl ExactTurnOracleNet {
            fn solve_pbs(&self, pbs: &[f32]) -> CfvOutput {
                assert_eq!(pbs.len(), PBS_INPUT_DIM);
                let mut flop = [Card::from_index(0).unwrap(); 3];
                for slot in 0..3 {
                    let base = 2652 + slot * 52;
                    let idx = (0..52)
                        .find(|&c| pbs[base + c] > 0.5)
                        .expect("flop board card one-hot");
                    flop[slot] = Card::from_index(idx as u8).unwrap();
                }
                let turn_base = 2652 + 3 * 52;
                let turn_idx = (0..52)
                    .find(|&c| pbs[turn_base + c] > 0.5)
                    .expect("turn board card one-hot");
                let turn = Card::from_index(turn_idx as u8).unwrap();

                let spr = pbs[2918].max(0.0);
                let pot_i = 10_000i32;
                let stack_i = ((pot_i as f64) * (spr as f64)).round().max(1.0) as i32;

                let mut range = [Range::default(), Range::default()];
                let mut any0 = false;
                let mut any1 = false;
                for k in 0..NUM_COMBOS {
                    let hc = Range::index_to_hole(k);
                    let w0 = pbs[k];
                    let w1 = pbs[NUM_COMBOS + k];
                    if w0 > 0.0 {
                        range[0].set(hc, w0);
                        any0 = true;
                    }
                    if w1 > 0.0 {
                        range[1].set(hc, w1);
                        any1 = true;
                    }
                }
                if !any0 || !any1 {
                    return CfvOutput {
                        cfv_oop: vec![0.0; NUM_COMBOS],
                        cfv_ip: vec![0.0; NUM_COMBOS],
                    };
                }

                let mut tcfg = self.template_tree.clone();
                tcfg.initial_state = BoardState::Turn;
                tcfg.starting_pot = pot_i;
                tcfg.effective_stack = stack_i;
                let cc = CardConfig {
                    range,
                    flop,
                    turn: Some(turn),
                    river: None,
                };
                let Ok(mut subgame) = SlabGame::new(cc, ActionTree::new(tcfg).unwrap()) else {
                    return CfvOutput {
                        cfv_oop: vec![0.0; NUM_COMBOS],
                        cfv_ip: vec![0.0; NUM_COMBOS],
                    };
                };
                subgame.solve(self.iters, 0.0);
                let pot_f = pot_i as f32;
                let mut cfv_oop = vec![0.0f32; NUM_COMBOS];
                let mut cfv_ip = vec![0.0f32; NUM_COMBOS];
                for (val, &(a, b)) in subgame
                    .expected_value_per_hand(0)
                    .into_iter()
                    .zip(subgame.private_cards[0].iter())
                {
                    cfv_oop[combo_index(HoleCards::new(a, b).unwrap())] = val / pot_f;
                }
                for (val, &(a, b)) in subgame
                    .expected_value_per_hand(1)
                    .into_iter()
                    .zip(subgame.private_cards[1].iter())
                {
                    cfv_ip[combo_index(HoleCards::new(a, b).unwrap())] = val / pot_f;
                }
                CfvOutput { cfv_oop, cfv_ip }
            }
        }

        impl CfvNet for ExactTurnOracleNet {
            fn boundary_cfv(&self, pbs: &[f32]) -> CfvOutput {
                self.solve_pbs(pbs)
            }

            fn boundary_cfv_batch(&self, pbs: &[f32], n: usize) -> Vec<CfvOutput> {
                (0..n)
                    .into_par_iter()
                    .map(|i| self.solve_pbs(&pbs[i * PBS_INPUT_DIM..(i + 1) * PBS_INPUT_DIM]))
                    .collect()
            }
        }

        let mut exact = small_flop_diag_game();
        let pot = exact.tree_config.starting_pot as f32;
        exact.run_iterations(500);
        exact.finalize();
        let expl_exact = exact.compute_exploitability();
        let s_exact = exact.root_average_strategy();

        let oracle_net = ExactTurnOracleNet {
            template_tree: exact.tree_config.clone(),
            iters: 127,
        };
        let cfg = DdlsConfig {
            truncate_at_turn: true,
            truncate_at_river: false,
        };
        let (expl_ddls, s_ddls, flop_nodes) =
            ddls_tb2_flop_exact_continuation_exploitability(&mut exact, &oracle_net, &cfg, 127);
        let root_l1: f32 = s_ddls
            .iter()
            .zip(&s_exact)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / s_ddls.len().max(1) as f32;
        let pct_exact = 100.0 * expl_exact / pot;
        let pct_ddls = 100.0 * expl_ddls / pot;
        eprintln!(
            "[TB-2 FLOP ExactTurnOracle] pot={pot} expl_exact={expl_exact:.4}({pct_exact:.3}%) expl_ddls={expl_ddls:.4}({pct_ddls:.3}%) root_l1={root_l1:.5} flop_nodes={flop_nodes}"
        );
        assert!(flop_nodes > 0);
        assert!(
            pct_ddls <= 2.0,
            "ExactTurnOracle Flop TB-2 unconstrained exploitability {pct_ddls:.3}% > 2.0% pot (root_l1={root_l1:.5})"
        );

        // Negative control: ZeroNet (all-zero boundary CFV) must have high unconstrained exploitability (>5% pot)
        // and be >= 3x more exploitable than ExactTurnOracleNet.
        let (expl_zero, _s_zero, _) =
            ddls_tb2_flop_exact_continuation_exploitability(&mut exact, &ZeroNet, &cfg, 127);
        let pct_zero = 100.0 * expl_zero / pot;
        eprintln!(
            "[TB-2 FLOP ZeroNet NegCtrl] pot={pot} unconstrained={expl_zero:.4}({pct_zero:.3}%)"
        );
        assert!(
            pct_zero > 5.0,
            "ZeroNet Flop negative control unconstrained exploitability {pct_zero:.3}% must exceed 5.0% pot"
        );
        assert!(
            expl_zero >= expl_ddls * 3.0,
            "ZeroNet ({expl_zero:.4}) must be >= 3x more exploitable than ExactTurnOracle ({expl_ddls:.4})"
        );
    }

    fn small_flop_diag_game() -> SlabGame {
        let bet = BetSizeOptions::try_from(("50%", "")).unwrap();
        let tc = TreeConfig {
            initial_state: BoardState::Flop,
            starting_pot: 100,
            effective_stack: 200,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: [bet.clone(), bet.clone()],
            turn_bet_sizes: [bet.clone(), bet.clone()],
            river_bet_sizes: [bet.clone(), bet],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 0.0,
            force_allin_threshold: 0.0,
            merging_threshold: 0.1,
        };
        SlabGame::new(
            CardConfig {
                range: [
                    "AsAd,QdQc,9s9d".parse().unwrap(),
                    "KsKd,QsQc,JsJd".parse().unwrap(),
                ],
                flop: [
                    Card::new(Rank::Queen, Suit::Hearts),
                    Card::new(Rank::Eight, Suit::Diamonds),
                    Card::new(Rank::Three, Suit::Clubs),
                ],
                turn: None,
                river: None,
            },
            ActionTree::new(tc).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn tb2_flop_turn_boundary_splice_matches_direct_turn_subgame() {
        use rayon::prelude::*;

        struct BoundaryOracleNet {
            template_tree: TreeConfig,
            iters: u32,
        }
        impl BoundaryOracleNet {
            fn solve_pbs(&self, pbs: &[f32]) -> CfvOutput {
                assert_eq!(pbs.len(), PBS_INPUT_DIM);
                let mut flop = [Card::from_index(0).unwrap(); 3];
                for slot in 0..3 {
                    let base = 2652 + slot * 52;
                    let idx = (0..52).find(|&c| pbs[base + c] > 0.5).unwrap();
                    flop[slot] = Card::from_index(idx as u8).unwrap();
                }
                let turn_idx = (0..52).find(|&c| pbs[2652 + 3 * 52 + c] > 0.5).unwrap();
                let turn = Card::from_index(turn_idx as u8).unwrap();
                let spr = pbs[2918].max(0.0);
                let pot_i = 10_000i32;
                let stack_i = ((pot_i as f64) * (spr as f64)).round().max(1.0) as i32;
                let mut range = [Range::default(), Range::default()];
                let (mut any0, mut any1) = (false, false);
                for k in 0..NUM_COMBOS {
                    let hc = Range::index_to_hole(k);
                    if pbs[k] > 0.0 {
                        range[0].set(hc, pbs[k]);
                        any0 = true;
                    }
                    if pbs[NUM_COMBOS + k] > 0.0 {
                        range[1].set(hc, pbs[NUM_COMBOS + k]);
                        any1 = true;
                    }
                }
                if !any0 || !any1 {
                    return CfvOutput {
                        cfv_oop: vec![0.0; NUM_COMBOS],
                        cfv_ip: vec![0.0; NUM_COMBOS],
                    };
                }
                let mut tcfg = self.template_tree.clone();
                tcfg.initial_state = BoardState::Turn;
                tcfg.starting_pot = pot_i;
                tcfg.effective_stack = stack_i;
                let cc = CardConfig {
                    range,
                    flop,
                    turn: Some(turn),
                    river: None,
                };
                let mut subgame = SlabGame::new(cc, ActionTree::new(tcfg).unwrap()).unwrap();
                subgame.solve(self.iters, 0.0);
                let pot_f = pot_i as f32;
                let mut cfv_oop = vec![0.0f32; NUM_COMBOS];
                let mut cfv_ip = vec![0.0f32; NUM_COMBOS];
                for (val, &(a, b)) in subgame
                    .expected_value_per_hand(0)
                    .into_iter()
                    .zip(subgame.private_cards[0].iter())
                {
                    cfv_oop[combo_index(HoleCards::new(a, b).unwrap())] = val / pot_f;
                }
                for (val, &(a, b)) in subgame
                    .expected_value_per_hand(1)
                    .into_iter()
                    .zip(subgame.private_cards[1].iter())
                {
                    cfv_ip[combo_index(HoleCards::new(a, b).unwrap())] = val / pot_f;
                }
                CfvOutput { cfv_oop, cfv_ip }
            }
        }
        impl CfvNet for BoundaryOracleNet {
            fn boundary_cfv(&self, pbs: &[f32]) -> CfvOutput {
                self.solve_pbs(pbs)
            }
            fn boundary_cfv_batch(&self, pbs: &[f32], n: usize) -> Vec<CfvOutput> {
                (0..n)
                    .into_par_iter()
                    .map(|i| self.solve_pbs(&pbs[i * PBS_INPUT_DIM..(i + 1) * PBS_INPUT_DIM]))
                    .collect()
            }
        }

        let exact0 = small_flop_diag_game();
        let oracle_net = BoundaryOracleNet {
            template_tree: exact0.tree_config.clone(),
            iters: 127,
        };
        let r_oop = vec![1.0f32; exact0.private_cards[0].len()];
        let r_ip = vec![1.0f32; exact0.private_cards[1].len()];
        let ah = Card::new(Rank::Ace, Suit::Hearts);
        let d0 = exact0.eval_data();
        let mut checked = 0usize;
        for node in &exact0.node_arena {
            if node.turn == Some(ah)
                && node.river.is_none()
                && matches!(node.prev_action, Action::Chance(_))
            {
                let z_scale = boundary_z_scale(&exact0, &r_oop, &r_ip, &[ah]);
                let mut splice_oop = vec![0.0f32; exact0.private_cards[0].len()];
                let mut splice_ip = vec![0.0f32; exact0.private_cards[1].len()];
                ddls_turn_root_splice(
                    &mut splice_oop,
                    &exact0,
                    node,
                    0,
                    &r_oop,
                    &r_ip,
                    &d0,
                    &oracle_net,
                    true,
                );
                ddls_turn_root_splice(
                    &mut splice_ip,
                    &exact0,
                    node,
                    1,
                    &r_oop,
                    &r_ip,
                    &d0,
                    &oracle_net,
                    true,
                );
                for v in &mut splice_oop {
                    *v /= 45.0;
                }
                for v in &mut splice_ip {
                    *v /= 45.0;
                }

                let mut tcfg = exact0.tree_config.clone();
                tcfg.initial_state = BoardState::Turn;
                tcfg.starting_pot = exact0.tree_config.starting_pot + 2 * node.amount;
                tcfg.effective_stack = exact0.tree_config.effective_stack - node.amount;
                let mut sub = SlabGame::new(
                    CardConfig {
                        range: exact0.card_config.range.clone(),
                        flop: exact0.card_config.flop,
                        turn: Some(ah),
                        river: None,
                    },
                    ActionTree::new(tcfg).unwrap(),
                )
                .unwrap();
                sub.solve(127, 0.0);
                let direct_oop: Vec<f32> = sub
                    .expected_value_per_hand(0)
                    .into_iter()
                    .map(|v| v * z_scale / 45.0)
                    .collect();
                let direct_ip: Vec<f32> = sub
                    .expected_value_per_hand(1)
                    .into_iter()
                    .map(|v| v * z_scale / 45.0)
                    .collect();

                for (s, d) in splice_oop.iter().zip(&direct_oop) {
                    assert!(
                        (s - d).abs() <= 1e-3,
                        "amt={} OOP splice {s} vs direct {d}",
                        node.amount
                    );
                }
                for (s, d) in splice_ip.iter().zip(&direct_ip) {
                    assert!(
                        (s - d).abs() <= 1e-3,
                        "amt={} IP splice {s} vs direct {d}",
                        node.amount
                    );
                }
                checked += 1;
            }
        }
        assert!(checked >= 2, "expected at least Check->Check and Bet->Call turn boundaries");
    }

    #[test]
    fn tb2_turn_exact_river_oracle_and_zeronet_control() {
        use rayon::prelude::*;

        struct ExactRiverOracleNet {
            template_tree: TreeConfig,
            iters: u32,
        }

        impl ExactRiverOracleNet {
            fn solve_pbs(&self, pbs: &[f32]) -> CfvOutput {
                assert_eq!(pbs.len(), PBS_INPUT_DIM);
                let mut flop = [Card::from_index(0).unwrap(); 3];
                for slot in 0..3 {
                    let base = 2652 + slot * 52;
                    let idx = (0..52)
                        .find(|&c| pbs[base + c] > 0.5)
                        .expect("flop board card");
                    flop[slot] = Card::from_index(idx as u8).unwrap();
                }
                let turn_idx = (0..52)
                    .find(|&c| pbs[2652 + 3 * 52 + c] > 0.5)
                    .expect("turn board card");
                let river_idx = (0..52)
                    .find(|&c| pbs[2652 + 4 * 52 + c] > 0.5)
                    .expect("river board card");
                let turn = Card::from_index(turn_idx as u8).unwrap();
                let river = Card::from_index(river_idx as u8).unwrap();

                let spr = pbs[2918].max(0.0);
                let pot_i = 10_000i32;
                let stack_i = ((pot_i as f64) * (spr as f64)).round().max(1.0) as i32;

                let mut range = [Range::default(), Range::default()];
                let (mut any0, mut any1) = (false, false);
                for k in 0..NUM_COMBOS {
                    let hc = Range::index_to_hole(k);
                    let w0 = pbs[k];
                    let w1 = pbs[NUM_COMBOS + k];
                    if w0 > 0.0 {
                        range[0].set(hc, w0);
                        any0 = true;
                    }
                    if w1 > 0.0 {
                        range[1].set(hc, w1);
                        any1 = true;
                    }
                }
                if !any0 || !any1 {
                    return CfvOutput {
                        cfv_oop: vec![0.0; NUM_COMBOS],
                        cfv_ip: vec![0.0; NUM_COMBOS],
                    };
                }

                let mut tcfg = self.template_tree.clone();
                tcfg.initial_state = BoardState::River;
                tcfg.starting_pot = pot_i;
                tcfg.effective_stack = stack_i;
                let cc = CardConfig {
                    range,
                    flop,
                    turn: Some(turn),
                    river: Some(river),
                };
                let Ok(mut subgame) = SlabGame::new(cc, ActionTree::new(tcfg).unwrap()) else {
                    return CfvOutput {
                        cfv_oop: vec![0.0; NUM_COMBOS],
                        cfv_ip: vec![0.0; NUM_COMBOS],
                    };
                };
                subgame.solve(self.iters, 0.0);
                let pot_f = pot_i as f32;
                let mut cfv_oop = vec![0.0f32; NUM_COMBOS];
                let mut cfv_ip = vec![0.0f32; NUM_COMBOS];
                for (val, &(a, b)) in subgame
                    .expected_value_per_hand(0)
                    .into_iter()
                    .zip(subgame.private_cards[0].iter())
                {
                    cfv_oop[combo_index(HoleCards::new(a, b).unwrap())] = val / pot_f;
                }
                for (val, &(a, b)) in subgame
                    .expected_value_per_hand(1)
                    .into_iter()
                    .zip(subgame.private_cards[1].iter())
                {
                    cfv_ip[combo_index(HoleCards::new(a, b).unwrap())] = val / pot_f;
                }
                CfvOutput { cfv_oop, cfv_ip }
            }
        }

        impl CfvNet for ExactRiverOracleNet {
            fn boundary_cfv(&self, pbs: &[f32]) -> CfvOutput {
                self.solve_pbs(pbs)
            }

            fn boundary_cfv_batch(&self, pbs: &[f32], n: usize) -> Vec<CfvOutput> {
                (0..n)
                    .into_par_iter()
                    .map(|i| self.solve_pbs(&pbs[i * PBS_INPUT_DIM..(i + 1) * PBS_INPUT_DIM]))
                    .collect()
            }
        }

        let cfg = DdlsConfig {
            truncate_at_turn: false,
            truncate_at_river: true,
        };
        let mut exact_255 = tiny_turn_game();
        let pot = exact_255.tree_config.starting_pot as f32;
        exact_255.run_iterations(255);
        exact_255.finalize();
        let s_exact_255 = exact_255.root_average_strategy();

        let oracle_net = ExactRiverOracleNet {
            template_tree: exact_255.tree_config.clone(),
            iters: 127,
        };
        let mut g_oracle = tiny_turn_game();
        let oracle_res =
            ddls_tb2_locked_resolve_exploitability_detail(&mut g_oracle, &oracle_net, &cfg, 255, 255);
        let pct_oracle = 100.0 * oracle_res.unconstrained / pot;
        let s_ddls = g_oracle.root_average_strategy();
        let root_l1: f32 = s_ddls
            .iter()
            .zip(&s_exact_255)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / s_ddls.len().max(1) as f32;
        eprintln!(
            "[TB-2 TURN ExactRiverOracle] pot={pot} unconstrained={:.4}({pct_oracle:.3}%) locked_res={:.4}({:.3}%) root_l1={root_l1:.5}",
            oracle_res.unconstrained,
            oracle_res.locked_residual,
            100.0 * oracle_res.locked_residual / pot,
        );
        assert!(
            pct_oracle <= 0.5,
            "ExactRiverOracle Turn TB-2 unconstrained exploitability {pct_oracle:.3}% > 0.5% pot"
        );

        let mut g_zero = tiny_turn_game();
        let zero_res =
            ddls_tb2_locked_resolve_exploitability_detail(&mut g_zero, &ZeroNet, &cfg, 100, 300);
        let pct_zero = 100.0 * zero_res.unconstrained / pot;
        eprintln!(
            "[TB-2 TURN ZeroNet NegCtrl] pot={pot} unconstrained={:.4}({pct_zero:.3}%) locked_res={:.4}({:.3}%)",
            zero_res.unconstrained,
            zero_res.locked_residual,
            100.0 * zero_res.locked_residual / pot,
        );
        assert!(g_zero.locked_node_count() > 0);
        assert!(
            zero_res.unconstrained > zero_res.locked_residual,
            "unconstrained ({:.4}) must exceed locked_residual ({:.4})",
            zero_res.unconstrained,
            zero_res.locked_residual
        );
        assert!(
            pct_zero > 2.0,
            "ZeroNet Turn negative control {pct_zero:.3}% must exceed 2.0% pot"
        );
    }

    #[cfg(feature = "inference")]
    #[test]
    #[ignore = "TB-2 Flop ONNX exploitability:設 SLAB_TURN_CFVNET_ONNX=<path/cfvnet_turn.onnx> 再 --ignored --nocapture"]
    fn tb2_flop_onnx_locked_resolve_exploitability() {
        let path = std::env::var("SLAB_TURN_CFVNET_ONNX")
            .or_else(|_| std::env::var("SLAB_CFVNET_ONNX"))
            .expect("需設定 SLAB_TURN_CFVNET_ONNX 或 SLAB_CFVNET_ONNX");
        let net = slab_nn::OnnxCfvNet::from_file(&path).expect("載入 Turn-Net ONNX");
        let cfg = DdlsConfig {
            truncate_at_turn: true,
            truncate_at_river: false,
        };

        let make_matched_flop = |oop: &str, ip: &str, flop: [Card; 3], stack: i32| -> SlabGame {
            let bet = BetSizeOptions::try_from(("50%, a", "2.5x")).unwrap();
            let tc = TreeConfig {
                initial_state: BoardState::Flop,
                starting_pot: 100,
                effective_stack: stack,
                rake_rate: 0.0,
                rake_cap: 0.0,
                flop_bet_sizes: [bet.clone(), bet.clone()],
                turn_bet_sizes: [bet.clone(), bet.clone()],
                river_bet_sizes: [bet.clone(), bet],
                turn_donk_sizes: None,
                river_donk_sizes: None,
                add_allin_threshold: 1.5,
                force_allin_threshold: 0.15,
                merging_threshold: 0.1,
            };
            SlabGame::new(
                CardConfig {
                    range: [oop.parse().unwrap(), ip.parse().unwrap()],
                    flop,
                    turn: None,
                    river: None,
                },
                ActionTree::new(tc).unwrap(),
            )
            .unwrap()
        };

        let spot_builders: Vec<(&str, Box<dyn Fn() -> SlabGame>)> = vec![
            ("e3_flop_75", Box::new(tb3_e3_flop_game)),
            (
                "flop_matched_spr3",
                Box::new(move || {
                    make_matched_flop(
                        "QQ+,AQs+,KQs,AKo",
                        "JJ+,AJs+,KQs,AQo",
                        [
                            Card::new(Rank::Ace, Suit::Spades),
                            Card::new(Rank::King, Suit::Diamonds),
                            Card::new(Rank::Seven, Suit::Clubs),
                        ],
                        300,
                    )
                }),
            ),
            (
                "flop_matched_spr9",
                Box::new(move || {
                    make_matched_flop(
                        "JJ+,AQs+,KQs,AKo",
                        "TT+,AJs+,KQs,AQo+",
                        [
                            Card::new(Rank::Ten, Suit::Spades),
                            Card::new(Rank::Eight, Suit::Spades),
                            Card::new(Rank::Three, Suit::Clubs),
                        ],
                        900,
                    )
                }),
            ),
        ];

        eprintln!("[TB-2 FLOP] Turn-Net={path}");
        for (label, build_game) in spot_builders {
            let mut exact = build_game();
            let pot = exact.tree_config.starting_pot as f32;
            let spr = exact.tree_config.effective_stack as f32 / pot;
            let nodes = exact.node_arena.len();
            exact.run_iterations(600);
            exact.finalize();
            let expl_exact = exact.compute_exploitability();
            let s_exact = exact.root_average_strategy();

            let (expl_ddls, s_ddls, flop_nodes) =
                ddls_tb2_flop_exact_continuation_exploitability(&mut exact, &net, &cfg, 150);
            assert!(flop_nodes > 0 && expl_ddls.is_finite() && expl_ddls >= 0.0);

            let root_l1: f32 = s_ddls
                .iter()
                .zip(&s_exact)
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / s_ddls.len().max(1) as f32;

            let pct_exact = 100.0 * expl_exact / pot;
            let pct_ddls = 100.0 * expl_ddls / pot;
            let pct_gap = 100.0 * (expl_ddls - expl_exact) / pot;
            let verdict = if pct_ddls <= 2.0 { "GO" } else { "NO-GO" };
            eprintln!(
                "[TB-2 FLOP] spot={label} nodes={nodes} pot={pot} spr={spr:.2} expl_exact={expl_exact:.4}({pct_exact:.3}%) expl_ddls={expl_ddls:.4}({pct_ddls:.3}%) NN-gap={pct_gap:.3}% flop_nodes={flop_nodes} root_l1={root_l1:.5} verdict={verdict}"
            );
        }
    }

    #[cfg(feature = "inference")]
    #[test]
    #[ignore = "Wide real preflop chart range Flop TB-2 stress test (--ignored --nocapture)"]
    fn tb2_flop_wide_preflop_onnx_stress() {
        use std::time::Instant;

        let exact_iters: u32 = std::env::var("SLAB_TB2_EXACT_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(255);
        let ddls_iters: u32 = std::env::var("SLAB_TB2_DDLS_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(150);
        let wide_filter = std::env::var("SLAB_TB2_WIDE_FILTER").unwrap_or_default();

        let default_models = [
            (
                "new_100k".to_owned(),
                "C:/pokersolver/pokersolver/solver-lab/data/cfvnet_turn_gpu_v2_100k.onnx"
                    .to_owned(),
            ),
            (
                "legacy_1m".to_owned(),
                "C:/pokersolver/pokersolver/solver-lab/data/cfvnet_turn.onnx".to_owned(),
            ),
        ];
        let model_specs: Vec<(String, String)> = match std::env::var("SLAB_TURN_CFVNET_ONNX_LIST") {
            Ok(raw) if !raw.trim().is_empty() => raw
                .split(';')
                .filter_map(|item| {
                    let item = item.trim();
                    if item.is_empty() {
                        return None;
                    }
                    let (name, path) = item.split_once('=')?;
                    Some((name.trim().to_owned(), path.trim().to_owned()))
                })
                .collect(),
            _ => default_models.to_vec(),
        };
        let loaded_nets: Vec<(String, slab_nn::OnnxCfvNet)> = model_specs
            .iter()
            .map(|(name, path)| {
                let net = slab_nn::OnnxCfvNet::from_file(path)
                    .unwrap_or_else(|e| panic!("載入 {name} ({path}) 失敗: {e}"));
                (name.clone(), net)
            })
            .collect();

        let cfg = DdlsConfig {
            truncate_at_turn: true,
            truncate_at_river: false,
        };

        struct WideSpotSpec {
            label: &'static str,
            oop: &'static str,
            ip: &'static str,
            flop: [Card; 3],
            stack: i32,
        }

        let specs = [
            WideSpotSpec {
                label: "3bp_co_vs_btn_dry",
                oop: "AQs,AJs,ATs,A9s,A5s,KQs,KJs,KTs,K9s,AQo,KQo,QJs,QTs,Q9s,AJo,JTs,J9s,T9s,T8s,99,98s,88,87s,77,76s,66,65s,55,44",
                ip: "AA,AKs,AQs,AJs,A8s,A7s,A6s,A3s,A2s,AKo,KK,K8s,AQo,QQ,Q8s,QJo,J8s,KTo,A9o,86s,75s,65s,64s,54s,43s",
                flop: [
                    Card::new(Rank::King, Suit::Spades),
                    Card::new(Rank::Eight, Suit::Diamonds),
                    Card::new(Rank::Three, Suit::Clubs),
                ],
                stack: 350,
            },
            WideSpotSpec {
                label: "3bp_bb_vs_btn_wet",
                oop: "AA,AKs,AQs,AJs,ATs,AKo,KK,KQs,KJs,KTs,AQo,KQo,QQ,QJs,QTs,AJo,JJ,JTs,TT,99,76s,75s,74s,73s,Q6o,65s,64s,63s,K5o,Q5o,75o,65o,54s,53s,52s,K4o,43s,42s,A3o,K3o,32s,A2o,K2o",
                ip: "ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,KQs,KJs,KTs,K9s,K8s,K7s,KQo,QJs,QTs,Q9s,Q8s,AJo,KJo,QJo,JTs,J9s,J8s,ATo,KTo,T9s,T8s,T7s,A9o,98s,97s,88,87s,77,76s,66,65s,55,44,33,22",
                flop: [
                    Card::new(Rank::Jack, Suit::Hearts),
                    Card::new(Rank::Nine, Suit::Hearts),
                    Card::new(Rank::Six, Suit::Clubs),
                ],
                stack: 350,
            },
            WideSpotSpec {
                label: "srp_bb_vs_utg_spr9",
                oop: "AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,AKo,KQs,KJs,KTs,K9s,K8s,K7s,K6s,K5s,AQo,KQo,QJs,QTs,Q9s,Q8s,Q7s,AJo,KJo,QJo,JJ,JTs,J9s,J8s,J7s,ATo,KTo,QTo,JTo,TT,T9s,T8s,T7s,99,98s,97s,96s,88,87s,77,66,55,44,33,22",
                ip: "AA,AKs,AQs,AJs,ATs,A9s,A5s,AKo,KK,KQs,KJs,KTs,AQo,QQ,QJs,QTs,JJ,JTs,TT,T9s,99,98s,88,77,66",
                flop: [
                    Card::new(Rank::Queen, Suit::Spades),
                    Card::new(Rank::Ten, Suit::Diamonds),
                    Card::new(Rank::Four, Suit::Clubs),
                ],
                stack: 900,
            },
            WideSpotSpec {
                label: "srp_bb_vs_co_spr6",
                oop: "A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,KTs,K9s,K8s,K7s,K6s,K5s,K4s,K3s,K2s,QTs,Q9s,Q8s,Q7s,Q6s,Q5s,Q4s,KJo,QJo,JTs,J9s,J8s,J7s,J6s,J5s,J4s,ATo,KTo,QTo,JTo,T9s,T8s,T7s,T6s,T5s,T4s,A9o,K9o,Q9o,J9o,T9o,99,98s,97s,96s,95s,94s,A8o,98o,88,87s,86s,77,66,A5o,55,44,33,22",
                ip: "AA,AKs,AQs,AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,AKo,KK,KQs,KJs,KTs,K9s,K8s,K7s,AQo,KQo,QQ,QJs,QTs,Q9s,Q8s,AJo,KJo,QJo,JJ,JTs,J9s,J8s,ATo,KTo,QTo,JTo,TT,T9s,T8s,A9o,99,98s,97s,88,87s,86s,77,76s,75s,66,65s,64s,55,54s,44,43s,33,22",
                flop: [
                    Card::new(Rank::Ace, Suit::Clubs),
                    Card::new(Rank::Seven, Suit::Spades),
                    Card::new(Rank::Two, Suit::Diamonds),
                ],
                stack: 600,
            },
            WideSpotSpec {
                label: "srp_bb_vs_btn_spr35",
                oop: "A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,K9s,K8s,K7s,K6s,K5s,K4s,K3s,K2s,Q9s,Q8s,Q7s,Q6s,Q5s,Q4s,Q3s,Q2s,KJo,QJo,J9s,J8s,J7s,J6s,J5s,J4s,J3s,J2s,ATo,KTo,QTo,JTo,T9s,T8s,T7s,T6s,T5s,T4s,T3s,T2s,A9o,K9o,Q9o,J9o,T9o,98s,97s,96s,95s,94s,93s,92s,A8o,K8o,Q8o,J8o,T8o,98o,88,87s,86s,85s,84s,83s,82s,A7o,K7o,Q7o,J7o,T7o,97o,87o,77,72s,A6o,K6o,J6o,T6o,96o,86o,76o,66,62s,A5o,55,A4o,44,33,22",
                ip: "AA,AKs,AQs,AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,AKo,KK,KQs,KJs,KTs,K9s,K8s,K7s,K6s,K5s,K4s,K3s,K2s,AQo,KQo,QQ,QJs,QTs,Q9s,Q8s,Q7s,Q6s,Q5s,Q4s,Q3s,Q2s,AJo,KJo,QJo,JJ,JTs,J9s,J8s,J7s,J6s,ATo,KTo,QTo,JTo,TT,T9s,T8s,T7s,T6s,A9o,K9o,Q9o,J9o,T9o,99,98s,97s,96s,A8o,K8o,Q8o,J8o,T8o,98o,88,87s,86s,85s,A7o,K7o,97o,87o,77,76s,75s,74s,A6o,76o,66,65s,64s,A5o,55,54s,53s,A4o,44,43s,A3o,33,32s,A2o,22",
                flop: [
                    Card::new(Rank::Nine, Suit::Spades),
                    Card::new(Rank::Seven, Suit::Diamonds),
                    Card::new(Rank::Four, Suit::Spades),
                ],
                stack: 350,
            },
        ];

        let build_wide_game = |spec: &WideSpotSpec| -> SlabGame {
            let bet = BetSizeOptions::try_from(("50%, a", "2.5x")).unwrap();
            let tc = TreeConfig {
                initial_state: BoardState::Flop,
                starting_pot: 100,
                effective_stack: spec.stack,
                rake_rate: 0.0,
                rake_cap: 0.0,
                flop_bet_sizes: [bet.clone(), bet.clone()],
                turn_bet_sizes: [bet.clone(), bet.clone()],
                river_bet_sizes: [bet.clone(), bet],
                turn_donk_sizes: None,
                river_donk_sizes: None,
                add_allin_threshold: 1.5,
                force_allin_threshold: 0.15,
                merging_threshold: 0.1,
            };
            SlabGame::new(
                CardConfig {
                    range: [spec.oop.parse().unwrap(), spec.ip.parse().unwrap()],
                    flop: spec.flop,
                    turn: None,
                    river: None,
                },
                ActionTree::new(tc).unwrap(),
            )
            .unwrap()
        };

        eprintln!(
            "[TB-2 WIDE] exact_iters={exact_iters} ddls_iters={ddls_iters} filter={wide_filter:?}"
        );
        for spec in &specs {
            if !wide_filter.is_empty() && !spec.label.contains(&wide_filter) {
                continue;
            }
            let t_exact = Instant::now();
            let mut exact = build_wide_game(spec);
            let pot = exact.tree_config.starting_pot as f32;
            let spr = exact.tree_config.effective_stack as f32 / pot;
            let nodes = exact.node_arena.len();
            let mem_mb = exact.memory_usage() as f64 / (1024.0 * 1024.0);
            let h0 = exact.private_cards[0].len();
            let h1 = exact.private_cards[1].len();
            exact.run_iterations(exact_iters);
            exact.finalize();
            let expl_exact = exact.compute_exploitability();
            let s_exact = exact.root_average_strategy();
            let exact_s = t_exact.elapsed().as_secs_f64();
            let pct_exact = 100.0 * expl_exact / pot;
            eprintln!(
                "[TB-2 WIDE SPOT] spot={} spr={spr:.2} nodes={nodes} mem_mb={mem_mb:.1} h0={h0} h1={h1} expl_exact={expl_exact:.4}({pct_exact:.3}%) exact_s={exact_s:.2}",
                spec.label
            );

            let mut run_eval = |model_name: &str, net: &dyn CfvNet| {
                let t0 = Instant::now();
                let (expl, s_ddls, flop_nodes) =
                    ddls_tb2_flop_exact_continuation_exploitability(&mut exact, net, &cfg, ddls_iters);
                let elapsed_s = t0.elapsed().as_secs_f64();
                assert!(flop_nodes > 0 && expl.is_finite() && expl >= 0.0);
                let root_l1: f32 = s_ddls
                    .iter()
                    .zip(&s_exact)
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f32>()
                    / s_ddls.len().max(1) as f32;
                let pct_unconstrained = 100.0 * expl / pot;
                let pct_gap = 100.0 * (expl - expl_exact) / pot;
                let verdict = if pct_unconstrained <= 2.0 { "GO" } else { "NO-GO" };
                eprintln!(
                    "[TB-2 WIDE] spot={} model={model_name} unconstrained={expl:.4}({pct_unconstrained:.3}%) NN-gap={pct_gap:.3}% flop_nodes={flop_nodes} root_l1={root_l1:.5} elapsed_s={elapsed_s:.2} verdict={verdict}",
                    spec.label
                );
            };

            run_eval("zero_net", &ZeroNet);
            for (name, net) in &loaded_nets {
                run_eval(name, net);
            }
        }
    }
}
