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
//! **參考實作 option (a) — chance 節點邊界(設計 §3.2.2,未採為主路徑):**
//! [`is_truncation_boundary`](含 H4 `prev_player` 守衛)/ [`boundary_pbs`] / [`cfvnet_boundary`] 保留供對照;
//! 其 NN 須輸出 chance-summed-over-next-card CFV(M-B1 未訓此標籤)→ 故未採用。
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
//!    > 設計 §3.2.2 的 option (a)「chance 節點邊界 + chance-summed NN」對應的
//!    > [`is_truncation_boundary`] / [`boundary_pbs`] / [`cfvnet_boundary`] **保留作參考實作**(未採為主路徑)。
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

use slab_core::{
    combo_index, Action, Card, HoleCards, Street, NUM_COMBOS, PLAYER_CHANCE_FLAG, PLAYER_IP,
    PLAYER_MASK, PLAYER_OOP, PLAYER_TERMINAL_FLAG,
};
use slab_core::game::GameNode; // is_terminal/is_chance/player/regrets 等 trait 方法(ddls_recursive 用)
use slab_nn::{pbs_features, CfvNet, CfvOutput, PbsInput};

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
        Self { truncate_at_turn: true, truncate_at_river: true }
    }
}

/// 判別一個節點是否為**策略性發牌**截斷邊界(設計書 §3.2.1)。
///
/// 條件:① 是 chance 節點;② **prev_player ∈ {OOP, IP}**(排除 all-in 跨街自動發牌鏈,
/// 其 `prev_player == PLAYER_CHANCE` —— H4 守衛);③ 該 chance 所發的街與 `cfg` 啟用的截斷街相符
/// (turn-deal:`turn` 未發;river-deal:`turn` 已發、`river` 未發)。
#[inline]
pub fn is_truncation_boundary(node: &SlabNode, cfg: &DdlsConfig) -> bool {
    // ① chance 節點(player bit2)。
    if node.player & PLAYER_CHANCE_FLAG == 0 {
        return false;
    }
    // ② prev_player 守衛:chance 節點 player = PLAYER_CHANCE_FLAG | prev_player;
    //    prev == PLAYER_CHANCE(2)= all-in 自動發牌鏈 → 非策略性 → 不截斷(H4)。
    let prev = node.player & PLAYER_MASK;
    if prev != PLAYER_OOP && prev != PLAYER_IP {
        return false;
    }
    // ③ 街道(節點自帶 turn/river,發牌前)。
    let turn_deal = node.turn.is_none();
    let river_deal = node.turn.is_some() && node.river.is_none();
    (cfg.truncate_at_turn && turn_deal) || (cfg.truncate_at_river && river_deal)
}

/// 在邊界節點組 2920 維 PBS 向量(復用 `slab_nn::pbs_features`)。
///
/// board / street 由**節點自帶** `turn`/`river` + `card_config.flop` 推導(river 在邊界恒未發);
/// pot / stack 由 `tree_config` + `node.amount`(每方累積下注差額)推導;reach 由呼叫端(未來 `ddls_recursive`)
/// 沿樹傳入(各長 [`NUM_COMBOS`]);行動視角取 OOP(街道根 OOP 先行)。
pub fn boundary_pbs(game: &SlabGame, node: &SlabNode, r_oop: &[f32], r_ip: &[f32]) -> Vec<f32> {
    // 先決條件:截斷邊界 chance 節點 river 必未發。誤用於已發 river 節點會少推一張牌 → street 靜默編錯(無 panic)。
    debug_assert!(
        node.river.is_none(),
        "boundary_pbs 僅限截斷邊界節點(river 未發);誤用於已發 river 節點會靜默編錯 street"
    );
    let cc = &game.card_config;
    let mut board = vec![cc.flop[0], cc.flop[1], cc.flop[2]];
    if let Some(t) = node.turn {
        board.push(t);
    }
    // street = 邊界**發牌前**狀態之街道(設計 §3.2.2 chance-summed 解讀:PBS 描述「發該街牌完成前」的公共狀態):
    //   turn-deal(turn 未發,3 牌)→ Street::Flop;river-deal(turn 已發、river 未發,4 牌)→ Street::Turn。
    //   ⚠️ 見模組頂「開放設計決策」#1:若改用 river-root NN(M-B1 exporter 現訓練的),邊界須移至 river-root
    //   (5 牌、Street::River),屆時此處需改寫。`_` 在合法邊界不可達 → `unreachable!` 防未來誤用靜默錯。
    let street = match board.len() {
        3 => Street::Flop,
        4 => Street::Turn,
        n => unreachable!("邊界 board 長度 {n} 不合法(river 未發 → 只能 3 或 4)"),
    };
    // node.amount = 自初始籌碼計的每方累積下注差額 → pot 加 2×、stack 減 1×。
    let amt = node.amount.max(0);
    let pot = (game.tree_config.starting_pot + 2 * amt).max(0) as u32;
    let stack = (game.tree_config.effective_stack - amt).max(0) as u32;
    pbs_features(&PbsInput {
        r_oop,
        r_ip,
        board: &board,
        street,
        acting_position: PLAYER_OOP as usize,
        pot,
        stack,
        rake_rate: game.tree_config.rake_rate as f32,
    })
}

/// 邊界 splice:組 PBS → 查 `CfvNet` → 回兩玩家 chance-summed per-hand CFV([`CfvOutput`])。
///
/// **gate B 契約**:`CfvOutput` 為 **per-hand 直接對映**(已含 cf 除數 + 下一張牌期望)→ 未來 `ddls_recursive`
/// 呼叫端**逐手直接對應**,**不再乘除 cf 或對子節點求和**。
/// ⚠️ **但單位**:`CfvOutput` 為 **pot-normalised**(訓練標籤 ÷pot),oracle `result` 為**籌碼單位** →
/// `ddls_recursive` 寫入前**必須 ×pot 還原**(見模組頂「開放設計決策」#2)。「直接寫入」指對映直接,非免單位換算。
pub fn cfvnet_boundary(
    game: &SlabGame,
    node: &SlabNode,
    r_oop: &[f32],
    r_ip: &[f32],
    net: &dyn CfvNet,
) -> CfvOutput {
    let pbs = boundary_pbs(game, node, r_oop, r_ip);
    // 快速失敗:PBS 維度須與 NN input_dim 一致(否則延遲到 ort 推論才 shape-mismatch panic,難定位根因)。
    debug_assert_eq!(
        pbs.len(),
        slab_nn::PBS_INPUT_DIM,
        "PBS 維度({})須 == NN input_dim {}",
        pbs.len(),
        slab_nn::PBS_INPUT_DIM
    );
    net.boundary_cfv(&pbs)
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
    // ×pot 還原(fork #2):pot-normalised → chip-unit。pot 與 river_root_pbs 同式(同一 river-root)。
    let amt = node.amount.max(0);
    let pot = (game.tree_config.starting_pot + 2 * amt).max(0) as f32;
    for v in out.cfv_oop.iter_mut() {
        *v *= pot;
    }
    for v in out.cfv_ip.iter_mut() {
        *v *= pot;
    }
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
        debug_assert!(out.is_well_formed(), "river-root splice 須 oop/ip 各 {NUM_COMBOS} 長");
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
    let river = node.river.expect("river-root river 已發(is_river_root_boundary 保證)");
    let r_oop_1326 = scatter_reach_river_blocked(r_oop, &d.private_cards[PLAYER_OOP as usize], river);
    let r_ip_1326 = scatter_reach_river_blocked(r_ip, &d.private_cards[PLAYER_IP as usize], river);
    river_root_pbs(game, node, &r_oop_1326, &r_ip_1326)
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
    let cfv = if player == PLAYER_OOP as usize { &out.cfv_oop } else { &out.cfv_ip };
    // river 阻擋手 → 0(其 reach=0、上游 river chance 聚合亦不計;與全解該手 CFV→0 一致)。
    for (h, &(a, b)) in d.private_cards[player].iter().enumerate() {
        dst[h] = if a == river || b == river {
            0.0
        } else {
            cfv[combo_index(HoleCards::new(a, b).expect("private_cards combo 必相異"))] * pot
        };
    }
}

/// river-root 邊界 splice(**單筆**):PBS → `CfvNet`(原始)→ ×pot + gather 回 `result`。
/// chance fanout 對多 river-root 邊界改走 [`CfvNet::boundary_cfv_batch`] 批次(見 chance 分支),
/// 與此單筆**逐位元等價**(同 PBS、同 net、×pot/gather 共用 helper)。
fn ddls_river_root_splice(
    result: &mut [f32],
    game: &SlabGame,
    node: &SlabNode,
    player: usize,
    r_oop: &[f32],
    r_ip: &[f32],
    d: &EvalData,
    net: &dyn CfvNet,
) {
    let pbs = boundary_pbs_scattered(game, node, r_oop, r_ip, d);
    let out = net.boundary_cfv(&pbs);
    gather_boundary_cfv_into(result, &out, player, node, river_root_pot(game, node), d);
}

/// forward reach(private_cards 順序)→ 1326 canonical,且**含 `river` 的 combo 歸 0**
/// (對齊 exporter 5-board 過濾:訓練時 river 子博弈的 private_cards 已排除 river 阻擋手)。
fn scatter_reach_river_blocked(reach: &[f32], cards: &[(Card, Card)], river: Card) -> Vec<f32> {
    // 防上游傳入長度不符的 reach 被 zip 靜默截斷(否則部分 combo reach 悄悄歸 0、PBS 失真)。
    debug_assert_eq!(reach.len(), cards.len(), "reach 長度須 == private_cards[player] 手數");
    let mut out = vec![0.0f32; NUM_COMBOS];
    for (&w, &(a, b)) in reach.iter().zip(cards.iter()) {
        if a != river && b != river {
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
    net: &dyn CfvNet,
    scratch: &mut [Scratch],
) {
    let node = &game.node_arena[node_idx];

    // 截斷:river-root 邊界 → NN splice → **不遞迴**(整條 river 下注子樹被截掉)。
    if is_river_root_boundary(node, cfg) {
        ddls_river_root_splice(result, game, node, player, r_oop, r_ip, d, net);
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
            result, game, children.start, player, cfreach, r_oop, r_ip, params, d, cfg, net,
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
        let mut batch_actions: Vec<usize> = Vec::new();
        {
            let cfv = &mut frame.cfv; // 與 frame.strat 為不相交欄位 → 同時借用無衝突。
            let strat: &[f32] = &frame.strat;
            for a in 0..num_actions {
                let child = children.start + a;
                if is_river_root_boundary(&game.node_arena[child], cfg) {
                    // 邊界子:收集 PBS,NN 延到批次(此 slot 暫不填,批次後 gather)。
                    batch_pbs.extend_from_slice(&boundary_pbs_scattered(
                        game,
                        &game.node_arena[child],
                        r_oop,
                        r_ip,
                        d,
                    ));
                    batch_actions.push(a);
                } else {
                    // 非邊界子(終端 / 較深):cfreach = ÷cf 後整條 strat(同 oracle);forward reach 原樣傳下
                    // (chance 牌不改 belief;river 阻擋於邊界處理)。
                    let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
                    ddls_recursive(
                        &mut cfv[lo..hi], game, child, player, strat, r_oop, r_ip, params, d, cfg,
                        net, tail,
                    );
                }
            }
        }
        // 批次 NN → 分發(×pot + gather)到各邊界子的 cfv slot。
        if !batch_actions.is_empty() {
            let outs = net.boundary_cfv_batch(&batch_pbs, batch_actions.len());
            for (i, &a) in batch_actions.iter().enumerate() {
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
                // ⚠️ cf 尺度修正(2026-06-17,E0b 揪出):NN 邊界值 = **全 reach** 河根 CFV;非邊界子經
                // `cfreach/cf` 回傳已 ÷cf,邊界須同除 cf 才同尺度供 chance_sum(否則 ~cf× 過大)。
                // 對策略 scale-invariant(regret-matching 對 per-node 均勻尺度不變)故 TB-2 隱形;但值錯。
                // **不影響截斷關(TB-1):邊界不觸發 → 此迴圈不執行 → 逐位元不變。**
                for v in frame.cfv[lo..hi].iter_mut() {
                    *v /= cf;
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
        regret_matching_into(&mut frame.strat, &mut frame.denom, node.regrets(), num_actions);
        // forward reach:acting(= 英雄)reach × σ[a] 傳入子,對手 reach 原樣(§M10)。
        let acting = node.player();
        let r_acting = if acting == PLAYER_OOP as usize { r_oop } else { r_ip };
        for a in 0..num_actions {
            let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
            let base = a * num_hands;
            let child_acting: Vec<f32> =
                (0..num_hands).map(|h| r_acting[h] * frame.strat[base + h]).collect();
            let (cro, cri) = if acting == PLAYER_OOP as usize {
                (child_acting.as_slice(), r_ip)
            } else {
                (r_oop, child_acting.as_slice())
            };
            ddls_recursive(
                &mut frame.cfv[lo..hi], game, children.start + a, player, cfreach, cro, cri,
                params, d, cfg, net, tail,
            );
        }
        // node CFV = Σ_a σ[a]·cfv[a](共用 oracle SIMD)。
        crate::simd::node_cfv_mac(&mut result[..num_hands], &frame.strat, &frame.cfv, num_actions);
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
        regret_matching_into(&mut frame.strat, &mut frame.denom, node.regrets(), num_actions);
        let row_size = cfreach.len();
        // ②b §M10:對手(= acting)forward reach 需 **純** σ → 於 cfreach 乘入前快照。
        let acting = node.player();
        let r_acting = if acting == PLAYER_OOP as usize { r_oop } else { r_ip };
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
            let child_acting: Vec<f32> =
                (0..row_size).map(|h| r_acting[h] * pure_sigma[a * row_size + h]).collect();
            let (cro, cri) = if acting == PLAYER_OOP as usize {
                (child_acting.as_slice(), r_ip)
            } else {
                (r_oop, child_acting.as_slice())
            };
            ddls_recursive(
                &mut frame.cfv[lo..hi], game, children.start + a, player, &frame.strat[rlo..rhi],
                cro, cri, params, d, cfg, net, tail,
            );
        }
        crate::simd::node_cfv_sum(&mut result[..num_hands], &frame.cfv, num_actions);
    }
}

/// DDLS 固定迭代求解(與 [`SlabGame::run_iterations`] 對應,但走 [`ddls_recursive`] + CFVnet 邊界)。
///
/// `cfg` 全 false ⇒ 無截斷 ⇒ 與 `run_iterations` **逐位元相等(TB-1)**。副作用 = 樹上累積策略/遺憾更新;
/// 收尾平均策略仍用既有 [`SlabGame::finalize`]。**前提**:非壓縮、無鎖(`debug_assert` 於 `ddls_recursive`)。
pub fn ddls_run_iterations(game: &mut SlabGame, net: &dyn CfvNet, cfg: &DdlsConfig, num_iterations: u32) {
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
                &mut result, game, root, player, cfreach, r_oop, r_ip, &params, &d, cfg, net,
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
            out[base + h] = if de > 0.0 { strategy[base + h] / de } else { default };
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
    net: &dyn CfvNet,
    scratch: &mut [Scratch],
) {
    let node = &game.node_arena[node_idx];

    if is_river_root_boundary(node, cfg) {
        ddls_river_root_splice(result, game, node, player, r_oop, r_ip, d, net);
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
            result, game, children.start, player, cfreach, r_oop, r_ip, d, cfg, net, scratch,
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
        {
            let cfv = &mut frame.cfv;
            let strat: &[f32] = &frame.strat;
            for a in 0..num_actions {
                let child = children.start + a;
                if is_river_root_boundary(&game.node_arena[child], cfg) {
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
                        &mut cfv[lo..hi], game, child, player, strat, r_oop, r_ip, d, cfg, net, tail,
                    );
                }
            }
        }
        if !batch_actions.is_empty() {
            let outs = net.boundary_cfv_batch(&batch_pbs, batch_actions.len());
            for (i, &a) in batch_actions.iter().enumerate() {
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
                // ⚠️ cf 尺度修正:NN 邊界值 = **全 reach** 河根 CFV;非邊界子經 `cfreach/cf` 回傳已 ÷cf,
                // 邊界須同除 cf 才與之同尺度供 chance_sum(否則 ~cf× 過大;對策略 scale-invariant 故 TB-2 隱形)。
                for v in frame.cfv[lo..hi].iter_mut() {
                    *v /= cf;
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
        let r_acting = if acting == PLAYER_OOP as usize { r_oop } else { r_ip };
        for a in 0..num_actions {
            let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
            let base = a * num_hands;
            let child_acting: Vec<f32> =
                (0..num_hands).map(|h| r_acting[h] * frame.strat[base + h]).collect();
            let (cro, cri) = if acting == PLAYER_OOP as usize {
                (child_acting.as_slice(), r_ip)
            } else {
                (r_oop, child_acting.as_slice())
            };
            ddls_avg_cfv_recursive(
                &mut frame.cfv[lo..hi], game, children.start + a, player, cfreach, cro, cri, d, cfg,
                net, tail,
            );
        }
        crate::simd::node_cfv_mac(&mut result[..num_hands], &frame.strat, &frame.cfv, num_actions);
    } else {
        // 對手節點:σ̄ 乘進 cfreach(子 cfreach);forward reach × 純 σ̄;node CFV = Σ cfv[a];**不**累積。
        avg_strategy_local_into(&mut frame.strat, node, num_actions);
        let row_size = cfreach.len();
        let acting = node.player();
        let r_acting = if acting == PLAYER_OOP as usize { r_oop } else { r_ip };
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
            let child_acting: Vec<f32> =
                (0..row_size).map(|h| r_acting[h] * pure_sigma[a * row_size + h]).collect();
            let (cro, cri) = if acting == PLAYER_OOP as usize {
                (child_acting.as_slice(), r_ip)
            } else {
                (r_oop, child_acting.as_slice())
            };
            ddls_avg_cfv_recursive(
                &mut frame.cfv[lo..hi], game, children.start + a, player, &frame.strat[rlo..rhi],
                cro, cri, d, cfg, net, tail,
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
    let num_hands = game.private_cards[player].len();
    let d = game.eval_data();
    let cfreach = &game.initial_weights[player ^ 1];
    let r_oop = &game.initial_weights[PLAYER_OOP as usize];
    let r_ip = &game.initial_weights[PLAYER_IP as usize];
    let mut pool = vec![Scratch::default(); game.max_solve_depth + 1];
    let mut result = vec![0.0f32; num_hands];
    ddls_avg_cfv_recursive(
        &mut result, game, game.root_index, player, cfreach, r_oop, r_ip, &d, cfg, net, &mut pool,
    );
    result
}

// ───────── ReBeL Phase 0 de-risk:on-distribution river 訓練資料 harvest ─────────
// river-root 鎖定後 river 子樹**無**邊界(river 後無更多街)→ value pass(truncate off)永不呼叫 net;
// harvest 用此 no-op 佔位(被呼叫即 bug)。
struct HarvestNoNet;
impl CfvNet for HarvestNoNet {
    fn boundary_cfv(&self, _pbs: &[f32]) -> CfvOutput {
        CfvOutput { cfv_oop: vec![0.0; NUM_COMBOS], cfv_ip: vec![0.0; NUM_COMBOS] }
    }
}

/// per `private_cards[player]` 序 CFV → scatter 1326(÷pot;river 阻擋手歸 0),對齊 exporter 訓練標籤
/// convention(river-initial 的 private_cards 本就無 river-阻擋手 → 1326 對應位 = 0)。
fn scatter_cfv_river_blocked(cfv_ph: &[f32], cards: &[(Card, Card)], river: Card, pot: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; NUM_COMBOS];
    for (h, &(a, b)) in cards.iter().enumerate() {
        if a == river || b == river {
            continue;
        }
        out[combo_index(HoleCards::new(a, b).expect("private_cards combo 必相異"))] = cfv_ph[h] / pot;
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
    harvest_walk(game, game.root_index, &r_oop, &r_ip, &d, &mut pool, &mut out);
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
    let on = DdlsConfig { truncate_at_turn: false, truncate_at_river: true };
    if is_river_root_boundary(node, &on) {
        let pbs = boundary_pbs_scattered(game, node, r_oop, r_ip, d);
        let pot = river_root_pot(game, node);
        let off = DdlsConfig { truncate_at_turn: false, truncate_at_river: false };
        let no_net = HarvestNoNet;
        let no = d.private_cards[PLAYER_OOP as usize].len();
        let ni = d.private_cards[PLAYER_IP as usize].len();
        // CFV rooted 於 river-root:player=OOP → hero 節點(cfreach=對手 IP reach);player=IP → 對手節點。
        let mut cfv_oop = vec![0.0f32; no];
        ddls_avg_cfv_recursive(
            &mut cfv_oop, game, node_idx, PLAYER_OOP as usize, r_ip, r_oop, r_ip, d, &off, &no_net, pool,
        );
        let mut cfv_ip = vec![0.0f32; ni];
        ddls_avg_cfv_recursive(
            &mut cfv_ip, game, node_idx, PLAYER_IP as usize, r_oop, r_oop, r_ip, d, &off, &no_net, pool,
        );
        let river = node.river.expect("river-root river 已發");
        let y_oop = scatter_cfv_river_blocked(&cfv_oop, &d.private_cards[PLAYER_OOP as usize], river, pot);
        let y_ip = scatter_cfv_river_blocked(&cfv_ip, &d.private_cards[PLAYER_IP as usize], river, pot);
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
    let r_acting = if acting == PLAYER_OOP as usize { r_oop } else { r_ip };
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

/// 【⑤ TB-2 權威量測】把 DDLS(NN 邊界)解出的 **turn 平均策略鎖定** → **river 子樹精確重解** →
/// 全樹 [`compute_exploitability`](SlabGame::compute_exploitability)。回 σ̄_ddls(turn)+ 精確(river) 的
/// **全樹可剝削度**(籌碼;÷ 起始 pot 得尺度無關 go/no-go,設計書 §6 ≤ 2% pot)。
///
/// 對齊使用者「對精確解的可剝削度」裁決(2026-06-17):量到的是 **NN 誤差害 turn 策略偏掉、再被精確
/// best-response 剝削**的真實損失 —— **非**設計書 M11 的 in-arena 必要非充分量(那種把 NN 值當葉、
/// solver 本就對其最佳化 → 恆低、抓不到 NN 誤差)。
///
/// 步驟:① [`ddls_run_iterations`](截斷開、NN 邊界,`ddls_iters`)→ turn 節點累積 σ̄_ddls;
/// ② 鎖所有 turn 決策節點([`lock_turn_decision_nodes`]);③ [`SlabGame::reset_for_resolve`]
/// (保留鎖定手累積、歸零 river);④ [`SlabGame::run_iterations`](`resolve_iters`,精確、turn 凍結);
/// ⑤ [`SlabGame::finalize`] + `compute_exploitability`。**前提**:非壓縮、無預存鎖(全新 turn 樹)。
pub fn ddls_tb2_locked_resolve_exploitability(
    game: &mut SlabGame,
    net: &dyn CfvNet,
    cfg: &DdlsConfig,
    ddls_iters: u32,
    resolve_iters: u32,
) -> f32 {
    ddls_run_iterations(game, net, cfg, ddls_iters);
    lock_turn_decision_nodes(game);
    // 防假 GO:若無 turn 節點被鎖(如 ddls_iters 太小 → turn 累積全 0),reset+重解會退化成純精確解,
    // 量到 ~= expl_exact 卻與 NN 無關。此守門使該退化在 API 層即 panic,而非靜默回傳假 GO。
    assert!(
        game.locked_node_count() > 0,
        "TB-2:無 turn 決策節點被鎖定(ddls_iters={ddls_iters} 太小?)→ 退化成純精確重解 = 假 GO"
    );
    game.reset_for_resolve().expect("reset_for_resolve(非壓縮)");
    game.run_iterations(resolve_iters);
    game.finalize();
    game.compute_exploitability()
}

#[cfg(test)]
mod tests {
    use super::*; // 含 NUM_COMBOS / Action / PLAYER_* / Street(父模組已匯入)
    use crate::{CardConfig, SlabGame};
    use slab_core::{Card, Range, Rank, Suit};
    use slab_nn::PBS_INPUT_DIM;
    use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
    use slab_tree::bet_size::BetSizeOptions;

    /// mock CfvNet:回 pot-normalised 全 0(證 splice plumbing,不需訓練網路)。
    struct ZeroNet;
    impl CfvNet for ZeroNet {
        fn boundary_cfv(&self, pbs: &[f32]) -> CfvOutput {
            // mock 也驗 PBS 維度 → 讓 boundary_pbs/splice 維度錯在測試即曝露(非靜默忽略)。
            assert_eq!(pbs.len(), PBS_INPUT_DIM, "mock 驗 PBS 維度");
            CfvOutput { cfv_oop: vec![0.0; NUM_COMBOS], cfv_ip: vec![0.0; NUM_COMBOS] }
        }
    }

    fn chance_node(prev_player: u8, turn: Option<Card>, river: Option<Card>) -> SlabNode {
        let mut n = SlabNode { player: PLAYER_CHANCE_FLAG | prev_player, ..Default::default() };
        n.turn = turn;
        n.river = river;
        n
    }

    #[test]
    fn boundary_detection_logic() {
        let c = Card::new(Rank::Queen, Suit::Clubs);
        let turn_cfg = DdlsConfig { truncate_at_turn: true, truncate_at_river: false };
        let river_cfg = DdlsConfig { truncate_at_turn: false, truncate_at_river: true };
        let both = DdlsConfig::next_street();
        let none = DdlsConfig::default();

        // turn-deal(turn 未發,prev=OOP)。
        let turn_deal = chance_node(PLAYER_OOP, None, None);
        assert!(is_truncation_boundary(&turn_deal, &turn_cfg));
        assert!(is_truncation_boundary(&turn_deal, &both));
        assert!(!is_truncation_boundary(&turn_deal, &river_cfg));
        assert!(!is_truncation_boundary(&turn_deal, &none));

        // river-deal(turn 已發、river 未發,prev=IP)。
        let river_deal = chance_node(PLAYER_IP, Some(c), None);
        assert!(is_truncation_boundary(&river_deal, &river_cfg));
        assert!(is_truncation_boundary(&river_deal, &both));
        assert!(!is_truncation_boundary(&river_deal, &turn_cfg));

        // all-in 跨街自動發牌(prev = PLAYER_CHANCE=2)→ 守衛排除。
        let allin_deal = chance_node(slab_core::PLAYER_CHANCE, None, None);
        assert!(!is_truncation_boundary(&allin_deal, &both), "all-in 自動發牌不可為邊界(H4)");

        // 非 chance(player 節點)→ 永不為邊界。
        let player_node = SlabNode { player: PLAYER_OOP, ..Default::default() };
        assert!(!is_truncation_boundary(&player_node, &both));
        // 終端 → 永不為邊界。
        let terminal = SlabNode { player: slab_core::PLAYER_TERMINAL_FLAG | PLAYER_OOP, ..Default::default() };
        assert!(!is_truncation_boundary(&terminal, &both));
    }

    fn tiny_turn_game() -> SlabGame {
        let card_config = CardConfig {
            range: ["QQ+,AKs".parse::<Range>().unwrap(), "KK+,AQs+".parse::<Range>().unwrap()],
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

    #[test]
    fn boundary_pbs_and_splice_well_formed() {
        let game = tiny_turn_game();
        // river-deal 邊界節點(turn = 賽局的 turn、river 未發)。
        let node = chance_node(PLAYER_OOP, game.card_config.turn, None);
        let r = vec![0.25f32; NUM_COMBOS];
        let pbs = boundary_pbs(&game, &node, &r, &r);
        assert_eq!(pbs.len(), PBS_INPUT_DIM, "PBS 須 {PBS_INPUT_DIM} 維");

        let out = cfvnet_boundary(&game, &node, &r, &r, &ZeroNet);
        assert!(out.is_well_formed(), "splice 輸出須 oop/ip 各 {NUM_COMBOS} 長");
    }

    /// 整合 sanity:真 turn-initial 樹掃 node_arena → river-deal chance 節點在 truncate_at_river 下為邊界,
    /// 且 player/terminal 節點永不為邊界;truncate_at_turn-only / 全 false 時 0 邊界(turn 已發,無 turn-deal)。
    #[test]
    fn boundary_scan_on_real_turn_tree() {
        let game = tiny_turn_game();
        let river_cfg = DdlsConfig { truncate_at_turn: false, truncate_at_river: true };
        let turn_only = DdlsConfig { truncate_at_turn: true, truncate_at_river: false };
        let none = DdlsConfig::default();

        let mut n_river = 0usize;
        for node in &game.node_arena {
            if is_truncation_boundary(node, &river_cfg) {
                n_river += 1;
                // 邊界必為 chance + river-deal。
                assert!(node.player & PLAYER_CHANCE_FLAG != 0);
                assert!(node.turn.is_some() && node.river.is_none());
            }
            // turn-only 與 none 在 turn-initial 樹中應 0 邊界(無 turn-deal chance)。
            assert!(!is_truncation_boundary(node, &turn_only));
            assert!(!is_truncation_boundary(node, &none));
        }
        assert!(n_river > 0, "turn-initial 樹應有 ≥1 river-deal 邊界");
    }

    // ── option (b) river-root 截斷主路徑 ──────────────────────────────────────

    /// mock CfvNet:回 pot-normalised 常數 `c`(供驗 ×pot 換算)。
    struct ConstNet(f32);
    impl CfvNet for ConstNet {
        fn boundary_cfv(&self, pbs: &[f32]) -> CfvOutput {
            assert_eq!(pbs.len(), PBS_INPUT_DIM, "mock 驗 PBS 維度");
            CfvOutput { cfv_oop: vec![self.0; NUM_COMBOS], cfv_ip: vec![self.0; NUM_COMBOS] }
        }
    }

    /// 合成 river-root 節點(turn=Qc、river=Ah,與 tiny_turn_game flop Td9d6h 不衝突)。
    fn river_root_node(player: u8, prev: Action, amount: i32) -> SlabNode {
        let mut n = SlabNode { player, ..Default::default() };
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
        let on = DdlsConfig { truncate_at_turn: false, truncate_at_river: true };
        let off = DdlsConfig::default();

        // 策略性 river-root(決策、prev=Chance(river)、river 已發)→ 邊界。
        let rr = river_root_node(PLAYER_OOP, Action::Chance(river), 0);
        assert!(is_river_root_boundary(&rr, &on));
        assert!(!is_river_root_boundary(&rr, &off), "truncate 關 → 非邊界");

        // truncate_at_turn-only 不啟用 river 截斷(option (b) 只看 truncate_at_river)。
        let turn_only = DdlsConfig { truncate_at_turn: true, truncate_at_river: false };
        assert!(!is_river_root_boundary(&rr, &turn_only));

        // turn-root(prev=Chance(turn)、river 未發)→ 非 river-root 邊界。
        let mut tr = river_root_node(PLAYER_OOP, Action::Chance(turn), 0);
        tr.river = None;
        assert!(!is_river_root_boundary(&tr, &on));

        // all-in showdown river-root(終端)→ 終端排除(H4 免守衛)。
        let term = river_root_node(slab_core::PLAYER_TERMINAL_FLAG | PLAYER_OOP, Action::Chance(river), 0);
        assert!(!is_river_root_boundary(&term, &on), "all-in showdown river-root 非邊界(H4)");

        // river chance 節點(chance、river 未發)→ 非邊界(chance 排除)。
        let mut rc = river_root_node(PLAYER_CHANCE_FLAG | PLAYER_OOP, Action::Chance(turn), 0);
        rc.river = None;
        assert!(!is_river_root_boundary(&rc, &on));

        // river 內較深決策(prev≠Chance)→ 非街道根 → 非邊界。
        let deep = river_root_node(PLAYER_IP, Action::Bet(60), 60);
        assert!(!is_river_root_boundary(&deep, &on), "river 內較深決策非 river-root");

        // 病態:chance 旗標 + prev=Chance + river 已發(架構上不存在 → river chance 節點 river 必未發;
        //   但驗 chance 守衛優先短路,即使 prev/river 同時成立也排除)。
        let chance_with_river = river_root_node(PLAYER_CHANCE_FLAG | PLAYER_OOP, Action::Chance(river), 0);
        assert!(
            !is_river_root_boundary(&chance_with_river, &on),
            "chance 旗標優先排除(即使 prev=Chance、river 已發)"
        );
    }

    #[test]
    fn cfvnet_river_boundary_applies_pot() {
        let game = tiny_turn_game(); // starting_pot=100
        let r = vec![0.25f32; NUM_COMBOS];
        // amount=30 → river-root pot = 100 + 2×30 = 160。ConstNet(0.01) pot-norm → ×160 = 1.6 chip-unit。
        let node = river_root_node(PLAYER_OOP, Action::Chance(Card::new(Rank::Ace, Suit::Hearts)), 30);

        let pbs = river_root_pbs(&game, &node, &r, &r);
        assert_eq!(pbs.len(), PBS_INPUT_DIM, "river-root PBS 須 {PBS_INPUT_DIM} 維(5 牌 river)");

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

        let on = DdlsConfig { truncate_at_turn: false, truncate_at_river: true };
        let s = ddls_walk_eval(&game, &ZeroNet, &on, &r, &r);
        assert!(s.river_boundaries > 0, "turn 樹應 ≥1 river-root 截斷");
        assert_eq!(s.river_subtree_entries, 0, "截斷不變量:river 下注子樹完全不進入");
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

        assert_eq!(g_oracle.node_arena.len(), g_ddls.node_arena.len(), "節點數須相同");
        let mut checked = 0usize;
        for (i, (no, nd)) in g_oracle.node_arena.iter().zip(g_ddls.node_arena.iter()).enumerate() {
            let (ro, rd) = (no.regrets(), nd.regrets());
            assert_eq!(ro.len(), rd.len(), "節點 {i} regrets 長度不符");
            for (h, (a, b)) in ro.iter().zip(rd.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "節點 {i} regrets[{h}] 非逐位元相等:{a} vs {b}");
            }
            let (so, sd) = (no.strategy(), nd.strategy());
            assert_eq!(so.len(), sd.len(), "節點 {i} strategy 長度不符");
            for (h, (a, b)) in so.iter().zip(sd.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "節點 {i} strategy[{h}] 非逐位元相等:{a} vs {b}");
            }
            checked += 1;
        }
        assert!(checked > 0, "應比對 ≥1 節點");
    }

    /// turn 樹但 **OOP 與 IP range 手數不對稱**(AA=6 手 vs KK+,AQs+,KQs=多手)。
    fn asym_turn_game() -> SlabGame {
        let card_config = CardConfig {
            range: ["AA".parse::<Range>().unwrap(), "KK+,AQs+,KQs".parse::<Range>().unwrap()],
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
        for (i, (no, nd)) in g_oracle.node_arena.iter().zip(g_ddls.node_arena.iter()).enumerate() {
            for (h, (a, b)) in no.regrets().iter().zip(nd.regrets().iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "節點 {i} regrets[{h}] 非逐位元相等");
            }
            for (h, (a, b)) in no.strategy().iter().zip(nd.strategy().iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "節點 {i} strategy[{h}] 非逐位元相等");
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
                CfvOutput { cfv_oop: vec![0.0; NUM_COMBOS], cfv_ip: vec![0.0; NUM_COMBOS] }
            }
        }

        let mut game = tiny_turn_game();
        let range_sum: f32 = game.initial_weights[PLAYER_OOP as usize].iter().sum();
        assert!(range_sum > 0.0, "OOP range 非空");

        let net = CaptureNet { oop_sums: Mutex::new(Vec::new()) };
        let cfg = DdlsConfig { truncate_at_turn: false, truncate_at_river: true };
        ddls_run_iterations(&mut game, &net, &cfg, 1);

        let sums = net.oop_sums.lock().unwrap().clone();
        assert!(!sums.is_empty(), "truncate_at_river 的 turn 樹至少命中 1 個 river-root 邊界");
        let eps = 1e-3 * range_sum.max(1.0);
        // (a) ×σ 已乘入:至少一邊界嚴格 < range(②a 佔位會 == range → 失敗)。
        assert!(
            sums.iter().any(|&s| s < range_sum - eps),
            "無邊界 reach-sum < range-sum {range_sum} → ×σ 未乘入(疑回退 ②a):{sums:?}"
        );
        // (b) reach ∈ [0, range](σ≤1 + 阻擋單調縮小)。
        for (i, &s) in sums.iter().enumerate() {
            assert!(s >= 0.0, "邊界 {i} reach-sum 須非負:{s}");
            assert!(s <= range_sum + eps, "邊界 {i} reach-sum {s} 不應超 range-sum {range_sum}");
        }
    }

    /// **TB-2 鎖定生效 gate(快,ZeroNet 免 NN)**:防「鎖定沒套用 → reset+重解退化成精確解 = 假 GO」。
    /// 證 [`lock_turn_decision_nodes`] 在 DDLS 解後鎖到 **≥1 turn 決策節點**,且鎖到的**全是** turn 決策
    /// 節點(`!terminal && !chance && river.is_none()`)—— river-root 及更深(`river.is_some()`)不鎖。
    #[test]
    fn tb_b2_lock_turn_nodes_applies() {
        let mut g = tiny_turn_game();
        let cfg = DdlsConfig { truncate_at_turn: false, truncate_at_river: true };
        assert_eq!(g.locked_node_count(), 0, "解前無鎖");
        ddls_run_iterations(&mut g, &ZeroNet, &cfg, 16);
        lock_turn_decision_nodes(&mut g);
        let n_locked = g.locked_node_count();
        assert!(n_locked > 0, "lock_turn_decision_nodes 須鎖 ≥1 turn 決策節點(否則 TB-2 退化成精確解)");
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
        let path = match std::env::var("SLAB_CFVNET_ONNX") {
            Ok(p) => p,
            Err(_) => {
                eprintln!("[TB-B2 smoke] 跳過:未設 SLAB_CFVNET_ONNX");
                return;
            }
        };
        let net = slab_nn::OnnxCfvNet::from_file(&path).expect("載入 cfvnet onnx");
        let mut game = tiny_turn_game();
        let cfg = DdlsConfig { truncate_at_turn: false, truncate_at_river: true };
        ddls_run_iterations(&mut game, &net, &cfg, 64);
        game.finalize();
        let strat = game.root_average_strategy();
        assert!(!strat.is_empty(), "root 平均策略非空");
        assert!(strat.iter().all(|x| x.is_finite()), "root 平均策略須全有限(真 net 無 NaN/inf)");
        let full_arena_expl = game.compute_exploitability();
        assert!(full_arena_expl.is_finite(), "full-arena exploitability 須有限");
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
        let path = match std::env::var("SLAB_CFVNET_ONNX") {
            Ok(p) => p,
            Err(_) => {
                eprintln!("[TB-2] 跳過:未設 SLAB_CFVNET_ONNX");
                return;
            }
        };
        let net = slab_nn::OnnxCfvNet::from_file(&path).expect("載入 cfvnet onnx");
        let cfg = DdlsConfig { truncate_at_turn: false, truncate_at_river: true };
        let pot = 100.0f32; // tiny_turn_game starting_pot

        // 基準:全樹精確解的可剝削度(收斂地板;DDLS 應 ≥ 此)。
        let mut exact = tiny_turn_game();
        exact.run_iterations(1500);
        exact.finalize();
        let expl_exact = exact.compute_exploitability();

        // DDLS(NN 邊界)→ 鎖 turn → 精確重解 river → 全樹可剝削度。
        let mut g = tiny_turn_game();
        let expl_ddls = ddls_tb2_locked_resolve_exploitability(&mut g, &net, &cfg, 300, 1000);

        // 防假 GO:鎖定須生效(否則退化成精確重解)+ 量 σ̄_ddls vs σ̄_exact 差異。
        // L1≈0 = 可疑(鎖失敗 / NN 完美再現精確解);L1>0 + expl 低 = 真結果(NN 導引 turn 仍近最優)。
        let locked = g.locked_node_count();
        assert!(locked > 0, "TB-2 鎖定須生效(locked_node_count>0);否則退化成精確重解 = 假 GO");
        let (s_ddls, s_exact) = (g.root_average_strategy(), exact.root_average_strategy());
        let root_l1: f32 = s_ddls.iter().zip(&s_exact).map(|(a, b)| (a - b).abs()).sum::<f32>()
            / s_ddls.len().max(1) as f32;

        let pct_ddls = 100.0 * expl_ddls / pot;
        let pct_exact = 100.0 * expl_exact / pot;
        let pct_gap = 100.0 * (expl_ddls - expl_exact) / pot;
        eprintln!(
            "[TB-2] pot={pot} expl_exact={expl_exact:.4}({pct_exact:.3}%) \
             expl_ddls={expl_ddls:.4}({pct_ddls:.3}%) NN-gap={pct_gap:.3}%"
        );
        eprintln!(
            "[TB-2] locked_turn_nodes={locked} root-strat-L1(σ̄_ddls vs σ̄_exact)={root_l1:.5} \
             (≈0 ⇒ 鎖失敗或 NN 完美再現;>0 + 低 expl ⇒ 真:NN 導引 turn 仍近最優)"
        );
        eprintln!(
            "[TB-2] go/no-go(≤2% pot):{}",
            if pct_ddls <= 2.0 { "GO" } else { "NO-GO(NN 誤差過高 / range OOD / trunk 迭代不足)" }
        );
        assert!(expl_ddls.is_finite() && expl_ddls >= 0.0, "expl_ddls 須有限非負");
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

    /// 3 個風格不同的深 turn spot(濕連張 / 乾 A 高張 / 中張順面),掃 N=3 避免從單盤面妄下定論。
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
        let path = match std::env::var("SLAB_CFVNET_ONNX") {
            Ok(p) => p,
            Err(_) => {
                eprintln!("[TB-3] 跳過:未設 SLAB_CFVNET_ONNX");
                return;
            }
        };
        let net = slab_nn::OnnxCfvNet::from_file(&path).expect("載入 cfvnet onnx");
        let cfg = DdlsConfig { truncate_at_turn: false, truncate_at_river: true };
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

            let mut g = deep_turn_spots().into_iter().find(|(l, _)| *l == label).unwrap().1;
            let expl_ddls = ddls_tb2_locked_resolve_exploitability(&mut g, &net, &cfg, 300, 1000);

            let locked = g.locked_node_count();
            assert!(locked > 0, "TB-3 鎖定須生效");
            let (s_ddls, s_exact) = (g.root_average_strategy(), exact.root_average_strategy());
            let root_l1: f32 = s_ddls.iter().zip(&s_exact).map(|(a, b)| (a - b).abs()).sum::<f32>()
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
        let mse = pred.iter().zip(truth).map(|(p, t)| (p - t) * (p - t)).sum::<f32>() / n;
        mse.sqrt() / std.max(1e-12)
    }

    /// **reach-weighted** 相對 RMSE:以 per-hand 權重 w(= forward reach / range)加權。零 reach / 範圍外
    /// 手牌 w≈0 → 不污染(其 CFV 無意義、NN 未受約束會亂輸出)。這才是 CFV 誤差的正確比較基準。
    #[cfg(feature = "inference")]
    fn rel_rmse_weighted(pred: &[f32], truth: &[f32], w: &[f32]) -> f32 {
        let sw: f32 = w.iter().sum::<f32>().max(1e-12);
        let wmean = truth.iter().zip(w).map(|(t, &wi)| wi * t).sum::<f32>() / sw;
        let wvar = truth.iter().zip(w).map(|(t, &wi)| wi * (t - wmean) * (t - wmean)).sum::<f32>() / sw;
        let wmse = pred
            .iter()
            .zip(truth)
            .zip(w)
            .map(|((p, t), &wi)| wi * (p - t) * (p - t))
            .sum::<f32>()
            / sw;
        wmse.sqrt() / wvar.sqrt().max(1e-12)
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
        let path = match std::env::var("SLAB_CFVNET_ONNX") {
            Ok(p) => p,
            Err(_) => {
                eprintln!("[E0] 跳過:未設 SLAB_CFVNET_ONNX");
                return;
            }
        };
        let net = slab_nn::OnnxCfvNet::from_file(&path).expect("載入 cfvnet onnx");
        let cfg = DdlsConfig { truncate_at_turn: false, truncate_at_river: true };
        eprintln!("[E0] net={path}");
        eprintln!(
            "[E0] 量:DDLS(NN river 邊界)turn 解→鎖 turn+精確重解 river 的 root per-hand CFV \
             vs 全樹精確解 root CFV 的 rel-RMSE(value 空間;TB-2 可剝削度的 value 對偶)"
        );
        for (label, _) in deep_turn_spots() {
            // exact 基線(全樹精確解)。
            let mut exact = deep_turn_spots().into_iter().find(|(l, _)| *l == label).unwrap().1;
            exact.run_iterations(1500);
            exact.finalize();
            let ev_exact: Vec<Vec<f32>> = (0..2).map(|p| exact.expected_value_per_hand(p)).collect();

            // DDLS(NN 邊界)→ 鎖 turn → 精確重解 river → root CFV(完全解出 → expected_value_per_hand 有效)。
            let mut g = deep_turn_spots().into_iter().find(|(l, _)| *l == label).unwrap().1;
            ddls_run_iterations(&mut g, &net, &cfg, 300);
            lock_turn_decision_nodes(&mut g);
            assert!(g.locked_node_count() > 0, "E0 鎖定須生效(否則退化成精確解 → 假地板)");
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
        let path = match std::env::var("SLAB_CFVNET_ONNX") {
            Ok(p) => p,
            Err(_) => {
                eprintln!("[E0b] 跳過:未設 SLAB_CFVNET_ONNX");
                return;
            }
        };
        let net = slab_nn::OnnxCfvNet::from_file(&path).expect("載入 cfvnet onnx");
        let cfg = DdlsConfig { truncate_at_turn: false, truncate_at_river: true };
        eprintln!("[E0b] net={path}");
        eprintln!(
            "[E0b] 量 S1 = river-net 邊界誤差(同 σ̄_ddls turn 策略;NN river vs 精確重解 river 的 root CFV \
             rel-RMSE)→ 隔離 equilibrium 選擇,純測 river-net 當 turn-label 邊界夠不夠準(方案 B vs A 裁決數)"
        );
        for (label, _) in deep_turn_spots() {
            let mut g = deep_turn_spots().into_iter().find(|(l, _)| *l == label).unwrap().1;
            ddls_run_iterations(&mut g, &net, &cfg, 300);
            // bootstrap 標籤(NN river,平均策略)— 須在 lock/resolve 改動 game 之前讀。
            let boot: Vec<Vec<f32>> =
                (0..2).map(|p| ddls_bootstrap_root_cfv(&g, &net, &cfg, p)).collect();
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
            let ws_oop = rel_rmse_weighted(&boot[0], &semi[0], &w_oop);
            let ws_ip = rel_rmse_weighted(&boot[1], &semi[1], &w_ip);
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
            let mag = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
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
        let n_games: usize =
            std::env::var("SLAB_PHASE0_GAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(150);
        let iters: u32 =
            std::env::var("SLAB_PHASE0_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(500);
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
        eprintln!("[Phase0] {n} 個 on-dist river 樣本（{n_games} turn 賽局 × {iters} iters）→ {out}.bin");
    }

    /// 真 turn 樹掃 `is_river_root_boundary`:turn-root(prev=None)非邊界;每個邊界皆「決策 + prev=Chance +
    /// 5 牌 river」;掃描計數與走樹命中數**交叉核對**(走樹會訪每個 river-root 邊界恰一次)。
    #[test]
    fn river_root_boundary_scan_on_real_turn_tree() {
        let game = tiny_turn_game();
        let on = DdlsConfig { truncate_at_turn: false, truncate_at_river: true };

        // turn-root(prev_action=None)永不為 river-root 邊界(防條件誤放寬到 Action::None)。
        assert!(
            !is_river_root_boundary(&game.node_arena[game.root_index], &on),
            "turn-root(prev=None)非 river-root 邊界"
        );

        let mut n = 0usize;
        for node in &game.node_arena {
            if is_river_root_boundary(node, &on) {
                n += 1;
                assert!(node.player & (PLAYER_CHANCE_FLAG | PLAYER_TERMINAL_FLAG) == 0, "邊界須決策節點");
                assert!(matches!(node.prev_action, Action::Chance(_)), "邊界須街道根(prev=Chance)");
                assert!(node.turn.is_some() && node.river.is_some(), "邊界須 5 牌 river-root");
            }
        }
        assert!(n > 0, "turn 樹應有 ≥1 river-root 邊界");

        // 交叉核對:走樹訪每個 river-root 邊界恰一次(較深 river 節點 prev≠Chance、river 後無 chance → 無漏無重)。
        let r = vec![0.25f32; NUM_COMBOS];
        let s = ddls_walk_eval(&game, &ZeroNet, &on, &r, &r);
        assert_eq!(s.river_boundaries, n, "走樹命中數({})應 == 掃描計數({n})", s.river_boundaries);
    }

    // ───────── ReBeL Phase 1a:river-only self-play 骨架 + throughput 基準 ─────────

    /// river-initial 子賽局(Phase 1 單街骨架用;對齊 exporter `river_tree_config`)。
    /// bet "50%, a" / 2.5x、無 donk、pot 100、stack=stack。
    fn river_initial_game(oop: &str, ip: &str, flop: [Card; 3], turn: Card, river: Card, stack: i32) -> SlabGame {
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
            fn f(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
        }
        let n_games: usize =
            std::env::var("SLAB_P1A_GAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(100);
        let iters: u32 =
            std::env::var("SLAB_P1A_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(500);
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
                let mut rng = Sm(0x5EED_u64.wrapping_add(gi as u64).wrapping_mul(0x2545_F491_4F6C_DD1D));
                // 隨機 5 張相異 board
                let mut b = [0u8; 5];
                let mut k = 0;
                while k < 5 {
                    let c = (rng.next() % 52) as u8;
                    if !b[..k].contains(&c) { b[k] = c; k += 1; }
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

    /// **Phase 1 v2 §6 go/no-go**:turn 樹節點數(self-play 是否有意義)。
    /// river 樹 = 21 節點(太小、退化成 harvest);若 turn 樹也 < 1000 → 跳 Phase 2 flop 樹。
    #[test]
    fn p1a_prime_turn_tree_size() {
        for (name, g) in deep_turn_spots() {
            eprintln!("[P1a'] {name}: turn 樹節點數 = {}", g.node_arena.len());
        }
        // 所有 spot 都要 > 1000 才值得 self-play(否則退化)。
        let all_big = deep_turn_spots().iter().all(|(_, g)| g.node_arena.len() > 1000);
        assert!(all_big, "turn 樹節點數應 > 1000,否則 self-play 退化(跳 Phase 2)");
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
                assert!((new_opp[h] - r_opp0[h]).abs() < 1e-6, "opponent range 應不變");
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
        let (ca, cb) = hands_oop[0];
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
        assert!((sum_oop - 1.0).abs() < 1e-5, "chance 後 OOP range 總和應 = 1,實際 {sum_oop}");
        let sum_ip: f32 = new_ip.iter().sum();
        assert!((sum_ip - 1.0).abs() < 1e-5, "chance 後 IP range 總和應 = 1,實際 {sum_ip}");
    }

    /// **Phase 1c' 前置驗證**:覆寫 `initial_weights`(變形 range)後 re-solve 是否正常。
    /// 若 panic 或數值異常 → 1c' 的「同子賽局 + range 演化 re-solve」路徑走不通,需重建 game。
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

        // 覆寫 initial_weights + reset_for_resolve + re-solve
        g.initial_weights[PLAYER_OOP as usize] = deformed_oop.clone();
        g.initial_weights[PLAYER_IP as usize] = deformed_ip.clone();
        g.locked_nodes.clear();
        g.locked_hand_masks.clear();
        g.reset_for_resolve().expect("reset_for_resolve 應成功");
        g.run_iterations(100);
        g.finalize();

        // 驗證:re-solve 後根策略存在、可剝削度有限(非 NaN/inf)
        let expl = g.compute_exploitability();
        assert!(expl.is_finite() && expl >= 0.0, "re-solve 後可剝削度應有限 ≥0,實際 {expl}");
        eprintln!("[P1c'] 覆寫 range re-solve:可剝削度 = {expl:.4}(有限 → 路徑可行)");
    }
}
