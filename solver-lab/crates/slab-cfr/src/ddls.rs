//! Tier B —— DDLS(Depth-Limited Solving / 街道邊界截斷)邊界機制(`tier-b` feature)。
//!
//! 🔒 **加性鐵律**:本模組以 `#[cfg(feature = "tier-b")]` 隔離,**絕不修改** locked oracle
//! (`solve_recursive` / `evaluate_terminal` / `cfvalue_recursive` / `best_cfv_recursive` / `river_cfr.cu`)。
//! feature off(預設)→ 不編入 → 20 CPU + 6 GPU oracle gate 路徑逐位元不變。
//!
//! ## 本模組提供的「邊界機制」(M-B2 骨架,已可單測)
//! - [`DdlsConfig`]:截斷設定(turn / river 邊界)。
//! - [`is_truncation_boundary`]:**正確判別**策略性發牌 chance 邊界(設計書 §3.2.1):
//!   含 **`prev_player` 守衛**排除 all-in 跨街自動發牌鏈(H4 —— 否則會對 all-in 線注入 NN 近似、破壞 EV)。
//! - [`boundary_pbs`]:在邊界節點以節點自帶 board/pot + 傳入 reach 組 2920 維 PBS(復用 `slab_nn::pbs_features`)。
//! - [`cfvnet_boundary`]:邊界 splice —— PBS → `CfvNet::boundary_cfv`(**gate B 契約**:NN 輸出 =
//!   chance-summed per-hand CFV〔已含 cf 除數 + 下一張牌期望〕→ 呼叫端**直接寫入、不再乘除 cf 或求和**)。
//!
//! ## 待整合(M-B2 核心,非本骨架範圍)
//! 完整 `ddls_recursive`(設計書 §3.2.2):與 `solve_recursive` **並存**的**完整自我遞迴** DCFR+ 走樹,
//! 每處遞迴呼叫 `ddls_recursive` 自己(非 `solve_recursive`,否則截斷不傳播 → H2),只共用**無遞迴輔助**:
//! `evaluate_terminal`、regret-matching、chance 除數(45/44−dead)、`simd::node_cfv_mac`(mul-then-add 非 FMA)、
//! `chance_sum_with_iso`(f64 暫和 + 同構 swap 還原);在 [`is_truncation_boundary`] 為真的節點以
//! [`cfvnet_boundary`] 取代整條子樹遞迴。`truncate_*` 全 false 時須與 `solve_recursive` **逐位元相等(TB-1)**
//! —— 即每一處共用輔助的運算元/序/捨入皆須對齊,缺一即破位元。需訓練好的 `CfvNet` 才驗得了 TB-2 → 留待產出 `.onnx` 後做。
//!
//! ## ⚠️ 開放設計決策(`ddls_recursive` 整合前**必須定案**;對抗審查 `wf_abdea105` 揭露)
//! 本骨架忠實實作**設計書 §3.2.2 的「chance 節點邊界 + chance-summed NN」**(一次查詢取代整條子樹),
//! 但與 **M-B1 已建 exporter** 存在兩項須先消解的不一致:
//! 1. **NN 角色 / 邊界位置**:`is_truncation_boundary` 偵測的是**發牌前 chance 節點**(設計 §3.2.2,NN 須輸出
//!    chance-summed-over-next-card CFV);而 `slab-nn-export` 目前訓練的是 **river-root spot**(5 牌、`Street::River`、
//!    river-root CFV),角色不同。**二擇一**:(a) exporter 改產 chance-summed 標籤(訓練 chance-node NN);或
//!    (b) 截斷改於 **river-root**(5 牌)查 M-B1 的 river CFVnet —— 則 `is_truncation_boundary`/[`boundary_pbs`]
//!    須改偵測 river-root(`river.is_some()`、`Street::River`、board 5 牌)。**未定案前,`boundary_pbs` 的 street/board
//!    與 NN 訓練側會 mismatch。**
//! 2. **CfvOutput 單位**:`slab_nn::CfvOutput` 與訓練標籤為 **pot-normalised**(÷pot);但 oracle `result` 為**籌碼單位**。
//!    `ddls_recursive` 寫入前**必須 ×pot 還原**(或全線改 chip-unit)→ 否則 ~`starting_pot`× 系統性尺度偏差。
//!    gate B「直接寫入」指的是 per-hand 對映直接(免再乘除 cf / 免對子節點求和),**不**代表免單位換算。

use slab_core::{Street, PLAYER_CHANCE_FLAG, PLAYER_IP, PLAYER_MASK, PLAYER_OOP};
use slab_nn::{pbs_features, CfvNet, CfvOutput, PbsInput};

use crate::game::SlabGame;
use crate::node::SlabNode;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CardConfig, SlabGame};
    use slab_core::{Card, Range, Rank, Suit, NUM_COMBOS};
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
}
