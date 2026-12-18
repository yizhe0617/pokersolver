// 📌 來源 postflop-solver/src/game/mod.rs:34-115 (PostFlopGame 欄位)
// 📌 來源 postflop-solver/src/game/base.rs:20-117 (Game impl)
// 📌 來源 postflop-solver/src/game/base.rs:119-563 (建構邏輯)
// 📌 來源 postflop-solver/src/game/card.rs:106-245 (CardConfig::valid_indices / hand_strength)
//
// 移植說明(C2 / C3):
//   - oracle CardConfig 含 range[2]/flop[3]/turn/river(u8 sentinel NOT_DEALT=255);
//     slab-cfr CardConfig 以 Option<Card> 取代 turn/river sentinel(N-M3)。
//   - hand_strength 靜態全表:river-only 只填 (turn,river) 對應的一格,
//     以 card_pair_to_index(turn.index(), river.index()) 定址。
//   - node_arena 以 Vec<SlabNode> 代替 Vec<MutexLike<PostFlopNode>>;
//     build_tree_recursive 遞迴填入,無 unsafe。
//   - allocate_memory:per-node Vec<f32> resize(取代 oracle 全域 Vec<u8> + raw pointer)。
//   - Game trait impl:evaluate() 以 todo!("M1-D") 預留 D 段填入。

use std::mem::MaybeUninit;

use rayon::prelude::*;

use slab_core::{
    game::{
        Game, GameNode, StrengthItem, PLAYER_CHANCE_FLAG, PLAYER_FOLD_FLAG, PLAYER_MASK,
        PLAYER_TERMINAL_FLAG,
    },
    Action, Card, Range,
};
use slab_eval::Hand;
use slab_tree::action_tree::{ActionTree, BoardState, NodeView, TreeConfig};

use crate::node::SlabNode;

// ─────────────────────────────────────────────────────────────────────────────
// 輔助:card_pair_to_index(安全版 oracle card.rs:88-93)
// 📌 來源 postflop-solver/src/card.rs:88-93
// ─────────────────────────────────────────────────────────────────────────────

/// 把兩張公共牌的 index 轉成 0..1326 的 combo 索引。
/// 📌 來源 card.rs:88-93(公式: c1*(101-c1)/2 + c2 - 1,保證 c1 < c2)
#[inline]
fn card_pair_to_index(c1: u8, c2: u8) -> usize {
    let (lo, hi) = if c1 < c2 { (c1, c2) } else { (c2, c1) };
    lo as usize * (101 - lo as usize) / 2 + hi as usize - 1
}

// ─────────────────────────────────────────────────────────────────────────────
// 花色同構(M1-X2)型別與資料(📌 來源 card.rs:34-35 IsomorphismData / SwapList)
// ─────────────────────────────────────────────────────────────────────────────

/// 同構花色互換清單:`[player]` → 該玩家私牌陣列中需互換的 `(i, j)` 索引對。
/// 📌 來源 postflop-solver/src/card.rs:34(`type SwapList = [Vec<(u16, u16)>; 2];`)
pub(crate) type SwapList = [Vec<(u16, u16)>; 2];

/// `CardConfig::isomorphism` 的回傳:(ref_turn, card_turn, swap_turn, ref_river, card_river, swap_river)。
/// 📌 來源 card.rs:35(IsomorphismData)。slab 差異:`card_*` 存**原始 card index(u8 0..51)**
/// 而非 `Card` 型別(全部用途皆為 `1<<card` 位元 / `card&3` 花色 / `.len()`,u8 最貼合 oracle 算術)。
pub(crate) type IsomorphismData = (
    Vec<u8>,            // isomorphism_ref_turn:每個被消去 turn 牌 → 代表子索引
    Vec<u8>,            // isomorphism_card_turn:被消去的 turn 牌(原始 index)
    [SwapList; 4],      // isomorphism_swap_turn:[被消去花色] → 互換清單
    Vec<Vec<u8>>,       // isomorphism_ref_river:外層 turn card index(0..52)
    [Vec<u8>; 4],       // isomorphism_card_river:外層 turn 花色(turn&3)
    [[SwapList; 4]; 4], // isomorphism_swap_river:[turn 花色][被消去花色]
);

// ─────────────────────────────────────────────────────────────────────────────
// CardConfig — 牌面配置
// 📌 來源 postflop-solver/src/card.rs:37-49 (CardConfig)
// 差異:turn/river 改 Option<Card>(N-M3);range 用 slab_core::Range。
// ─────────────────────────────────────────────────────────────────────────────

/// 牌面配置:手牌範圍、公共牌。
///
/// # NOT_DEALT 表示
/// oracle 以 `NOT_DEALT: Card = u8::MAX` 作 sentinel;slab-cfr 改 `Option<Card>`(N-M3)。
#[derive(Debug, Clone)]
pub struct CardConfig {
    /// 雙方手牌範圍:`[OOP, IP]`。
    /// 📌 來源 card.rs:39
    pub range: [Range; 2],

    /// 翻牌三張(必填)。
    /// 📌 來源 card.rs:42
    pub flop: [Card; 3],

    /// 轉牌(`None` = 未發)。
    /// 📌 來源 card.rs:45
    pub turn: Option<Card>,

    /// 河牌(`None` = 未發)。
    /// 📌 來源 card.rs:47
    pub river: Option<Card>,
}

impl Default for CardConfig {
    fn default() -> Self {
        // 翻牌先以 Card::from_index(0).unwrap() × 3 佔位;呼叫端必須覆寫正確值
        let placeholder = Card::from_index(0).unwrap();
        Self {
            range: Default::default(),
            flop: [placeholder; 3],
            turn: None,
            river: None,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// CardConfig::isomorphism — 花色同構(M1-X2)
// 📌 逐字移植 postflop-solver/src/card.rs:247-432
// 差異:turn/river 由 NOT_DEALT sentinel 改 Option<Card>;card_* 以原始 u8 index 存。
// ─────────────────────────────────────────────────────────────────────────────

impl CardConfig {
    /// 計算花色同構資料。📌 逐字移植 card.rs:247-361。
    ///
    /// 回傳 turn/river 兩街的(代表參照 ref、被消去牌 card、互換清單 swap)。
    /// 只讀 `range`(花色等價類)、`flop`、`turn`、`river` 與 `private_cards`(建 swap 清單)。
    /// 同構是**精確且不改變解**的優化:被消去的同構牌其 CFV 等於代表牌經花色互換的結果。
    pub(crate) fn isomorphism(&self, private_cards: &[Vec<(Card, Card)>; 2]) -> IsomorphismData {
        // 花色等價類:suit_isomorphism[s] 相同 ⇔ 兩花色對雙方 range 皆同構。📌 card.rs:248-261
        let mut suit_isomorphism = [0u8; 4];
        let mut next_index = 1u8;
        'outer: for suit2 in 1u8..4 {
            for suit1 in 0..suit2 {
                if self.range[0].is_suit_isomorphic(suit1, suit2)
                    && self.range[1].is_suit_isomorphic(suit1, suit2)
                {
                    suit_isomorphism[suit2 as usize] = suit_isomorphism[suit1 as usize];
                    continue 'outer;
                }
            }
            suit_isomorphism[suit2 as usize] = next_index;
            next_index += 1;
        }

        // flop 遮罩與各花色 rankset。📌 card.rs:263-270
        let flop_idx = [
            self.flop[0].index(),
            self.flop[1].index(),
            self.flop[2].index(),
        ];
        let flop_mask: u64 = (1u64 << flop_idx[0]) | (1u64 << flop_idx[1]) | (1u64 << flop_idx[2]);
        let mut flop_rankset = [0u16; 4];
        for &card in &flop_idx {
            let rank = card >> 2;
            let suit = card & 3;
            flop_rankset[suit as usize] |= 1u16 << rank;
        }

        let mut isomorphic_suit: [Option<u8>; 4] = [None; 4];
        let mut reverse_table = vec![usize::MAX; 52 * 51 / 2];

        let mut isomorphism_ref_turn: Vec<u8> = Vec::new();
        let mut isomorphism_card_turn: Vec<u8> = Vec::new();
        let mut isomorphism_swap_turn: [SwapList; 4] = Default::default();

        // ── turn 同構(turn 未發)──。📌 card.rs:280-305
        if self.turn.is_none() {
            for suit1 in 1u8..4 {
                for suit2 in 0..suit1 {
                    if flop_rankset[suit1 as usize] == flop_rankset[suit2 as usize]
                        && suit_isomorphism[suit1 as usize] == suit_isomorphism[suit2 as usize]
                    {
                        isomorphic_suit[suit1 as usize] = Some(suit2);
                        Self::isomorphism_swap_internal(
                            &mut isomorphism_swap_turn,
                            &mut reverse_table,
                            suit1,
                            suit2,
                            private_cards,
                        );
                        break;
                    }
                }
            }

            Self::isomorphism_internal(
                &mut isomorphism_ref_turn,
                &mut isomorphism_card_turn,
                flop_mask,
                &isomorphic_suit,
            );
        }

        let mut isomorphism_ref_river: Vec<Vec<u8>> = vec![Vec::new(); 52];
        let mut isomorphism_card_river: [Vec<u8>; 4] = Default::default();
        let mut isomorphism_swap_river: [[SwapList; 4]; 4] = Default::default();

        // ── river 同構(river 未發)──。📌 card.rs:312-351
        // turn-init(turn 已定)時 fixed_turn=Some;只處理該 turn(其餘 continue)。
        if self.river.is_none() {
            let fixed_turn = self.turn.map(|c| c.index());
            for turn in 0u8..52 {
                // 跳過 flop 牌;若 turn 已定,只處理該 turn。📌 card.rs:314-316
                //   oracle: `(1<<turn)&flop_mask != 0 || (self.turn != NOT_DEALT && self.turn != turn)`
                if (1u64 << turn) & flop_mask != 0 || fixed_turn.is_some_and(|t| t != turn) {
                    continue;
                }

                let turn_mask = flop_mask | (1u64 << turn);
                let mut turn_rankset = flop_rankset;
                turn_rankset[(turn & 3) as usize] |= 1u16 << (turn >> 2);

                isomorphic_suit.fill(None);

                for suit1 in 1u8..4 {
                    for suit2 in 0..suit1 {
                        // 📌 card.rs:326-330:`flop_rankset 相等 || turn 已定`,且 turn_rankset 相等,且花色類相等
                        if (flop_rankset[suit1 as usize] == flop_rankset[suit2 as usize]
                            || fixed_turn.is_some())
                            && turn_rankset[suit1 as usize] == turn_rankset[suit2 as usize]
                            && suit_isomorphism[suit1 as usize] == suit_isomorphism[suit2 as usize]
                        {
                            isomorphic_suit[suit1 as usize] = Some(suit2);
                            Self::isomorphism_swap_internal(
                                &mut isomorphism_swap_river[(turn & 3) as usize],
                                &mut reverse_table,
                                suit1,
                                suit2,
                                private_cards,
                            );
                            break;
                        }
                    }
                }

                Self::isomorphism_internal(
                    &mut isomorphism_ref_river[turn as usize],
                    &mut isomorphism_card_river[(turn & 3) as usize],
                    turn_mask,
                    &isomorphic_suit,
                );
            }
        }

        (
            isomorphism_ref_turn,
            isomorphism_card_turn,
            isomorphism_swap_turn,
            isomorphism_ref_river,
            isomorphism_card_river,
            isomorphism_swap_river,
        )
    }

    /// 建某對同構花色 `suit1`↔`suit2` 的私牌互換清單。📌 逐字移植 card.rs:363-402。
    /// 前置:`suit1`↔`suit2` 為合法同構 ⇒ 每手互換後仍在 range 內(`index` 必有效、非 usize::MAX)。
    fn isomorphism_swap_internal(
        swap_list: &mut [SwapList; 4],
        reverse_table: &mut [usize],
        suit1: u8,
        suit2: u8,
        private_cards: &[Vec<(Card, Card)>; 2],
    ) {
        let swap_list = &mut swap_list[suit1 as usize];
        // 把 card 的花色 suit1↔suit2 互換(其餘不變);以原始 index 運算。📌 card.rs:371-379
        let replacer = |card: u8| -> u8 {
            if card & 3 == suit1 {
                card - suit1 + suit2
            } else if card & 3 == suit2 {
                card + suit1 - suit2
            } else {
                card
            }
        };

        for player in 0..2 {
            // 同一 swap_list 跨多 turn(同花色)共用 → 已建則略過。📌 card.rs:382-384
            if !swap_list[player].is_empty() {
                continue;
            }

            reverse_table.fill(usize::MAX);
            let cards = &private_cards[player];

            // 反查表:(c1,c2) combo index → 手牌陣列索引。📌 card.rs:389-391
            for (i, &(c1, c2)) in cards.iter().enumerate() {
                reverse_table[card_pair_to_index(c1.index(), c2.index())] = i;
            }

            // 每手互換花色後查其新索引;只記 i<index(避免重複對)。📌 card.rs:393-400
            for (i, &(c1, c2)) in cards.iter().enumerate() {
                let c1 = replacer(c1.index());
                let c2 = replacer(c2.index());
                let index = reverse_table[card_pair_to_index(c1, c2)];
                // 不變量:suit1↔suit2 為合法同構(flop/turn_rankset 相等)⇒ 互換後手牌必仍在
                // private_cards 內 ⇒ index 永不為 usize::MAX。debug_assert 守此前提(release 編譯掉、
                // 不影響逐位元 gate);若 is_suit_isomorphic 退化或誤傳非同構花色對,此處 debug build 立即爆。
                debug_assert!(
                    index != usize::MAX,
                    "isomorphism_swap_internal:互換 suit{suit1}↔{suit2} 後手牌不在 range(同構前提被破壞)"
                );
                if i < index {
                    swap_list[player].push((i as u16, index as u16));
                }
            }
        }
    }

    /// 建某街 chance 的(被消去牌 → 代表子索引)對映。📌 逐字移植 card.rs:404-432。
    /// 升冪掃描未現身牌:同構花色的牌「被消去」(記 ref+card),其餘為代表(分配遞增 index)。
    /// `push_card`:`isomorphism_card` 為空才填(river 同花色多 turn 共用同一 card 清單)。
    fn isomorphism_internal(
        isomorphism_ref: &mut Vec<u8>,
        isomorphism_card: &mut Vec<u8>,
        mask: u64,
        isomorphic_suit: &[Option<u8>; 4],
    ) {
        let push_card = isomorphism_card.is_empty();
        let mut counter = 0u8;
        let mut indices = [0u8; 52];

        for card in 0u8..52 {
            if (1u64 << card) & mask != 0 {
                continue;
            }

            let suit = card & 3;

            if let Some(replace_suit) = isomorphic_suit[suit as usize] {
                // 被消去:對映到同點數、代表花色的牌(其 index 必已分配,因升冪掃描)。📌 card.rs:421-426
                let replace_card = card - suit + replace_suit;
                isomorphism_ref.push(indices[replace_card as usize]);
                if push_card {
                    isomorphism_card.push(card);
                }
            } else {
                // 代表:分配遞增 index。📌 card.rs:427-430
                indices[card as usize] = counter;
                counter += 1;
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// SlabGame — 安全版 PostFlopGame(M1-C river-only 子集)
// 📌 來源 postflop-solver/src/game/mod.rs:34-115
// ─────────────────────────────────────────────────────────────────────────────

/// HU 後翻賽局完整狀態(river-only 先行版)。
///
/// # 省略欄位
/// bunching_*/isomorphism_*/壓縮相關欄位全部省略(M1 不啟用),
/// 留 M1-X/M2 再加。
///
/// # 儲存模型
/// oracle 以全域 `storage1/storage2: Vec<u8>` + raw pointer 管理;
/// slab-cfr 改為 per-node `Vec<f32>`(見 node.rs SlabNode)。
/// `node_arena: Vec<SlabNode>` 是唯一的節點容器;索引即 arena ID。
pub struct SlabGame {
    // ── 配置 ──────────────────────────────────────────────────────────────
    /// 牌面配置(手牌範圍 + 公共牌)。
    /// 📌 來源 mod.rs:39
    pub card_config: CardConfig,

    /// 賽局樹配置(下注尺寸/pot/stack 等)。
    /// 📌 來源 mod.rs:40
    pub tree_config: TreeConfig,

    /// 下注動作樹(抽象,不含牌面)。
    /// 📌 來源 mod.rs:43
    pub action_root: ActionTree,

    // ── 由配置推導的欄位 ──────────────────────────────────────────────────
    /// 有效對戰組合總數(用於正規化 EV)。
    /// 📌 來源 mod.rs:46
    pub num_combinations: f64,

    /// 各玩家初始到達機率(reach probability)。
    /// 📌 來源 mod.rs:47
    pub initial_weights: [Vec<f32>; 2],

    /// 各玩家私牌組合列表(與 initial_weights 一一對應)。
    /// 📌 來源 mod.rs:48
    pub private_cards: [Vec<(Card, Card)>; 2],

    /// 同手牌索引:player p 的手牌 i 在對手陣列中的索引(u16::MAX=無)。
    /// 用於 terminal evaluation 去牌包含-排除。
    /// 📌 來源 mod.rs:49
    pub same_hand_index: [Vec<u16>; 2],

    /// 不衝突的私牌索引(對 flop+turn+river 有效),外層 = card_pair_to_index(turn,river)。
    /// river-init 填 1 格;turn-init 填該 turn 的所有 river;flop-init 填所有 (turn,river) 對。
    /// 📌 來源 mod.rs:54(valid_indices_river: Vec<[Vec<u16>;2]>)
    pub valid_indices_river: Vec<[Vec<u16>; 2]>,

    /// turn 板(flop+turn)的不衝突私牌索引,**外層以 turn card index(0..52)定址**(全表 52 槽)。
    /// 用於 **turn-fold 終端**(river=None、turn=Some)。turn-init 填 1 槽;flop-init 填 49 槽。
    /// 📌 來源 mod.rs:53(valid_indices_turn: Vec<[Vec<u16>;2]>)+ evaluation.rs:52
    pub valid_indices_turn: Vec<[Vec<u16>; 2]>,

    /// flop 板(僅 3 張公共牌)的不衝突私牌索引。用於 **flop-fold 終端**(turn=None、river=None)。
    /// 📌 來源 mod.rs:52(valid_indices_flop)+ evaluation.rs:54
    pub valid_indices_flop: [Vec<u16>; 2],

    /// 各 (turn,river) 補完的手牌強度(含首尾哨兵,升冪排序)。
    /// 外層索引 = card_pair_to_index(turn.index(), river.index())。
    /// 📌 來源 mod.rs:57(hand_strength: Vec<[Vec<StrengthItem>;2]>)
    pub hand_strength: Vec<[Vec<StrengthItem>; 2]>,

    // ── 節點 Arena ────────────────────────────────────────────────────────
    /// 節點競技場:所有 SlabNode 的線性容器。
    /// 索引 0 = 根節點。
    /// 📌 來源 mod.rs:95(node_arena: Vec<MutexLike<PostFlopNode>>)
    pub node_arena: Vec<SlabNode>,

    /// 根節點在 node_arena 中的索引(目前恆為 0)。
    pub root_index: usize,

    /// 樹最大遞迴深度(M1-X1:solver scratch pool 長度 = 此值 + 1;建樹後一次算出)。
    pub max_solve_depth: usize,

    /// 折扣模式:`None` = 固定 DCFR+(預設,oracle 逐位元);`Some(n)` = **HS-DCFR** 時變排程
    /// (n = 總迭代預算 = 排程分母)。由 `set_hs_dcfr` 設定。
    pub hs_dcfr_n: Option<u32>,
    /// HS-DCFR 的 γ 截距(15=HS-DCFR(15)、30=HS-DCFR(30));僅 `hs_dcfr_n=Some` 時生效。
    /// 預設 **15**(實測對本 repo 已調好的 DCFR+ 基準,HS(15) 優於 HS(30))。
    pub hs_gamma0: f64,

    /// Phase D:int16/u16 壓縮儲存模式。`false`(預設)= f32 路徑(逐位元 gate);
    /// `true` = block-FP int16(記憶體砍半 + 頻寬紓解,選用精度模式,容差 gate)。
    /// 須在 `allocate_memory` 前設定(決定配置 f32 還是壓縮陣列)。
    pub compression_enabled: bool,

    /// DDLS-only build mode: turn-root boundary nodes are retained without descendants.
    turn_subtrees_truncated: bool,

    /// 是否已求解完畢。
    /// 📌 來源 mod.rs:23-30(State enum → 簡化為 bool)
    pub is_solved: bool,

    /// **節點鎖定**(study UI / PioSolver-style node locking)。`locked_nodes[node_idx]=true` 的
    /// 決策節點:**鎖定手**的策略固定為寫入 `node.strategy` 的鎖定分佈 — solve 不更新其遺憾/
    /// 累積策略、exploitability 的 best-response 亦不可在該手偏離(鎖定 = 強制行為)。
    /// **空 vec = 無鎖定(預設)→ 所有 solve/讀取路徑逐位元不變**(`gate:lock_allfalse_bit_identical`)。
    /// API:[`lock_current_node_strategy`](Self::lock_current_node_strategy) /
    /// [`unlock_current_node`](Self::unlock_current_node) / [`reset_for_resolve`](Self::reset_for_resolve)。
    pub locked_nodes: Vec<bool>,

    /// **per-hand 部分鎖定 mask**:`node_idx → [bool; num_hands(player)]`(true=該手鎖定)。
    /// 鎖定策略中**每手欄總和為 0 的手 = 不鎖**(繼續訓練,postflop-solver 語意)。
    /// 鎖定節點查無 mask = 全節點鎖定(手動構造路徑;`lock_current_node_strategy` 恆寫入 mask)。
    pub locked_hand_masks: std::collections::BTreeMap<usize, Vec<bool>>,

    // ── bunching(M2)──────────────────────────────────────────────────────
    /// bunching 死牌數 = 2 × 折牌人數(0 = 未啟用 bunching = M1 路徑)。
    /// 影響 chance_factor(45/44 − 此值)與終端評估;由 `set_bunching_effect`(M2-B)設定。
    /// 📌 來源 base.rs:54-59(chance_factor)。
    pub bunching_num_dead_cards: usize,

    // ── bunching arena(M2-B river-initial / M2-B2 turn+flop-initial)─────────
    // 以下欄位僅在 `set_bunching_effect` 成功後填寫(bunching_num_dead_cards > 0)。
    // M2-B = river-initial(turn+river 皆已定);**M2-B2** 再補 `bunching_num_turn`(turn 層 fold)
    // + `bunching_num_flop`(flop 層 fold)+ river 表併入 X2 同構 skip,涵蓋 turn/flop-initial。
    // **equity 係數表 `bunching_coef_flop/turn` 只供 interpreter 讀回端用、不在 solve 路徑上
    // (evaluation.rs 終端只用 `bunching_num_*`)→ 延到 interpreter 移植時再做**,避免無法對
    // oracle gate 驗證的死碼(📌 evaluation.rs:279-285 vs interpreter.rs:1196-1201)。
    /// bunching 正規化分母 = Σ(英雄 player 0 各手)result_6cards 權重。
    /// 取代 M1 的 `num_combinations`(終端金額除以此值)。📌 base.rs:980-986。
    pub bunching_num_combinations: f64,

    /// 扁平 bunching 權重 arena;**index 0 = dummy 0.0 哨兵**(offset=0 代表「手牌被公牌阻擋,跳過」)。
    /// 各段由 `bunching_num_river` 的 offset 定址,每段長 = num_private_hands(對手)。📌 base.rs:807。
    pub bunching_arena: Vec<f32>,

    /// bunching showdown 強度表。外層 = card_pair_to_index(turn,river);
    /// 內層 `[player]` = 長度 num_private_hands(player) 的扁平 u16 強度(以手牌索引定址,0=未評估/衝突)。
    /// hero 側逐手取 `[pair][player][h]`、對手側整段取 `[pair][player^1]`。📌 base.rs:810-832。
    pub bunching_strength: Vec<[Vec<u16>; 2]>,

    /// river(showdown / river-fold)的 arena offset 索引。
    /// `bunching_num_river[player][card_pair_to_index(turn,river)][hand]` = arena 起始 offset(0=阻擋)。
    /// 📌 base.rs:938-987 + push_vec_to_arena_f32:1286-1305。
    pub bunching_num_river: [Vec<Vec<usize>>; 2],

    /// turn 層 fold 終端(turn-initial / flop-initial 起,fold-on-turn;5 死牌=hero2+opp2+turn)。
    /// `bunching_num_turn[player][turn_card(0..52)][hand]` = arena 起始 offset(0=阻擋/空)。
    /// 外層以**原始 turn card index** 定址(非代表壓縮);非當前 turn 的格子為空。📌 base.rs:77, 871-924。
    pub bunching_num_turn: [Vec<Vec<usize>>; 2],

    /// flop 層 fold 終端(flop-initial,fold-on-flop;4 死牌=hero2+opp2)。
    /// `bunching_num_flop[player][hand]` = arena 起始 offset(0=阻擋)。
    /// **僅 flop-initial 填寫**;turn/river-initial 為空。📌 base.rs:76, 834-866。
    pub bunching_num_flop: [Vec<usize>; 2],

    /// **equity 係數表**(turn 層,interpreter equity 讀回用;**非** solve 路徑)。
    /// `bunching_coef_turn[player][turn_card(0..52)][hand]` = arena 起始 offset(f64→f32),
    /// 該 offset 起 opponent_len 段 = 對「所有代表 river」預聚合的 win/lose 權益係數 ÷(44−dead)。
    /// turn/flop-initial 才填(river 未發)。📌 base.rs:80, 995-1102。
    pub bunching_coef_turn: [Vec<Vec<usize>>; 2],

    /// **equity 係數表**(flop 層,interpreter equity 讀回用;**非** solve 路徑)。
    /// `bunching_coef_flop[player][hand]` = arena 起始 offset;段 = 對「所有代表 turn」預聚合 ÷(45−dead)。
    /// 僅 flop-initial 填。📌 base.rs:79, 1110-1181。
    pub bunching_coef_flop: [Vec<usize>; 2],

    // ── interpreter equity 讀回(narrow;root,turn_swap/river_swap=None)─────────
    /// 正規化權重 `[player][hand]`(`cache_normalized_weights` 填;equity() 用)。
    pub normalized_weights: [Vec<f32>; 2],
    /// `normalized_weights` 是否已快取(equity() 前置)。
    pub is_normalized_weight_cached: bool,

    // ── M4 interpreter 導覽狀態(`back_to_root`/`play` 維護)──────────────────────
    // 📌 對齊 oracle PostFlopGame 的 action_history/node_history/weights/total_bet_amount/
    //    turn/river/turn_swap/river_swap/turn_swapped_suit(interpreter.rs 狀態)。
    /// 已執行的動作索引序列(`play` 的引數;chance 的 usize::MAX 會被換成實際索引)。
    pub action_history: Vec<usize>,
    /// 已走訪節點的 arena index 序列;當前節點 = `node_history.last()`(空 = root)。
    pub node_history: Vec<usize>,
    /// 當前導覽節點的 per-player reach 權重 `[player][hand]`(root = initial_weights)。
    pub interp_weights: [Vec<f32>; 2],
    /// 當前節點各動作的快取 CFV `[player][hand]`(`play` 進 player 節點時填;`expected_values` 用)。
    pub cfvalues_cache: [Vec<f32>; 2],
    /// 導覽中的 turn/river(經同構可能與 node.turn/river 不同;M4-3 用)。
    pub interp_turn: Option<Card>,
    pub interp_river: Option<Card>,
    /// 同構 swap 狀態(M4-3;M4-1/2 恆 None → 與 root-only 行為一致)。
    pub turn_swapped_suit: Option<(u8, u8)>,
    pub turn_swap: Option<u8>,
    pub river_swap: Option<(u8, u8)>,
    /// 雙方累計下注額(`play` 維護;`total_bet_amount()` 讀)。📌 interpreter.rs:851。
    pub total_bet_amount: [i32; 2],
    /// 此子賽局根已累積的下注額；`back_to_root` 會回到此基線。
    pub root_bet_amount: [i32; 2],
    /// 此子賽局根前的最後公開動作，供導覽端延續 raise 金額語意。
    pub root_prev_action: Action,

    // ── 花色同構(M1-X2)──────────────────────────────────────────────────────
    // 由 `CardConfig::isomorphism` 在 `check_and_init` 算出(只讀 private_cards)。
    // chance 節點建樹時只展開「代表花色」子(跳過 isomorphism_card_*);solver 在 chance
    // 分支以 isomorphism_ref_*/swap_* 把被消去牌的 CFV 從代表子 swap 還原(精確、不改解)。
    // 全空(無同構)時:建樹/solver 行為與無同構**逐位元一致**。📌 來源 mod.rs:64-69。
    /// turn-deal chance:每個被消去 turn 牌對應的代表子索引(與 `isomorphism_card_turn` 同序)。
    /// 📌 base.rs:64(isomorphism_ref_turn: Vec<u8>)
    pub isomorphism_ref_turn: Vec<u8>,
    /// turn-deal chance:被消去的 turn 牌原始 index(建樹 skip / solver 花色查 `&3`)。
    /// 📌 base.rs:65(isomorphism_card_turn: Vec<Card>)
    pub isomorphism_card_turn: Vec<u8>,
    /// turn-deal chance:`[被消去花色]` → 互換清單。📌 base.rs:66(isomorphism_swap_turn: [SwapList;4])
    pub isomorphism_swap_turn: [SwapList; 4],
    /// river-deal chance:外層以 **turn card index(0..52)** 定址,內為該 turn 下被消去 river 牌的代表子索引。
    /// 📌 base.rs:67(isomorphism_ref_river: Vec<Vec<u8>>)
    pub isomorphism_ref_river: Vec<Vec<u8>>,
    /// river-deal chance:外層以 **turn 花色(turn&3)** 定址,內為被消去 river 牌原始 index。
    /// 📌 base.rs:68(isomorphism_card_river: [Vec<Card>;4])
    pub isomorphism_card_river: [Vec<u8>; 4],
    /// river-deal chance:`[turn 花色][被消去花色]` → 互換清單。📌 base.rs:69(isomorphism_swap_river: [[SwapList;4];4])
    pub isomorphism_swap_river: [[SwapList; 4]; 4],
}

/// GPU 解算自動 fp16(cfreach/cfv 暫態 buffer 半精度)門檻:任一玩家私有手數 > 此值即啟用。
/// 寬範圍(>700 手/board)走 fp16 省 VRAM;窄範圍維持 fp32。`slab serve`、`build-lib`、
/// `gpu_estimate` 三條路徑共用此單一來源(估算與實解的 fp16 判定一致,避免 VRAM 估算偏差)。
pub const FP16_HAND_THRESHOLD: usize = 700;

/// 依兩玩家私有手數判定是否自動啟用 fp16(`max(h0,h1) > FP16_HAND_THRESHOLD`)。
pub fn auto_fp16(num_oop_hands: usize, num_ip_hands: usize) -> bool {
    num_oop_hands.max(num_ip_hands) > FP16_HAND_THRESHOLD
}

impl SlabGame {
    // ─────────────────────────────────────────────────────────────────────
    // 建構 API
    // ─────────────────────────────────────────────────────────────────────

    /// 以指定配置建立 `SlabGame`(river-only)。
    ///
    /// 流程:
    /// 1. `init_hands`:私牌 + 初始權重
    /// 2. `init_card_fields`:same_hand_index / valid_indices / hand_strength
    /// 3. `build_node_arena`:遍歷 ActionTree 建 SlabNode 陣列
    /// 4. `allocate_memory`:resize 各決策節點的 Vec<f32>
    ///
    /// 📌 對應 oracle base.rs:143-172 (update_config 流程)
    pub fn new(card_config: CardConfig, action_root: ActionTree) -> Result<Self, String> {
        Self::new_inner(card_config, action_root, false, false, false)
    }

    /// 直接以 **int16 壓縮模式**建構(避免先配 f32 再 `set_compression` 釋放的記憶體 peak)。
    /// allocate_memory 直接配 i16/u16 → peak ≈ f32 的一半,讓 9.5GB 級大樹塞得下。
    pub fn new_compressed(
        card_config: CardConfig,
        action_root: ActionTree,
    ) -> Result<Self, String> {
        Self::new_inner(card_config, action_root, true, false, false)
    }

    /// 由既有動作歷史建立子賽局。
    ///
    /// 新根保留原樹該節點的行動者、累積下注額與剩餘子樹；`history` 只接受
    /// `ActionTree` 可播放的玩家動作，跨街 chance 由 `CardConfig` 表示。
    pub fn new_from_history(
        card_config: CardConfig,
        mut action_root: ActionTree,
        history: &[Action],
    ) -> Result<Self, String> {
        action_root.apply_history(history)?;
        Self::new_inner(card_config, action_root, false, true, false)
    }

    /// 建立供 DDLS flop turn-splice 使用的截枝 arena。
    #[cfg(feature = "tier-b")]
    pub fn new_ddls_flop_truncated(
        card_config: CardConfig,
        action_root: ActionTree,
    ) -> Result<Self, String> {
        if card_config.turn.is_some() || card_config.river.is_some() {
            return Err("new_ddls_flop_truncated requires flop-initial cards".into());
        }
        if action_root.config().initial_state != BoardState::Flop {
            return Err("new_ddls_flop_truncated requires BoardState::Flop".into());
        }
        Self::new_inner(card_config, action_root, false, false, true)
    }

    fn new_inner(
        card_config: CardConfig,
        action_root: ActionTree,
        compression: bool,
        root_from_history: bool,
        turn_subtrees_truncated: bool,
    ) -> Result<Self, String> {
        let tree_config = action_root.config().clone();
        let root_bet_amount = if root_from_history {
            action_root.total_bet_amount()
        } else {
            [0, 0]
        };
        let root_prev_action = if root_from_history {
            action_root
                .history()
                .last()
                .copied()
                .unwrap_or(Action::None)
        } else {
            Action::None
        };

        // 驗證初始狀態:River(river-only)/ Turn(M1-F,1 層 chance)/ Flop(M1-G,2 層 chance)
        if !matches!(
            tree_config.initial_state,
            BoardState::River | BoardState::Turn | BoardState::Flop
        ) {
            return Err(format!(
                "SlabGame::new: 未知 initial_state={:?}",
                tree_config.initial_state
            ));
        }

        let mut game = SlabGame {
            card_config,
            tree_config,
            action_root,
            num_combinations: 0.0,
            initial_weights: Default::default(),
            private_cards: Default::default(),
            same_hand_index: Default::default(),
            valid_indices_river: Vec::new(),
            valid_indices_turn: Vec::new(),
            valid_indices_flop: Default::default(),
            hand_strength: Vec::new(),
            node_arena: Vec::new(),
            root_index: 0,
            max_solve_depth: 0,
            hs_dcfr_n: None,
            hs_gamma0: 15.0,
            compression_enabled: compression,
            turn_subtrees_truncated,
            is_solved: false,
            locked_nodes: Vec::new(),
            locked_hand_masks: std::collections::BTreeMap::new(),
            bunching_num_dead_cards: 0,
            bunching_num_combinations: 0.0,
            bunching_arena: Vec::new(),
            bunching_strength: Vec::new(),
            bunching_num_river: Default::default(),
            bunching_num_turn: Default::default(),
            bunching_num_flop: Default::default(),
            bunching_coef_turn: Default::default(),
            bunching_coef_flop: Default::default(),
            normalized_weights: Default::default(),
            is_normalized_weight_cached: false,
            action_history: Vec::new(),
            node_history: Vec::new(),
            interp_weights: Default::default(),
            cfvalues_cache: Default::default(),
            interp_turn: None,
            interp_river: None,
            turn_swapped_suit: None,
            turn_swap: None,
            river_swap: None,
            total_bet_amount: root_bet_amount,
            root_bet_amount,
            root_prev_action,
            isomorphism_ref_turn: Vec::new(),
            isomorphism_card_turn: Vec::new(),
            isomorphism_swap_turn: Default::default(),
            isomorphism_ref_river: Vec::new(),
            isomorphism_card_river: Default::default(),
            isomorphism_swap_river: Default::default(),
        };

        game.check_and_init(root_from_history)?;
        Ok(game)
    }

    pub(crate) fn turn_subtrees_truncated(&self) -> bool {
        self.turn_subtrees_truncated
    }

    pub(crate) fn assert_full_tree_api(&self, api: &str) {
        assert!(
            !self.turn_subtrees_truncated,
            "{api} is unavailable on a turn-truncated arena; use ddls_run_iterations_flop"
        );
    }

    /// 替換目前私牌序的 reach 權重，並同步更新終端 CFV 所用的有效組合數。
    ///
    /// Phase 1c' 的 belief 更新只改權重，不改私牌宇宙；呼叫端仍須在既有策略
    /// 已累積時自行選擇是否 `reset_for_resolve`。bunching 的權重表需另行重建，故拒絕混用。
    pub fn set_initial_weights(&mut self, weights: [Vec<f32>; 2]) -> Result<(), String> {
        if self.bunching_num_dead_cards != 0 {
            return Err("set_initial_weights 不支援已啟用 bunching 的賽局".to_string());
        }
        for player in 0..2 {
            if weights[player].len() != self.private_cards[player].len() {
                return Err(format!(
                    "player {player} 權重長度 {} 與私牌數 {} 不符",
                    weights[player].len(),
                    self.private_cards[player].len()
                ));
            }
            if weights[player]
                .iter()
                .any(|weight| !weight.is_finite() || *weight < 0.0)
            {
                return Err(format!("player {player} 權重須為有限非負數"));
            }
        }
        self.validate_isomorphism_weights(&weights)?;
        let num_combinations = Self::num_combinations_for(&self.private_cards, &weights);
        if !num_combinations.is_finite() || num_combinations <= 0.0 {
            return Err("Valid card assignment does not exist".to_string());
        }
        self.initial_weights = weights;
        self.num_combinations = num_combinations;
        self.is_solved = false;
        self.back_to_root();
        Ok(())
    }

    fn validate_isomorphism_weights(&self, weights: &[Vec<f32>; 2]) -> Result<(), String> {
        let check = |label: &str, swaps: &SwapList| -> Result<(), String> {
            for player in 0..2 {
                for &(a, b) in &swaps[player] {
                    let (a, b) = (a as usize, b as usize);
                    if a >= weights[player].len() || b >= weights[player].len() {
                        return Err(format!("{label} player {player} orbit index out of range"));
                    }
                    if weights[player][a].to_bits() != weights[player][b].to_bits() {
                        return Err(format!(
                            "set_initial_weights requires active suit-isomorphism invariant weights: {label} player {player} hands {a}/{b} differ"
                        ));
                    }
                }
            }
            Ok(())
        };
        for suit in 0..4 {
            check("turn", &self.isomorphism_swap_turn[suit])?;
        }
        for turn_suit in 0..4 {
            for removed_suit in 0..4 {
                check(
                    "river",
                    &self.isomorphism_swap_river[turn_suit][removed_suit],
                )?;
            }
        }
        Ok(())
    }

    // ─────────────────────────────────────────────────────────────────────
    // check_and_init:驗證 + 全部初始化
    // 📌 對應 oracle base.rs:356-563 (check_card_config + init_card_fields + init_root)
    // ─────────────────────────────────────────────────────────────────────
    fn check_and_init(&mut self, root_from_history: bool) -> Result<(), String> {
        // ── 1. 驗證 CardConfig ──────────────────────────────────────────────
        let flop = self.card_config.flop;
        let turn = self.card_config.turn;
        let river = self.card_config.river;

        // 牌面與 initial_state 一致性(📌 base.rs:410-416):
        // (turn=None)→Flop、(turn=Some,river=None)→Turn、(turn=Some,river=Some)→River。
        let expected_state = match (turn.is_some(), river.is_some()) {
            (false, _) => BoardState::Flop,
            (true, false) => BoardState::Turn,
            (true, true) => BoardState::River,
        };
        if self.tree_config.initial_state != expected_state {
            return Err(format!(
                "initial_state={:?} 與牌面(turn={turn:?},river={river:?})不一致,期望 {expected_state:?}",
                self.tree_config.initial_state
            ));
        }

        // 翻牌三張唯一且合法
        for &c in &flop {
            if flop.iter().filter(|&&x| x == c).count() > 1 {
                return Err(format!("Flop cards must be unique: {flop:?}"));
            }
        }
        // turn / river 衝突檢查(各自存在時)
        if let Some(turn_card) = turn {
            if flop.contains(&turn_card) {
                return Err(format!("Turn card conflicts with flop: {turn_card:?}"));
            }
            if let Some(river_card) = river {
                if flop.contains(&river_card) {
                    return Err(format!("River card conflicts with flop: {river_card:?}"));
                }
                if turn_card == river_card {
                    return Err("Turn and river cards are identical".to_string());
                }
            }
        }

        // ── 2. 初始化手牌 ───────────────────────────────────────────────────
        // 📌 來源 base.rs:467-485 (init_hands)
        self.init_hands();

        // ── 3. 計算 num_combinations ────────────────────────────────────────
        // 📌 來源 base.rs:440-456
        self.refresh_num_combinations()?;

        // ── 4. same_hand_index ──────────────────────────────────────────────
        // 📌 來源 base.rs:488-501 (init_card_fields 片段)
        // same_hand_index[p][i]:對手陣列中與英雄手牌 i 相同 (c1,c2) 的索引;
        // (R7-ALGO-4)用於 terminal_fold 的去牌包含-排除:
        // cfreach_same = opponent_cfreach[same_hand_index[p][i]]
        for p in 0..2 {
            let player_hands = &self.private_cards[p];
            let opp_hands = &self.private_cards[p ^ 1];
            self.same_hand_index[p] = player_hands
                .iter()
                .map(|hand| opp_hands.binary_search(hand).map_or(u16::MAX, |i| i as u16))
                .collect();
        }

        // ── 5/6. valid_indices(三板態)+ hand_strength（統一方法,以牌面約束自適應）──
        // 📌 來源 card.rs:106-245。四個方法各自依 card_config 的 turn/river 是否給定填對應格:
        //   flop(全體)/ turn(per-card:turn-init 1 槽、flop-init 49 槽)/
        //   river & hand_strength((turn,river) pair:river-init 1、turn-init 48、flop-init 1176)。
        self.init_valid_indices_flop();
        self.init_valid_indices_turn();
        self.init_valid_indices_river();
        self.init_hand_strength();

        // ── 6.5 花色同構(M1-X2)─────────────────────────────────────────────
        // 📌 來源 base.rs:519(`= self.card_config.isomorphism(&self.private_cards)`)。
        // 須在 build_node_arena **之前**(建樹要靠 isomorphism_card_* 跳過同構子)。
        // 只讀 private_cards;全空(無同構)時建樹/solver 行為與無同構逐位元一致。
        let (ref_turn, card_turn, swap_turn, ref_river, card_river, swap_river) =
            self.card_config.isomorphism(&self.private_cards);
        self.isomorphism_ref_turn = ref_turn;
        self.isomorphism_card_turn = card_turn;
        self.isomorphism_swap_turn = swap_turn;
        self.isomorphism_ref_river = ref_river;
        self.isomorphism_card_river = card_river;
        self.isomorphism_swap_river = swap_river;

        // ── 7. 建立 node_arena ──────────────────────────────────────────────
        self.build_node_arena(root_from_history);

        // M1-X1:scratch pool 長度 = 樹最大深度 + 1(建樹後一次算出,solver 重用)。
        self.max_solve_depth = crate::solver::tree_depth(&self.node_arena, self.root_index);

        // ── 8. allocate_memory ──────────────────────────────────────────────
        self.allocate_memory();

        Ok(())
    }

    // ─────────────────────────────────────────────────────────────────────
    // init_hands:私牌 + 初始權重
    // 📌 來源 postflop-solver/src/game/base.rs:467-485
    // ─────────────────────────────────────────────────────────────────────
    fn init_hands(&mut self) {
        let flop = self.card_config.flop;
        let turn = self.card_config.turn;
        let river = self.card_config.river;

        // board_mask = flop ∪ turn ∪ river
        // 📌 來源 base.rs:472-476
        let mut board_mask: u64 =
            (1 << flop[0].index()) | (1 << flop[1].index()) | (1 << flop[2].index());
        if let Some(t) = turn {
            board_mask |= 1 << t.index();
        }
        if let Some(r) = river {
            board_mask |= 1 << r.index();
        }

        // 📌 來源 base.rs:479-484
        for p in 0..2 {
            let (hands, weights) = self.card_config.range[p].get_hands_weights(board_mask);
            self.initial_weights[p] = weights;
            self.private_cards[p] = hands;
        }
    }

    fn refresh_num_combinations(&mut self) -> Result<(), String> {
        let num_combinations =
            Self::num_combinations_for(&self.private_cards, &self.initial_weights);
        if !num_combinations.is_finite() || num_combinations <= 0.0 {
            return Err("Valid card assignment does not exist".to_string());
        }
        self.num_combinations = num_combinations;
        Ok(())
    }

    fn num_combinations_for(
        private_cards: &[Vec<(Card, Card)>; 2],
        weights: &[Vec<f32>; 2],
    ) -> f64 {
        let mut total = 0.0;
        for (i, &(c1, c2)) in private_cards[0].iter().enumerate() {
            let oop_mask = (1u64 << c1.index()) | (1u64 << c2.index());
            for (j, &(c3, c4)) in private_cards[1].iter().enumerate() {
                let ip_mask = (1u64 << c3.index()) | (1u64 << c4.index());
                if oop_mask & ip_mask == 0 {
                    total += weights[0][i] as f64 * weights[1][j] as f64;
                }
            }
        }
        total
    }

    // ─────────────────────────────────────────────────────────────────────
    // init_valid_indices_river:(turn,river) pair 的不衝突私牌索引(統一三板態)
    // 📌 來源 card.rs:130-181。依 card_config 的 turn/river 是否給定加約束:
    //   river-init(turn,river 皆 Some)→ 1 對;turn-init(turn Some)→ 48 對;
    //   flop-init(皆 None)→ 全 1176 對。river-init 結果與原單格版逐位元相同(E2 不變)。
    // ─────────────────────────────────────────────────────────────────────
    fn init_valid_indices_river(&mut self) {
        let table_size = 52 * 51 / 2;
        self.valid_indices_river = (0..table_size).map(|_| [Vec::new(), Vec::new()]).collect();

        let flop = self.card_config.flop;
        let flop_mask: u64 =
            (1u64 << flop[0].index()) | (1u64 << flop[1].index()) | (1u64 << flop[2].index());
        let fixed_turn = self.card_config.turn.map(|c| c.index());
        let fixed_river = self.card_config.river.map(|c| c.index());

        for board1 in 0u8..52 {
            if (flop_mask >> board1) & 1 == 1 {
                continue;
            }
            for board2 in (board1 + 1)..52u8 {
                if (flop_mask >> board2) & 1 == 1 {
                    continue;
                }
                // 約束:turn/river 若已給定,(board1,board2) 必含之
                if let Some(t) = fixed_turn {
                    if board1 != t && board2 != t {
                        continue;
                    }
                }
                if let Some(r) = fixed_river {
                    if board1 != r && board2 != r {
                        continue;
                    }
                }
                let pair_idx = card_pair_to_index(board1, board2);
                let board_mask = flop_mask | (1u64 << board1) | (1u64 << board2);
                for p in 0..2 {
                    self.valid_indices_river[pair_idx][p] = self.private_cards[p]
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &(c1, c2))| {
                            let hand_mask: u64 = (1u64 << c1.index()) | (1u64 << c2.index());
                            if hand_mask & board_mask == 0 {
                                Some(i as u16)
                            } else {
                                None
                            }
                        })
                        .collect();
                }
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────────
    // init_hand_strength:每個 (turn,river) pair 的 7 張評估 + 哨兵 + 升冪排序(統一三板態)
    // 📌 來源 card.rs:183-245。約束同 init_valid_indices_river:
    //   river-init 1 對 / turn-init 48 對 / flop-init 1176 對。
    //   board5 = flop+board1+board2(Hand 為無序集 → 與 flop+turn+river 等價);river-init 結果不變(E2)。
    // ─────────────────────────────────────────────────────────────────────
    fn init_hand_strength(&mut self) {
        let table_size = 52 * 51 / 2;
        self.hand_strength = (0..table_size).map(|_| [Vec::new(), Vec::new()]).collect();

        let flop = self.card_config.flop;
        let board3 = Hand::new()
            .add_card(flop[0])
            .add_card(flop[1])
            .add_card(flop[2]);
        let flop_mask: u64 =
            (1u64 << flop[0].index()) | (1u64 << flop[1].index()) | (1u64 << flop[2].index());
        let fixed_turn = self.card_config.turn.map(|c| c.index());
        let fixed_river = self.card_config.river.map(|c| c.index());

        for board1 in 0u8..52 {
            if (flop_mask >> board1) & 1 == 1 {
                continue;
            }
            for board2 in (board1 + 1)..52u8 {
                if (flop_mask >> board2) & 1 == 1 {
                    continue;
                }
                if let Some(t) = fixed_turn {
                    if board1 != t && board2 != t {
                        continue;
                    }
                }
                if let Some(r) = fixed_river {
                    if board1 != r && board2 != r {
                        continue;
                    }
                }
                let pair_idx = card_pair_to_index(board1, board2);
                let board5 = board3
                    .add_card(Card::from_index(board1).unwrap())
                    .add_card(Card::from_index(board2).unwrap());
                let board_mask5: u64 = flop_mask | (1u64 << board1) | (1u64 << board2);

                for p in 0..2 {
                    let mut strength: Vec<StrengthItem> =
                        Vec::with_capacity(self.private_cards[p].len() + 2);
                    // 哨兵:0(最弱)/ u16::MAX(最強),排序後分置首尾(📌 card.rs:208-216)
                    strength.push(StrengthItem {
                        strength: 0,
                        index: 0,
                    });
                    strength.push(StrengthItem {
                        strength: u16::MAX,
                        index: u16::MAX,
                    });
                    for (i, &(c1, c2)) in self.private_cards[p].iter().enumerate() {
                        let hand_mask: u64 = (1u64 << c1.index()) | (1u64 << c2.index());
                        if hand_mask & board_mask5 != 0 {
                            continue; // 與公共牌衝突
                        }
                        let hand7 = board5.add_card(c1).add_card(c2);
                        let s = hand7.evaluate() + 1; // +1 避免與哨兵 0 重疊
                        strength.push(StrengthItem {
                            strength: s,
                            index: i as u16,
                        });
                    }
                    strength.shrink_to_fit();
                    strength.sort_unstable();
                    self.hand_strength[pair_idx][p] = strength;
                }
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────────
    // flop / turn 板的不衝突私牌索引(turn-fold / flop-fold 終端用)
    // 📌 來源 card.rs:106-128 + evaluation.rs:51-54。M1 無同構 → 全枚舉。
    // ─────────────────────────────────────────────────────────────────────

    /// flop 板(僅 3 張)的不衝突私牌索引 → `valid_indices_flop`(**flop-fold 終端**)。
    /// flop-init:init_hands 已以 flop-only board_mask 篩過 → 全體有效;此處顯式過濾對三板態皆正確
    /// (turn/river-init 不會取用此表)。📌 card.rs:110-117 + evaluation.rs:54。
    fn init_valid_indices_flop(&mut self) {
        let flop = self.card_config.flop;
        let board_mask: u64 =
            (1u64 << flop[0].index()) | (1u64 << flop[1].index()) | (1u64 << flop[2].index());
        for p in 0..2 {
            self.valid_indices_flop[p] = self.private_cards[p]
                .iter()
                .enumerate()
                .filter_map(|(i, &(c1, c2))| {
                    let hand_mask: u64 = (1u64 << c1.index()) | (1u64 << c2.index());
                    if hand_mask & board_mask == 0 {
                        Some(i as u16)
                    } else {
                        None
                    }
                })
                .collect();
        }
    }

    /// turn 板(flop+turn)的不衝突私牌索引,**外層以 turn card index 定址**(全表 52 槽)。
    /// turn-init(turn=Some)填 1 槽;flop-init(turn=None)填所有 49 個非 flop turn 槽。
    /// 用於 **turn-fold 終端**(📌 evaluation.rs:52)。river-init 亦會填該 turn 1 槽(實際不取用)。
    fn init_valid_indices_turn(&mut self) {
        self.valid_indices_turn = (0..52usize).map(|_| [Vec::new(), Vec::new()]).collect();

        let flop = self.card_config.flop;
        let flop_mask: u64 =
            (1u64 << flop[0].index()) | (1u64 << flop[1].index()) | (1u64 << flop[2].index());
        let fixed_turn = self.card_config.turn.map(|c| c.index());

        for turn_index in 0u8..52 {
            if (flop_mask >> turn_index) & 1 == 1 {
                continue; // 已在 flop
            }
            if let Some(t) = fixed_turn {
                if turn_index != t {
                    continue; // turn-init:只填該 turn 槽
                }
            }
            let board_mask = flop_mask | (1u64 << turn_index);
            for p in 0..2 {
                self.valid_indices_turn[turn_index as usize][p] = self.private_cards[p]
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &(c1, c2))| {
                        let hand_mask: u64 = (1u64 << c1.index()) | (1u64 << c2.index());
                        if hand_mask & board_mask == 0 {
                            Some(i as u16)
                        } else {
                            None
                        }
                    })
                    .collect();
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────────
    // build_node_arena:遍歷 ActionTree 建 SlabNode(river-only 無 chance;
    // turn-initial 在 river-deal chance 節點按未發牌展開)
    // 📌 對應 oracle base.rs:523-563 (init_root + build_tree_recursive + push_chances)
    // ─────────────────────────────────────────────────────────────────────
    fn build_node_arena(&mut self, root_from_history: bool) {
        // board_mask = flop ∪ turn ∪ (river,若 river-initial)。
        // river-initial:含 river(樹無 chance 節點);turn-initial:不含 river(chance 發 river)。
        let flop = self.card_config.flop;
        let mut board_mask: u64 =
            (1u64 << flop[0].index()) | (1u64 << flop[1].index()) | (1u64 << flop[2].index());
        if let Some(t) = self.card_config.turn {
            board_mask |= 1u64 << t.index();
        }
        if let Some(r) = self.card_config.river {
            board_mask |= 1u64 << r.index();
        }

        // 計算總節點數(chance 節點按**代表花色**未發牌展開計入,跳過同構牌)並預分配。
        // 📌 來源 base.rs:524-535 + 589-615(count_num_nodes,含 chance fanout + 同構縮減)。
        // 借用:count/build 同時讀 isomorphism_card_*(immut)+ 寫 node_arena(mut)= 不相交欄位。
        let total = if root_from_history {
            count_action_nodes_with_board(
                self.action_root.current_view(),
                board_mask,
                self.card_config.turn,
                self.card_config.river,
                &self.isomorphism_card_turn,
                &self.isomorphism_card_river,
                self.turn_subtrees_truncated,
                Action::None,
            )
        } else {
            count_action_nodes_with_board(
                self.action_root.root_view(),
                board_mask,
                self.card_config.turn,
                self.card_config.river,
                &self.isomorphism_card_turn,
                &self.isomorphism_card_river,
                self.turn_subtrees_truncated,
                Action::None,
            )
        };
        self.node_arena = (0..total).map(|_| SlabNode::default()).collect();
        self.root_index = 0;

        // 根節點設 turn/river(turn-initial:river=None)
        // 📌 來源 base.rs:551-554
        self.node_arena[0].turn = self.card_config.turn;
        self.node_arena[0].river = self.card_config.river;

        // 遞迴建樹(chance 節點按代表花色展開見 build_tree_recursive)
        // 📌 來源 base.rs:555 + 692-708 + push_chances 712-758
        let mut next_free = 1usize;
        if root_from_history {
            build_tree_recursive(
                &mut self.node_arena,
                0,
                self.action_root.current_view(),
                &mut next_free,
                self.card_config.turn,
                self.card_config.river,
                board_mask,
                &self.isomorphism_card_turn,
                &self.isomorphism_card_river,
                self.turn_subtrees_truncated,
                Action::None,
            );
        } else {
            build_tree_recursive(
                &mut self.node_arena,
                0,
                self.action_root.root_view(),
                &mut next_free,
                self.card_config.turn,
                self.card_config.river,
                board_mask,
                &self.isomorphism_card_turn,
                &self.isomorphism_card_river,
                self.turn_subtrees_truncated,
                Action::None,
            );
        }
        // count 與 build 採同一 skip 邏輯 → 必相等。升 assert(建構期、開銷可忽略,release 亦護;
        // 同構讓 count 由「乘」改「逐代表加總」,assert 守住兩者一致,亦對齊架構審查 §6 建議)。
        assert_eq!(
            next_free, total,
            "build_node_arena: next_free({next_free}) != total({total})(arena 大小不符)"
        );
    }

    // ─────────────────────────────────────────────────────────────────────
    // allocate_memory:per-node Vec<f32> resize
    // 📌 對應 oracle base.rs:1419-1449 (allocate_memory_nodes)
    // 安全版:直接 resize per-node Vec 而非 raw pointer 偏移
    // ─────────────────────────────────────────────────────────────────────
    fn allocate_memory(&mut self) {
        for node_idx in 0..self.node_arena.len() {
            let player = self.node_arena[node_idx].player as usize;

            if self.node_arena[node_idx].is_terminal() {
                // 終端節點:不配置 storage
                continue;
            }

            if self.node_arena[node_idx].is_chance() {
                // chance 節點 cfvalues 大小 = num_private_hands(前手玩家的對手)。
                // 📌 來源 base.rs:1430-1435。
                // ⚠️ 修正(架構審查 R-CRIT):all-in 跨街 chance 的 player = PLAYER_CHANCE_FLAG|PLAYER_CHANCE
                //   → prev_player = player & PLAYER_MASK = 2(PLAYER_CHANCE);舊碼 `1 - 2` usize 下溢 panic。
                //   對齊 node.rs cfvalue_storage_player(PLAYER_CHANCE → None):此類節點無前手玩家 → size 0。
                let prev_player = player & (PLAYER_MASK as usize);
                let size = if prev_player <= 1 {
                    self.num_private_hands(1 - prev_player)
                } else {
                    0 // PLAYER_CHANCE(all-in 跨街)→ 無 cfvalues
                };
                // Phase D:壓縮模式只配 cfvalues_c(i16);chance cfvalues 為 finalize-only。
                if self.compression_enabled {
                    self.node_arena[node_idx]
                        .cfvalues_c
                        .data_mut()
                        .resize(size, 0);
                } else {
                    self.node_arena[node_idx]
                        .cfvalues
                        .vec_mut()
                        .resize(size, 0.0);
                }
                // M4-4 修正:chance 節點若 prev_action==Chance(all-in 後自動發牌鏈)→ slab `has_cfvalues_ip()`
                //   (=`matches!(prev_action,None|Chance)`)為 true → 此處配 IP 節點級 CFV,使 finalize 末
                //   save_cfvalues_ip 不被長度守衛跳過(消 allocate⟺save 不一致)。
                //   ⚠️ 對齊註記校正(M4-4 follow-up 對抗驗證):oracle 的 has_cfvalues_ip(=num_elements_ip!=0)對
                //   **chance 節點恆 false**(num_elements_ip 僅 push_actions〔決策節點〕設、push_chances 不設)→
                //   oracle 對此類節點**不配** cfvalues_ip。slab 述詞較寬故配+寫,但這些節點 amount==effective_stack
                //   →interpreter 不可導覽(is_terminal_node 短路)→ 該欄不可達、求解不用 = **良性分歧**。
                //   「對齊 oracle base.rs:795-797」僅對**決策節點** subgame-root 精確(見 m4_4_oracle_allin_chain gate 說明)。
                let ip_size = if self.node_arena[node_idx].has_cfvalues_ip() {
                    self.num_private_hands(1) // IP = player 1
                } else {
                    0
                };
                if self.compression_enabled {
                    self.node_arena[node_idx]
                        .cfvalues_ip_c
                        .data_mut()
                        .resize(ip_size, 0);
                } else {
                    self.node_arena[node_idx]
                        .cfvalues_ip
                        .vec_mut()
                        .resize(ip_size, 0.0);
                }
                continue;
            }

            // 決策節點
            // 📌 來源 base.rs:1436-1447
            let num_actions = self.node_arena[node_idx].num_actions;
            let player_id = player & PLAYER_MASK as usize;
            let num_hands = self.num_private_hands(player_id);
            let size = num_actions * num_hands;

            // Phase D:壓縮模式配 u16/i16 陣列(取代 f32);scale 初值 0(CompCell default)。
            // 首迭代 decode 讀 scale=0 → 0(累積初值正確);regret-matching 讀全 0 → 均勻策略(同 f32 路徑)。
            if self.compression_enabled {
                self.node_arena[node_idx]
                    .strategy_c
                    .data_mut()
                    .resize(size, 0u16);
                self.node_arena[node_idx]
                    .regrets_c
                    .data_mut()
                    .resize(size, 0i16);
                // cfvalues_c:finalize-only(陷阱⑦),迭代中不碰。
                self.node_arena[node_idx]
                    .cfvalues_c
                    .data_mut()
                    .resize(size, 0i16);
                // M4-4:subgame-root 配 IP 節點級 CFV 的 int16 變體(對齊 f32 路徑的 cfvalues_ip)。
                let ip_size = if self.node_arena[node_idx].has_cfvalues_ip() {
                    self.num_private_hands(1) // IP = player 1
                } else {
                    0
                };
                self.node_arena[node_idx]
                    .cfvalues_ip_c
                    .data_mut()
                    .resize(ip_size, 0i16);
            } else {
                self.node_arena[node_idx]
                    .strategy
                    .vec_mut()
                    .resize(size, 0.0);
                self.node_arena[node_idx]
                    .regrets
                    .vec_mut()
                    .resize(size, 0.0);
                // cfvalues:決策節點存「各動作 CFV」(= num_actions*num_hands),
                // 由 finalize(cfvalue_recursive save=true)寫入,供 M4 查詢每動作 EV。
                // 📌 來源 base.rs:795-797(num_elements for cfvalues)
                self.node_arena[node_idx]
                    .cfvalues
                    .vec_mut()
                    .resize(size, 0.0);
                // M4-2:subgame-root(prev_action ∈ {None, Chance})節點另配 IP(player 1)
                // **節點級逐手 CFV**(= num IP hands,非 ×num_actions),供 interpreter
                // expected_values(IP) 在「IP 非行動方」的 subgame-root 查到 IP EV。
                // 📌 base.rs:795-798(num_elements_ip)。M4-2 f32-only(int16 變體留 M4-4)。
                let ip_size = if self.node_arena[node_idx].has_cfvalues_ip() {
                    self.num_private_hands(1) // IP = player 1
                } else {
                    0
                };
                self.node_arena[node_idx]
                    .cfvalues_ip
                    .vec_mut()
                    .resize(ip_size, 0.0);
            }
        }
    }

    /// 切換 int16 壓縮模式並**重新配置**儲存。會清空既有累積策略/遺憾/scale →
    /// **必須在 solve 前呼叫**(對應 oracle `allocate_memory(enable_compression)`)。
    pub fn set_compression(&mut self, enabled: bool) {
        self.compression_enabled = enabled;
        self.is_solved = false; // 清空累積量 → 回到未解狀態(防 solve 後切換使 finalize no-op)
                                // 清空兩種模式的 per-node 儲存 + scale,回收記憶體;allocate_memory 依新 flag 配置活躍陣列。
                                // scale 用 set_scale_mut(安全 &mut 路徑,非熱路徑 UnsafeCell)。
        for node in &mut self.node_arena {
            node.strategy.vec_mut().clear();
            node.strategy.vec_mut().shrink_to_fit();
            node.regrets.vec_mut().clear();
            node.regrets.vec_mut().shrink_to_fit();
            node.cfvalues.vec_mut().clear();
            node.cfvalues.vec_mut().shrink_to_fit();
            node.cfvalues_ip.vec_mut().clear(); // M4-2:清 IP 節點級 CFV(壓縮模式不配置;int16 變體留 M4-4)
            node.cfvalues_ip.vec_mut().shrink_to_fit();
            node.strategy_c.data_mut().clear();
            node.strategy_c.data_mut().shrink_to_fit();
            node.strategy_c.set_scale_mut(0.0);
            node.regrets_c.data_mut().clear();
            node.regrets_c.data_mut().shrink_to_fit();
            node.regrets_c.set_scale_mut(0.0);
            node.cfvalues_c.data_mut().clear();
            node.cfvalues_c.data_mut().shrink_to_fit();
            node.cfvalues_c.set_scale_mut(0.0);
            node.cfvalues_ip_c.data_mut().clear(); // M4-4:int16 IP 節點級 CFV
            node.cfvalues_ip_c.data_mut().shrink_to_fit();
            node.cfvalues_ip_c.set_scale_mut(0.0);
        }
        self.allocate_memory();
    }

    // ─────────────────────────────────────────────────────────────────────
    // 公開工具方法
    // ─────────────────────────────────────────────────────────────────────

    /// 回傳有效牌面的 hand_strength 切片(river-only)。
    /// 外層索引 = card_pair_to_index(turn, river)。
    pub fn hand_strength_for_river(&self) -> &[Vec<StrengthItem>; 2] {
        let turn_card = self.card_config.turn.unwrap();
        let river_card = self.card_config.river.unwrap();
        let board1 = turn_card.index().min(river_card.index());
        let board2 = turn_card.index().max(river_card.index());
        let idx = card_pair_to_index(board1, board2);
        &self.hand_strength[idx]
    }

    /// 回傳有效私牌索引(river-only)。
    pub fn valid_indices_for_river(&self) -> &[Vec<u16>; 2] {
        let turn_card = self.card_config.turn.unwrap();
        let river_card = self.card_config.river.unwrap();
        let board1 = turn_card.index().min(river_card.index());
        let board2 = turn_card.index().max(river_card.index());
        let idx = card_pair_to_index(board1, board2);
        &self.valid_indices_river[idx]
    }

    /// 估算記憶體用量(bytes)。Phase D:壓縮模式計 2 bytes/元素(i16/u16)。
    pub fn memory_usage(&self) -> usize {
        self.node_arena.iter().fold(0, |acc, node| {
            if self.compression_enabled {
                acc + node.strategy_c.len() * 2
                    + node.regrets_c.len() * 2
                    + node.cfvalues_c.len() * 2
                    + node.cfvalues_ip_c.len() * 2 // M4-4
            } else {
                acc + node.strategy.len() * 4
                    + node.regrets.len() * 4
                    + node.cfvalues.len() * 4
                    + node.cfvalues_ip.len() * 4 // M4-2:subgame-root 的 IP 節點級 CFV
            }
        })
    }

    /// GPU 解算是否自動啟用 fp16(寬範圍省 VRAM;見 [`FP16_HAND_THRESHOLD`])。
    pub fn auto_fp16(&self) -> bool {
        auto_fp16(self.private_cards[0].len(), self.private_cards[1].len())
    }

    // ─────────────────────────────────────────────────────────────────────
    // M2-B:bunching effect(river-initial)
    // 📌 來源 base.rs:181-215(公開 wrapper)+ 805-993(river 路徑內部)
    //
    // 範圍:**river-initial**(turn+river 皆已定)。flop/turn-initial 與 equity 係數表
    // (bunching_num_flop/turn、bunching_coef_flop/turn)延後至 M2-B2。
    // 設計註:oracle river 早回傳前呼叫 `assign_zero_weights()` 把「arena slice 全 0」的英雄手
    // reach 歸零;因 arena 對稱(w_0(i,j)=result(OOP_i∪IP_j∪board)=w_1(j,i)),此類手的
    // best_cfv 與其對對手 CFV 的貢獻皆為 0 → 對 EV/exploitability 為**嚴格 no-op**,故 slab 不複製
    // (僅影響不可能手的策略頻率「顯示」,不影響 E2 驗收指標)。詳見審查備忘-架構。
    // ─────────────────────────────────────────────────────────────────────

    /// 啟用 bunching effect(**river / turn / flop-initial** 皆支援;river=M2-B、turn/flop=M2-B2)。
    ///
    /// # 前置
    /// - `data.is_ready()`(已呼叫 `BunchingData::process()`)。
    /// - `data.flop()` 須與 `card_config.flop` 升冪排序後相同。
    ///
    /// # 成功後
    /// `bunching_num_dead_cards / bunching_num_combinations / bunching_arena / bunching_strength`
    /// + 依街道填 `bunching_num_river`(必)/`bunching_num_turn`(turn/flop-initial)/`bunching_num_flop`
    /// (flop-initial)。`bunching_num_combinations > 0`。可重複呼叫(內部先 reset)。
    ///
    /// 📌 base.rs:181-215 + 805-1108(turn/flop equity 係數表 995-1185 為 interpreter 專用,未移植)
    pub fn set_bunching_effect(
        &mut self,
        data: &slab_bunching::BunchingData,
    ) -> Result<(), String> {
        if !data.is_ready() {
            return Err("set_bunching_effect:BunchingData::process() 尚未完成".to_string());
        }
        // M2-B2:三種 initial_state(river / turn / flop-initial)皆支援。
        // 街道由 card_config.turn/river 的 Some/None 推斷(內部依此選 num_flop/turn/river 表)。
        // flop 牌面比對(升冪)。📌 base.rs:182-194
        let mut flop_sorted = self.card_config.flop;
        flop_sorted.sort_unstable_by_key(|c| c.index());
        if flop_sorted != data.flop() {
            return Err(format!(
                "set_bunching_effect:flop 牌面不符 game={flop_sorted:?} bunching={:?}",
                data.flop()
            ));
        }

        self.reset_bunching_effect();
        self.set_bunching_effect_internal(data)
    }

    /// 清除 bunching 資料,回到 M1 路徑(bunching_num_dead_cards=0)。📌 base.rs:204-215
    pub fn reset_bunching_effect(&mut self) {
        self.bunching_num_dead_cards = 0;
        self.bunching_num_combinations = 0.0;
        self.bunching_arena = Vec::new();
        self.bunching_strength = Vec::new();
        self.bunching_num_river = Default::default();
        self.bunching_num_turn = Default::default();
        self.bunching_num_flop = Default::default();
        self.bunching_coef_turn = Default::default();
        self.bunching_coef_flop = Default::default();
        self.normalized_weights = Default::default();
        self.is_normalized_weight_cached = false;
    }

    /// 把巢狀 `Vec<Vec<Vec<f32>>>` 推進 arena,回傳每段起始 offset(空段=0 哨兵)。
    /// 📌 base.rs:1286-1305(逐字)。
    fn push_vec_to_arena_f32(arena: &mut Vec<f32>, vec: Vec<Vec<Vec<f32>>>) -> Vec<Vec<usize>> {
        let mut ret = Vec::with_capacity(vec.len());
        for outer in vec.into_iter() {
            let mut indices = Vec::with_capacity(outer.len());
            for inner in outer.into_iter() {
                if inner.is_empty() {
                    indices.push(0);
                } else {
                    indices.push(arena.len());
                    arena.extend(inner);
                }
            }
            ret.push(indices);
        }
        ret
    }

    /// 就地套用花色互換(equity 係數表建構用;泛型 T)。📌 utility.rs:232-241(apply_swap)。
    #[inline]
    fn apply_swap<T>(slice: &mut [T], swap: &[(u16, u16)]) {
        for &(i, j) in swap {
            slice.swap(i as usize, j as usize);
        }
    }

    /// 同 `push_vec_to_arena_f32`,但來源為 `f64`(推進時轉 `f32`)。📌 base.rs:1308-1327(逐字)。
    fn push_vec_to_arena_f64(arena: &mut Vec<f32>, vec: Vec<Vec<Vec<f64>>>) -> Vec<Vec<usize>> {
        let mut ret = Vec::with_capacity(vec.len());
        for outer in vec.into_iter() {
            let mut indices = Vec::with_capacity(outer.len());
            for inner in outer.into_iter() {
                if inner.is_empty() {
                    indices.push(0);
                } else {
                    indices.push(arena.len());
                    arena.extend(inner.into_iter().map(|v| v as f32));
                }
            }
            ret.push(indices);
        }
        ret
    }

    /// Fill consecutive valid hero rows for one river board. Row offsets have
    /// already been assigned in board/hero order; no task changes their layout.
    fn fill_bunching_river_rows(
        out: &mut [f32],
        board_mask: u64,
        player_masks: &[u64],
        opponent_masks: &[u64],
        data: &slab_bunching::BunchingData,
    ) {
        if opponent_masks.is_empty() {
            return;
        }
        let valid_players = player_masks.iter().filter(|&&m| m & board_mask == 0);
        for (row, &player_mask) in out.chunks_exact_mut(opponent_masks.len()).zip(valid_players) {
            let dead = player_mask | board_mask;
            for (weight, &opponent_mask) in row.iter_mut().zip(opponent_masks) {
                *weight = if dead & opponent_mask != 0 {
                    0.0
                } else {
                    data.result_6cards(dead | opponent_mask)
                };
            }
        }
    }

    /// bunching effect 內部實作(river / turn / flop-initial 的 num 表 + **turn/flop equity 係數表**)。
    /// 📌 base.rs:805-1185(全段:river+turn+flop num 路徑 + turn/flop equity 係數表)。
    /// 係數表(995-1185)只供 interpreter `equity()` 讀回端、不在 CFR solve 路徑。
    fn set_bunching_effect_internal(
        &mut self,
        data: &slab_bunching::BunchingData,
    ) -> Result<(), String> {
        // 3-a. 死牌數 = 2 × 折牌人數。📌 base.rs:806
        self.bunching_num_dead_cards = data.fold_ranges().len() * 2;

        // 3-b. arena,index 0 = dummy 0.0 哨兵。📌 base.rs:807
        let mut arena: Vec<f32> = vec![0.0];

        // 3-c. bunching_strength(showdown 強度;跳過首尾哨兵 [1..len-1])。📌 base.rs:810-832
        //      nph 預先取出 → 閉包不借 self,避免與 self.bunching_strength 賦值衝突。
        let nph = [self.private_cards[0].len(), self.private_cards[1].len()];
        self.bunching_strength = self
            .hand_strength
            .iter()
            .map(|pair_strength| {
                if pair_strength[0].is_empty() {
                    return [Vec::new(), Vec::new()];
                }
                let mut ret = [vec![0u16; nph[0]], vec![0u16; nph[1]]];
                for player in 0..2 {
                    let s = &pair_strength[player];
                    let len = s.len();
                    for &item in &s[1..len - 1] {
                        ret[player][item.index as usize] = item.strength;
                    }
                }
                ret
            })
            .collect();

        // 3-d. flop num combinations(flop 層 fold 終端;flop-initial,turn 未發才建)。
        //      每英雄手一段(無公牌可撞 → 不跳手);唯一跳過 = 英雄/對手手撞牌。📌 base.rs:834-866。
        //      須為 flop-initial 的**第一個**權重區塊 → num_combinations = Σ(dummy + flop-num[0])。
        if self.card_config.turn.is_none() {
            for player in 0..2 {
                let player_cards = &self.private_cards[player];
                let opponent_cards = &self.private_cards[player ^ 1];
                let mut indices = Vec::with_capacity(player_cards.len());

                for &(c1, c2) in player_cards {
                    indices.push(arena.len());
                    let player_mask: u64 = (1u64 << c1.index()) | (1u64 << c2.index());
                    for &(c3, c4) in opponent_cards {
                        let opponent_mask: u64 = (1u64 << c3.index()) | (1u64 << c4.index());
                        if player_mask & opponent_mask != 0 {
                            arena.push(0.0); // 英雄/對手手撞 → 權重 0
                        } else {
                            // 4-card mask = hero(2)|opp(2);flop 由 result_4cards 內部 compress。📌 base.rs:850
                            let mask = player_mask | opponent_mask;
                            arena.push(data.result_4cards(mask));
                        }
                    }
                }

                if player == 0 {
                    self.bunching_num_combinations =
                        arena.iter().fold(0.0f64, |a, &x| a + x as f64);
                    if self.bunching_num_combinations == 0.0 {
                        self.reset_bunching_effect();
                        return Err("set_bunching_effect:無有效組合(flop-spot)".to_string());
                    }
                }
                self.bunching_num_flop[player] = indices;
            }
        }

        // 3-e. flop mask + 被 X2 同構消去的 turn 牌 mask(turn-initial 時 turn 固定 → 該表空 → 0)。
        let flop = self.card_config.flop;
        let flop_mask: u64 =
            (1u64 << flop[0].index()) | (1u64 << flop[1].index()) | (1u64 << flop[2].index());
        let fixed_turn = self.card_config.turn.map(|c| c.index());
        let fixed_river = self.card_config.river.map(|c| c.index());
        // 📌 base.rs:869。`isomorphism_card_turn` 由 check_and_init 算出(M1-X2)。
        let skip_turn_mask: u64 = self.isomorphism_card_turn.iter().map(|&c| 1u64 << c).sum();

        // 3-f. turn 表(turn 層 fold 終端;turn-initial / flop-initial,river 未發才建)。
        //      外層 0..52 以**原始 turn card** 定址;非當前 turn / 被消去 turn / 撞 flop → 空。
        //      📌 base.rs:871-924 + push_vec_to_arena_f32:1286-1305。
        if self.card_config.river.is_none() {
            for player in 0..2 {
                let player_cards = &self.private_cards[player];
                let opponent_cards = &self.private_cards[player ^ 1];
                let mut buf: Vec<Vec<Vec<f32>>> = Vec::with_capacity(52);

                for turn in 0u8..52 {
                    let bit_turn: u64 = 1u64 << turn;
                    // 撞 flop / 被同構消去 / 非固定 turn → 此 turn 空(📌 base.rs:880-885)。
                    if bit_turn & (flop_mask | skip_turn_mask) != 0
                        || fixed_turn.is_some_and(|t| t != turn)
                    {
                        buf.push(Vec::new());
                        continue;
                    }

                    let mut outer = Vec::with_capacity(player_cards.len());
                    for &(c1, c2) in player_cards {
                        let player_mask: u64 = (1u64 << c1.index()) | (1u64 << c2.index());
                        if player_mask & bit_turn != 0 {
                            outer.push(Vec::new()); // 英雄手撞 turn → 空(offset 0)
                            continue;
                        }
                        let mut inner = Vec::with_capacity(opponent_cards.len());
                        for &(c3, c4) in opponent_cards {
                            let opponent_mask: u64 = (1u64 << c3.index()) | (1u64 << c4.index());
                            if (player_mask | bit_turn) & opponent_mask != 0 {
                                inner.push(0.0); // 對手手撞 → 權重 0
                            } else {
                                // 5-card mask = hero(2)|opp(2)|turn。📌 base.rs:902
                                let mask = player_mask | opponent_mask | bit_turn;
                                inner.push(data.result_5cards(mask));
                            }
                        }
                        outer.push(inner);
                    }
                    buf.push(outer);
                }

                self.bunching_num_turn[player] = Self::push_vec_to_arena_f32(&mut arena, buf);

                // turn-initial:player 0 寫完算 num_combinations(arena 含 dummy 求和)。📌 base.rs:916-922
                if fixed_turn.is_some() && player == 0 {
                    self.bunching_num_combinations =
                        arena.iter().fold(0.0f64, |a, &x| a + x as f64);
                    if self.bunching_num_combinations == 0.0 {
                        self.reset_bunching_effect();
                        return Err("set_bunching_effect:無有效組合(turn-spot)".to_string());
                    }
                }
            }
        }

        // 3-g. river 表(showdown / river-fold 的 arena offset)。全枚舉合法 (turn,river) pair;
        //      river-initial 只 1 對通過;turn-initial 留「固定 turn × 代表 river」。
        //      📌 base.rs:938-987(is_board_possible 含 X2 同構 skip)+ push_vec_to_arena_f32。
        //      直接欄位存取(self.private_cards / isomorphism_card_river 唯讀 + bunching_num_river/
        //      num_combinations 寫)→ 欄位層級借用拆分,免 clone。
        let table_size = 52 * 51 / 2;
        for player in 0..2 {
            let player_masks: Vec<u64> = self.private_cards[player]
                .iter()
                .map(|&(a, b)| (1u64 << a.index()) | (1u64 << b.index()))
                .collect();
            let opponent_masks: Vec<u64> = self.private_cards[player ^ 1]
                .iter()
                .map(|&(a, b)| (1u64 << a.index()) | (1u64 << b.index()))
                .collect();
            // 同構消去的 river(外層 turn 花色定址);river-initial 時全空 → skip 為 no-op。
            let iso_card_river = &self.isomorphism_card_river;
            let mut per_pair: Vec<Vec<usize>> = vec![Vec::new(); table_size];
            let mut plans = Vec::new();
            let arena_start = arena.len();
            let mut end_offset = arena_start;

            for board1 in 0u8..52 {
                let bit_board1: u64 = 1u64 << board1;
                if bit_board1 & flop_mask != 0 {
                    continue;
                }
                for board2 in (board1 + 1)..52 {
                    let bit_board2: u64 = 1u64 << board2;
                    if bit_board2 & flop_mask != 0 {
                        continue;
                    }
                    // is_board_possible:(turn=board1,river=board2) 或反向至少一合法。
                    // 📌 base.rs:926-936:撞 flop 已於外層過濾;此處再加 skip_turn_mask
                    //    + river 被 X2 同構消去(iso_card_river[turn 花色])+ 固定 turn/river。
                    let possible = |turn: u8, river: u8| -> bool {
                        (1u64 << turn) & skip_turn_mask == 0
                            && !iso_card_river[(turn & 3) as usize].contains(&river)
                            && fixed_turn.is_none_or(|t| t == turn)
                            && fixed_river.is_none_or(|r| r == river)
                    };
                    if !possible(board1, board2) && !possible(board2, board1) {
                        continue;
                    }

                    // 📌 base.rs:950 board_mask = turn|river(**不含 flop**;flop 由
                    //    result_6cards 內部 compress_mask 處理)。
                    let board_mask = bit_board1 | bit_board2;
                    let pair_idx = card_pair_to_index(board1, board2);
                    let mut outer = Vec::with_capacity(player_masks.len());
                    let board_start = end_offset;
                    for &player_mask in &player_masks {
                        if player_mask & board_mask != 0 {
                            outer.push(0);
                        } else {
                            outer.push(end_offset);
                            end_offset = match end_offset.checked_add(opponent_masks.len()) {
                                Some(offset) => offset,
                                None => {
                                    self.reset_bunching_effect();
                                    return Err("set_bunching_effect:river arena size overflow".into());
                                }
                            };
                        }
                    }
                    plans.push((board_mask, end_offset - board_start));
                    per_pair[pair_idx] = outer;
                }
            }

            // Allocate the final region once, then split it into disjoint board
            // slices. No intermediate copy of the potentially large river arena.
            if arena.try_reserve_exact(end_offset - arena_start).is_err() {
                self.reset_bunching_effect();
                return Err("set_bunching_effect:river arena allocation failed".into());
            }
            arena.resize(end_offset, 0.0);
            // Small tables do not amortize per-board Rayon task overhead.
            if plans.len() <= 1 || end_offset - arena_start < 1_000_000 {
                let mut remaining = &mut arena[arena_start..];
                for &(board_mask, len) in &plans {
                    let (out, rest) = remaining.split_at_mut(len);
                    remaining = rest;
                    Self::fill_bunching_river_rows(
                        out, board_mask, &player_masks, &opponent_masks, data,
                    );
                }
            } else {
                rayon::scope(|scope| {
                    let mut remaining = &mut arena[arena_start..];
                    let players = &player_masks;
                    let opponents = &opponent_masks;
                    for &(board_mask, len) in &plans {
                        let (out, rest) = remaining.split_at_mut(len);
                        remaining = rest;
                        scope.spawn(move |_| {
                            Self::fill_bunching_river_rows(out, board_mask, players, opponents, data);
                        });
                    }
                });
            }

            // **river-initial 才**在此算 bunching_num_combinations(turn-initial 已於 3-f 算)。
            // (整段 arena 含 dummy 0.0 求和 = Σ player0 權重)。📌 base.rs:980-986
            if fixed_river.is_some() && player == 0 {
                self.bunching_num_combinations = arena.iter().fold(0.0f64, |a, &x| a + x as f64);
                if self.bunching_num_combinations == 0.0 {
                    self.reset_bunching_effect();
                    return Err("set_bunching_effect:無有效組合(river-spot)".to_string());
                }
            }

            self.bunching_num_river[player] = per_pair;
        }

        // 3-h. river-initial 早回傳(係數表只在 river 未發時才有意義)。📌 base.rs:989-993
        if fixed_river.is_some() {
            self.bunching_arena = arena;
            return Ok(());
        }

        // 3-i. turn equity 係數表(turn/flop-initial;interpreter equity 讀回用)。📌 base.rs:995-1102。
        //      各 turn 獨立平行計算，以 turn 索引順序收集；每個 turn 內的 river 累加順序不變。
        //      對每張 turn,遍歷所有 river,把「贏(+)/輸(−)/平(0)」的 num_river 權益**預聚合**、
        //      被 X2 同構消去的 river 用 `isomorphism_swap_river` 還原到代表 river 再累加,最後 ÷(44−dead)。
        for player in 0..2 {
            let player_cards = &self.private_cards[player];
            let opponent_len = self.private_cards[player ^ 1].len();
            let player_len = player_cards.len();

            let build_turn = |turn: u8| {
                let bit_turn = 1u64 << turn;
                if bit_turn & (flop_mask | skip_turn_mask) != 0
                    || fixed_turn.is_some_and(|t| t != turn)
                {
                    return Vec::new();
                }

                // outer[英雄手] = vec![0.0; opponent_len](撞 turn 的手 → 空)。📌 base.rs:1014-1021
                let mut outer: Vec<Vec<f64>> = Vec::with_capacity(player_len);
                for &(c1, c2) in player_cards {
                    let player_mask = (1u64 << c1.index()) | (1u64 << c2.index());
                    if player_mask & bit_turn != 0 {
                        outer.push(Vec::new());
                    } else {
                        outer.push(vec![0.0f64; opponent_len]);
                    }
                }

                let mut children: Vec<u8> = Vec::with_capacity(48);
                let iso_ref = &self.isomorphism_ref_river[turn as usize];
                let iso_card = &self.isomorphism_card_river[turn as usize & 3];
                let iso_swap = &self.isomorphism_swap_river[turn as usize & 3];

                for river in 0u8..52 {
                    let bit_river = 1u64 << river;
                    if bit_river & (flop_mask | bit_turn) != 0 {
                        continue;
                    }
                    // 代表 river(非同構則自身、入 children;同構則查代表)。📌 base.rs:1034-1042
                    let pos = iso_card.iter().position(|&c| c == river);
                    let (river_ref, swap_option) = if let Some(pos) = pos {
                        (
                            children[iso_ref[pos] as usize],
                            Some(&iso_swap[river as usize & 3]),
                        )
                    } else {
                        children.push(river);
                        (river, None)
                    };

                    let player_swap: Option<Vec<usize>> = swap_option.map(|swap| {
                        let mut tmp: Vec<usize> = (0..player_len).collect();
                        Self::apply_swap(&mut tmp, &swap[player]);
                        tmp
                    });

                    let pair_index = card_pair_to_index(turn, river_ref);
                    let arena_indices = &self.bunching_num_river[player][pair_index];
                    let player_strength = &self.bunching_strength[pair_index][player];
                    let opponent_strength = &self.bunching_strength[pair_index][player ^ 1];

                    for (i, inner) in outer.iter_mut().enumerate() {
                        let player_index = player_swap.as_ref().map_or(i, |map| map[i]);
                        let index = arena_indices[player_index];
                        let threshold = player_strength[player_index];
                        if index == 0 {
                            continue;
                        }
                        // num + opp 強度切片(同構則 swap 還原)。📌 base.rs:1064-1073
                        let mut num_buf: Vec<f32>;
                        let mut str_buf: Vec<u16>;
                        let (num_ref, str_ref): (&[f32], &[u16]) = if let Some(swap) = swap_option {
                            num_buf = arena[index..index + opponent_len].to_vec();
                            str_buf = opponent_strength.clone();
                            Self::apply_swap(&mut num_buf, &swap[player ^ 1]);
                            Self::apply_swap(&mut str_buf, &swap[player ^ 1]);
                            (&num_buf, &str_buf)
                        } else {
                            (
                                &arena[index..index + opponent_len],
                                opponent_strength.as_slice(),
                            )
                        };

                        for ((dst, &num), &strength) in inner.iter_mut().zip(num_ref).zip(str_ref) {
                            #[allow(clippy::comparison_chain)]
                            if strength < threshold {
                                *dst += num as f64;
                            } else if strength > threshold {
                                *dst -= num as f64;
                            }
                        }
                    }
                }

                let num_possible_river = (44 - self.bunching_num_dead_cards) as f64;
                for inner in outer.iter_mut() {
                    for c in inner.iter_mut() {
                        *c /= num_possible_river;
                    }
                }
                outer
            };
            let buf: Vec<Vec<Vec<f64>>> =
                if fixed_turn.is_none() && player_len.saturating_mul(opponent_len) >= 4096 {
                    (0u8..52).into_par_iter().map(build_turn).collect()
                } else {
                    (0u8..52).map(build_turn).collect()
                };
            self.bunching_coef_turn[player] = Self::push_vec_to_arena_f64(&mut arena, buf);
        }

        // turn-initial 早回傳。📌 base.rs:1104-1108
        if fixed_turn.is_some() {
            self.bunching_arena = arena;
            return Ok(());
        }

        // 3-j. flop equity 係數表(flop-initial)。📌 base.rs:1110-1181。
        //      對每張 turn(被同構消去者用 isomorphism_swap_turn 還原到代表 turn),累加其
        //      `bunching_coef_turn` 段(上一步剛 push 進 arena),最後 ÷(45−dead)。
        for player in 0..2 {
            let player_len = self.num_private_hands(player);
            let opponent_len = self.num_private_hands(player ^ 1);

            let mut outer: Vec<Vec<f64>> = vec![vec![0.0f64; opponent_len]; player_len];
            let mut children: Vec<u8> = Vec::with_capacity(49);

            for turn in 0u8..52 {
                let bit_turn = 1u64 << turn;
                if bit_turn & flop_mask != 0 {
                    continue;
                }
                // 代表 turn。📌 base.rs:1126-1136
                let pos = self.isomorphism_card_turn.iter().position(|&c| c == turn);
                let (turn_ref, swap_option) = if let Some(pos) = pos {
                    (
                        children[self.isomorphism_ref_turn[pos] as usize],
                        Some(&self.isomorphism_swap_turn[turn as usize & 3]),
                    )
                } else {
                    children.push(turn);
                    (turn, None)
                };

                let player_swap: Option<Vec<usize>> = swap_option.map(|swap| {
                    let mut tmp: Vec<usize> = (0..player_len).collect();
                    Self::apply_swap(&mut tmp, &swap[player]);
                    tmp
                });

                let arena_indices = &self.bunching_coef_turn[player][turn_ref as usize];
                for (i, inner) in outer.iter_mut().enumerate() {
                    let player_index = player_swap.as_ref().map_or(i, |map| map[i]);
                    let index = arena_indices[player_index];
                    if index == 0 {
                        continue;
                    }
                    let mut num_buf: Vec<f32>;
                    let num_ref: &[f32] = if let Some(swap) = swap_option {
                        num_buf = arena[index..index + opponent_len].to_vec();
                        Self::apply_swap(&mut num_buf, &swap[player ^ 1]);
                        &num_buf
                    } else {
                        &arena[index..index + opponent_len]
                    };
                    for (dst, &num) in inner.iter_mut().zip(num_ref) {
                        *dst += num as f64;
                    }
                }
            }

            let num_possible_turn = (45 - self.bunching_num_dead_cards) as f64;
            for inner in outer.iter_mut() {
                for c in inner.iter_mut() {
                    *c /= num_possible_turn;
                }
            }
            // push 單一 outer(包成 vec![outer] → 取回唯一段)。📌 base.rs:1176-1180
            self.bunching_coef_flop[player] = Self::push_vec_to_arena_f64(&mut arena, vec![outer])
                .into_iter()
                .next()
                .unwrap_or_default();
        }

        self.bunching_arena = arena;
        Ok(())
    }

    /// 終端 CFV — bunching 路徑(M2-B river-initial / **M2-B2 turn-initial**;無 rake → amount_tie=0)。
    /// `result` 已歸零。📌 來源 evaluation.rs:255-323。
    /// **fold 終端依街道分派**索引表(river/turn/flop);**showdown 必在 river**(全板)。
    /// `Game::evaluate` 與 solver 自由函式 `evaluate_terminal_bunching` 維持同一語義。
    fn evaluate_bunching(
        &self,
        result: &mut [f32],
        node: &SlabNode,
        player: usize,
        cfreach: &[f32],
        half_pot: f64,
    ) {
        let amount_win = (half_pot / self.bunching_num_combinations) as f32;
        let amount_lose = (-half_pot / self.bunching_num_combinations) as f32;
        let amount_tie = 0.0f32; // 無 rake
        let opponent_len = self.private_cards[player ^ 1].len();

        if node.player & PLAYER_FOLD_FLAG == PLAYER_FOLD_FLAG {
            let folded_player = (node.player & PLAYER_MASK) as usize;
            let payoff = if folded_player != player {
                amount_win
            } else {
                amount_lose
            };
            // 📌 base.rs:279-285:river-fold → num_river;turn-fold → num_turn;flop-fold → num_flop。
            let indices = if let Some(river) = node.river {
                let turn = node.turn.expect("river 已發 → turn 必已發");
                &self.bunching_num_river[player][card_pair_to_index(turn.index(), river.index())]
            } else if let Some(turn) = node.turn {
                &self.bunching_num_turn[player][turn.index() as usize]
            } else {
                &self.bunching_num_flop[player]
            };
            slab_equity::evaluate_fold_bunching(
                result,
                payoff,
                cfreach,
                indices,
                &self.bunching_arena,
                opponent_len,
            );
        } else {
            // showdown 必在 river(全板)。📌 base.rs:298
            let river = node.river.expect("bunching showdown 必在 river");
            let turn = node.turn.expect("river 已發 → turn 必已發");
            let pair_idx = card_pair_to_index(turn.index(), river.index());
            slab_equity::evaluate_showdown_bunching(
                result,
                amount_win,
                amount_lose,
                amount_tie,
                cfreach,
                &self.bunching_num_river[player][pair_idx],
                &self.bunching_arena,
                opponent_len,
                &self.bunching_strength[pair_idx][player ^ 1], // 對手強度向量
                &self.bunching_strength[pair_idx][player],     // 英雄逐手強度
            );
        }
    }

    // ── interpreter equity 讀回(**M4-2 任意導覽節點 + M4-3/M4-3b 花色同構**)──────────
    // 📌 base.rs/interpreter.rs:439-648, 1109-1242。
    //
    // **M4-2 推廣**:reach 權重用 **`interp_weights`**(隨 play/apply_history 更新)、板態用導覽板。
    //   既有 root equity gate 先呼叫 `back_to_root()` → 與舊行為逐位元一致(零回歸)。
    // **M4-3/M4-3b 同構**:swap 機制 = arena 存**代表幀**(cfvalues/bunching 表),導覽 reach + 顯示是 **actual 幀**。
    //   - **非-bunching** equity/cache_normalized_weights:用 actual 板 `interp_turn/river` 重算 → **不 swap**(oracle 亦然)。
    //   - **bunching** path(M4-3b):bunching 表以 **node.turn/river(代表幀)** 索引;weights 經 `apply_interp_swap(.,true)`
    //     轉代表幀算 inner_product,結果經 `apply_interp_swap(.,false)` 轉回 actual(`cache_normalized_weights` bunching 分支 +
    //     `equity_internal_bunching`〔opp_weights〕+ `equity`〔結果〕)。
    //   彩虹 spot:turn_swap/river_swap 恆 None → `apply_interp_swap` no-op + node 板==interp 板 → 與舊逐位元一致。
    //   gate:`m4_3_oracle_iso_navigation`(非-bunching)、`m4_3b_oracle_bunching_iso`(bunching),皆對 oracle 通過。

    /// 快取正規化權重(`equity()`/`expected_values()` 前置)。**M4-2**:reach 權重 = **`interp_weights`**(導覽)。
    /// 無 bunching 走 same_hand_index 排除式;bunching 走 `bunching_num_*` + arena。📌 base.rs:439-552。
    pub fn cache_normalized_weights(&mut self) {
        if self.is_normalized_weight_cached {
            return;
        }
        let nph = [self.num_private_hands(0), self.num_private_hands(1)];
        self.normalized_weights = [vec![0.0f32; nph[0]], vec![0.0f32; nph[1]]];

        if self.bunching_num_dead_cards == 0 {
            // 無 bunching:📌 base.rs:449-507。board_mask = **導覽板** turn|river(M4-2)。
            let mut board_mask: u64 = 0;
            if let Some(t) = self.interp_turn {
                board_mask |= 1u64 << t.index();
            }
            if let Some(r) = self.interp_river {
                board_mask |= 1u64 << r.index();
            }
            let mut weight_sum = [0.0f64; 2];
            let mut weight_sum_minus = [[0.0f64; 52]; 2];
            for player in 0..2 {
                for (&(c1, c2), &w) in self.private_cards[player]
                    .iter()
                    .zip(self.interp_weights[player].iter())
                {
                    let mask = (1u64 << c1.index()) | (1u64 << c2.index());
                    if mask & board_mask == 0 {
                        let w = w as f64;
                        weight_sum[player] += w;
                        weight_sum_minus[player][c1.index() as usize] += w;
                        weight_sum_minus[player][c2.index() as usize] += w;
                    }
                }
            }
            for player in 0..2 {
                let player_cards = &self.private_cards[player];
                let same_hand_index = &self.same_hand_index[player];
                let player_weights = &self.interp_weights[player];
                let opponent_weights = &self.interp_weights[player ^ 1];
                let opp_sum = weight_sum[player ^ 1];
                let opp_sum_minus = &weight_sum_minus[player ^ 1];
                let out = &mut self.normalized_weights[player];
                for (i, w) in out.iter_mut().enumerate() {
                    let (c1, c2) = player_cards[i];
                    let mask = (1u64 << c1.index()) | (1u64 << c2.index());
                    if mask & board_mask == 0 {
                        let same_i = same_hand_index[i];
                        let opp_same = if same_i == u16::MAX {
                            0.0
                        } else {
                            opponent_weights[same_i as usize] as f64
                        };
                        let opp_w = opp_sum + opp_same
                            - opp_sum_minus[c1.index() as usize]
                            - opp_sum_minus[c2.index() as usize];
                        *w = player_weights[i] * opp_w as f32;
                    } else {
                        *w = 0.0;
                    }
                }
            }
        } else {
            // bunching:📌 oracle interpreter.rs:510-548。
            // **M4-3b 同構**:bunching 表以 **node.turn/river(代表幀)** 索引(turn 曾 swap 時 ≠ interp 板);
            //   導覽 reach 轉代表幀(reverse=true)算 inner_product,normalized_weights 再轉回 actual(reverse=false)。
            //   彩虹 swap=None → apply_interp_swap no-op、node 板==interp 板 → 與舊行為逐位元一致。
            let cur = self.current_node_idx();
            let node_turn = self.node_arena[cur].turn;
            let node_river = self.node_arena[cur].river;
            let mut w_rep = [
                self.interp_weights[0].clone(),
                self.interp_weights[1].clone(),
            ];
            self.apply_interp_swap(&mut w_rep[0], 0, true);
            self.apply_interp_swap(&mut w_rep[1], 1, true);
            for player in 0..2 {
                let opponent_len = self.num_private_hands(player ^ 1);
                let indices: &[usize] = match (node_turn, node_river) {
                    (Some(t), Some(r)) => {
                        &self.bunching_num_river[player][card_pair_to_index(t.index(), r.index())]
                    }
                    (Some(t), None) => &self.bunching_num_turn[player][t.index() as usize],
                    (None, _) => &self.bunching_num_flop[player],
                };
                let mut out: Vec<f32> = indices
                    .iter()
                    .zip(w_rep[player].iter())
                    .map(|(&index, &w)| {
                        if index != 0 {
                            let slice = &self.bunching_arena[index..index + opponent_len];
                            w * slab_equity::inner_product(&w_rep[player ^ 1], slice)
                        } else {
                            0.0
                        }
                    })
                    .collect();
                self.apply_interp_swap(&mut out, player, false);
                self.normalized_weights[player] = out;
            }
        }
        self.is_normalized_weight_cached = true;
    }

    /// 逐手 equity(0..1;**M4-2:任意導覽節點**,彩虹)。前置:`cache_normalized_weights()`。📌 base.rs:602-648。
    pub fn equity(&self, player: usize) -> Vec<f32> {
        assert!(
            self.is_normalized_weight_cached,
            "equity:需先呼叫 cache_normalized_weights()"
        );
        let num_hands = self.num_private_hands(player);
        let tmp: Vec<f32> = if self.bunching_num_dead_cards == 0 {
            let mut t = vec![0.0f64; num_hands];
            // M4-2:用**導覽板**(已發 turn/river)決定 equity 累加方式。
            match (self.interp_turn, self.interp_river) {
                (Some(turn), Some(river)) => {
                    self.equity_internal(&mut t, player, turn.index(), river.index(), 0.5);
                }
                (Some(turn), None) => {
                    for river in 0u8..52 {
                        if turn.index() != river {
                            self.equity_internal(&mut t, player, turn.index(), river, 0.5 / 44.0);
                        }
                    }
                }
                (None, _) => {
                    for turn in 0u8..52 {
                        for river in (turn + 1)..52 {
                            self.equity_internal(&mut t, player, turn, river, 1.0 / (45.0 * 44.0));
                        }
                    }
                }
            }
            t.into_iter().map(|v| v as f32).collect()
        } else {
            // M4-3b:bunching 在代表幀算(equity_internal_bunching 內 opp_weights 已轉代表),
            //   結果轉回 actual 幀(reverse=false)。📌 oracle interpreter.rs:633。彩虹 swap=None → no-op。
            let mut t = self.equity_internal_bunching(player);
            self.apply_interp_swap(&mut t, player, false);
            t
        };
        tmp.iter()
            .zip(self.interp_weights[player].iter())
            .zip(self.normalized_weights[player].iter())
            .map(|((&v, &w_raw), &w_norm)| {
                if w_norm > 0.0 {
                    v * (w_raw / w_norm) + 0.5
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// 無 bunching 的單一 (turn,river) board equity 累加(贏 +amount·對手權重 / 輸 −)。📌 base.rs:1109-1180。
    fn equity_internal(&self, result: &mut [f64], player: usize, turn: u8, river: u8, amount: f64) {
        let pair_index = card_pair_to_index(turn, river);
        let hand_strength = &self.hand_strength[pair_index];
        let player_strength = &hand_strength[player];
        let opponent_strength = &hand_strength[player ^ 1];
        let player_len = player_strength.len();
        let opponent_len = opponent_strength.len();
        if player_len == 0 || opponent_len == 0 {
            return; // 無效 board(撞 flop / 未填)→ hand_strength 空。
        }
        let player_cards = &self.private_cards[player];
        let opponent_cards = &self.private_cards[player ^ 1];
        let opponent_weights = &self.interp_weights[player ^ 1]; // M4-2:導覽對手 reach

        let mut weight_sum = 0.0f64;
        let mut weight_minus = [0.0f64; 52];
        let valid = &player_strength[1..player_len - 1];

        // 第一遍:贏(對手強度 < 英雄,跳過首尾哨兵)。
        let mut i = 1usize;
        for &StrengthItem { strength, index } in valid {
            while opponent_strength[i].strength < strength {
                let oi = opponent_strength[i].index as usize;
                let (c1, c2) = opponent_cards[oi];
                let wi = opponent_weights[oi] as f64;
                weight_sum += wi;
                weight_minus[c1.index() as usize] += wi;
                weight_minus[c2.index() as usize] += wi;
                i += 1;
            }
            let (c1, c2) = player_cards[index as usize];
            let opp_w =
                weight_sum - weight_minus[c1.index() as usize] - weight_minus[c2.index() as usize];
            result[index as usize] += amount * opp_w;
        }

        // 第二遍:輸(對手強度 > 英雄)。
        weight_sum = 0.0;
        weight_minus.fill(0.0);
        i = opponent_len - 2;
        for &StrengthItem { strength, index } in valid.iter().rev() {
            while opponent_strength[i].strength > strength {
                let oi = opponent_strength[i].index as usize;
                let (c1, c2) = opponent_cards[oi];
                let wi = opponent_weights[oi] as f64;
                weight_sum += wi;
                weight_minus[c1.index() as usize] += wi;
                weight_minus[c2.index() as usize] += wi;
                i -= 1;
            }
            let (c1, c2) = player_cards[index as usize];
            let opp_w =
                weight_sum - weight_minus[c1.index() as usize] - weight_minus[c2.index() as usize];
            result[index as usize] -= amount * opp_w;
        }
    }

    /// bunching 的逐手 equity(**M4-3b:導覽節點 + 同構**):flop/turn 用係數表、river 用 num+強度。📌 oracle interpreter.rs:1183-1242。
    /// **同構**:opponent_weights 先轉代表幀(reverse=true,oracle:1185-1191);bunching 表以 **node.turn/river(代表幀)** 索引。
    ///   回傳為代表幀,呼叫端 `equity()` 再轉回 actual(reverse=false)。彩虹 swap=None → no-op + node 板==interp 板。
    fn equity_internal_bunching(&self, player: usize) -> Vec<f32> {
        let mut opp_buf = self.interp_weights[player ^ 1].clone();
        self.apply_interp_swap(&mut opp_buf, player ^ 1, true);
        let opponent_weights = &opp_buf;
        let opponent_len = opponent_weights.len();
        let cur = self.current_node_idx();
        let node_turn = self.node_arena[cur].turn;
        let node_river = self.node_arena[cur].river;
        if node_river.is_none() {
            let indices: &[usize] = if let Some(t) = node_turn {
                &self.bunching_coef_turn[player][t.index() as usize]
            } else {
                &self.bunching_coef_flop[player]
            };
            indices
                .iter()
                .map(|&index| {
                    if index != 0 {
                        let slice = &self.bunching_arena[index..index + opponent_len];
                        0.5 * slab_equity::inner_product(opponent_weights, slice)
                    } else {
                        0.0
                    }
                })
                .collect()
        } else {
            let t = node_turn.expect("river 已發 → turn 必已發").index();
            let r = node_river.expect("river").index();
            let pair_index = card_pair_to_index(t, r);
            let indices = &self.bunching_num_river[player][pair_index];
            let player_strength = &self.bunching_strength[pair_index][player];
            let opponent_strength = &self.bunching_strength[pair_index][player ^ 1];
            indices
                .iter()
                .zip(player_strength)
                .map(|(&index, &strength)| {
                    if index != 0 {
                        slab_equity::inner_product_cond(
                            opponent_weights,
                            &self.bunching_arena[index..index + opponent_len],
                            opponent_strength,
                            strength,
                            0.5,
                            -0.5,
                            0.0,
                        )
                    } else {
                        0.0
                    }
                })
                .collect()
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// impl Game for SlabGame
// 📌 來源 postflop-solver/src/game/base.rs:20-117
// ─────────────────────────────────────────────────────────────────────────────

// SAFETY(M1-X3):SlabGame 經 `node_arena: Vec<SlabNode>` 間接含 `CellVec`(UnsafeCell)。
// Sync 的正當性繼承 SlabNode 的 `CellVec` 不變量(單寫者/節點)。**重要**:對 SlabGame 的內部可變
// 只發生在 solve 遞迴(由 `&mut self` 的 solve_iteration/solve/finalize 觸發,或 `&self` 但邏輯單一擁有者
// 的 compute_exploitability,其平行閉包僅捕獲 `&[SlabNode]`/`&EvalData` 等共享切片、不捕獲 `&SlabGame`)。
// 任何「以 `&self` 經 cell 變異」的新方法都須維持此單寫者不變量,否則破壞此 Sync 承諾。
unsafe impl Send for SlabGame {}
unsafe impl Sync for SlabGame {}

impl Game for SlabGame {
    type Node = SlabNode;

    /// 根節點不可變引用。
    /// 📌 來源 base.rs:24-26
    #[inline]
    fn root(&self) -> &SlabNode {
        &self.node_arena[self.root_index]
    }

    /// 指定玩家的私牌組合數。
    /// 📌 來源 base.rs:29-31
    #[inline]
    fn num_private_hands(&self, player: usize) -> usize {
        self.private_cards[player].len()
    }

    /// 指定玩家的初始到達機率切片。
    /// 📌 來源 base.rs:34-36
    #[inline]
    fn initial_weights(&self, player: usize) -> &[f32] {
        &self.initial_weights[player]
    }

    /// 計算終端節點反事實值(CFV)。
    /// D 段完成前以 todo! 預留。
    /// 📌 來源 base.rs:39-51
    fn evaluate(
        &self,
        result: &mut [MaybeUninit<f32>],
        node: &SlabNode,
        player: usize,
        cfreach: &[f32],
    ) {
        let pot = (self.tree_config.starting_pot + 2 * node.amount) as f64;
        let half_pot = 0.5 * pot;

        // 歸零 result 後轉成 &mut [f32](MaybeUninit<f32> 與 f32 同佈局;📌 evaluation.rs:34-38)
        for v in result.iter_mut() {
            v.write(0.0);
        }
        let result: &mut [f32] = unsafe { &mut *(result as *mut _ as *mut [f32]) };

        // 📌 base.rs:46-51:bunching_dead==0 → M1 路徑(嚴格等同);>0 → bunching 路徑。
        if self.bunching_num_dead_cards != 0 {
            self.evaluate_bunching(result, node, player, cfreach, half_pot);
            return;
        }

        // ── M1 路徑(無 rake → amount_win = -amount_lose;📌 evaluation.rs:22-26)──
        let amount_win = half_pot / self.num_combinations;
        let amount_lose = -half_pot / self.num_combinations;
        let player_cards = &self.private_cards[player];
        let opponent_cards = &self.private_cards[player ^ 1];

        if node.player & PLAYER_FOLD_FLAG == PLAYER_FOLD_FLAG {
            // 有人棄牌(📌 evaluation.rs:41-93)。板態感知:river 終端用 (turn,river) 表;
            // turn-fold 終端(river=None)用 flop+turn 板的 valid_indices_turn(📌 evaluation.rs:49-55)。
            let folded_player = (node.player & PLAYER_MASK) as usize;
            let payoff = if folded_player != player {
                amount_win
            } else {
                amount_lose
            };
            let valid: &[Vec<u16>; 2] = if let Some(river) = node.river {
                // river 終端:(turn,river) pair 表
                let turn = node.turn.expect("river 已發 → turn 必已發");
                &self.valid_indices_river[card_pair_to_index(turn.index(), river.index())]
            } else if let Some(turn) = node.turn {
                // turn-fold 終端:per-turn 表(📌 evaluation.rs:52)
                &self.valid_indices_turn[turn.index() as usize]
            } else {
                // flop-fold 終端:flop 表(📌 evaluation.rs:54)
                &self.valid_indices_flop
            };
            slab_equity::terminal_fold(
                result,
                payoff,
                cfreach,
                player_cards,
                opponent_cards,
                &valid[player],
                &valid[player ^ 1],
                &self.same_hand_index[player],
            );
        } else {
            // showdown,無 rake,2-pass(📌 evaluation.rs:95-151)。showdown 恆在 river。
            let river = node
                .river
                .expect("showdown 必在 river(turn 終端只會是 fold)");
            let turn = node.turn.expect("river 已發 → turn 必已發");
            let hs = &self.hand_strength[card_pair_to_index(turn.index(), river.index())];
            slab_equity::terminal_showdown_norake(
                result,
                amount_win,
                amount_lose,
                cfreach,
                &hs[player],
                &hs[player ^ 1],
                player_cards,
                opponent_cards,
            );
        }
    }

    /// 機會因子(無 bunching)。
    /// 📌 來源 base.rs:54-59
    /// 無 bunching:
    ///   turn 節點(river 未發) = 45(52 - 3 flop - 4 private)
    ///   river 節點(turn 已發) = 44
    /// river-only 版本多半不呼叫,但仍實作(M1-F/G turn/flop 需要)。
    #[inline]
    fn chance_factor(&self, node: &SlabNode) -> usize {
        // 📌 來源 base.rs:54-59:45/44 − bunching_num_dead_cards(=2×折牌人數;0=未啟用)。
        let base = if node.turn.is_none() { 45 } else { 44 };
        base - self.bunching_num_dead_cards
    }

    /// 是否已求解。
    /// 📌 來源 base.rs:63-65
    #[inline]
    fn is_solved(&self) -> bool {
        self.is_solved
    }

    /// 標記為已求解。
    /// 📌 來源 base.rs:68-72(簡化:不呼叫 apply_history)
    #[inline]
    fn set_solved(&mut self) {
        self.is_solved = true;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 建樹輔助:count_action_nodes + build_tree_recursive
// 📌 來源 postflop-solver/src/game/base.rs:677-801
// ─────────────────────────────────────────────────────────────────────────────

/// 此 chance 節點(發牌前)應**跳過**的同構牌位元遮罩。
/// turn-deal(`parent_turn=None`)→ `iso_card_turn`;river-deal(`Some(t)`)→ `iso_card_river[t 花色]`。
/// 📌 對齊 oracle push_chances/count_num_nodes 的 `skip_mask`(base.rs:596/720)。
#[inline]
fn chance_skip_mask(
    parent_turn: Option<Card>,
    iso_card_turn: &[u8],
    iso_card_river: &[Vec<u8>; 4],
) -> u64 {
    match parent_turn {
        None => iso_card_turn.iter().fold(0u64, |m, &c| m | (1u64 << c)),
        Some(t) => iso_card_river[(t.index() & 3) as usize]
            .iter()
            .fold(0u64, |m, &c| m | (1u64 << c)),
    }
}

/// 統計節點總數(chance 節點按**代表花色**未發牌展開計入,跳過同構牌)。
/// `board_mask` = 此節點已知 board 牌(flop+turn[+river])位元遮罩;`parent_turn` 判別 turn/river-deal。
/// 同構下各代表子樹形狀可不同(river 子數依 turn 花色)→ **逐代表加總**(非乘),對齊 oracle
/// count_num_nodes 的 turn_coef/river_coef(base.rs:589-615)。無同構時 skip 為空 → 等同舊「乘 N」。
/// 📌 來源 base.rs:588-615
fn should_truncate_turn_boundary(
    player: u8,
    turn: Option<Card>,
    river: Option<Card>,
    prev_action: Action,
    cutoff: bool,
) -> bool {
    cutoff
        && turn.is_some()
        && river.is_none()
        && player & (PLAYER_TERMINAL_FLAG | PLAYER_CHANCE_FLAG) == 0
        && matches!(prev_action, Action::Chance(_))
}

pub(crate) fn count_action_nodes_with_board(
    node: NodeView,
    board_mask: u64,
    parent_turn: Option<Card>,
    parent_river: Option<Card>,
    iso_card_turn: &[u8],
    iso_card_river: &[Vec<u8>; 4],
    truncate_at_turn: bool,
    prev_action: Action,
) -> usize {
    if should_truncate_turn_boundary(
        node.player(),
        parent_turn,
        parent_river,
        prev_action,
        truncate_at_turn,
    ) {
        return 1;
    }
    if node.is_terminal() {
        1
    } else if node.is_chance() {
        // 抽象樹的 chance 節點僅 1 個子(下一街模板);展開成「代表未發牌」個子。
        let skip_mask = chance_skip_mask(parent_turn, iso_card_turn, iso_card_river);
        let dealing_turn = parent_turn.is_none();
        let mut total = 1usize;
        for card in 0u8..52 {
            if (board_mask >> card) & 1 == 1 || (skip_mask >> card) & 1 == 1 {
                continue;
            }
            let child_mask = board_mask | (1u64 << card);
            // dealing turn → 此 card 成為 turn(決定子層 river-deal 的 skip);否則 turn 沿用。
            let child_turn = if dealing_turn {
                Some(Card::from_index(card).unwrap())
            } else {
                parent_turn
            };
            total += count_action_nodes_with_board(
                node.child(0),
                child_mask,
                child_turn,
                if dealing_turn {
                    None
                } else {
                    Some(Card::from_index(card).unwrap())
                },
                iso_card_turn,
                iso_card_river,
                truncate_at_turn,
                Action::Chance(Card::from_index(card).unwrap()),
            );
        }
        total
    } else {
        1 + node
            .actions_and_children()
            .map(|(action, c)| {
                count_action_nodes_with_board(
                    c,
                    board_mask,
                    parent_turn,
                    parent_river,
                    iso_card_turn,
                    iso_card_river,
                    truncate_at_turn,
                    action,
                )
            })
            .sum::<usize>()
    }
}

/// 遞迴建立 SlabNode 陣列;chance 節點按未發牌展開(每張一個子,綁定該牌)。
/// `board_mask` = 此節點已知 board;chance 節點據此枚舉未發牌。
/// dealing turn(parent_turn=None)設 child.turn;dealing river(parent_turn=Some)設 child.river。
/// 📌 來源 base.rs:677-709(build_tree_recursive)+ 712-758(push_chances)
fn build_tree_recursive(
    arena: &mut Vec<SlabNode>,
    node_idx: usize,
    action_node: NodeView,
    next_free: &mut usize,
    parent_turn: Option<Card>,
    parent_river: Option<Card>,
    board_mask: u64,
    iso_card_turn: &[u8],
    iso_card_river: &[Vec<u8>; 4],
    truncate_at_turn: bool,
    prev_action: Action,
) {
    // 設定當前節點基礎屬性(turn/river 由 parent 傳入)
    // 📌 來源 base.rs:684-686
    arena[node_idx].player = action_node.player();
    arena[node_idx].amount = action_node.amount();
    arena[node_idx].turn = parent_turn;
    arena[node_idx].river = parent_river;

    if should_truncate_turn_boundary(
        action_node.player(),
        parent_turn,
        parent_river,
        prev_action,
        truncate_at_turn,
    ) {
        arena[node_idx].children = node_idx..node_idx;
        arena[node_idx].num_actions = 0;
        return;
    }

    if arena[node_idx].is_terminal() {
        return;
    }

    if arena[node_idx].is_chance() {
        // 機會節點:抽象樹僅 1 個子(下一街模板);展開成每張**代表花色**未發牌一個子
        // (跳過同構牌,被消去牌的 CFV 由 solver 用 swap 從代表還原)。
        // 📌 base.rs:712-758(push_chances,含 skip_mask):turn-deal(parent_turn=None)/river-deal。
        let dealing_turn = parent_turn.is_none();
        let skip_mask = chance_skip_mask(parent_turn, iso_card_turn, iso_card_river);
        let undealt: Vec<Card> = (0u8..52)
            .filter(|&c| (board_mask >> c) & 1 == 0 && (skip_mask >> c) & 1 == 0)
            .map(|c| Card::from_index(c).unwrap())
            .collect();
        let num_children = undealt.len();

        let children_start = *next_free;
        let children_end = children_start + num_children;
        *next_free = children_end;
        arena[node_idx].children = children_start..children_end;
        arena[node_idx].num_actions = num_children;

        for (i, &card) in undealt.iter().enumerate() {
            let child_idx = children_start + i;
            arena[child_idx].prev_action = slab_core::Action::Chance(card);
            // dealing turn → 設 child.turn(river 仍 None);dealing river → turn 沿用、設 child.river
            let (child_turn, child_river) = if dealing_turn {
                (Some(card), None)
            } else {
                (parent_turn, Some(card))
            };
            let child_mask = board_mask | (1u64 << card.index());
            let template = action_node.child(0); // NodeView 非 Copy → 每輪重取
            build_tree_recursive(
                arena,
                child_idx,
                template,
                next_free,
                child_turn,
                child_river,
                child_mask,
                iso_card_turn,
                iso_card_river,
                truncate_at_turn,
                Action::Chance(card),
            );
        }
        return;
    }

    // 決策節點:配置子節點範圍並遞迴
    // 📌 來源 base.rs:698-709 (push_actions + 遞迴)
    let num_children = action_node.num_children();
    if num_children == 0 {
        return;
    }

    let children_start = *next_free;
    let children_end = children_start + num_children;
    *next_free = children_end;
    arena[node_idx].children = children_start..children_end;
    arena[node_idx].num_actions = num_children;

    // 📌 來源 base.rs:786-791(子的 turn/river 由遞迴頂端依 parent 設定)
    for (i, (action, child_action_node)) in action_node.actions_and_children().enumerate() {
        let child_idx = children_start + i;
        arena[child_idx].prev_action = action;
        build_tree_recursive(
            arena,
            child_idx,
            child_action_node,
            next_free,
            parent_turn,
            parent_river,
            board_mask,
            iso_card_turn,
            iso_card_river,
            truncate_at_turn,
            action,
        );
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ActionTreeNode 的公開 helper trait 需求
// ─────────────────────────────────────────────────────────────────────────────
// （R7 整合:原 porter 的 ActionTreeNodeExt / ActionTreeExt 跨 crate 橋接已移除——
//  它違規地對 slab-tree 的 pub(crate) `ActionTreeNode` impl trait、並假設 `root_node_internal()`。
//  改用 slab-tree 公開的 `ActionTree::root_view()` 與 `NodeView`,見上方
//  count_action_nodes / build_tree_recursive。)

// ─────────────────────────────────────────────────────────────────────────────
// 測試
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tb4_cutoff_predicate_requires_first_post_turn_decision_after_chance() {
        let turn = Some(Card::new(Rank::Queen, Suit::Hearts));
        let river = Some(Card::new(Rank::Two, Suit::Clubs));
        let chance = Action::Chance(Card::new(Rank::Ace, Suit::Spades));

        assert!(should_truncate_turn_boundary(0, turn, None, chance, true));
        for action in [
            Action::Check,
            Action::Call,
            Action::Bet(10),
            Action::Raise(20),
        ] {
            assert!(!should_truncate_turn_boundary(0, turn, None, action, true));
        }
        assert!(!should_truncate_turn_boundary(
            PLAYER_TERMINAL_FLAG,
            turn,
            None,
            chance,
            true
        ));
        assert!(!should_truncate_turn_boundary(
            PLAYER_CHANCE_FLAG,
            turn,
            None,
            chance,
            true
        ));
        assert!(!should_truncate_turn_boundary(0, None, None, chance, true));
        assert!(!should_truncate_turn_boundary(0, turn, river, chance, true));
        assert!(!should_truncate_turn_boundary(0, turn, None, chance, false));
    }
    use slab_core::{Action, Card, Rank, Suit};
    use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
    use slab_tree::bet_size::{BetSizeOptions, DonkSizeOptions};

    // ── 建立 basic spot river 版輔助函式 ────────────────────────────────────
    fn make_river_card_config() -> CardConfig {
        // 📌 flop: Td9d6h(T=rank8, d=suit1; 9=rank7, d=suit1; 6=rank4, h=suit2)
        let t_d = Card::new(Rank::Ten, Suit::Diamonds);
        let nine_d = Card::new(Rank::Nine, Suit::Diamonds);
        let six_h = Card::new(Rank::Six, Suit::Hearts);
        let q_c = Card::new(Rank::Queen, Suit::Clubs);
        let two_c = Card::new(Rank::Two, Suit::Clubs); // river: 2c 不衝突

        let oop_range: Range = "66+,A8s+,A5s-A4s,AJo+,K9s+,KQo,QTs+,JTs,96s+,85s+,75s+,65s,54s"
            .parse()
            .unwrap();
        let ip_range: Range =
            "QQ-22,AQs-A2s,ATo+,K5s+,KJo+,Q8s+,J8s+,T7s+,96s+,86s+,75s+,64s+,53s+"
                .parse()
                .unwrap();

        CardConfig {
            range: [oop_range, ip_range],
            flop: [t_d, nine_d, six_h],
            turn: Some(q_c),
            river: Some(two_c),
        }
    }

    fn make_river_action_tree() -> ActionTree {
        let bet_sizes = BetSizeOptions::try_from(("60%, e, a", "2.5x")).unwrap();
        let donk_sizes = DonkSizeOptions::try_from("50%").unwrap();
        let config = TreeConfig {
            initial_state: BoardState::River,
            starting_pot: 200,
            effective_stack: 900,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: Default::default(),
            turn_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            river_bet_sizes: [bet_sizes.clone(), bet_sizes],
            turn_donk_sizes: None,
            river_donk_sizes: Some(donk_sizes),
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        };
        ActionTree::new(config).unwrap()
    }

    // ── M1-X2:isomorphism() 計算驗證(單花翻牌消去兩花色)──────────────────
    // 📌 對齊 oracle game/tests.rs:788 isomorphism_monotone(同單花結構)。
    #[test]
    fn isomorphism_monotone_flop_eliminates_two_suits() {
        // 全紅心 flop(Qh Jh 2h)+ 花色對稱範圍:diamonds(1)/spades(3) 同構於 clubs(0)
        // → 各 13 張被消去 = 26;clubs(0)/hearts(2,flop 花色)為代表(23 子)。
        let qh = Card::new(Rank::Queen, Suit::Hearts);
        let jh = Card::new(Rank::Jack, Suit::Hearts);
        let two_h = Card::new(Rank::Two, Suit::Hearts);
        // 標準寫法範圍本即花色對稱(不指定具體花色)。
        let sym: Range = "88+,A8s+,AJo+,K9s+,KQo,QTs+,JTs".parse().unwrap();
        let cfg = CardConfig {
            range: [sym, sym],
            flop: [qh, jh, two_h],
            turn: None,
            river: None,
        };
        // private_cards:以 flop board_mask 過濾(isomorphism 僅用其建 swap 清單)。
        let flop_mask = (1u64 << qh.index()) | (1u64 << jh.index()) | (1u64 << two_h.index());
        let pc = [
            cfg.range[0].get_hands_weights(flop_mask).0,
            cfg.range[1].get_hands_weights(flop_mask).0,
        ];
        let (ref_turn, card_turn, swap_turn, _ref_river, _card_river, _swap_river) =
            cfg.isomorphism(&pc);

        // turn-deal:消去全部 diamonds(13)+spades(13) = 26;ref 一一對應。
        assert_eq!(card_turn.len(), 26, "monotone flop turn-deal 應消去 26 張");
        assert_eq!(ref_turn.len(), 26, "每個被消去牌對應一代表參照");
        // 代表 turn 子 = 49 − 26 = 23(clubs 13 + hearts 10)。
        assert_eq!(49 - card_turn.len(), 23, "代表 turn 子應為 23");
        // 被消去牌的 ref 必指向合法代表索引(< 23)。
        assert!(
            ref_turn.iter().all(|&r| (r as usize) < 23),
            "ref 應 < 代表數"
        );
        // 被消去花色(1/3)有 swap 清單;代表花色(0/2)無。
        assert!(
            !swap_turn[1].iter().all(|v| v.is_empty()),
            "diamonds(1) 應有 swap"
        );
        assert!(
            !swap_turn[3].iter().all(|v| v.is_empty()),
            "spades(3) 應有 swap"
        );
        assert!(
            swap_turn[0].iter().all(|v| v.is_empty()),
            "clubs(0) 代表 → 無 swap"
        );
        assert!(
            swap_turn[2].iter().all(|v| v.is_empty()),
            "hearts(2) 代表 → 無 swap"
        );
    }

    // ── M1-X2:彩虹翻牌(無花色重複)→ 無 turn 同構 ────────────────────────
    #[test]
    fn isomorphism_rainbow_flop_no_turn_iso() {
        // Qh 8d 3c:三花色各一張、ranks 互異 → 無兩花色 flop_rankset 相等 → turn 無同構。
        let qh = Card::new(Rank::Queen, Suit::Hearts);
        let eight_d = Card::new(Rank::Eight, Suit::Diamonds);
        let three_c = Card::new(Rank::Three, Suit::Clubs);
        let sym: Range = "88+,A8s+,AJo+,K9s+".parse().unwrap();
        let cfg = CardConfig {
            range: [sym, sym],
            flop: [qh, eight_d, three_c],
            turn: None,
            river: None,
        };
        let flop_mask =
            (1u64 << qh.index()) | (1u64 << eight_d.index()) | (1u64 << three_c.index());
        let pc = [
            cfg.range[0].get_hands_weights(flop_mask).0,
            cfg.range[1].get_hands_weights(flop_mask).0,
        ];
        let (ref_turn, card_turn, _swap_turn, _ref_river, _card_river, _swap_river) =
            cfg.isomorphism(&pc);
        assert!(card_turn.is_empty(), "彩虹翻牌 turn-deal 不應消去任何牌");
        assert!(ref_turn.is_empty(), "彩虹翻牌 turn-deal 無同構參照");
    }

    // ── M1-X2:two-tone 翻牌(僅一對花色同構)——驗中間情形 ────────────────────
    #[test]
    fn isomorphism_two_tone_flop_eliminates_one_suit() {
        // Two-tone flop Ah 8h 3c:hearts={A,8}、clubs={3}、diamonds={}、spades={}。
        // 花色對稱範圍 → spades(3) 同構於 diamonds(1,皆空 rankset);clubs/hearts 因 rankset 互異不同構。
        // 故只消去 spades(中間情形:單一對花色同構,有別於單花的兩對、彩虹的零對)。
        let ah = Card::new(Rank::Ace, Suit::Hearts);
        let eight_h = Card::new(Rank::Eight, Suit::Hearts);
        let three_c = Card::new(Rank::Three, Suit::Clubs);
        let sym: Range = "88+,A8s+,AJo+,K9s+".parse().unwrap();
        let cfg = CardConfig {
            range: [sym, sym],
            flop: [ah, eight_h, three_c],
            turn: None,
            river: None,
        };
        let flop_mask =
            (1u64 << ah.index()) | (1u64 << eight_h.index()) | (1u64 << three_c.index());
        let pc = [
            cfg.range[0].get_hands_weights(flop_mask).0,
            cfg.range[1].get_hands_weights(flop_mask).0,
        ];
        let (ref_turn, card_turn, swap_turn, _r, _c, _s) = cfg.isomorphism(&pc);
        // 只消去 spades(13 張,皆不在 flop)→ 代表 = clubs/diamonds/hearts。
        assert_eq!(card_turn.len(), 13, "two-tone flop 應只消去 spades(13 張)");
        assert_eq!(ref_turn.len(), 13, "13 個被消去牌各對應一代表");
        // 被消去花色 spades(3)有 swap;diamonds(1,其代表)與 clubs(0)/hearts(2)無。
        assert!(
            !swap_turn[3].iter().all(|v| v.is_empty()),
            "spades(3) 應有 swap"
        );
        assert!(
            swap_turn[1].iter().all(|v| v.is_empty()),
            "diamonds(1) 代表 → 無 swap"
        );
        assert!(
            swap_turn[0].iter().all(|v| v.is_empty()),
            "clubs(0) 代表 → 無 swap"
        );
        assert!(
            swap_turn[2].iter().all(|v| v.is_empty()),
            "hearts(2) 代表 → 無 swap"
        );
    }

    // ── solver smoke:在真實 river spot 跑 DCFR+ 迭代,端到端無 panic + 遺憾累積 ──
    #[test]
    fn solver_runs_river_spot_without_panic() {
        let mut game = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        game.run_iterations(30);
        // 迭代後應有非零累積策略(證明 solve_recursive 的 player 分支真的更新了節點)
        let any_nonzero = game
            .node_arena
            .iter()
            .any(|n| n.strategy.as_slice().iter().any(|&x| x != 0.0));
        assert!(any_nonzero, "迭代後應有累積策略(strategy 非全零)");
        // 全為有限值(無 NaN/Inf → regret-matching/fma/折扣更新數值穩定)
        let all_finite = game.node_arena.iter().all(|n| {
            n.strategy
                .as_slice()
                .iter()
                .chain(n.regrets.as_slice().iter())
                .all(|&x| x.is_finite())
        });
        assert!(all_finite, "策略/遺憾應全為有限值(無 NaN/Inf)");
    }

    // ── Phase D:int16 壓縮路徑快速冒煙(**非-ignored**,river spot → CI 真正跑壓縮路徑)──
    // 對抗式驗證(wf_14b04254)指出:唯一壓縮 gate 是 ignored → CI 從不跑壓縮路徑。本測試補上覆蓋:
    // 壓縮模式端到端(solve→exploitability→EV→root 策略)+ 對 f32 容差 + 記憶體砍半。
    #[test]
    fn int16_river_compression_smoke() {
        const T: u32 = 60;
        // f32 基準
        let mut g0 = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        let m0 = g0.memory_usage();
        let e0_init = g0.compute_exploitability();
        g0.run_iterations(T);
        let e0 = g0.compute_exploitability();
        let ev0 = g0.current_ev();

        // int16 壓縮(直接建構,避免 f32 peak)
        let mut g1 =
            SlabGame::new_compressed(make_river_card_config(), make_river_action_tree()).unwrap();
        let m1 = g1.memory_usage();
        let e1_init = g1.compute_exploitability();
        g1.run_iterations(T);
        let e1 = g1.compute_exploitability();
        let ev1 = g1.current_ev();

        // ① 記憶體砍半
        let ratio = m1 as f64 / m0 as f64;
        assert!(
            (0.45..=0.55).contains(&ratio),
            "int16 記憶體應 ~50%:{m1}/{m0}={ratio:.3}"
        );

        // ② 壓縮路徑真的更新了節點(strategy_c 有非零 → solve 的壓縮分支執行了)
        let any_nonzero = g1
            .node_arena
            .iter()
            .any(|n| n.strategy_c.as_slice().iter().any(|&x| x != 0));
        assert!(any_nonzero, "壓縮模式迭代後 strategy_c 應有非零值");

        // ③ EV 有限 + 零和 + 對 f32 容差內
        assert!(ev1[0].is_finite() && ev1[1].is_finite(), "int16 EV 應有限");
        assert!(
            (ev1[0] + ev1[1]).abs() < 0.05,
            "int16 EV 應零和:{}+{}",
            ev1[0],
            ev1[1]
        );
        assert!(
            (ev1[0] - ev0[0]).abs() < 0.1,
            "int16 EV 對 f32 容差:f32={} int16={}",
            ev0[0],
            ev1[0]
        );

        // ④ exploitability 隨迭代下降(壓縮路徑收斂)
        assert!(e1 < e1_init, "int16 exploitability 應下降:{e1_init}→{e1}");
        assert!(
            e1 >= 0.0 && e1.is_finite(),
            "int16 exploitability 應有限非負:{e1}"
        );

        // ⑤ root 平均策略是合法分佈(每手各動作機率和 ≈ 1)
        let strat = g1.root_average_strategy();
        let na = g1.node_arena[g1.root_index].num_actions;
        let nh = g1.num_private_hands(0);
        for h in 0..nh {
            let s: f32 = (0..na).map(|a| strat[a * nh + h]).sum();
            assert!(
                (s - 1.0).abs() < 1e-3,
                "壓縮 root 策略 hand {h} 機率和={s} 應≈1"
            );
        }
        eprintln!("int16 river smoke: expl f32 {e0_init:.4}→{e0:.4} / int16 {e1_init:.4}→{e1:.4}, mem {:.0}%", 100.0 * ratio);
    }

    // ── M4-1:interpreter 導覽自洽 smoke(非-ignored;river spot 無 chance)──────────
    #[test]
    fn m4_river_navigation_smoke() {
        let mut game = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        game.run_iterations(30);

        // back_to_root:當前 = root、history 空、非終端
        game.back_to_root();
        assert_eq!(
            game.current_node_idx(),
            game.root_index,
            "root_to_back 後當前=root"
        );
        assert!(game.history().is_empty(), "root history 應空");
        assert!(!game.is_terminal_node(), "root 非終端");
        assert!(!game.is_chance_node(), "river spot root 非 chance");

        // interpreter strategy() @ root == root_average_strategy(同源)
        let s_interp = game.strategy();
        let s_root = game.root_average_strategy();
        assert_eq!(s_interp.len(), s_root.len(), "strategy 長度");
        for (a, b) in s_interp.iter().zip(&s_root) {
            assert!(
                (a - b).abs() < 1e-6,
                "interpreter strategy 應 = root_average_strategy"
            );
        }

        // root 動作集非空(OOP 決策)
        let acts = game.available_actions();
        assert!(!acts.is_empty(), "root 應有可用動作");
        let na = acts.len();

        // 導覽:play(0) 推進 + history 記錄 + reach 權重被乘(若多動作)
        let w_before: f32 = game.interp_weights[0].iter().sum();
        game.play(0);
        assert_eq!(game.history(), &[0usize], "history=[0]");
        assert_ne!(game.current_node_idx(), game.root_index, "play 後當前≠root");
        if na > 1 {
            let w_after: f32 = game.interp_weights[0].iter().sum();
            assert!(
                w_after <= w_before + 1e-6,
                "play 後 OOP reach 應 ≤(策略 ∈[0,1] 乘進)"
            );
        }

        // apply_history 冪等(重放同序列 → 同節點)
        let target = game.current_node_idx();
        let h = game.history().to_vec();
        game.apply_history(&h);
        assert_eq!(
            game.history(),
            h.as_slice(),
            "apply_history 重放後 history 一致"
        );
        assert_eq!(
            game.current_node_idx(),
            target,
            "apply_history 重放後當前節點一致"
        );

        // current_board:river spot = flop3 + turn + river = 5 張
        assert_eq!(game.current_board().len(), 5, "river spot board=5 張");
    }

    // ── E1b:exploitability 隨迭代收斂(DCFR+ 正確性的核心行為) ──────────────
    #[test]
    fn exploitability_decreases_with_iterations() {
        let mut game = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        let initial = game.compute_exploitability();
        // 早停關閉(target=0)→ 跑滿迭代
        let final_expl = game.solve(300, 0.0);
        eprintln!("exploitability: initial={initial:.4} final={final_expl:.4}");
        assert!(
            initial > 0.0,
            "初始(均勻策略)exploitability 應為正,got {initial}"
        );
        assert!(
            final_expl >= -1e-2,
            "exploitability 不應為負,got {final_expl}"
        );
        assert!(final_expl < initial, "exploitability 應隨迭代下降");
        // DCFR+ 河道收斂快:300 迭代應 ≥10× 下降
        assert!(
            final_expl < initial * 0.1,
            "exploitability 收斂不足:initial={initial} final={final_expl}"
        );
    }

    // ── E1b:finalize 標記已解 + 填回 cfvalues ───────────────────────────────
    #[test]
    fn finalize_marks_solved_and_fills_cfvalues() {
        let mut game = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        assert!(!game.is_solved());
        game.solve(50, 0.0); // solve 內含 finalize
        assert!(game.is_solved(), "solve 後應已標記 is_solved");

        // 決策節點的 cfvalues 應已配置且有限
        let mut any_decision = false;
        for node in &game.node_arena {
            if node.is_terminal() || node.is_chance() {
                continue;
            }
            any_decision = true;
            let player_id = node.player() & (PLAYER_MASK as usize);
            let expected = node.num_actions * game.num_private_hands(player_id);
            assert_eq!(node.cfvalues.len(), expected, "cfvalues 長度應={expected}");
            assert!(
                node.cfvalues.as_slice().iter().all(|&x| x.is_finite()),
                "cfvalues 應全有限"
            );
        }
        assert!(any_decision, "應至少有一個決策節點");

        // 再次 finalize 為 no-op(不 panic、is_solved 維持)
        game.finalize();
        assert!(game.is_solved());
    }

    // ── E1b:root 平均策略為合法機率分佈(各 hand 欄總和≈1) ──────────────────
    #[test]
    fn root_average_strategy_is_distribution() {
        let mut game = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        game.solve(50, 0.0);

        let root = game.root();
        let num_actions = root.num_actions();
        let num_hands = game.num_private_hands(root.player() & (PLAYER_MASK as usize));
        let strat = game.root_average_strategy();
        assert_eq!(strat.len(), num_actions * num_hands);

        for h in 0..num_hands {
            let sum: f32 = (0..num_actions).map(|a| strat[a * num_hands + h]).sum();
            assert!((sum - 1.0).abs() < 1e-3, "hand {h} 策略總和應≈1,got {sum}");
        }
    }

    // ── 節點鎖定 gate(study UI lock/re-solve;v1 CPU 非壓縮)────────────────────

    // gate:locked_nodes 全 false(非空)與空 vec 必須**逐位元一致**
    // (證明鎖定分支為純增量:無鎖定時原路徑數學完全不變)。
    #[test]
    fn lock_allfalse_bit_identical() {
        let mut g0 = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        let mut g1 = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        g1.locked_nodes = vec![false; g1.node_arena.len()];
        let e0 = g0.solve(100, 0.0);
        let e1 = g1.solve(100, 0.0);
        assert_eq!(e0.to_bits(), e1.to_bits(), "exploitability 應逐位元一致");
        let s0 = g0.root_average_strategy();
        let s1 = g1.root_average_strategy();
        assert_eq!(s0.len(), s1.len());
        for (i, (a, b)) in s0.iter().zip(&s1).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "root 策略 [{i}] 應逐位元一致");
        }
        let (ev0, ev1) = (g0.current_ev(), g1.current_ev());
        assert_eq!(ev0[0].to_bits(), ev1[0].to_bits(), "EV 應逐位元一致");
    }

    // gate:鎖定 root 全壓 Bet(120) 後重解 — ① root 策略恆 = 鎖定分佈(凍結);
    // ② 受限重解收斂(expl 下降、有限非負);③ IP 對 bet 的回應相對無鎖基準改變(適應)。
    #[test]
    fn lock_freeze_and_constrained_resolve() {
        // 基準(無鎖):IP 對 Bet(120) 的均衡回應
        let mut base = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        base.solve(300, 0.0);
        base.back_to_root();
        base.play(1); // root actions = [Check, Bet(120), AllIn(900)]
        let ip_base = base.strategy();

        // 鎖定:root 全部手 100% Bet(120)
        let mut g = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        g.solve(300, 0.0);
        g.back_to_root();
        let na = g.node_arena[g.root_index].num_actions;
        let nh = g.num_private_hands(0);
        assert!(na >= 2, "測試需 root ≥2 動作");
        let mut lock = vec![0.0f32; na * nh];
        for h in 0..nh {
            lock[nh + h] = 1.0; // action 1 = Bet(120)
        }
        g.lock_current_node_strategy(&lock).unwrap();
        assert!(g.current_node_locked());
        assert_eq!(g.locked_node_count(), 1);

        // 鎖定立即可見:strategy()(讀累積儲存)= 鎖定分佈,未重解亦然
        let s_now = g.strategy();
        for h in 0..nh {
            assert!(
                (s_now[nh + h] - 1.0).abs() < 1e-6,
                "鎖定後 strategy() 應立即 = 鎖定值,h{h}={}",
                s_now[nh + h]
            );
        }

        // 受限重解(未鎖節點歸零 fresh + 重跑 solve)
        g.reset_for_resolve().unwrap();
        let expl_initial = g.compute_exploitability();
        let expl = g.solve(300, 0.0);
        assert!(
            expl.is_finite() && expl >= -1e-2,
            "受限重解 expl 應有限非負,got {expl}"
        );
        assert!(
            expl < expl_initial,
            "受限重解 expl 應下降:{expl_initial}→{expl}"
        );

        // ① root 策略恆 = 鎖定分佈(凍結:solve 不更新鎖定節點)
        let s = g.root_average_strategy();
        for h in 0..nh {
            for a in 0..na {
                let want = if a == 1 { 1.0 } else { 0.0 };
                assert!(
                    (s[a * nh + h] - want).abs() < 1e-6,
                    "重解後 root 應維持鎖定:a{a} h{h} = {}",
                    s[a * nh + h]
                );
            }
        }

        // ③ IP 對 bet 的回應改變(OOP 全範圍下注 → IP 防守須適應 merged 範圍)
        g.back_to_root();
        g.play(1);
        let ip_locked = g.strategy();
        assert_eq!(ip_base.len(), ip_locked.len());
        let max_diff = ip_base
            .iter()
            .zip(&ip_locked)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-3,
            "鎖定重解後 IP 回應應改變(max_diff={max_diff})"
        );
        eprintln!("lock gate: expl {expl_initial:.4}→{expl:.4}, IP max_diff={max_diff:.4}");
    }

    // gate:per-hand 部分鎖定 — 鎖定手凍結 = 鎖定分佈、未鎖手繼續訓練(≠鎖定分佈、為合法分佈)、
    // 受限重解收斂、locked_strategy_blob 哨兵正確。
    #[test]
    fn lock_partial_hands_freeze_and_train() {
        let mut g = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        g.solve(300, 0.0);
        g.back_to_root();
        let na = g.node_arena[g.root_index].num_actions;
        let nh = g.num_private_hands(0);
        assert!(na >= 2 && nh >= 4, "測試需 root ≥2 動作、≥4 手");
        // 前半手鎖 100% action 1;後半手零欄 = 不鎖
        let half = nh / 2;
        let mut lock = vec![0.0f32; na * nh];
        for h in 0..half {
            lock[nh + h] = 1.0;
        }
        g.lock_current_node_strategy(&lock).unwrap();
        assert!(g.current_node_locked());
        assert_eq!(g.current_node_locked_hand_count(), half, "鎖定手數 = 前半");

        // locked_strategy_blob:root 段鎖定手 = 機率、未鎖手 = -1
        let blob = g.locked_strategy_blob().expect("有鎖 → Some");
        // root 是 arena 第一個決策節點(root_index=0)→ blob 開頭即 root 段
        for h in 0..half {
            assert!((blob[nh + h] - 1.0).abs() < 1e-6, "鎖定手 a1 應=1");
            assert!(blob[h].abs() < 1e-6, "鎖定手 a0 應=0");
        }
        for h in half..nh {
            for a in 0..na {
                assert_eq!(blob[a * nh + h], -1.0, "未鎖手應為 -1 哨兵");
            }
        }

        // 受限重解
        g.reset_for_resolve().unwrap();
        let expl = g.solve(300, 0.0);
        assert!(
            expl.is_finite() && expl >= -1e-2,
            "部分鎖定重解 expl 應有限非負,got {expl}"
        );

        let s = g.root_average_strategy();
        // 鎖定手:恆 = 鎖定分佈
        for h in 0..half {
            assert!(
                (s[nh + h] - 1.0).abs() < 1e-6,
                "鎖定手 h{h} 應凍結 100% a1,got {}",
                s[nh + h]
            );
        }
        // 未鎖手:合法分佈(總和≈1)且整體非全 a1(有訓練自由度)
        let mut any_free = false;
        for h in half..nh {
            let sum: f32 = (0..na).map(|a| s[a * nh + h]).sum();
            assert!(
                (sum - 1.0).abs() < 1e-3,
                "未鎖手 h{h} 應為合法分佈,sum={sum}"
            );
            if s[nh + h] < 0.99 {
                any_free = true;
            }
        }
        assert!(any_free, "未鎖手應有訓練結果(非全部 100% a1)");
        eprintln!("partial lock gate: expl={expl:.4}, locked={half}/{nh}");
    }

    // gate:鎖定輸入驗證(壓縮 / 長度 / 負值 / 零欄 / 未鎖 unlock)
    #[test]
    fn lock_validation_errors() {
        // 壓縮模式拒絕(v1)
        let mut gc =
            SlabGame::new_compressed(make_river_card_config(), make_river_action_tree()).unwrap();
        gc.run_iterations(10);
        gc.back_to_root();
        assert!(
            gc.lock_current_node_strategy(&[]).is_err(),
            "壓縮模式應拒絕鎖定"
        );

        let mut g = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        g.run_iterations(10);
        g.back_to_root();
        let na = g.node_arena[g.root_index].num_actions;
        let nh = g.num_private_hands(0);
        // 長度錯誤
        assert!(
            g.lock_current_node_strategy(&vec![1.0; na * nh - 1])
                .is_err(),
            "長度錯誤應拒絕"
        );
        // 負值
        let mut bad = vec![1.0f32; na * nh];
        bad[0] = -0.5;
        assert!(g.lock_current_node_strategy(&bad).is_err(), "負值應拒絕");
        // 全零(無任何鎖定手)→ 拒絕
        assert!(
            g.lock_current_node_strategy(&vec![0.0; na * nh]).is_err(),
            "全零應拒絕(至少需鎖一手)"
        );
        // 零欄 = 部分鎖定(第 0 手不鎖,其餘鎖)→ 合法
        let mut zerocol = vec![1.0f32; na * nh];
        for a in 0..na {
            zerocol[a * nh] = 0.0;
        }
        assert!(
            g.lock_current_node_strategy(&zerocol).is_ok(),
            "零欄=部分鎖定應合法"
        );
        assert_eq!(
            g.current_node_locked_hand_count(),
            nh - 1,
            "部分鎖定手數 = nh-1"
        );
        assert!(g.unlock_current_node().is_ok());
        // 未鎖 unlock
        assert!(g.unlock_current_node().is_err(), "未鎖定節點 unlock 應拒絕");
        // 正常鎖定(每手均勻)→ unlock OK
        assert!(g.lock_current_node_strategy(&vec![1.0; na * nh]).is_ok());
        assert_eq!(g.locked_node_count(), 1);
        assert!(g.unlock_current_node().is_ok());
        assert_eq!(g.locked_node_count(), 0);
    }

    // ── E2:對 oracle(postflop-solver)交叉驗收(第一個數值硬里程碑) ──────────
    // Ground truth 由 `_refs/postflop-solver/examples/slab_e2_river.rs` 產出(同一 river
    // spot,高精度 2000 迭代)。重現指令(2026-06-05):
    //   $env:RUSTFLAGS="-A dangerous_implicit_autorefs"
    //   cargo run --release --no-default-features --features rayon `
    //     --example slab_e2_river --manifest-path C:\pokersolver\_refs\postflop-solver\Cargo.toml
    //   (oracle ref 兩處相容性微調:lib.rs 將 `mod file;` 加 `#[cfg(feature="bincode")]`
    //    以略過 bincode 2.x 破壞;RUSTFLAGS 放行 Rust 1.96 的 dangerous_implicit_autorefs。)
    // oracle 輸出:EXPLOITABILITY 0.003013 / CURRENT_EV_OOP -7.226583 / CURRENT_EV_IP 7.226583
    //   / NUM_OOP_HANDS 167 / NUM_IP_HANDS 246 / ROOT_ACTIONS Check Bet(120) AllIn(900)
    //   / ROOT_FREQ 0.691226 0.308774 0.000000
    // 實測:slab 與 oracle **逐位元一致**(near-verbatim port + 相同 DCFR+ 迭代序)。
    #[test]
    fn e2_oracle_river_cross_validation() {
        const ORACLE_EV_OOP: f32 = -7.226583;
        const ORACLE_EV_IP: f32 = 7.226583;
        const ORACLE_FREQ: [f32; 3] = [0.691226, 0.308774, 0.0];
        let pot = 200.0f32;
        let tol = pot * 0.005; // 1.0 籌碼(里程碑門檻;實際差≈0)

        let mut game = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        let expl = game.solve(2000, 0.0);

        // 手牌數一致(樹/去牌建構相同)
        assert_eq!(game.num_private_hands(0), 167, "OOP 手牌數");
        assert_eq!(game.num_private_hands(1), 246, "IP 手牌數");

        // ① exploitability 收斂 < pot×0.005
        assert!(expl < tol, "slab exploitability={expl} 應 < {tol}");

        // ② 賽局價值對 oracle(差 < pot×0.005)且零和
        let ev = game.current_ev();
        assert!(
            (ev[0] - ORACLE_EV_OOP).abs() < tol,
            "OOP EV slab={} oracle={ORACLE_EV_OOP}",
            ev[0]
        );
        assert!(
            (ev[1] - ORACLE_EV_IP).abs() < tol,
            "IP EV slab={} oracle={ORACLE_EV_IP}",
            ev[1]
        );
        assert!(
            (ev[0] + ev[1]).abs() < 0.05,
            "EV 應零和,got {}+{}",
            ev[0],
            ev[1]
        );

        // ③ root 動作集一致:[Check, Bet(120), AllIn(900)]
        let root_children = game.node_arena[game.root_index].children.clone();
        let actions: Vec<Action> = root_children
            .map(|c| game.node_arena[c].prev_action)
            .collect();
        assert_eq!(actions.len(), 3, "root 動作數,got {actions:?}");
        assert!(
            matches!(actions[0], Action::Check),
            "action0={:?}",
            actions[0]
        );
        assert!(
            matches!(actions[1], Action::Bet(120)),
            "action1={:?}",
            actions[1]
        );
        assert!(
            matches!(actions[2], Action::AllIn(900)),
            "action2={:?}",
            actions[2]
        );

        // ④ root 動作頻率(原始權重加權)對 oracle 差 < 2%
        let num_hands = game.num_private_hands(0);
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            let freq = (s / wsum) as f32;
            assert!(
                (freq - oracle_f).abs() < 0.02,
                "action {a} freq slab={freq} oracle={oracle_f}"
            );
        }
    }

    // ── M4-2:interpreter「任意導覽節點」對 oracle 交叉驗收 ──────────────────────
    // Ground truth 由 `_refs/postflop-solver/examples/slab_m4_2_navigation.rs`(同一 E2 river spot,
    // 2000 迭代)產出。重現指令(2026-06-06):
    //   $env:RUSTFLAGS="-A dangerous_implicit_autorefs"
    //   cargo run --release --no-default-features --features rayon `
    //     --example slab_m4_2_navigation --manifest-path C:\pokersolver\_refs\postflop-solver\Cargo.toml
    // 觸發全部 M4-2 分支:ROOT_EV_OOP(行動方 node.cfvalues 動作平均)、**ROOT_EV_IP(cfvalues_ip)**、
    //   NAV_EV_IP(IP 行動方)、**NAV_EV_OOP(cfvalues_cache 非行動方)**、equity 推廣(interp_weights+導覽板)。
    // river-only → 無 chance/無同構 → apply_swap no-op → 對應 M4-2 彩虹範圍。摘要=(reach 加權均, v[0], v[n/2], v[n-1])。
    #[test]
    fn m4_2_oracle_navigation_cross_validation() {
        // oracle 摘要常數(wmean, v[0], v[n/2], v[n-1]):
        const ROOT_EV_OOP: (f64, f32, f32, f32) = (92.686199, -0.000001, 126.080460, 145.183899);
        const ROOT_EV_IP: (f64, f32, f32, f32) = (107.349649, 229.888443, 123.295372, 37.149868);
        const ROOT_EQ_OOP: (f64, f32, f32, f32) = (0.516440, 0.012931, 0.693182, 0.765854);
        const ROOT_EQ_IP: (f64, f32, f32, f32) = (0.484637, 0.880240, 0.659864, 0.275735);
        const NAV_EV_IP: (f64, f32, f32, f32) = (79.878162, 238.979858, 25.399246, 0.006143);
        const NAV_EV_OOP: (f64, f32, f32, f32) = (241.725638, 119.687363, 0.0, 0.0);
        const NAV_EQ_OOP: (f64, f32, f32, f32) = (0.609206, 0.012931, 0.0, 0.0);
        const NAV_EQ_IP: (f64, f32, f32, f32) = (0.398026, 0.780134, 0.330453, 0.272742);
        const EV_TOL: f64 = 0.5; // 籌碼(分支錯 → 差 10s-100s;寬容 f32 reduction 序)
        const EQ_TOL: f64 = 0.005;

        let mut game = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        game.solve(2000, 0.0); // 末尾 finalize → 存 node.cfvalues + cfvalues_ip + 設 is_solved

        assert_eq!(game.num_private_hands(0), 167);
        assert_eq!(game.num_private_hands(1), 246);

        // 摘要 helper(鏡像 oracle:weight = 玩家**導覽 reach** interp_weights)。
        let summ = |vals: &[f32], w: &[f32]| -> (f64, f32, f32, f32) {
            let wsum: f64 = w.iter().map(|&x| x as f64).sum();
            let wmean = vals
                .iter()
                .zip(w.iter())
                .map(|(&v, &x)| v as f64 * x as f64)
                .sum::<f64>()
                / wsum;
            let n = vals.len();
            (wmean, vals[0], vals[n / 2], vals[n - 1])
        };
        let chk = |tag: &str, got: (f64, f32, f32, f32), exp: (f64, f32, f32, f32), tol: f64| {
            assert!(
                (got.0 - exp.0).abs() < tol,
                "{tag} wmean slab={} oracle={}",
                got.0,
                exp.0
            );
            assert!(
                (got.1 as f64 - exp.1 as f64).abs() < tol,
                "{tag} v0 slab={} oracle={}",
                got.1,
                exp.1
            );
            assert!(
                (got.2 as f64 - exp.2 as f64).abs() < tol,
                "{tag} vmid slab={} oracle={}",
                got.2,
                exp.2
            );
            assert!(
                (got.3 as f64 - exp.3 as f64).abs() < tol,
                "{tag} vlast slab={} oracle={}",
                got.3,
                exp.3
            );
        };

        // ── ROOT(back_to_root + cache)──
        game.back_to_root();
        game.cache_normalized_weights();
        let w_oop = game.interp_weights[0].clone();
        let w_ip = game.interp_weights[1].clone();
        chk(
            "ROOT_EV_OOP",
            summ(&game.expected_values(0), &w_oop),
            ROOT_EV_OOP,
            EV_TOL,
        );
        chk(
            "ROOT_EV_IP",
            summ(&game.expected_values(1), &w_ip),
            ROOT_EV_IP,
            EV_TOL,
        ); // cfvalues_ip
        chk(
            "ROOT_EQ_OOP",
            summ(&game.equity(0), &w_oop),
            ROOT_EQ_OOP,
            EQ_TOL,
        );
        chk(
            "ROOT_EQ_IP",
            summ(&game.equity(1), &w_ip),
            ROOT_EQ_IP,
            EQ_TOL,
        );

        // ── 導覽 root → Bet(120)(action index 1)→ IP 節點 ──
        game.apply_history(&[1]);
        game.cache_normalized_weights();
        assert_eq!(game.current_player(), 1, "導覽後應為 IP 行動");
        let nav_actions = game.available_actions();
        assert_eq!(
            nav_actions.len(),
            3,
            "IP 對 Bet 應 [Fold,Call,Raise],got {nav_actions:?}"
        );
        assert!(
            matches!(nav_actions[0], Action::Fold),
            "nav0={:?}",
            nav_actions[0]
        );
        assert!(
            matches!(nav_actions[1], Action::Call),
            "nav1={:?}",
            nav_actions[1]
        );
        assert!(
            matches!(nav_actions[2], Action::Raise(300)),
            "nav2={:?}",
            nav_actions[2]
        );

        let nw_oop = game.interp_weights[0].clone();
        let nw_ip = game.interp_weights[1].clone();
        chk(
            "NAV_EV_IP",
            summ(&game.expected_values(1), &nw_ip),
            NAV_EV_IP,
            EV_TOL,
        ); // IP 行動方
        chk(
            "NAV_EV_OOP",
            summ(&game.expected_values(0), &nw_oop),
            NAV_EV_OOP,
            EV_TOL,
        ); // cfvalues_cache
        chk(
            "NAV_EQ_OOP",
            summ(&game.equity(0), &nw_oop),
            NAV_EQ_OOP,
            EQ_TOL,
        );
        chk(
            "NAV_EQ_IP",
            summ(&game.equity(1), &nw_ip),
            NAV_EQ_IP,
            EQ_TOL,
        );
    }

    // ── M4-4(a):chance 節點 EV 對 oracle 交叉驗收 ──────────────────────────────
    // Ground truth `_refs/postflop-solver/examples/slab_m4_4_chance_ev.rs`(彩虹 Qh8d3c,無同構,
    // 導覽 OOP Check→IP Check 到 turn-deal chance 節點,1000 迭代)。觸發 chance-node EV 路徑:
    //   storage player 讀 node.cfvalues(M4-4 在 cfvalue_recursive chance 分支新寫)、另一方讀 cfvalues_cache。
    #[test]
    #[ignore = "heavy: flop-init 2 層 chance,1000 迭代;--release -- --ignored"]
    fn m4_4_oracle_chance_ev_cross_validation() {
        const CH_EV_OOP: (f64, f32, f32, f32) = (26.968263, 4.821163, 74.099396, 39.642517);
        const CH_EV_IP: (f64, f32, f32, f32) = (32.271088, 6.157373, 72.816025, 44.892338);
        const EV_TOL: f64 = 1.0;
        let mut game = SlabGame::new(make_flop_card_config(), make_flop_action_tree()).unwrap();
        game.solve(1000, 0.0);
        let summ = |vals: &[f32], w: &[f32]| -> (f64, f32, f32, f32) {
            let wsum: f64 = w.iter().map(|&x| x as f64).sum();
            let wmean = if wsum > 0.0 {
                vals.iter()
                    .zip(w.iter())
                    .map(|(&v, &x)| v as f64 * x as f64)
                    .sum::<f64>()
                    / wsum
            } else {
                0.0
            };
            let n = vals.len();
            (wmean, vals[0], vals[n / 2], vals[n - 1])
        };
        let chk = |tag: &str, got: (f64, f32, f32, f32), exp: (f64, f32, f32, f32)| {
            assert!(
                (got.0 - exp.0).abs() < EV_TOL,
                "{tag} wmean slab={} oracle={}",
                got.0,
                exp.0
            );
            assert!(
                (got.1 as f64 - exp.1 as f64).abs() < EV_TOL,
                "{tag} v0 slab={} oracle={}",
                got.1,
                exp.1
            );
            assert!(
                (got.2 as f64 - exp.2 as f64).abs() < EV_TOL,
                "{tag} vmid slab={} oracle={}",
                got.2,
                exp.2
            );
            assert!(
                (got.3 as f64 - exp.3 as f64).abs() < EV_TOL,
                "{tag} vlast slab={} oracle={}",
                got.3,
                exp.3
            );
        };
        game.back_to_root();
        game.play(0); // OOP Check
        game.play(0); // IP Check
        assert!(
            game.is_chance_node(),
            "check→check 應為 turn-deal chance 節點"
        );
        game.cache_normalized_weights();
        let w0 = game.interp_weights[0].clone();
        let w1 = game.interp_weights[1].clone();
        chk("CH_EV_OOP", summ(&game.expected_values(0), &w0), CH_EV_OOP);
        chk("CH_EV_IP", summ(&game.expected_values(1), &w1), CH_EV_IP);
    }

    // ── M4-4(b):int16 interpreter 相容(壓縮 expected_values decode 路徑)對 f32 golden ──
    // 重用 m4_2 E2 river f32 golden;壓縮模式 expected_values 應在 int16 量化容差內。驗三條 decode 路徑:
    //   ROOT EV_IP=cfvalues_ip_c、NAV 行動方 EV_IP=cfvalues_c、NAV 非行動方 EV_OOP=cfvalues_cache(play 時 int16 decode)。
    #[test]
    #[ignore = "heavy: river 2000 迭代(壓縮);--release -- --ignored"]
    fn m4_4_int16_interpreter_smoke() {
        const TOL: f64 = 4.0; // int16 量化 + 壓縮解微差;decode bug 會差 10s-100s → 仍可抓
        let mut game = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        game.set_compression(true);
        game.solve(2000, 0.0);
        let wmean = |vals: &[f32], w: &[f32]| -> f64 {
            let wsum: f64 = w.iter().map(|&x| x as f64).sum();
            vals.iter()
                .zip(w.iter())
                .map(|(&v, &x)| v as f64 * x as f64)
                .sum::<f64>()
                / wsum
        };
        // ROOT:EV_IP 走 cfvalues_ip_c(int16 IP 節點級)、EV_OOP 走 node.cfvalues_c。
        game.back_to_root();
        game.cache_normalized_weights();
        let w_oop = game.interp_weights[0].clone();
        let w_ip = game.interp_weights[1].clone();
        let ev_ip = wmean(&game.expected_values(1), &w_ip);
        let ev_oop = wmean(&game.expected_values(0), &w_oop);
        assert!(
            (ev_ip - 107.349649).abs() < TOL,
            "ROOT int16 EV_IP(cfvalues_ip_c)={ev_ip} vs f32 107.35"
        );
        assert!(
            (ev_oop - 92.686199).abs() < TOL,
            "ROOT int16 EV_OOP={ev_oop} vs f32 92.69"
        );
        // NAV root→Bet120:IP 行動方=cfvalues_c、OOP 非行動方=cfvalues_cache。
        game.apply_history(&[1]);
        game.cache_normalized_weights();
        let nw_ip = game.interp_weights[1].clone();
        let nw_oop = game.interp_weights[0].clone();
        let ev_ip_nav = wmean(&game.expected_values(1), &nw_ip);
        let ev_oop_nav = wmean(&game.expected_values(0), &nw_oop);
        assert!(
            (ev_ip_nav - 79.878162).abs() < TOL,
            "NAV int16 EV_IP(cfvalues_c)={ev_ip_nav} vs f32 79.88"
        );
        assert!(
            (ev_oop_nav - 241.725638).abs() < TOL,
            "NAV int16 EV_OOP(cfvalues_cache)={ev_oop_nav} vs f32 241.73"
        );
    }

    // ── M4-4(c):all-in 鏈 chance 節點 IP cfvalues_ip 專屬 gate(follow-up) ──────────────
    //
    // **結構事實 1(決定本 gate 的設計;此「IP 查詢」實為不可達 dead path)**:flop all-in + call 後,
    //   build 出 chance→chance→terminal 的 all-in 自動發牌鏈;其中 river-deal chance 節點 `prev_action==Chance`。
    //   **但** `is_terminal_node() = node.is_terminal() || node.amount==effective_stack`(interpreter.rs:81;
    //   slab solver.rs:1284 逐字移植):雙方全下後 amount==effective_stack → 整條 all-in 鏈在 interpreter
    //   **視為終端、`play` 會 panic、不可導覽** → 該 chance 節點的 IP `cfvalues_ip` **無法經 public 導覽查詢**
    //   (oracle/slab 皆然)。∴ M4-4 對抗驗證所述「expected_values(IP) 讀空→靜默錯」實為**不可達路徑**
    //   (該 IP 讀分支對「可導覽 subgame-root」——決策節點 prev_action∈{None,Chance}——已由 m4_2/m4_3 ROOT/PT_EV_IP 涵蓋)。
    // **結構事實 2(對抗驗證揭示,對齊宣稱之校正)**:oracle 的 `has_cfvalues_ip`(=`num_elements_ip!=0`)對
    //   **chance 節點恆 false**——`num_elements_ip` 僅在 push_actions〔決策節點,base.rs:795-797 依該決策節點 prev_action〕設,
    //   push_chances〔chance 節點〕不設。故 oracle 對 all-in 鏈 chance 節點**不配** cfvalues_ip(len 0);
    //   slab 的述詞 `matches!(prev_action,None|Chance)` 較寬 → 對這些**不可達** chance 節點仍配+寫
    //   = **良性分歧**(finalize-only 顯示欄、求解不用、不可達);故 M4-4 修正「對齊 oracle base.rs:796」一語
    //   僅對**決策節點** subgame-root 精確,對 chance 節點實為 slab 特有。**修正本身良性**(消 allocate/save 不一致),
    //   但若要嚴格對齊 oracle 可改收斂 has_cfvalues_ip 述詞(後端改動,需走完整協定;見 README changelog follow-up 註)。
    // 故本 follow-up 以兩面 grounding 驗收(而非不可能的導覽 IP EV 交叉比對):
    //     (A) **oracle 數值 grounding**:同 spot solve → exploitability + ROOT 賽局價值 +
    //         **可導覽的 all-in 進入點**(flop AllIn→IP Call,is_terminal_node()==true)的 expected_values
    //         對 oracle 一致。此進入點 EV 需窮舉 turn×river runout(經 chance→chance→showdown)
    //         才算得出 → 對其交叉驗證 = all-in 鏈(含被修正節點)求解 + 評估正確的證據。
    //     (B) **白箱 allocate⟺save-guard 一致性回歸**(見下,robust 於 has_cfvalues_ip 述詞選擇):
    //         all-in 鏈 chance 節點的 cfvalues_ip 長度須與 has_cfvalues_ip() 一致、has 時須已寫入。
    //         此即修正本身的回歸:**修正前 has==true 卻 len==0(不一致)→ 本斷言即 fail**。
    // Ground truth `_refs/postflop-solver/examples/slab_m4_4_allin_chance_ip.rs`(SPR 0.75 spot,1000 迭代;
    //   OOP 均衡 shove ~30.4% → all-in 線 reach 充足、EV 穩定):
    //   EXPLOITABILITY 0.000614 / NUM 15,15 / ROOT_EV_OOP wmean 31.073897 / ROOT_EV_IP wmean 31.268048
    //   / ALLIN_PT_EV_OOP wmean 55.330487 / ALLIN_PT_EV_IP wmean 104.227629。
    // 跑:cargo test -p slab-cfr --release -- --ignored m4_4_oracle_allin_chain
    #[test]
    #[ignore = "heavy: all-in 鏈 flop spot(2 層 chance + showdown),1000 迭代;以 --release -- --ignored 跑"]
    fn m4_4_oracle_allin_chain_ip_cross_validation() {
        const ROOT_EV_OOP: f64 = 31.073897;
        const ROOT_EV_IP: f64 = 31.268048;
        const ALLIN_PT_EV_OOP: f64 = 55.330487;
        const ALLIN_PT_EV_IP: f64 = 104.227629;
        const TOL: f64 = 2.0; // 1000 迭代 DCFR+ 對 oracle;絕對 EV ~31-104 量級(reach 加權,穩定)

        let mut game =
            SlabGame::new(make_flop_card_config(), make_flop_allin_action_tree()).unwrap();
        let expl = game.solve(1000, 0.0);

        // 基本結構
        assert_eq!(game.num_private_hands(0), 15, "OOP 手牌數");
        assert_eq!(game.num_private_hands(1), 15, "IP 手牌數");
        assert!(
            expl < 0.05,
            "all-in spot exploitability={expl} 應收斂(<0.05)"
        );

        let wmean = |vals: &[f32], w: &[f32]| -> f64 {
            let wsum: f64 = w.iter().map(|&x| x as f64).sum();
            if wsum > 0.0 {
                vals.iter()
                    .zip(w.iter())
                    .map(|(&v, &x)| v as f64 * x as f64)
                    .sum::<f64>()
                    / wsum
            } else {
                0.0
            }
        };

        // ── (A1) ROOT 賽局價值對 oracle ──
        game.back_to_root();
        game.cache_normalized_weights();
        let rw0 = game.interp_weights[0].clone();
        let rw1 = game.interp_weights[1].clone();
        let root_oop = wmean(&game.expected_values(0), &rw0);
        let root_ip = wmean(&game.expected_values(1), &rw1);
        assert!(
            (root_oop - ROOT_EV_OOP).abs() < TOL,
            "ROOT_EV_OOP slab={root_oop} oracle={ROOT_EV_OOP}"
        );
        assert!(
            (root_ip - ROOT_EV_IP).abs() < TOL,
            "ROOT_EV_IP slab={root_ip} oracle={ROOT_EV_IP}"
        );

        // ── (A2) 導覽到 all-in 進入點:OOP AllIn → IP Call(動態定位動作索引)──
        game.back_to_root();
        let ra = game.available_actions();
        let allin = ra
            .iter()
            .position(|a| matches!(a, Action::AllIn(_)))
            .expect("root 應含 OOP AllIn");
        game.play(allin);
        let ia = game.available_actions();
        let call = ia
            .iter()
            .position(|a| matches!(a, Action::Call))
            .expect("IP 面對 all-in 應有 Call");
        game.play(call);
        // 雙方全下 → amount==effective_stack → interpreter 視為終端、不可再 play(對齊 oracle)。
        assert!(
            game.is_terminal_node(),
            "AllIn→Call 後 amount==effective_stack → is_terminal_node()==true"
        );
        assert!(
            !game.is_chance_node(),
            "all-in 進入點在 interpreter 不算 chance(終端短路)"
        );
        game.cache_normalized_weights();
        let aw0 = game.interp_weights[0].clone();
        let aw1 = game.interp_weights[1].clone();
        let pt_oop = wmean(&game.expected_values(0), &aw0);
        let pt_ip = wmean(&game.expected_values(1), &aw1);
        assert!(
            (pt_oop - ALLIN_PT_EV_OOP).abs() < TOL,
            "ALLIN_PT_EV_OOP slab={pt_oop} oracle={ALLIN_PT_EV_OOP}"
        );
        assert!(
            (pt_ip - ALLIN_PT_EV_IP).abs() < TOL,
            "ALLIN_PT_EV_IP slab={pt_ip} oracle={ALLIN_PT_EV_IP}"
        );

        // ── (B) 白箱回歸:all-in 鏈 chance 節點的 **allocate ⟺ save-guard 一致性不變量** ──
        // 修正前的 bug 本質 = **不一致**:has_cfvalues_ip()==true(slab 述詞)使 finalize 末
        //   `save_cfvalues_ip` 嘗試寫,但 allocate_memory chance 分支未配 → cfvalues_ip.len()==0 →
        //   長度守衛(solver.rs:919)靜默跳過。本不變量直接鎖該一致性:
        //     `cfvalues_ip.len() == if has_cfvalues_ip() { num_ip } else { 0 }`,且 has 時須已寫入(finite、非全零)。
        // **修正前 has_cfvalues_ip()==true 但 len==0 → 即違反 → fail。**
        // 設計刻意以「述詞→長度」的一致性(而非硬寫 len==num_ip)表述,故對 has_cfvalues_ip 述詞選擇穩健:
        //   ⚠️ 結構事實(對抗驗證揭示):**oracle 的 `has_cfvalues_ip` 對 chance 節點恆 false**
        //   (oracle `num_elements_ip` 僅 push_actions〔決策節點〕設、push_chances〔chance 節點〕不設),
        //   故 oracle 對 all-in 鏈 chance 節點**不配** cfvalues_ip(len 0);slab 述詞 `matches!(prev_action,None|Chance)`
        //   較寬 → 對這些**不可達**節點仍配+寫(良性分歧:finalize-only 顯示欄、求解不用、interpreter 不可達)。
        //   若日後把 slab 述詞收斂成決策節點限定(嚴格對齊 oracle),此不變量自動允許 len==0(免改本 gate)。
        let num_ip = game.num_private_hands(1);
        let mut count = 0usize;
        let mut total_abs = 0.0f64;
        for node in &game.node_arena {
            if node.is_chance() && matches!(node.prev_action, Action::Chance(_)) {
                // 此即 all-in 鏈 chance 節點(prev_action==Chance、chance 型別)。
                let expect_len = if node.has_cfvalues_ip() { num_ip } else { 0 };
                assert_eq!(
                    node.cfvalues_ip.len(),
                    expect_len,
                    "all-in 鏈 chance 節點 cfvalues_ip 長度須與 has_cfvalues_ip() 一致(修正前 has==true 卻 len==0 → fail)"
                );
                if node.has_cfvalues_ip() {
                    assert!(
                        node.cfvalues_ip.as_slice().iter().all(|x| x.is_finite()),
                        "all-in 鏈 chance 節點 cfvalues_ip 應全為有限值"
                    );
                    total_abs += node
                        .cfvalues_ip
                        .as_slice()
                        .iter()
                        .map(|&x| x.abs() as f64)
                        .sum::<f64>();
                }
                count += 1;
            }
        }
        assert!(
            count > 0,
            "應存在 all-in 鏈 chance 節點(is_chance && prev_action==Chance)"
        );
        // 現行 slab(has_cfvalues_ip 對 chance==true)下,save_cfvalues_ip 應已寫入真實 CFV(非全零)。
        assert!(
            total_abs > 0.0,
            "all-in 鏈 chance 節點 cfvalues_ip 應已被 finalize 寫入真實 CFV(非全零;修正前長度守衛跳過寫入)"
        );
    }

    // ── M4-4(d):all-in 鏈 chance 節點 IP cfvalues_ip_c(int16 變體)一致性回歸 ──────────────
    // 同 (B) 的 allocate⟺save-guard 一致性,但壓縮模式 int16 變體 `cfvalues_ip_c`:
    //   `len == if has_cfvalues_ip() { num_ip } else { 0 }`,且 has 時 encode 應已執行(scale>0 證非零 CFV 被 encode)。
    //   修正前 has==true 卻 len==0 → encode 被長度守衛跳過 → 違反一致性 → fail。
    #[test]
    #[ignore = "heavy: all-in 鏈 flop spot(壓縮),1000 迭代;以 --release -- --ignored 跑"]
    fn m4_4_allin_chain_cfvalues_ip_int16_smoke() {
        let mut game =
            SlabGame::new(make_flop_card_config(), make_flop_allin_action_tree()).unwrap();
        game.set_compression(true);
        game.solve(1000, 0.0);

        let num_ip = game.num_private_hands(1);
        let mut count = 0usize;
        let mut scale_sum = 0.0f64;
        for node in &game.node_arena {
            if node.is_chance() && matches!(node.prev_action, Action::Chance(_)) {
                let expect_len = if node.has_cfvalues_ip() { num_ip } else { 0 };
                assert_eq!(
                    node.cfvalues_ip_c.len(),
                    expect_len,
                    "壓縮:all-in 鏈 chance 節點 cfvalues_ip_c 長度須與 has_cfvalues_ip() 一致(修正前 has==true 卻 len==0)"
                );
                if node.has_cfvalues_ip() {
                    let s = node.cfvalues_ip_c.scale();
                    assert!(
                        s.is_finite() && s >= 0.0,
                        "cfvalues_ip_c scale 應為有限非負,got {s}"
                    );
                    scale_sum += s as f64;
                }
                count += 1;
            }
        }
        assert!(count > 0, "應存在 all-in 鏈 chance 節點");
        assert!(
            scale_sum > 0.0,
            "至少部分 all-in 鏈 chance 節點 cfvalues_ip_c scale>0(證 encode 對真實 CFV 執行過)"
        );
    }

    // ── M2-D:bunching river 對 oracle 交叉驗收(M2 的數值硬里程碑) ────────────
    // Ground truth 由 `_refs/postflop-solver/examples/slab_m2d_river_bunching.rs`(同一 river
    // spot + 同一 1 家蓋牌範圍 FOLD_RANGE,高精度 2000 迭代)產出。重現指令(2026-06-05):
    //   $env:RUSTFLAGS="-A dangerous_implicit_autorefs"
    //   cargo run --release --no-default-features --features rayon `
    //     --example slab_m2d_river_bunching --manifest-path C:\pokersolver\_refs\postflop-solver\Cargo.toml
    // oracle 輸出:EXPLOITABILITY 0.002252 / CURRENT_EV_OOP -6.911655 / IP 6.911655
    //   / ROOT_FREQ 0.696583 0.303417 0.000000
    // 對照 E2 無 bunching(EV_OOP -7.226583)→ bunching 使 EV 改變 ~0.315 籌碼 → 測試非退化。
    // ignored:bunching process() 需建 C(49,6)≈13.9M 表(debug 慢);以 --release -- --ignored 跑。
    #[test]
    #[ignore = "heavy: bunching process() 建 C(49,6)≈13.9M 表;以 --release -- --ignored 跑"]
    fn m2d_oracle_river_bunching_cross_validation() {
        const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        const ORACLE_EV_OOP: f32 = -6.911655;
        const ORACLE_EV_IP: f32 = 6.911655;
        const ORACLE_FREQ: [f32; 3] = [0.696583, 0.303417, 0.0];
        const M1_EV_OOP: f32 = -7.226583; // E2 無 bunching → 用於「非退化」檢查
        let pot = 200.0f32;
        let tol = pot * 0.005; // 1.0 籌碼

        let cfg = make_river_card_config();
        let flop = cfg.flop;
        let mut game = SlabGame::new(cfg, make_river_action_tree()).unwrap();

        // bunching:1 家蓋牌(與 oracle harness 同範圍)。set_bunching_effect 在 new() 後呼叫
        // (slab new() 已含 allocate;set_bunching_effect 只讀 hand_strength/private_cards)。
        let fold_range: Range = FOLD_RANGE.parse().unwrap();
        let mut data = slab_bunching::BunchingData::new(&[fold_range], flop).unwrap();
        data.process();
        game.set_bunching_effect(&data).unwrap();
        assert_eq!(game.bunching_num_dead_cards, 2, "1 家蓋牌 → dead=2");
        assert!(
            game.bunching_num_combinations > 0.0,
            "bunching 組合數應為正"
        );

        let expl = game.solve(2000, 0.0);

        // ① exploitability 收斂 < pot×0.005
        assert!(expl < tol, "slab bunching exploitability={expl} 應 < {tol}");

        // ② 賽局價值對 oracle(差 < pot×0.005)且零和
        let ev = game.current_ev();
        assert!(
            (ev[0] - ORACLE_EV_OOP).abs() < tol,
            "OOP EV slab={} oracle={ORACLE_EV_OOP}",
            ev[0]
        );
        assert!(
            (ev[1] - ORACLE_EV_IP).abs() < tol,
            "IP EV slab={} oracle={ORACLE_EV_IP}",
            ev[1]
        );
        assert!(
            (ev[0] + ev[1]).abs() < 0.05,
            "EV 應零和,got {}+{}",
            ev[0],
            ev[1]
        );

        // ③ 非退化:bunching EV 與 M1(無 bunching)明顯不同 → 證明 bunching 真的生效
        assert!(
            (ev[0] - M1_EV_OOP).abs() > 0.1,
            "bunching EV 應與 M1 明顯不同(證明 dispatch 走 bunching 路徑),slab={} M1={M1_EV_OOP}",
            ev[0]
        );

        // ④ root 動作頻率(原始權重加權)對 oracle 差 < 2%
        let num_hands = game.num_private_hands(0);
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            let freq = (s / wsum) as f32;
            assert!(
                (freq - oracle_f).abs() < 0.02,
                "action {a} freq slab={freq} oracle={oracle_f}"
            );
        }
    }

    // ── M2-B2:bunching turn-initial 對 oracle 交叉驗收(M2-B2 的數值硬里程碑) ────
    // Ground truth 由 `_refs/postflop-solver/examples/slab_m2b2_turn_bunching.rs`(同一 turn-initial
    // spot + 同一 1 家蓋牌範圍 FOLD_RANGE,高精度 2000 迭代)產出。重現指令(2026-06-06):
    //   $env:RUSTFLAGS="-A dangerous_implicit_autorefs"
    //   cargo run --release --no-default-features --features rayon `
    //     --example slab_m2b2_turn_bunching --manifest-path C:\pokersolver\_refs\postflop-solver\Cargo.toml
    // oracle 輸出:EXPLOITABILITY 0.008253 / CURRENT_EV_OOP -7.003328 / IP 7.003328
    //   / ROOT_ACTIONS Check Bet(120) Bet(216) AllIn(900) / ROOT_FREQ 0.953438 0.046562 0 0
    // 非退化:同 spot M1(無 bunching)EV 在測試內即時解出比對(bunching 應使 EV 明顯改變)。
    // ignored:bunching process() 需建 C(49,5/6) 表(debug 慢);以 --release -- --ignored 跑。
    #[test]
    #[ignore = "heavy: bunching process() 建 C(49,5/6) 表;turn chance fanout;以 --release -- --ignored 跑"]
    fn m2b2_oracle_turn_bunching_cross_validation() {
        const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        const ORACLE_EV_OOP: f32 = -7.003328;
        const ORACLE_EV_IP: f32 = 7.003328;
        const ORACLE_FREQ: [f32; 4] = [0.953438, 0.046562, 0.0, 0.0];
        let pot = 200.0f32;
        let tol = pot * 0.005; // 1.0 籌碼

        // ── 非退化參考:同 turn spot M1(無 bunching)EV(測試內即時解)──
        let mut m1 = SlabGame::new(make_turn_card_config(), make_turn_action_tree()).unwrap();
        m1.solve(2000, 0.0);
        let m1_ev_oop = m1.current_ev()[0];

        // ── bunching:1 家蓋牌(與 oracle harness 同範圍)──
        let cfg = make_turn_card_config();
        let flop = cfg.flop;
        let mut game = SlabGame::new(cfg, make_turn_action_tree()).unwrap();
        let fold_range: Range = FOLD_RANGE.parse().unwrap();
        let mut data = slab_bunching::BunchingData::new(&[fold_range], flop).unwrap();
        data.process();
        game.set_bunching_effect(&data).unwrap();
        assert_eq!(game.bunching_num_dead_cards, 2, "1 家蓋牌 → dead=2");
        assert!(
            game.bunching_num_combinations > 0.0,
            "bunching 組合數應為正"
        );
        // turn-initial:固定 turn(Qc)的 bunching_num_turn 格子應非空(turn 層 fold 終端用)。
        let qc = Card::new(Rank::Queen, Suit::Clubs).index() as usize;
        assert!(
            !game.bunching_num_turn[0][qc].is_empty(),
            "turn-initial 應填 bunching_num_turn[固定 turn]"
        );

        let expl = game.solve(2000, 0.0);

        // ① exploitability 收斂(oracle 0.008253;放寬到 0.05 容雙實作微差)
        assert!(expl < 0.05, "slab bunching exploitability={expl} 應 < 0.05");

        // ② 賽局價值對 oracle(差 < pot×0.005)且零和
        let ev = game.current_ev();
        assert!(
            (ev[0] - ORACLE_EV_OOP).abs() < tol,
            "OOP EV slab={} oracle={ORACLE_EV_OOP}",
            ev[0]
        );
        assert!(
            (ev[1] - ORACLE_EV_IP).abs() < tol,
            "IP EV slab={} oracle={ORACLE_EV_IP}",
            ev[1]
        );
        assert!(
            (ev[0] + ev[1]).abs() < 0.05,
            "EV 應零和,got {}+{}",
            ev[0],
            ev[1]
        );

        // ③ 非退化:bunching EV 與 M1(無 bunching)明顯不同 → 證明 dispatch 走 bunching 路徑
        assert!(
            (ev[0] - m1_ev_oop).abs() > 0.05,
            "bunching EV 應與 M1 明顯不同(證明走 bunching 路徑),bunching={} M1={m1_ev_oop}",
            ev[0]
        );

        // ④ root 動作頻率(原始權重加權)對 oracle 差 < 2%
        let num_hands = game.num_private_hands(0);
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            let freq = (s / wsum) as f32;
            assert!(
                (freq - oracle_f).abs() < 0.02,
                "action {a} freq slab={freq} oracle={oracle_f}"
            );
        }
    }

    // Check exact layout, values, and deterministic coefficient accumulation on
    // both rainbow and suit-isomorphic boards. The weight oracle below enumerates
    // legal hero/opponent pairs directly in the original river-board order.
    #[test]
    #[ignore = "heavy: builds full C(49,6) bunching weights"]
    fn bunching_parallel_arena_matches_serial_weights_and_thread_count() {
        const FOLD_RANGE: &str =
            "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        let serial = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let parallel = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for (mut cfg, tree) in [
            (make_flop_card_config(), make_flop_action_tree()),
            (make_mono_flop_card_config(), make_mono_flop_action_tree()),
        ] {
            cfg.range = [
                "66+,A9s+,KTs+,QTs+,JTs".parse().unwrap(),
                "55+,A8s+,K9s+,QTs+,JTs".parse().unwrap(),
            ];
            let mut data = slab_bunching::BunchingData::new(
                &[FOLD_RANGE.parse().unwrap()],
                cfg.flop,
            )
            .unwrap();
            data.process();
            let mut game = SlabGame::new(cfg, tree).unwrap();
            serial.install(|| game.set_bunching_effect(&data)).unwrap();
            assert!(game.private_cards[0].len() * game.private_cards[1].len() >= 4096);
            let arena = game.bunching_arena.clone();
            let river = game.bunching_num_river.clone();
            let coef = game.bunching_coef_turn.clone();
            parallel.install(|| game.set_bunching_effect(&data)).unwrap();
            assert_eq!(river, game.bunching_num_river);
            assert_eq!(coef, game.bunching_coef_turn);
            assert_eq!(arena.len(), game.bunching_arena.len());
            assert!(arena.iter().zip(&game.bunching_arena).all(|(a, b)| a.to_bits() == b.to_bits()));

            for player in 0..2 {
                for b1 in 0u8..52 {
                    for b2 in (b1 + 1)..52 {
                        let offsets = &river[player][card_pair_to_index(b1, b2)];
                        if offsets.is_empty() {
                            continue;
                        }
                        let board = (1u64 << b1) | (1u64 << b2);
                        for (&offset, &(a, b)) in offsets.iter().zip(&game.private_cards[player]) {
                            let hero = (1u64 << a.index()) | (1u64 << b.index());
                            if hero & board != 0 {
                                assert_eq!(offset, 0);
                                continue;
                            }
                            assert_ne!(offset, 0);
                            for (j, &(c, d)) in game.private_cards[player ^ 1].iter().enumerate() {
                                let opponent = (1u64 << c.index()) | (1u64 << d.index());
                                let expected = if opponent & (hero | board) != 0 {
                                    0.0
                                } else {
                                    data.result_6cards(hero | opponent | board)
                                };
                                assert_eq!(arena[offset + j].to_bits(), expected.to_bits());
                            }
                        }
                    }
                }
            }
        }
    }

    // ── M2-B2:bunching flop-initial 對 oracle 交叉驗收(2 層 chance + bunching;heavy) ──
    // Ground truth 由 `_refs/postflop-solver/examples/slab_m2b2_flop_bunching.rs`(E3 spot Qh8d3c
    // + 同一 1 家蓋牌範圍 FOLD_RANGE,1000 迭代)產出。重現指令(2026-06-06):
    //   $env:RUSTFLAGS="-A dangerous_implicit_autorefs"
    //   cargo run --release --no-default-features --features rayon `
    //     --example slab_m2b2_flop_bunching --manifest-path C:\pokersolver\_refs\postflop-solver\Cargo.toml
    // oracle 輸出:EXPLOITABILITY 0.002935 / CURRENT_EV_OOP -0.555152 / IP 0.555152
    //   / ROOT_ACTIONS Check Bet(45) / ROOT_FREQ 0.843265 0.156735
    // 非退化:同 spot M1(無 bunching)EV_OOP=-0.557303(E3 常數)→ bunching 改變 ~0.00215 籌碼;
    //   小 spot 效應小,但 root 頻率亦由 0.8266→0.8433 偏移 → 證明 bunching 真的生效(非 no-op)。
    // ignored:bunching process() 建 C(49,4/5/6) 表 + 2 層 chance flop 樹;以 --release -- --ignored 跑。
    #[test]
    #[ignore = "heavy: bunching process(C(49,4/5/6)) + 2 層 chance flop 樹;以 --release -- --ignored 跑"]
    fn m2b2_oracle_flop_bunching_cross_validation() {
        const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        const ORACLE_EV_OOP: f32 = -0.555152;
        const ORACLE_EV_IP: f32 = 0.555152;
        const ORACLE_FREQ: [f32; 2] = [0.843265, 0.156735];
        const M1_EV_OOP: f32 = -0.557303; // E3 無 bunching → 非退化參考(slab-M1 對此差 ≈5e-6)
        let pot = 60.0f32;
        let tol = pot * 0.005; // 0.3 籌碼

        let cfg = make_flop_card_config();
        let flop = cfg.flop;
        let mut game = SlabGame::new(cfg, make_flop_action_tree()).unwrap();

        let fold_range: Range = FOLD_RANGE.parse().unwrap();
        let mut data = slab_bunching::BunchingData::new(&[fold_range], flop).unwrap();
        data.process();
        game.set_bunching_effect(&data).unwrap();
        assert_eq!(game.bunching_num_dead_cards, 2, "1 家蓋牌 → dead=2");
        assert!(
            game.bunching_num_combinations > 0.0,
            "bunching 組合數應為正"
        );
        // flop-initial:每英雄手一段 → bunching_num_flop[0] 長度 = OOP 手牌數(15)。
        assert_eq!(
            game.bunching_num_flop[0].len(),
            15,
            "flop-initial 應填 bunching_num_flop(每手一段)"
        );

        let expl = game.solve(1000, 0.0);

        // ① exploitability 收斂(oracle 0.002935)
        assert!(expl < tol, "flop bunching exploitability={expl} 應 < {tol}");

        // ② 賽局價值對 oracle(差 < pot×0.005)且零和
        let ev = game.current_ev();
        assert!(
            (ev[0] - ORACLE_EV_OOP).abs() < tol,
            "OOP EV slab={} oracle={ORACLE_EV_OOP}",
            ev[0]
        );
        assert!(
            (ev[1] - ORACLE_EV_IP).abs() < tol,
            "IP EV slab={} oracle={ORACLE_EV_IP}",
            ev[1]
        );
        assert!(
            (ev[0] + ev[1]).abs() < 0.05,
            "EV 應零和,got {}+{}",
            ev[0],
            ev[1]
        );

        // ③ 非退化:bunching EV 與 M1 不同(小 spot,實測 ~0.00215;門檻 0.0005 = 50× 浮點噪訊)
        assert!(
            (ev[0] - M1_EV_OOP).abs() > 0.0005,
            "bunching EV 應與 M1 不同(證明走 bunching 路徑),bunching={} M1={M1_EV_OOP}",
            ev[0]
        );

        // ④ root 動作頻率(混合)對 oracle 差 < 2%
        let num_hands = game.num_private_hands(0);
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            let freq = (s / wsum) as f32;
            assert!(
                (freq - oracle_f).abs() < 0.02,
                "action {a} freq slab={freq} oracle={oracle_f}"
            );
        }
    }

    // ── M2-A 3-fold:bunching 3 家對 oracle 交叉驗收(平行路徑端到端) ──────────
    // Ground truth 由 `_refs/postflop-solver/examples/slab_m2a_3fold_flop_bunching.rs`(E3 spot
    // + 3 家 suit-symmetric 蓋牌 F1/F2/F3,1000 迭代)產出。重現指令(2026-06-06):
    //   $env:RUSTFLAGS="-A dangerous_implicit_autorefs"
    //   cargo run --release --no-default-features --features rayon `
    //     --example slab_m2a_3fold_flop_bunching --manifest-path C:\pokersolver\_refs\postflop-solver\Cargo.toml
    // oracle 輸出:EXPLOITABILITY 0.002992 / CURRENT_EV_OOP -0.531029 / IP 0.531030
    //   / ROOT_ACTIONS Check Bet(45) / ROOT_FREQ 0.852577 0.147423
    // 驗 slab 3-fold 平行路徑(combine_par::<6> + phase2_par::<6>)的 result_Ncards(**非均勻權重**)
    // 經 set_bunching_effect → solver 端到端對 oracle。非退化:對 M1 -0.557303 改變 ~0.026 籌碼(3 家明顯)。
    #[test]
    #[ignore = "heavy: 3-fold bunching process C(49,6) 平行 + 2 層 chance flop 樹;以 --release -- --ignored 跑"]
    fn m2a_oracle_3fold_flop_bunching_cross_validation() {
        const F1: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        const F2: &str = "22+,A2s+,KTs+,QTs+,JTs,AJo+,KQo";
        const F3: &str = "55+,A8s+,KTs+,QJs,AQo+";
        const ORACLE_EV_OOP: f32 = -0.531029;
        const ORACLE_EV_IP: f32 = 0.531030;
        const ORACLE_FREQ: [f32; 2] = [0.852577, 0.147423];
        const M1_EV_OOP: f32 = -0.557303; // E3 無 bunching → 非退化參考
        let pot = 60.0f32;
        let tol = pot * 0.005; // 0.3 籌碼

        let cfg = make_flop_card_config();
        let flop = cfg.flop;
        let mut game = SlabGame::new(cfg, make_flop_action_tree()).unwrap();

        let f1: Range = F1.parse().unwrap();
        let f2: Range = F2.parse().unwrap();
        let f3: Range = F3.parse().unwrap();
        let mut data = slab_bunching::BunchingData::new(&[f1, f2, f3], flop).unwrap();
        data.process();
        game.set_bunching_effect(&data).unwrap();
        assert_eq!(game.bunching_num_dead_cards, 6, "3 家蓋牌 → dead=6");
        assert!(
            game.bunching_num_combinations > 0.0,
            "bunching 組合數應為正"
        );

        let expl = game.solve(1000, 0.0);
        assert!(
            expl < tol,
            "3-fold flop bunching exploitability={expl} 應 < {tol}"
        );

        let ev = game.current_ev();
        assert!(
            (ev[0] - ORACLE_EV_OOP).abs() < tol,
            "OOP EV slab={} oracle={ORACLE_EV_OOP}",
            ev[0]
        );
        assert!(
            (ev[1] - ORACLE_EV_IP).abs() < tol,
            "IP EV slab={} oracle={ORACLE_EV_IP}",
            ev[1]
        );
        assert!(
            (ev[0] + ev[1]).abs() < 0.05,
            "EV 應零和,got {}+{}",
            ev[0],
            ev[1]
        );
        assert!(
            (ev[0] - M1_EV_OOP).abs() > 0.005,
            "3 家 bunching EV 應與 M1 明顯不同,bunching={} M1={M1_EV_OOP}",
            ev[0]
        );

        let num_hands = game.num_private_hands(0);
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            let freq = (s / wsum) as f32;
            assert!(
                (freq - oracle_f).abs() < 0.02,
                "action {a} freq slab={freq} oracle={oracle_f}"
            );
        }
    }

    // ── M2-A 4-fold:bunching 4 家對 oracle 交叉驗收(C(49,8)≈3.6GB joint;極重) ──
    // Ground truth 由 `_refs/postflop-solver/examples/slab_m2a_4fold_flop_bunching.rs`(E3 spot
    // + 4 家 suit-symmetric 蓋牌 F1..F4,1000 迭代)產出。重現指令(2026-06-06):
    //   $env:RUSTFLAGS="-A dangerous_implicit_autorefs"
    //   cargo run --release --no-default-features --features rayon `
    //     --example slab_m2a_4fold_flop_bunching --manifest-path C:\pokersolver\_refs\postflop-solver\Cargo.toml
    // oracle 輸出:EXPLOITABILITY 0.003401 / CURRENT_EV_OOP -0.519000 / IP 0.519000
    //   / ROOT_ACTIONS Check Bet(45) / ROOT_FREQ 0.840232 0.159768
    // 驗 slab 4-fold 平行路徑(combine_par::<8> + phase2_par::<8>,joint=C(49,8)≈3.6GB)端到端對
    // oracle。非退化:對 M1 -0.557303 改變 ~0.038 籌碼。**需 ~3.6GB 記憶體**(new() 以 try_reserve 守衛)。
    #[test]
    #[ignore = "very heavy: 4-fold bunching joint C(49,8)≈3.6GB + 平行 combine/zeta;以 --release -- --ignored 跑(需 ~4GB 空閒記憶體)"]
    fn m2a_oracle_4fold_flop_bunching_cross_validation() {
        const F1: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        const F2: &str = "22+,A2s+,KTs+,QTs+,JTs,AJo+,KQo";
        const F3: &str = "55+,A8s+,KTs+,QJs,AQo+";
        const F4: &str = "66+,ATs+,KJs+,QJs,AQo+";
        const ORACLE_EV_OOP: f32 = -0.519000;
        const ORACLE_EV_IP: f32 = 0.519000;
        const ORACLE_FREQ: [f32; 2] = [0.840232, 0.159768];
        const M1_EV_OOP: f32 = -0.557303; // E3 無 bunching → 非退化參考
        let pot = 60.0f32;
        let tol = pot * 0.005; // 0.3 籌碼

        let cfg = make_flop_card_config();
        let flop = cfg.flop;
        let mut game = SlabGame::new(cfg, make_flop_action_tree()).unwrap();

        let ranges: Vec<Range> = [F1, F2, F3, F4]
            .iter()
            .map(|s| s.parse().unwrap())
            .collect();
        let mut data = match slab_bunching::BunchingData::new(&ranges, flop) {
            Ok(d) => d,
            // try_reserve 守衛:記憶體不足時不視為測試失敗(環境限制)。
            Err(e) => {
                eprintln!("跳過 4-fold gate(記憶體不足):{e}");
                return;
            }
        };
        data.process();
        game.set_bunching_effect(&data).unwrap();
        assert_eq!(game.bunching_num_dead_cards, 8, "4 家蓋牌 → dead=8");
        assert!(
            game.bunching_num_combinations > 0.0,
            "bunching 組合數應為正"
        );

        let expl = game.solve(1000, 0.0);
        assert!(
            expl < tol,
            "4-fold flop bunching exploitability={expl} 應 < {tol}"
        );

        let ev = game.current_ev();
        assert!(
            (ev[0] - ORACLE_EV_OOP).abs() < tol,
            "OOP EV slab={} oracle={ORACLE_EV_OOP}",
            ev[0]
        );
        assert!(
            (ev[1] - ORACLE_EV_IP).abs() < tol,
            "IP EV slab={} oracle={ORACLE_EV_IP}",
            ev[1]
        );
        assert!(
            (ev[0] + ev[1]).abs() < 0.05,
            "EV 應零和,got {}+{}",
            ev[0],
            ev[1]
        );
        assert!(
            (ev[0] - M1_EV_OOP).abs() > 0.005,
            "4 家 bunching EV 應與 M1 明顯不同,bunching={} M1={M1_EV_OOP}",
            ev[0]
        );

        let num_hands = game.num_private_hands(0);
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            let freq = (s / wsum) as f32;
            assert!(
                (freq - oracle_f).abs() < 0.02,
                "action {a} freq slab={freq} oracle={oracle_f}"
            );
        }
    }

    // ── equity 讀回(interpreter narrow)對 oracle 交叉驗收 ─────────────────────
    // equity 為「攤牌權益(0..1),依雙方 initial_weights 加權」→ **與 solve 無關**(只看範圍+牌面+
    // bunching),故測試免 solve。摘要 = (加權均 WMEAN, eq[0], eq[n/2], eq[n−1]),對 oracle 比 < 0.005。
    // Ground truth 由 `_refs/.../examples/slab_eq_{flop_nobunch,flop_bunching,turn_bunching}.rs`(同 spot)。
    fn equity_summary(game: &SlabGame, player: usize) -> (f64, f32, f32, f32) {
        let eq = game.equity(player);
        let w = &game.normalized_weights[player];
        let wsum: f64 = w.iter().map(|&x| x as f64).sum();
        let wmean = eq
            .iter()
            .zip(w.iter())
            .map(|(&e, &x)| e as f64 * x as f64)
            .sum::<f64>()
            / wsum;
        let n = eq.len();
        (wmean, eq[0], eq[n / 2], eq[n - 1])
    }

    // 無 bunching:驗 equity_internal(board 枚舉)+ cache_normalized_weights(same_hand_index)。
    // 對稱 spot → 兩家相同、WMEAN=0.5。輕量(免 solve、免 bunching process)→ 非 ignored。
    #[test]
    fn equity_flop_nobunch_matches_oracle() {
        // oracle slab_eq_flop_nobunch:N=15 WMEAN=0.5 E0=0.117172 EMID=0.977273 ELAST=0.726171
        let mut game = SlabGame::new(make_flop_card_config(), make_flop_action_tree()).unwrap();
        game.back_to_root(); // M4-2:初始化導覽狀態=root(interp_weights=initial_weights、導覽板=card_config)
        game.cache_normalized_weights();
        for player in 0..2 {
            let (wmean, e0, emid, elast) = equity_summary(&game, player);
            assert!((wmean - 0.5).abs() < 0.005, "P{player} WMEAN={wmean}");
            assert!((e0 - 0.117172).abs() < 0.005, "P{player} E0={e0}");
            assert!((emid - 0.977273).abs() < 0.005, "P{player} EMID={emid}");
            assert!((elast - 0.726171).abs() < 0.005, "P{player} ELAST={elast}");
        }
    }

    // bunching flop-initial:驗 bunching_coef_flop + equity_internal_bunching(flop 節點)。
    #[test]
    #[ignore = "heavy: bunching process C(49,6);以 --release -- --ignored 跑"]
    fn eq_oracle_flop_bunching() {
        const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        // oracle slab_eq_flop_bunching:N=15 WMEAN=0.5 E0=0.119270 EMID=0.977945 ELAST=0.732966
        let cfg = make_flop_card_config();
        let flop = cfg.flop;
        let mut game = SlabGame::new(cfg, make_flop_action_tree()).unwrap();
        let mut data =
            slab_bunching::BunchingData::new(&[FOLD_RANGE.parse().unwrap()], flop).unwrap();
        data.process();
        game.set_bunching_effect(&data).unwrap();
        game.back_to_root(); // M4-2:初始化導覽狀態=root
        game.cache_normalized_weights();
        for player in 0..2 {
            let (wmean, e0, emid, elast) = equity_summary(&game, player);
            assert!((wmean - 0.5).abs() < 0.005, "P{player} WMEAN={wmean}");
            assert!((e0 - 0.119270).abs() < 0.005, "P{player} E0={e0}");
            assert!((emid - 0.977945).abs() < 0.005, "P{player} EMID={emid}");
            assert!((elast - 0.732966).abs() < 0.005, "P{player} ELAST={elast}");
        }
    }

    // bunching turn-initial:驗 bunching_coef_turn + equity_internal_bunching(turn 節點)。非對稱範圍。
    #[test]
    #[ignore = "heavy: bunching process C(49,6);以 --release -- --ignored 跑"]
    fn eq_oracle_turn_bunching() {
        const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        // oracle slab_eq_turn_bunching:
        //   P0 N=167 WMEAN=0.532196 E0=0.053495 EMID=0.686556 ELAST=0.665031
        //   P1 N=250 WMEAN=0.467804 E0=0.267132 EMID=0.545929 ELAST=0.323039
        const EXP: [(f64, f32, f32, f32); 2] = [
            (0.532196, 0.053495, 0.686556, 0.665031),
            (0.467804, 0.267132, 0.545929, 0.323039),
        ];
        let cfg = make_turn_card_config();
        let flop = cfg.flop;
        let mut game = SlabGame::new(cfg, make_turn_action_tree()).unwrap();
        let mut data =
            slab_bunching::BunchingData::new(&[FOLD_RANGE.parse().unwrap()], flop).unwrap();
        data.process();
        game.set_bunching_effect(&data).unwrap();
        game.back_to_root(); // M4-2:初始化導覽狀態=root
        game.cache_normalized_weights();
        for player in 0..2 {
            let (wmean, e0, emid, elast) = equity_summary(&game, player);
            let (xw, x0, xm, xl) = EXP[player];
            assert!(
                (wmean - xw).abs() < 0.005,
                "P{player} WMEAN slab={wmean} oracle={xw}"
            );
            assert!(
                (e0 - x0).abs() < 0.005,
                "P{player} E0 slab={e0} oracle={x0}"
            );
            assert!(
                (emid - xm).abs() < 0.005,
                "P{player} EMID slab={emid} oracle={xm}"
            );
            assert!(
                (elast - xl).abs() < 0.005,
                "P{player} ELAST slab={elast} oracle={xl}"
            );
        }
    }

    // bunching **單花 flop**:flop Th8h5h 觸發 turn/river 同構 → coef 建構(3-i/3-j)走 **iso-swap 分支**
    // (彩虹 eq_oracle_flop_bunching 不觸發此分支)→ 驗 bunching_coef_flop 的 swap 還原。
    #[test]
    #[ignore = "heavy: bunching process C(49,6);以 --release -- --ignored 跑"]
    fn eq_oracle_mono_flop_bunching() {
        const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        // oracle slab_eq_mono_flop_bunching:N=22 WMEAN=0.5 E0=0.212363 EMID=0.416695 ELAST=0.932307
        let cfg = make_mono_flop_card_config();
        let flop = cfg.flop;
        let mut game = SlabGame::new(cfg, make_mono_flop_action_tree()).unwrap();
        let mut data =
            slab_bunching::BunchingData::new(&[FOLD_RANGE.parse().unwrap()], flop).unwrap();
        data.process();
        game.set_bunching_effect(&data).unwrap();
        // 確認此 spot 真的觸發同構(否則沒驗到 swap 分支)。
        assert!(
            !game.isomorphism_card_turn.is_empty(),
            "單花 flop 應觸發 turn 同構(否則未驗 coef swap 分支)"
        );
        game.back_to_root(); // M4-2:初始化導覽狀態=root
        game.cache_normalized_weights();
        for player in 0..2 {
            let (wmean, e0, emid, elast) = equity_summary(&game, player);
            assert!((wmean - 0.5).abs() < 0.005, "P{player} WMEAN={wmean}");
            assert!((e0 - 0.212363).abs() < 0.005, "P{player} E0={e0}");
            assert!((emid - 0.416695).abs() < 0.005, "P{player} EMID={emid}");
            assert!((elast - 0.932307).abs() < 0.005, "P{player} ELAST={elast}");
        }
    }

    // HS-DCFR(15) 模式收斂到**同一 Nash**(e3 flop EV 對 oracle 容差內)。固定模式 oracle 逐位元由
    // e3_oracle_flop_cross_validation 守;此處驗 HS 時變排程仍解出同解(Theorem 3.1 O(1/√T))。
    #[test]
    #[ignore = "heavy: 2 層 chance flop × 1000 迭代;以 --release -- --ignored 跑"]
    fn hs_dcfr_converges_to_same_nash() {
        const ORACLE_EV_OOP: f32 = -0.557303;
        let tol = 60.0 * 0.005; // 0.3
        let mut game = SlabGame::new(make_flop_card_config(), make_flop_action_tree()).unwrap();
        game.set_hs_dcfr(1000); // HS-DCFR(15),n=1000
        assert_eq!(game.hs_gamma0, 15.0, "HS 預設 γ₀=15");
        game.solve(1000, 0.0);
        let ev = game.current_ev();
        assert!(
            (ev[0] - ORACLE_EV_OOP).abs() < tol,
            "HS-DCFR EV_OOP {} 應收斂到 oracle {ORACLE_EV_OOP}",
            ev[0]
        );
        assert!((ev[0] + ev[1]).abs() < 0.05, "零和 {}+{}", ev[0], ev[1]);
    }

    // ── M1-F turn-initial 輔助 ───────────────────────────────────────────────
    fn make_turn_card_config() -> CardConfig {
        // 同 river spot,但 turn-initial:turn=Qc 給定、river=None(由 chance 發)
        let mut cfg = make_river_card_config();
        cfg.river = None;
        cfg
    }

    fn make_turn_action_tree() -> ActionTree {
        let bet_sizes = BetSizeOptions::try_from(("60%, e, a", "2.5x")).unwrap();
        let donk_sizes = DonkSizeOptions::try_from("50%").unwrap();
        let config = TreeConfig {
            initial_state: BoardState::Turn,
            starting_pot: 200,
            effective_stack: 900,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: Default::default(),
            turn_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            river_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: Some(donk_sizes),
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        };
        ActionTree::new(config).unwrap()
    }

    // ── M1-F:turn-initial 建樹(含 chance 展開)+ 求解收斂 ────────────────────
    #[test]
    fn turn_initial_builds_and_solves() {
        let mut game = SlabGame::new(make_turn_card_config(), make_turn_action_tree()).unwrap();

        // 樹含 chance 節點(river 發牌),river chance 應有 48 子(52 − 3 flop − 1 turn)
        let chance = game
            .node_arena
            .iter()
            .find(|n| n.is_chance())
            .expect("turn-initial 樹應含 chance 節點");
        assert_eq!(
            chance.num_actions, 48,
            "river chance 應有 48 子,got {}",
            chance.num_actions
        );

        // 收斂:exploitability 下降(DCFR+ 在 turn 仍快速收斂)。
        // 迭代數壓低讓 cargo test 不卡;嚴格數值對 oracle 驗收見 e2_oracle_turn(ignored, release)。
        let initial = game.compute_exploitability();
        let final_expl = game.solve(40, 0.0);
        eprintln!("turn-initial exploitability: initial={initial:.4} final={final_expl:.4}");
        assert!(initial > 0.0, "初始 exploitability 應為正");
        assert!(final_expl >= -1e-2, "exploitability 不應為負:{final_expl}");
        assert!(
            final_expl < initial * 0.3,
            "turn-initial exploitability 應收斂:initial={initial} final={final_expl}"
        );
        assert!(game.is_solved(), "solve 後應已 finalize");
    }

    // ── M1-G flop-initial 輔助(小 range tractable + 對稱 spot:Qh 8d 3c)─────────
    // 對稱範圍(雙方同)→ 僅位置小邊、混合策略 + check-down 到河 → 真正驗到 2 層 chance + showdown。
    fn make_flop_card_config() -> CardConfig {
        CardConfig {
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
        }
    }

    fn make_flop_action_tree() -> ActionTree {
        // 單一 75% bet、無 raise、無 donk、不強制 allin → 樹小(每節點 2-3 動作)
        let bet_sizes = BetSizeOptions::try_from(("75%", "")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::Flop,
            starting_pot: 60,
            effective_stack: 200,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            turn_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            river_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 0.0,
            force_allin_threshold: 0.0,
            merging_threshold: 0.1,
        };
        ActionTree::new(config).unwrap()
    }

    // M4-4(c):含 flop all-in 線的 flop-initial 樹。**極低 SPR(stack 45 / pot 60 → SPR 0.75)**:
    // 75% pot 下注 = 45 = 全下 → all-in 為標準尺寸、會被頻繁採用(OOP 均衡 shove ~30%)→ all-in 線
    // 有實質 reach、其 EV 數值穩定可對 oracle 交叉驗證。OOP AllIn → IP Call → 雙方全下 →
    // chance→chance→terminal 的 all-in 自動發牌鏈(river-deal chance 節點 prev_action==Chance →
    // has_cfvalues_ip)。與 oracle harness slab_m4_4_allin_chance_ip.rs 同 TreeConfig。
    fn make_flop_allin_action_tree() -> ActionTree {
        let bet_sizes = BetSizeOptions::try_from(("75%", "")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::Flop,
            starting_pot: 60,
            effective_stack: 45,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            turn_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            river_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        };
        ActionTree::new(config).unwrap()
    }

    // ── M1-G:flop-initial 建樹(2 層 chance:turn-deal 49 子 → river-deal 48 子)──
    #[test]
    fn flop_initial_builds_and_solves() {
        let mut game = SlabGame::new(make_flop_card_config(), make_flop_action_tree()).unwrap();

        // turn-chance(turn=None)應有 49 子(52 − 3 flop)
        let turn_chance = game
            .node_arena
            .iter()
            .find(|n| n.is_chance() && n.turn.is_none())
            .expect("flop-initial 應含 turn-chance(turn=None)");
        assert_eq!(
            turn_chance.num_actions, 49,
            "turn-chance 應 49 子,got {}",
            turn_chance.num_actions
        );
        // river-chance(turn=Some)應有 48 子(52 − 3 flop − 1 turn)
        let river_chance = game
            .node_arena
            .iter()
            .find(|n| n.is_chance() && n.turn.is_some())
            .expect("flop-initial 應含 river-chance(turn=Some)");
        assert_eq!(river_chance.num_actions, 48, "river-chance 應 48 子");

        // valid_indices_flop 非空(flop-fold 終端用)
        assert!(
            !game.valid_indices_flop[0].is_empty(),
            "valid_indices_flop[OOP] 不應為空"
        );
        assert!(
            !game.valid_indices_flop[1].is_empty(),
            "valid_indices_flop[IP] 不應為空"
        );

        // 3 迭代 non-panic + 全有限(完整收斂/oracle 驗收見 ignored release 測試)
        game.run_iterations(3);
        let all_finite = game.node_arena.iter().all(|n| {
            n.strategy
                .as_slice()
                .iter()
                .chain(n.regrets.as_slice().iter())
                .all(|&x| x.is_finite())
        });
        assert!(all_finite, "3 迭代後策略/遺憾應全為有限值");
    }

    // ── 回歸(架構審查 R-CRIT):flop all-in 線產生 PLAYER_CHANCE_FLAG|PLAYER_CHANCE chance 節點;
    //    舊 allocate_memory `1 - prev_player` 對 prev_player=2 會 usize 下溢 panic,修正後應正常建樹。──
    #[test]
    fn flop_allin_chance_builds_without_panic() {
        let bet_sizes = BetSizeOptions::try_from(("75%, a", "")).unwrap(); // 含 all-in
        let config = TreeConfig {
            initial_state: BoardState::Flop,
            starting_pot: 60,
            effective_stack: 120, // 低 SPR → flop all-in 可達
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            turn_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            river_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        };
        let action_tree = ActionTree::new(config).unwrap();
        // 建樹不應 panic(修正前在 allocate_memory 下溢)
        let game = SlabGame::new(make_flop_card_config(), action_tree).unwrap();
        // 確認 all-in 跨街 chance 節點(player & MASK == PLAYER_CHANCE=2)存在 → 回歸路徑有被走到
        let has_chance_chance = game
            .node_arena
            .iter()
            .any(|n| n.is_chance() && (n.player & 0b11) == 2);
        assert!(has_chance_chance, "應含 all-in 跨街 chance 節點(回歸路徑)");
    }

    // ── M1-G E3:flop-initial 對 oracle 交叉驗收(2 層 chance + showdown;heavy → #[ignore])──
    // Ground truth: `_refs/postflop-solver/examples/slab_e3_flop.rs`(對稱 spot Qh8d3c,1000 迭代)。
    // 重現:$env:RUSTFLAGS="-A dangerous_implicit_autorefs";
    //   cargo run --release --no-default-features --features rayon `
    //     --example slab_e3_flop --manifest-path C:\pokersolver\_refs\postflop-solver\Cargo.toml
    // oracle:EXPLOITABILITY 0.001562 / CURRENT_EV_OOP -0.557303 / IP 0.557304
    //   / NUM 15/15 / ROOT_ACTIONS Check Bet(45) / ROOT_FREQ 0.826629 0.173371
    // 實測 slab(1000 迭代):賽局價值 -0.557298(差 ≈5e-6)、頻率 0.8267/0.1733(差 ≈8e-5)。
    // **對稱 spot 強制混合策略 + check-down 到河 → 驗到完整 2 層 chance(flop→turn→river)+ showdown。**
    // 跑:cargo test -p slab-cfr --release -- --ignored e3_oracle_flop
    #[test]
    #[ignore = "heavy: 2-layer chance (49×48) flop tree;以 --release -- --ignored 跑"]
    fn e3_oracle_flop_cross_validation() {
        const ORACLE_EV_OOP: f32 = -0.557303;
        const ORACLE_EV_IP: f32 = 0.557304;
        const ORACLE_FREQ: [f32; 2] = [0.826629, 0.173371];
        let pot = 60.0f32;
        let tol = pot * 0.005; // 0.3 籌碼

        let mut game = SlabGame::new(make_flop_card_config(), make_flop_action_tree()).unwrap();
        let expl = game.solve(1000, 0.0);

        assert_eq!(game.num_private_hands(0), 15, "OOP 手牌數");
        assert_eq!(game.num_private_hands(1), 15, "IP 手牌數");
        assert!(expl < tol, "flop exploitability={expl} 應 < {tol}");

        // 賽局價值對 oracle(差 < pot×0.005)且零和
        let ev = game.current_ev();
        assert!(
            (ev[0] - ORACLE_EV_OOP).abs() < tol,
            "OOP EV slab={} oracle={ORACLE_EV_OOP}",
            ev[0]
        );
        assert!(
            (ev[1] - ORACLE_EV_IP).abs() < tol,
            "IP EV slab={} oracle={ORACLE_EV_IP}",
            ev[1]
        );
        assert!(
            (ev[0] + ev[1]).abs() < 0.05,
            "EV 應零和,got {}+{}",
            ev[0],
            ev[1]
        );

        // root 動作集 [Check, Bet(45)]
        let children = game.node_arena[game.root_index].children.clone();
        let actions: Vec<Action> = children.map(|c| game.node_arena[c].prev_action).collect();
        assert_eq!(actions.len(), 2, "root 動作數,got {actions:?}");
        assert!(
            matches!(actions[0], Action::Check),
            "action0={:?}",
            actions[0]
        );
        assert!(
            matches!(actions[1], Action::Bet(45)),
            "action1={:?}",
            actions[1]
        );

        // root 動作頻率(混合)對 oracle 差 < 2%
        let num_hands = game.num_private_hands(0);
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            let freq = (s / wsum) as f32;
            assert!(
                (freq - oracle_f).abs() < 0.02,
                "action {a} freq slab={freq} oracle={oracle_f}"
            );
        }
    }

    // ── Phase D:int16 壓縮 vs f32(同 spot、同迭代數)數值驗收 ──────────────────
    // 證明軌(wf_b9d43dd9):int16 為 block-FP per-node scale,跨迭代誤差 worst-case O(T·2⁻¹⁵)、
    // RMS √T·2⁻¹⁵;有量化噪聲地板(高 T 時 expl 不再趨近 f32,但遠低於實用門檻)。
    // 本 gate 驗:① 記憶體砍半 ② EV 對 f32 在容差內 ③ root 策略偏差在 T-aware worst-case 界內
    // ④ int16 仍收斂到有效解(expl 小)。bit-exact-vs-oracle-int16 為後續強化。
    #[test]
    #[ignore = "heavy: e3 flop 2 層 chance × 300 迭代 × 雙模式"]
    fn int16_matches_f32_within_proven_bounds() {
        const T: u32 = 300;

        let solve_mode = |compress: bool| {
            let mut game = SlabGame::new(make_flop_card_config(), make_flop_action_tree()).unwrap();
            if compress {
                game.set_compression(true);
            }
            let mem = game.memory_usage();
            game.run_iterations(T);
            (
                game.compute_exploitability(),
                game.current_ev(),
                game.root_average_strategy(),
                mem,
            )
        };

        let (e_f32, ev_f32, s_f32, m_f32) = solve_mode(false);
        let (e_i16, ev_i16, s_i16, m_i16) = solve_mode(true);

        // ① 記憶體砍半(i16 = f32 的 ~50%)
        let mem_ratio = m_i16 as f64 / m_f32 as f64;
        assert!(
            (0.45..=0.55).contains(&mem_ratio),
            "int16 記憶體應 ~50%:{m_i16}/{m_f32} = {mem_ratio:.3}"
        );

        // ② EV 對 f32 容差內(ΔEV < 0.05 籌碼)+ 零和
        assert!(
            (ev_i16[0] - ev_f32[0]).abs() < 0.05,
            "ΔEV_OOP f32={} int16={}",
            ev_f32[0],
            ev_i16[0]
        );
        assert!(
            (ev_i16[0] + ev_i16[1]).abs() < 0.05,
            "int16 EV 應零和:{}+{}",
            ev_i16[0],
            ev_i16[1]
        );

        // ③ root 策略偏差 < T-aware worst-case 界 max(5e-3, (2/3)·T·2⁻¹⁵)
        let sigma_bound = (2.0 / 3.0 * T as f32 / 32768.0).max(5e-3);
        let sdev = s_f32
            .iter()
            .zip(&s_i16)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(sdev < sigma_bound, "max|Δσ_root|={sdev} 應 < {sigma_bound}");

        // ④ int16 仍收斂到有效解(exploitability 小;不要求嚴格 ≤ f32,因量化地板)
        assert!(
            (0.0..0.5).contains(&e_i16),
            "int16 exploitability={e_i16} 應收斂"
        );
        eprintln!(
            "int16 vs f32(T={T}):expl {e_f32:.5}→{e_i16:.5}  ΔEV={:.5}  σdev={sdev:.5}  mem {:.0}%",
            (ev_i16[0] - ev_f32[0]).abs(),
            100.0 * mem_ratio
        );
    }

    // ── M1-X2:flop-initial 單花翻牌(觸發 turn-deal + river 同構)對 oracle 交叉驗收 ──
    // 既有 e3(彩虹 Qh8d3c)不觸發 turn 同構;本 gate 用單花 hearts flop + 花色對稱範圍,
    // turn-deal chance 由 49 縮為 23 子(diamonds/spades 同構於 clubs)→ 同時驗 turn-deal + river 同構。
    // Ground truth 由 `_refs/postflop-solver/examples/slab_x2_mono_flop.rs`(flop-initial,1000 迭代,oracle 同構開)。
    // 重現:$env:RUSTFLAGS="-A dangerous_implicit_autorefs";
    //   cargo run --release --no-default-features --features rayon `
    //     --example slab_x2_mono_flop --manifest-path C:\pokersolver\_refs\postflop-solver\Cargo.toml
    // oracle:EXPLOITABILITY 0.002175 / EV_OOP -1.240092 / IP 1.240091 / NUM 22/22
    //   / ROOT [Check,Bet(45)] / FREQ 0.864099 0.135901
    // 跑:cargo test -p slab-cfr --release -- --ignored x2_oracle_mono_flop
    #[test]
    #[ignore = "heavy: flop-initial 2 層 chance(同構後 23×river),1000 迭代;以 --release -- --ignored 跑"]
    fn x2_oracle_mono_flop_cross_validation() {
        const ORACLE_EV_OOP: f32 = -1.240092;
        const ORACLE_EV_IP: f32 = 1.240091;
        const ORACLE_FREQ: [f32; 2] = [0.864099, 0.135901];
        let pot = 60.0f32;
        let tol = pot * 0.005;

        let mut game =
            SlabGame::new(make_mono_flop_card_config(), make_mono_flop_action_tree()).unwrap();

        // 同構生效硬證據:turn-deal chance(turn=None)代表子 = 23
        //(單花 hearts flop → diamonds/spades 同構於 clubs,消去 26 張;無同構為 49)。
        let turn_deal = game
            .node_arena
            .iter()
            .find(|n| n.is_chance() && n.turn.is_none())
            .expect("flop-init 應有 turn-deal chance 節點");
        assert_eq!(
            turn_deal.num_actions, 23,
            "turn-deal 同構後代表子應為 23(無同構為 49),got {}",
            turn_deal.num_actions
        );
        assert_eq!(
            game.isomorphism_card_turn.len(),
            26,
            "turn-deal 應消去 26 張(diamonds+spades);診斷用",
        );

        let expl = game.solve(1000, 0.0);

        assert_eq!(game.num_private_hands(0), 22, "OOP 手牌數");
        assert_eq!(game.num_private_hands(1), 22, "IP 手牌數");
        assert!(expl < tol, "mono-flop exploitability={expl} 應 < {tol}");

        // 賽局價值對 oracle(差 < pot×0.005)且零和
        let ev = game.current_ev();
        assert!(
            (ev[0] - ORACLE_EV_OOP).abs() < tol,
            "OOP EV slab={} oracle={ORACLE_EV_OOP}",
            ev[0]
        );
        assert!(
            (ev[1] - ORACLE_EV_IP).abs() < tol,
            "IP EV slab={} oracle={ORACLE_EV_IP}",
            ev[1]
        );
        assert!(
            (ev[0] + ev[1]).abs() < 0.05,
            "EV 應零和,got {}+{}",
            ev[0],
            ev[1]
        );

        // root 動作集 [Check, Bet(45)](pot 60 × 75%)
        let children = game.node_arena[game.root_index].children.clone();
        let actions: Vec<Action> = children.map(|c| game.node_arena[c].prev_action).collect();
        assert_eq!(actions.len(), 2, "root 動作數,got {actions:?}");
        assert!(
            matches!(actions[0], Action::Check),
            "action0={:?}",
            actions[0]
        );
        assert!(
            matches!(actions[1], Action::Bet(45)),
            "action1={:?}",
            actions[1]
        );

        // root 動作頻率(混合)對 oracle 差 < 2%
        let num_hands = game.num_private_hands(0);
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            let freq = (s / wsum) as f32;
            assert!(
                (freq - oracle_f).abs() < 0.02,
                "action {a} freq slab={freq} oracle={oracle_f}"
            );
        }
    }

    // ── M4-3:interpreter 同構導覽(導覽穿過消去 turn 牌)對 oracle 交叉驗收 ──────────
    // Ground truth 由 `_refs/postflop-solver/examples/slab_m4_3_iso_navigation.rs`(同一 mono-flop spot,
    // 1000 迭代)產出。重現指令(2026-06-06):
    //   $env:RUSTFLAGS="-A dangerous_implicit_autorefs"
    //   cargo run --release --no-default-features --features rayon `
    //     --example slab_m4_3_iso_navigation --manifest-path C:\pokersolver\_refs\postflop-solver\Cargo.toml
    // 導覽:OOP Check(0)→ IP Check(0)→ turn-deal play **2d(card index 1,diamonds 同構消去)**
    //   → 觸發 turn_swap=Some(1)/turn_swapped_suit=Some((1,0))。觸發全部 M4-3 非-bunching swap 路徑:
    //   play() iso 轉換、assign_zero_weights、expected_values_detail 的 row apply_interp_swap(reverse=false)、
    //   cfvalues_ip 讀取(post-chance)、終端 cfreach apply_interp_swap(reverse=true)。摘要=(reach 加權均,3 樣本)。
    #[test]
    #[ignore = "heavy: flop-initial 2 層 chance + 同構,1000 迭代;以 --release -- --ignored 跑"]
    fn m4_3_oracle_iso_navigation_cross_validation() {
        const PT_EV_OOP: (f64, f32, f32, f32) = (28.622881, 2.798174, 17.496256, 77.022781);
        const PT_EV_IP: (f64, f32, f32, f32) = (31.911698, 3.187094, 22.995968, 77.687195);
        const PT_EQ_OOP: (f64, f32, f32, f32) = (0.501395, 0.202401, 0.490890, 0.957671);
        const PT_EQ_IP: (f64, f32, f32, f32) = (0.508703, 0.198062, 0.504650, 0.959064);
        // post-river(導覽穿過消去 river 2s → river_swap):
        const PR_EV_OOP: (f64, f32, f32, f32) = (28.062230, 2.043365, 26.206680, 73.752693);
        const PR_EV_IP: (f64, f32, f32, f32) = (30.899586, 2.136967, 30.248489, 76.857368);
        const PR_EQ_OOP: (f64, f32, f32, f32) = (0.494098, 0.168111, 0.602561, 0.982090);
        const PR_EQ_IP: (f64, f32, f32, f32) = (0.503120, 0.161023, 0.614000, 0.986153);
        // showdown 終端(turn+river 雙 swap,測終端 cfreach apply_interp_swap reverse=true):
        const SD_EV_OOP: (f64, f32, f32, f32) = (33.402543, 5.513653, 58.583370, 60.0);
        const SD_EV_IP: (f64, f32, f32, f32) = (24.091060, 3.696211, 47.796768, 0.0);
        const EV_TOL: f64 = 1.0; // 籌碼(swap 排列錯 → 差 10s;寬容 2 層 chance f32 reduction 序)
        const EQ_TOL: f64 = 0.01;

        let mut game =
            SlabGame::new(make_mono_flop_card_config(), make_mono_flop_action_tree()).unwrap();
        // 同構生效硬證據:turn-deal 代表子 23、消去 26。
        assert_eq!(game.isomorphism_card_turn.len(), 26, "turn 應消去 26 張");
        game.solve(1000, 0.0); // 末尾 finalize → 存 cfvalues + cfvalues_ip
        assert_eq!(game.num_private_hands(0), 22);
        assert_eq!(game.num_private_hands(1), 22);

        let summ = |vals: &[f32], w: &[f32]| -> (f64, f32, f32, f32) {
            let wsum: f64 = w.iter().map(|&x| x as f64).sum();
            let wmean = if wsum > 0.0 {
                vals.iter()
                    .zip(w.iter())
                    .map(|(&v, &x)| v as f64 * x as f64)
                    .sum::<f64>()
                    / wsum
            } else {
                0.0
            };
            let n = vals.len();
            (wmean, vals[0], vals[n / 2], vals[n - 1])
        };
        let chk = |tag: &str, got: (f64, f32, f32, f32), exp: (f64, f32, f32, f32), tol: f64| {
            assert!(
                (got.0 - exp.0).abs() < tol,
                "{tag} wmean slab={} oracle={}",
                got.0,
                exp.0
            );
            assert!(
                (got.1 as f64 - exp.1 as f64).abs() < tol,
                "{tag} v0 slab={} oracle={}",
                got.1,
                exp.1
            );
            assert!(
                (got.2 as f64 - exp.2 as f64).abs() < tol,
                "{tag} vmid slab={} oracle={}",
                got.2,
                exp.2
            );
            assert!(
                (got.3 as f64 - exp.3 as f64).abs() < tol,
                "{tag} vlast slab={} oracle={}",
                got.3,
                exp.3
            );
        };

        // ── 導覽:OOP Check → IP Check → turn 2d(index 1,消去牌)──
        game.back_to_root();
        game.play(0); // OOP Check
        game.play(0); // IP Check
        game.play(1); // turn = 2d(card index 1,diamonds 同構消去 → turn_swap)

        // 導覽狀態硬證據:turn_swap 觸發、board 含 actual 牌 2d(index 1)。
        assert_eq!(
            game.turn_swap,
            Some(1),
            "2d(diamonds)應觸發 turn_swap=Some(1)"
        );
        assert_eq!(game.turn_swapped_suit, Some((1, 0)), "diamonds→clubs swap");
        let board = game.current_board();
        assert_eq!(board.len(), 4, "post-turn board 應 4 張,got {board:?}");
        assert!(
            board.contains(&1),
            "board 應含 actual turn 2d(index 1),got {board:?}"
        );
        assert_eq!(game.current_player(), 0, "post-turn 應 OOP 行動");
        let pt_actions = game.available_actions();
        assert_eq!(
            pt_actions.len(),
            2,
            "post-turn 應 [Check,Bet],got {pt_actions:?}"
        );

        game.cache_normalized_weights();
        let w_oop = game.interp_weights[0].clone();
        let w_ip = game.interp_weights[1].clone();
        chk(
            "PT_EV_OOP",
            summ(&game.expected_values(0), &w_oop),
            PT_EV_OOP,
            EV_TOL,
        );
        chk(
            "PT_EV_IP",
            summ(&game.expected_values(1), &w_ip),
            PT_EV_IP,
            EV_TOL,
        ); // cfvalues_ip + swap
        chk(
            "PT_EQ_OOP",
            summ(&game.equity(0), &w_oop),
            PT_EQ_OOP,
            EQ_TOL,
        );
        chk("PT_EQ_IP", summ(&game.equity(1), &w_ip), PT_EQ_IP, EQ_TOL);

        // ── 續導覽穿過 river:OOP Check → IP Check → river 2s(card index 3,spades 同構消去 → river_swap)──
        game.play(0); // OOP Check (post-turn)
        game.play(0); // IP Check
        game.play(3); // river = 2s(card index 3,spades 消去 → river_swap)
        assert!(
            game.river_swap.is_some(),
            "2s(spades 消去)應觸發 river_swap"
        );
        let pr_board = game.current_board();
        assert_eq!(
            pr_board.len(),
            5,
            "post-river board 應 5 張,got {pr_board:?}"
        );
        assert!(
            pr_board.contains(&3),
            "board 應含 actual river 2s(index 3),got {pr_board:?}"
        );
        assert_eq!(game.current_player(), 0, "post-river 應 OOP 行動");
        game.cache_normalized_weights();
        let rw_oop = game.interp_weights[0].clone();
        let rw_ip = game.interp_weights[1].clone();
        chk(
            "PR_EV_OOP",
            summ(&game.expected_values(0), &rw_oop),
            PR_EV_OOP,
            EV_TOL,
        );
        chk(
            "PR_EV_IP",
            summ(&game.expected_values(1), &rw_ip),
            PR_EV_IP,
            EV_TOL,
        );
        chk(
            "PR_EQ_OOP",
            summ(&game.equity(0), &rw_oop),
            PR_EQ_OOP,
            EQ_TOL,
        );
        chk("PR_EQ_IP", summ(&game.equity(1), &rw_ip), PR_EQ_IP, EQ_TOL);

        // ── 續導覽到 showdown 終端:OOP Check → IP Check(測終端 showdown evaluate + cfreach apply_interp_swap
        //    reverse=true,turn+river 雙 swap)──
        game.play(0); // OOP Check (post-river)
        game.play(0); // IP Check → showdown 終端
        assert!(
            game.is_terminal_node(),
            "river check-check 應為 showdown 終端"
        );
        game.cache_normalized_weights();
        let sw_oop = game.interp_weights[0].clone();
        let sw_ip = game.interp_weights[1].clone();
        chk(
            "SD_EV_OOP",
            summ(&game.expected_values(0), &sw_oop),
            SD_EV_OOP,
            EV_TOL,
        );
        chk(
            "SD_EV_IP",
            summ(&game.expected_values(1), &sw_ip),
            SD_EV_IP,
            EV_TOL,
        );
    }

    // ── M4-3b:同構 + **bunching** 導覽對 oracle 交叉驗收 ──────────────────────────
    // Ground truth 由 `_refs/postflop-solver/examples/slab_m4_3b_bunching_iso.rs`(同 mono-flop spot
    // + 1 家蓋牌 FOLD_RANGE,1000 迭代)產出。重現指令(2026-06-06):
    //   $env:RUSTFLAGS="-A dangerous_implicit_autorefs"
    //   cargo run --release --no-default-features --features rayon `
    //     --example slab_m4_3b_bunching_iso --manifest-path C:\pokersolver\_refs\postflop-solver\Cargo.toml
    // 觸發 M4-3b bunching swap 全路徑:cache_normalized_weights bunching swap、equity_internal_bunching
    //   opp swap + equity 結果 swap、assign_zero_weights bunching(導覽穿過 iso turn/river deal)。
    // 對照 M4-3 非-bunching(PT_EV_OOP 28.62)→ bunching 改變值(29.87)= 非退化。
    #[test]
    #[ignore = "heavy: bunching process C(49,6) + flop-init 2 層 chance 同構,1000 迭代;--release -- --ignored"]
    fn m4_3b_oracle_bunching_iso_cross_validation() {
        const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        const PT_EV_OOP: (f64, f32, f32, f32) = (29.865256, 3.040235, 19.225815, 77.820953);
        const PT_EV_IP: (f64, f32, f32, f32) = (32.368388, 3.323778, 24.541712, 77.406754);
        const PT_EQ_OOP: (f64, f32, f32, f32) = (0.513184, 0.202548, 0.517333, 0.960930);
        const PT_EQ_IP: (f64, f32, f32, f32) = (0.512103, 0.195024, 0.522175, 0.961058);
        const PR_EV_OOP: (f64, f32, f32, f32) = (30.416134, 2.625018, 30.223404, 73.841331);
        const PR_EV_IP: (f64, f32, f32, f32) = (30.645498, 2.287262, 31.726534, 76.570709);
        const PR_EQ_OOP: (f64, f32, f32, f32) = (0.514897, 0.166754, 0.650739, 0.987344);
        const PR_EQ_IP: (f64, f32, f32, f32) = (0.504322, 0.166079, 0.628877, 0.987833);
        const EV_TOL: f64 = 1.0;
        const EQ_TOL: f64 = 0.01;

        let mut game =
            SlabGame::new(make_mono_flop_card_config(), make_mono_flop_action_tree()).unwrap();
        let mut data =
            slab_bunching::BunchingData::new(&[FOLD_RANGE.parse().unwrap()], game.card_config.flop)
                .unwrap();
        data.process();
        game.set_bunching_effect(&data).unwrap();
        assert!(game.bunching_num_dead_cards > 0, "應啟用 bunching");
        assert_eq!(
            game.isomorphism_card_turn.len(),
            26,
            "turn 應消去 26 張(同構)"
        );
        game.solve(1000, 0.0);

        let summ = |vals: &[f32], w: &[f32]| -> (f64, f32, f32, f32) {
            let wsum: f64 = w.iter().map(|&x| x as f64).sum();
            let wmean = if wsum > 0.0 {
                vals.iter()
                    .zip(w.iter())
                    .map(|(&v, &x)| v as f64 * x as f64)
                    .sum::<f64>()
                    / wsum
            } else {
                0.0
            };
            let n = vals.len();
            (wmean, vals[0], vals[n / 2], vals[n - 1])
        };
        let chk = |tag: &str, got: (f64, f32, f32, f32), exp: (f64, f32, f32, f32), tol: f64| {
            assert!(
                (got.0 - exp.0).abs() < tol,
                "{tag} wmean slab={} oracle={}",
                got.0,
                exp.0
            );
            assert!(
                (got.1 as f64 - exp.1 as f64).abs() < tol,
                "{tag} v0 slab={} oracle={}",
                got.1,
                exp.1
            );
            assert!(
                (got.2 as f64 - exp.2 as f64).abs() < tol,
                "{tag} vmid slab={} oracle={}",
                got.2,
                exp.2
            );
            assert!(
                (got.3 as f64 - exp.3 as f64).abs() < tol,
                "{tag} vlast slab={} oracle={}",
                got.3,
                exp.3
            );
        };

        // ── 導覽穿過 iso turn 2d ──
        game.back_to_root();
        game.play(0); // OOP Check
        game.play(0); // IP Check
        game.play(1); // turn 2d(diamonds 消去 → turn_swap)
        assert_eq!(game.turn_swap, Some(1), "2d 應觸發 turn_swap");
        assert_eq!(game.current_player(), 0);
        game.cache_normalized_weights();
        let w0 = game.interp_weights[0].clone();
        let w1 = game.interp_weights[1].clone();
        chk(
            "PT_EV_OOP",
            summ(&game.expected_values(0), &w0),
            PT_EV_OOP,
            EV_TOL,
        );
        chk(
            "PT_EV_IP",
            summ(&game.expected_values(1), &w1),
            PT_EV_IP,
            EV_TOL,
        );
        chk("PT_EQ_OOP", summ(&game.equity(0), &w0), PT_EQ_OOP, EQ_TOL);
        chk("PT_EQ_IP", summ(&game.equity(1), &w1), PT_EQ_IP, EQ_TOL);

        // ── 續導覽穿過 iso river 2s ──
        game.play(0); // OOP Check
        game.play(0); // IP Check
        game.play(3); // river 2s(spades 消去 → river_swap)
        assert!(game.river_swap.is_some(), "2s 應觸發 river_swap");
        game.cache_normalized_weights();
        let rw0 = game.interp_weights[0].clone();
        let rw1 = game.interp_weights[1].clone();
        chk(
            "PR_EV_OOP",
            summ(&game.expected_values(0), &rw0),
            PR_EV_OOP,
            EV_TOL,
        );
        chk(
            "PR_EV_IP",
            summ(&game.expected_values(1), &rw1),
            PR_EV_IP,
            EV_TOL,
        );
        chk("PR_EQ_OOP", summ(&game.equity(0), &rw0), PR_EQ_OOP, EQ_TOL);
        chk("PR_EQ_IP", summ(&game.equity(1), &rw1), PR_EQ_IP, EQ_TOL);
    }

    fn make_mono_flop_card_config() -> CardConfig {
        // 單花 hearts flop Th8h5h + 花色對稱範圍 "AA,KK,QQ,AKs"(觸發 turn-deal + river 同構)。
        let th = Card::new(Rank::Ten, Suit::Hearts);
        let eight_h = Card::new(Rank::Eight, Suit::Hearts);
        let five_h = Card::new(Rank::Five, Suit::Hearts);
        let r: Range = "AA,KK,QQ,AKs".parse().unwrap();
        CardConfig {
            range: [r, r],
            flop: [th, eight_h, five_h],
            turn: None,
            river: None,
        }
    }

    fn make_mono_flop_action_tree() -> ActionTree {
        let bet_sizes = BetSizeOptions::try_from(("75%", "")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::Flop,
            starting_pot: 60,
            effective_stack: 200,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            turn_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            river_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 0.0,
            force_allin_threshold: 0.0,
            merging_threshold: 0.1,
        };
        ActionTree::new(config).unwrap()
    }

    // ── M1-X2:turn-initial 觸發 river-deal 同構 對 oracle 交叉驗收 ──
    // 孤立驗 river-deal 同構(`chance_iso` 的 Some(turn) 分支 + `isomorphism_swap_river[turn 花色]`):
    // 單花 hearts flop Th8h5h + hearts turn 2h + 對稱範圍 → turn 後 c/d/s rankset 皆空且同構 →
    // diamonds/spades 同構於 clubs,river-deal chance 48→22。
    // Ground truth:`_refs/postflop-solver/examples/slab_x2_turn_river_iso.rs`(turn-init,1000 迭代,oracle 同構開)。
    // 重現:$env:RUSTFLAGS="-A dangerous_implicit_autorefs";
    //   cargo run --release --no-default-features --features rayon `
    //     --example slab_x2_turn_river_iso --manifest-path C:\pokersolver\_refs\postflop-solver\Cargo.toml
    // oracle:EXPLOITABILITY 0.001103 / EV_OOP -2.109493 / IP 2.109494 / NUM 22/22 / ROOT [Check,Bet(45)] / FREQ 0.959873 0.040127
    // 跑:cargo test -p slab-cfr --release -- --ignored x2_oracle_turn_river_iso
    #[test]
    #[ignore = "heavy: turn-initial river-deal(同構後 22 子),1000 迭代;以 --release -- --ignored 跑"]
    fn x2_oracle_turn_river_iso_cross_validation() {
        const ORACLE_EV_OOP: f32 = -2.109493;
        const ORACLE_EV_IP: f32 = 2.109494;
        const ORACLE_FREQ: [f32; 2] = [0.959873, 0.040127];
        let pot = 60.0f32;
        let tol = pot * 0.005;

        let mut game =
            SlabGame::new(make_turn_iso_card_config(), make_turn_iso_action_tree()).unwrap();

        // river-deal 同構生效硬證據:
        // ① 所有 chance 節點(turn=Some(2h),river-deal)代表子 = 22(turn 後 c/d/s 同構 → 消去 d+s=26;無同構為 48)。
        let river_deal = game
            .node_arena
            .iter()
            .find(|n| n.is_chance())
            .expect("turn-init 應有 river-deal chance 節點");
        assert!(
            river_deal.turn.is_some(),
            "turn-init 的 chance 應為 river-deal(turn=Some)"
        );
        assert_eq!(
            river_deal.num_actions, 22,
            "river-deal 同構後代表子應為 22(無同構為 48),got {}",
            river_deal.num_actions
        );
        // ② turn 花色 hearts(2)的 swap_river 對被消去花色 diamonds(1)/spades(3) 非空(river-deal swap 路徑已建)。
        assert!(
            !game.isomorphism_swap_river[2][1]
                .iter()
                .all(|v| v.is_empty()),
            "isomorphism_swap_river[hearts][diamonds] 應非空"
        );
        assert!(
            !game.isomorphism_swap_river[2][3]
                .iter()
                .all(|v| v.is_empty()),
            "isomorphism_swap_river[hearts][spades] 應非空"
        );

        let expl = game.solve(1000, 0.0);

        assert_eq!(game.num_private_hands(0), 22, "OOP 手牌數");
        assert_eq!(game.num_private_hands(1), 22, "IP 手牌數");
        assert!(
            expl < tol,
            "turn-river-iso exploitability={expl} 應 < {tol}"
        );

        // 賽局價值對 oracle(差 < pot×0.005)且零和
        let ev = game.current_ev();
        assert!(
            (ev[0] - ORACLE_EV_OOP).abs() < tol,
            "OOP EV slab={} oracle={ORACLE_EV_OOP}",
            ev[0]
        );
        assert!(
            (ev[1] - ORACLE_EV_IP).abs() < tol,
            "IP EV slab={} oracle={ORACLE_EV_IP}",
            ev[1]
        );
        assert!(
            (ev[0] + ev[1]).abs() < 0.05,
            "EV 應零和,got {}+{}",
            ev[0],
            ev[1]
        );

        // root 動作集 [Check, Bet(45)] + 頻率對 oracle 差 < 2%
        let children = game.node_arena[game.root_index].children.clone();
        let actions: Vec<Action> = children.map(|c| game.node_arena[c].prev_action).collect();
        assert_eq!(actions.len(), 2, "root 動作數,got {actions:?}");
        assert!(
            matches!(actions[0], Action::Check),
            "action0={:?}",
            actions[0]
        );
        assert!(
            matches!(actions[1], Action::Bet(45)),
            "action1={:?}",
            actions[1]
        );

        let num_hands = game.num_private_hands(0);
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            let freq = (s / wsum) as f32;
            assert!(
                (freq - oracle_f).abs() < 0.02,
                "action {a} freq slab={freq} oracle={oracle_f}"
            );
        }
    }

    fn make_turn_iso_card_config() -> CardConfig {
        // 單花 hearts flop Th8h5h + hearts turn 2h(turn-init)+ 對稱範圍 → river-deal 同構。
        let th = Card::new(Rank::Ten, Suit::Hearts);
        let eight_h = Card::new(Rank::Eight, Suit::Hearts);
        let five_h = Card::new(Rank::Five, Suit::Hearts);
        let two_h = Card::new(Rank::Two, Suit::Hearts);
        let r: Range = "AA,KK,QQ,AKs".parse().unwrap();
        CardConfig {
            range: [r, r],
            flop: [th, eight_h, five_h],
            turn: Some(two_h),
            river: None,
        }
    }

    fn make_turn_iso_action_tree() -> ActionTree {
        let bet_sizes = BetSizeOptions::try_from(("75%", "")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::Turn,
            starting_pot: 60,
            effective_stack: 200,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            turn_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            river_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 0.0,
            force_allin_threshold: 0.0,
            merging_threshold: 0.1,
        };
        ActionTree::new(config).unwrap()
    }

    // ── M1-F E2:turn-initial 對 oracle 交叉驗收(heavy:48× river-fanout → #[ignore])──
    // Ground truth 由 `_refs/postflop-solver/examples/slab_e2_turn.rs`(turn-initial,2000 迭代)。
    // 重現:$env:RUSTFLAGS="-A dangerous_implicit_autorefs";
    //   cargo run --release --no-default-features --features rayon `
    //     --example slab_e2_turn --manifest-path C:\pokersolver\_refs\postflop-solver\Cargo.toml
    // oracle:EXPLOITABILITY 0.012055 / CURRENT_EV_OOP -8.038669 / IP 8.038669
    //   / NUM 167/250 / ROOT [Check,Bet(120),Bet(216),AllIn(900)] / FREQ 0.963710 0.036289 0 0
    // 實測 slab(2000 迭代):賽局價值 -8.038568(差 ≈1e-4)、freq 0.9639/0.0361(差 ≈2e-4)。
    // 非 bit-exact(48-river chance 加總序略異),但賽局價值吻合 → chance fanout / chance_factor=44
    // / turn-fold valid_indices_turn / 全 river 表 全部正確。
    // 跑:cargo test -p slab-cfr --release -- --ignored e2_oracle_turn
    #[test]
    #[ignore = "heavy: 48× river-fanout tree, 2000 迭代;以 --release -- --ignored 跑"]
    fn e2_oracle_turn_cross_validation() {
        const ORACLE_EV_OOP: f32 = -8.038669;
        const ORACLE_EV_IP: f32 = 8.038669;
        const ORACLE_FREQ: [f32; 4] = [0.963710, 0.036289, 0.0, 0.0];
        let pot = 200.0f32;
        let tol = pot * 0.005;

        let mut game = SlabGame::new(make_turn_card_config(), make_turn_action_tree()).unwrap();
        let expl = game.solve(2000, 0.0);

        assert_eq!(game.num_private_hands(0), 167, "OOP 手牌數");
        assert_eq!(game.num_private_hands(1), 250, "IP 手牌數");
        assert!(expl < tol, "turn exploitability={expl} 應 < {tol}");

        // 賽局價值對 oracle(差 < pot×0.005)且零和
        let ev = game.current_ev();
        assert!(
            (ev[0] - ORACLE_EV_OOP).abs() < tol,
            "OOP EV slab={} oracle={ORACLE_EV_OOP}",
            ev[0]
        );
        assert!(
            (ev[1] - ORACLE_EV_IP).abs() < tol,
            "IP EV slab={} oracle={ORACLE_EV_IP}",
            ev[1]
        );
        assert!(
            (ev[0] + ev[1]).abs() < 0.05,
            "EV 應零和,got {}+{}",
            ev[0],
            ev[1]
        );

        // root 動作集 [Check, Bet(120), Bet(216), AllIn(900)]
        let children = game.node_arena[game.root_index].children.clone();
        let actions: Vec<Action> = children.map(|c| game.node_arena[c].prev_action).collect();
        assert_eq!(actions.len(), 4, "root 動作數,got {actions:?}");
        assert!(
            matches!(actions[0], Action::Check),
            "action0={:?}",
            actions[0]
        );
        assert!(
            matches!(actions[1], Action::Bet(120)),
            "action1={:?}",
            actions[1]
        );
        assert!(
            matches!(actions[2], Action::Bet(216)),
            "action2={:?}",
            actions[2]
        );
        assert!(
            matches!(actions[3], Action::AllIn(900)),
            "action3={:?}",
            actions[3]
        );

        // root 動作頻率對 oracle 差 < 2%
        let num_hands = game.num_private_hands(0);
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            let freq = (s / wsum) as f32;
            assert!(
                (freq - oracle_f).abs() < 0.02,
                "action {a} freq slab={freq} oracle={oracle_f}"
            );
        }
    }

    // ── private_cards 非空且不含與 board 衝突手牌 ────────────────────────────
    #[test]
    fn private_cards_nonempty_and_no_board_conflict() {
        let card_config = make_river_card_config();
        let action_tree = make_river_action_tree();
        let game = SlabGame::new(card_config.clone(), action_tree).unwrap();

        let board_mask: u64 = card_config
            .flop
            .iter()
            .fold(0u64, |m, c| m | (1 << c.index()))
            | (1u64 << card_config.turn.unwrap().index())
            | (1u64 << card_config.river.unwrap().index());

        for p in 0..2 {
            assert!(
                !game.private_cards[p].is_empty(),
                "private_cards[{p}] 不應為空"
            );
            for &(c1, c2) in &game.private_cards[p] {
                let hand_mask = (1u64 << c1.index()) | (1u64 << c2.index());
                assert_eq!(
                    hand_mask & board_mask,
                    0,
                    "hand ({c1:?},{c2:?}) 與 board 衝突"
                );
            }
        }
    }

    // ── num_combinations > 0 ────────────────────────────────────────────────
    #[test]
    fn num_combinations_positive() {
        let game = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        assert!(game.num_combinations > 0.0);
    }

    // ── node_arena 非空且 root num_actions 合理 ─────────────────────────────
    #[test]
    fn node_arena_nonempty_root_actions_reasonable() {
        let game = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        assert!(!game.node_arena.is_empty(), "node_arena 不應為空");
        let root = game.root();
        assert!(!root.is_terminal());
        assert!(!root.is_chance());
        // river-only root = OOP 首先行動,至少有 Check 與 Bet
        assert!(
            root.num_actions() >= 2,
            "root num_actions={} 太少",
            root.num_actions()
        );
    }

    // ── allocate_memory:玩家節點 strategy/regrets 長度正確 ─────────────────
    #[test]
    fn allocated_strategy_regrets_correct_size() {
        let game = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();

        for node in &game.node_arena {
            if node.is_terminal() || node.is_chance() {
                continue;
            }
            let player_id = node.player() & (PLAYER_MASK as usize);
            let expected = node.num_actions * game.num_private_hands(player_id);
            assert_eq!(
                node.strategy.len(),
                expected,
                "strategy 長度應={expected},實際={}",
                node.strategy.len()
            );
            assert_eq!(
                node.regrets.len(),
                expected,
                "regrets 長度應={expected},實際={}",
                node.regrets.len()
            );
        }
    }

    #[test]
    fn new_from_history_preserves_true_subgame_state_and_weights() {
        let history = [Action::Bet(120)];
        let full = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        let expected_idx = full.node_arena[full.root_index]
            .children
            .clone()
            .find(|&idx| full.node_arena[idx].prev_action == history[0])
            .expect("river root 應有 Bet(120)");
        let expected = &full.node_arena[expected_idx];
        let expected_player = expected.player;
        let expected_amount = expected.amount;
        let expected_actions = expected.num_actions;

        let mut sub = SlabGame::new_from_history(
            make_river_card_config(),
            make_river_action_tree(),
            &history,
        )
        .unwrap();
        let root = &sub.node_arena[sub.root_index];
        assert_eq!(sub.action_root.history(), &history);
        assert_eq!(root.player, expected_player, "下游根行動者須相同");
        assert_eq!(root.amount, expected_amount, "下游根累積下注額須相同");
        assert_eq!(root.num_actions, expected_actions, "下游根可用動作須相同");
        assert!(
            sub.node_arena.len() < full.node_arena.len(),
            "子樹應小於完整樹"
        );
        assert_eq!(sub.root_bet_amount, sub.action_root.total_bet_amount());
        sub.back_to_root();
        assert_eq!(sub.total_bet_amount(), sub.root_bet_amount);

        let mut full_nav =
            SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
        full_nav.back_to_root();
        let bet_idx = full_nav
            .available_actions()
            .iter()
            .position(|&action| action == history[0])
            .expect("完整樹須可導覽至 Bet(120)");
        full_nav.play(bet_idx);
        let raise_idx = full_nav
            .available_actions()
            .iter()
            .position(|&action| action == Action::Raise(300))
            .expect("IP 須可 Raise(300)");
        full_nav.play(raise_idx);
        sub.back_to_root();
        let sub_raise_idx = sub
            .available_actions()
            .iter()
            .position(|&action| action == Action::Raise(300))
            .expect("子賽局 IP 須可 Raise(300)");
        sub.play(sub_raise_idx);
        assert_eq!(
            sub.total_bet_amount(),
            full_nav.total_bet_amount(),
            "子賽局導覽後的 raise 累積下注額須與完整樹一致"
        );

        let old_combinations = sub.num_combinations;
        let mut weights = sub.initial_weights.clone();
        for player_weights in &mut weights {
            for weight in player_weights {
                *weight *= 0.5;
            }
        }
        sub.set_initial_weights(weights).unwrap();
        assert!(
            (sub.num_combinations - old_combinations * 0.25).abs() <= old_combinations * 1e-6,
            "替換雙方 reach 後有效組合數須同步縮放"
        );
        sub.run_iterations(8);
        sub.finalize();
        assert!(
            sub.compute_exploitability().is_finite(),
            "下游子賽局應可正常求解"
        );
    }
}
