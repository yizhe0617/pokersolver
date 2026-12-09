//! Phase 1(river 全-CFR-on-GPU)FFI 邊界資料型別。**純資料、無 CUDA 呼叫**(no_cuda 下亦可用、可測)。
//!
//! `GpuNode` / `GpuStrengthItem` 為 `#[repr(C)]`,kernel 端 `.cu` 須定義**相同記憶體佈局**。
//! `GpuUploadData` 是 CPU 端把一個 **river-only** spot 攤平後的一次性上傳資料(單一 (turn,river) 牌對的
//! 靜態表 + 27 節點樹拓樸);後續 FFI 以指標+長度過界(見 S2)。

/// river/turn/flop 樹的單一節點拓樸(`#[repr(C)]`,FFI 與 kernel 共用)。
/// **欄位順序/型別須與 `cuda/river_cfr.cu::GpuNode` 完全一致**(repr(C) 佈局相同)。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuNode {
    /// 累積下注額;pot = `starting_pot + 2*amount`。
    pub amount: i32,
    /// 子節點起始 arena index(decision/chance 節點:`play(a) = children_start + a`)。
    pub children_start: u32,
    /// flat `d_strategy`/`d_regrets` 緩衝中此節點切片的起點(element offset);**終端/chance = u32::MAX**。
    pub strat_offset: u32,
    /// **P2**:此 chance 節點被消去同構牌在 flat `iso_rep`/`iso_card_suit`/`iso_perm` 的起點;非 chance = 0。
    pub iso_offset: u32,
    /// **P2**:此 chance 節點被消去同構牌數(= `refs.len()`);0 = 無同構 / 非 chance。
    pub iso_len: u16,
    /// 原始 `PLAYER_*` 旗標(含 TERMINAL/CHANCE/FOLD bit)。
    pub player: u8,
    /// 可用動作數(decision:動作數;chance:代表子數,可達 48)。
    pub num_actions: u8,
    /// 1 = 終端節點。
    pub is_terminal: u8,
    /// 1 = fold 終端(`PLAYER_FOLD_FLAG`);0 = showdown 或非終端。
    pub is_fold: u8,
    /// **P2**:1 = chance 節點(`PLAYER_CHANCE_FLAG`)。
    pub is_chance: u8,
    /// **P2**:chance factor(turn-deal=45 / river-deal=44;非 chance=0)。reach 下傳除以此。
    pub cf: u8,
    /// **P2**:節點所屬 turn 牌原始 index(0..51),`0xFF`=未發(flop 節點/turn-deal chance)。終端表選擇 + iso river dispatch。
    pub turn_card: u8,
    /// **P2**:節點所屬 river 牌原始 index(0..51),`0xFF`=未發。終端表選擇子。
    pub river_card: u8,
}

/// 排序後的手牌強度項(升冪 + 哨兵);對應 slab-core `StrengthItem`(`#[repr(C)]` 對齊上傳)。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuStrengthItem {
    pub strength: u16,
    pub index: u16,
}

/// river-only 全-CFR-on-GPU 的一次性上傳資料(CPU 端攤平;FFI 用切片/指標過界)。
#[derive(Clone, Debug, Default)]
pub struct GpuUploadData {
    /// 全節點拓樸(arena 順序;index 即 arena ID)。
    pub nodes: Vec<GpuNode>,
    pub num_decision: u32,
    pub num_terminal: u32,
    /// river-only 應為 0。
    pub num_chance: u32,
    /// `d_strategy`/`d_regrets` 長度(f32 元素數)= Σ_decision `num_actions * H_player`。
    pub strat_total_len: u32,
    /// `[OOP, IP]` 私手數。
    pub hand_counts: [u32; 2],
    pub starting_pot: i32,
    pub num_combinations: f32,
    pub root_index: u32,
    /// 每方私牌攤平 `(c1,c2)`:長度 `2*H`。
    pub private_cards: [Vec<u8>; 2],
    /// 每方初始範圍權重(reach 初值);長度 `H`。
    pub initial_weights: [Vec<f32>; 2],
    /// `same_hand_index`(fold 終端的「同手」項);長度 `H`。
    pub same_hand_index: [Vec<u16>; 2],
    /// river 牌對的有效手 index(fold 終端用)。
    pub valid_indices: [Vec<u16>; 2],
    /// river 牌對的升冪 strength(含哨兵;showdown 終端用)。
    pub strength: [Vec<GpuStrengthItem>; 2],

    // ── P2:chance + 花色同構(turn/flop;river-only 時全空、num_chance=0)──────────
    /// 跨所有 chance 節點串接:各被消去同構牌的**代表子 action index**(0..num_actions)。
    pub iso_rep: Vec<u16>,
    /// 同序:各被消去牌的花色(`card&3`;debug/assert 用,語義已折進 `iso_perm`)。
    pub iso_card_suit: Vec<u8>,
    /// **預解析 per-hand 置換**(取代 CPU 的就地 apply_swap → GPU gather 安全):
    /// 扁平 `[被消去牌 e][player p]` 區塊、每塊 stride = `iso_perm_stride`;
    /// `perm(e,p,h) = iso_perm[(e*2+p)*iso_perm_stride + h]`(= identity replay swap_table[suit][p])。
    pub iso_perm: Vec<u16>,
    /// `iso_perm` 每區塊行距(= `max(hand_counts)`;up-sweep 只讀 `[0,H_player)`)。
    pub iso_perm_stride: u32,

    // ── P2b/P3:per-board 終端表(統一三板態:river/turn/flop-initial)──
    // **river/showdown 終端依 (turn,river) pair index 選表**(`card_pair_to_index`,len 1326 → off len 1327);
    // **turn-fold 終端依 turn card(0..52)選表**(off len 53);**flop-fold 終端用單一 flop 表**(flop 固定)。
    // CSR:`*_off[i]..*_off[i+1]` 為第 i 個 board 的資料區間(無此 board → 區間長 0)。
    /// river/showdown 有效手 index(**CSR by (turn,river) pair index**;off len 1327),每方一份。
    pub term_valid_river: [Vec<u16>; 2],
    pub term_valid_river_off: [Vec<u32>; 2],
    /// river/showdown 升冪 strength(含哨兵;**CSR by (turn,river) pair index**;off len 1327),每方一份。
    pub term_strength_river: [Vec<GpuStrengthItem>; 2],
    pub term_strength_river_off: [Vec<u32>; 2],
    /// Stage1 static showdown buckets:per pair 52 card starts + 1 end offset.
    pub showdown_bucket_off: [Vec<u32>; 2],
    /// Stage1 static showdown buckets:original segment ranks,each item appears twice.
    pub showdown_bucket_rank: [Vec<u16>; 2],
    /// Stage3 static hero bounds: six u16 values per absolute river-strength CSR item.
    pub hero_bounds: [Vec<u16>; 2],
    /// turn-fold board 有效手 index(CSR by turn card;off len 53;showdown 不在 turn → 無 strength),每方一份。
    pub term_valid_turn: [Vec<u16>; 2],
    pub term_valid_turn_off: [Vec<u32>; 2],
    /// **P3**:flop-fold board 有效手 index(flop 固定 → 單一表、無 CSR;flop-initial 才非空),每方一份。
    pub term_valid_flop: [Vec<u16>; 2],

    // ── M2:bunching dense 終端(transposed arena;full-H 空間)。bunching off → enabled=false、全空 ───
    /// bunching 是否啟用(`bunching_num_dead_cards > 0`)。off → 走 incl-excl(位元同舊路徑)。
    pub bunching_enabled: bool,
    /// bunching 正規化分母(終端金額除數;取代 `num_combinations`)。off → 0.0。
    pub bunching_num_combinations: f64,
    /// per-board **transposed** arena,CSR by (turn,river) pair index(`bunch_arena_off` len 1327),每方一份。
    /// 段 = `valid_opp * valid_hero`(compact,Part 1),`arena_t[v*valid_hero + h]`。
    /// **寬範圍 Part 2:int16**(組合計數恆整數;反量化 scale=`bunch_arena_scale`。1 家蓋牌 max≤32767→scale=1 位元等同 f32)。
    pub bunch_arena: [Vec<i16>; 2],
    pub bunch_arena_off: [Vec<u32>; 2],
    /// per-board full-H by-hand 強度(= `bunching_strength[pair][player]`),CSR by pair(`bunch_strength_off` len 1327),每方一份。
    /// 段長 = `H_player`;0 = 阻擋/未評估哨兵(showdown sign 用)。**僅 showdown(river)用**;turn/flop-fold 無強度。
    pub bunch_strength: [Vec<u16>; 2],
    pub bunch_strength_off: [Vec<u32>; 2],
    // ── M2 Step 3:turn-fold / flop-fold bunching transposed arena(fold-only,無強度)──
    /// turn-fold transposed arena(int16,Part 2),CSR **by turn card**(`bunch_arena_turn_off` len 53),每方一份。
    pub bunch_arena_turn: [Vec<i16>; 2],
    pub bunch_arena_turn_off: [Vec<u32>; 2],
    /// flop-fold transposed arena(int16,Part 2),**單表**(flop 固定,無 off),每方一份。
    pub bunch_arena_flop: [Vec<i16>; 2],
    /// **寬範圍 Part 2:int16 反量化 scale**(per-player;river/turn/flop 各一)。`W_f32 ≈ i16 · scale`;
    /// `scale = if max≤32767 { 1.0 } else { max/32767 }`(scale=1 → 位元等同)。kernel 折進 per-terminal payoff/win-lose。
    pub bunch_arena_scale: [f32; 2],
    pub bunch_arena_turn_scale: [f32; 2],
    pub bunch_arena_flop_scale: [f32; 2],
}
