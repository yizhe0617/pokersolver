# slab-core — 引擎共用型別

> 上層導覽:[../../codemap.md](../../codemap.md) | 設計層:[Phase1-架構設計書.md §3](../../Phase1-架構設計書.md)
> 狀態:✅ **M1-A 完成**。被所有其他 crate 依賴的型別地基。

---

## 架構

**職責**:提供整個引擎共用、零依賴(僅 std)的撲克表示與引擎抽象 —— 牌/底牌/範圍/動作/賽局 trait/量化/spot。**不含演算法邏輯**(評估在 slab-eval、建樹在 slab-tree、求解在 slab-cfr)。

**設計要點**:
- **牌編碼鐵律**:`Card.index() = rank*4 + suit`(0..51),`rank = idx/4`、`suit = idx%4` —— 與 oracle postflop-solver **逐位元一致**,故所有對照(`combo_index`、`hand_strength`、bunching 索引)**無需轉換層**(已逐值驗 `combo_index_matches_oracle_formula`,駁回審查 H1 誤報)。
- **範圍以固定陣列**:`Range = [f32; 1326]`(取代 M0 HashMap),`combo_index(HoleCards)` 上三角定址,與 oracle `card_pair_to_index` 數學等價。
- **借用模型抽象(R5-H2/R7-RUST-2)**:`Game`/`GameNode` trait 不綁 raw pointer / RefCell;`GameNode::play()` 回傳 **arena index(usize)** 而非智慧指標,讓實作端(slab-cfr SlabGame)以 arena+per-node storage 安全遍歷。壓縮相關方法給 default(`unreachable!`/`false`),M1 只走 f32 路徑、M1-X1 才填。

**資料流**:其他 crate `use slab_core::{...}`;範圍字串 → `Range::from_str` → `[f32;1326]`;`(turn,river)` → `combo_index` → 定址 slab-cfr 的 `hand_strength`/`valid_indices`。

---

## 模塊(`crates/slab-core/src/`)

| 檔案 | 公開 API | 說明 |
|------|---------|------|
| **lib.rs** | re-export 全部下列型別 | crate 入口;`pub mod` + `pub use`。含 6 個型別單元測試(card 往返、combo_index 雙射/對 oracle 公式、HoleCards 拒同牌、quant 往返、可建 HU spot)。 |
| **card.rs** | `Suit`(Clubs=0..Spades=3)、`Rank`(Two=0..Ace=12)、`Card`(u8)、`NUM_CARDS=52`;`Card::new/from_index/index/rank/suit`、`Display` | 單張牌與花色/點數;`index=rank*4+suit`。 |
| **hand.rs** | `HoleCards`(`{lo,hi}` 保證 `lo<hi`)、`new/cards/contains` | 兩張底牌(無序,內部排序便於組合索引)。 |
| **range.rs** | `NUM_COMBOS=1326`、`combo_index(HoleCards)`、`Range`(`[f32;1326]`)、`impl FromStr`、`new/set/get_weight/clear/raw_data/is_suit_symmetric/is_suit_isomorphic/index_to_hole/get_hands_weights/len/is_empty/iter/weight` | 手牌範圍。**FromStr = 手寫 token parser(零 regex)**:pair/suited/offsuit/4-char + `+`/`-`/`:weight` + 拒重複牌(near-verbatim port from oracle range.rs 解析語義)。`index_to_hole` 用閉式(card.rs:99-103);`get_hands_weights(board_mask)` 回不與 board 衝突的組合。**`is_suit_isomorphic(s1,s2)`(M1-X2)**:兩花色互換後權重不變(供 slab-cfr `CardConfig::isomorphism` 建花色等價類;有別於 `is_suit_symmetric` 的「全 4 花色對稱」)。 |
| **action.rs** | `Action{None,Fold,Check,Call,Bet(i32),Raise(i32),AllIn(i32),Chance(Card)}` | 後翻動作;金額 i32;derive `Ord`/`Default=None`(對齊 oracle action_tree.rs)。 |
| **game.rs** | `PLAYER_*` 常數(OOP=0,IP=1,CHANCE=2,MASK=3,CHANCE_FLAG=4,TERMINAL_FLAG=8,FOLD_FLAG=24)、`trait Game`、`trait GameNode`、`StrengthItem{strength:u16,index:u16}` | 賽局抽象 trait(near-verbatim port from oracle interface.rs;MutexLike→arena index)。`StrengthItem` 升冪排序供 showdown 2-pass。含 DummyGame 測試證 trait 可實作。 |
| **quant.rs** | `QuantScale(pub f32)`、`to_i16/to_f32` | int16 量化的數學工具。**注意(R7-ALGO-2)**:僅 encode/decode 工具,**非** per-node scale 儲存;M1-X1 壓縮須在節點加 per-node `scale`。 |
| **board.rs** | `Street`、`Board`、`new/street/cards` | 公共牌(flop/turn/river);依牌數判街道。 |
| **spot.rs** | `Bunching`(`fold_ranges`,≤4 家)、`new/is_active`;`Spot{board,oop_range,ip_range,starting_pot,effective_stack,bunching}` | 一個待解 HU 後翻局面;`bunching: Option`(M1 無、M2 有)。 |
| **suit_iso.rs** | `apply_suit_perm_card`、`invert_perm`、`perms4`、`suit_perm_to_canonical`、`hand_index_perm_from_combos` | **花色同構純函式**(只依賴 `Card`,**SlabGame-free**)。**Tier B M-B0 gate A**:原散在 `slab-cli::lib_suitmap`(binary crate + 需 `SlabGame`),上抽至此供函式庫 crate(slab-nn)復用。`hand_index_perm_from_combos(actual_combos, canonical_combos, σ)` = actual→canonical 手索引雙射(只吃 combo 清單)。`slab-cli::lib_suitmap` 改 re-export + 薄 `SlabGame` wrapper,既有同構 gate 逐位元不變。5 單元測試。 |

> 變更同步:本檔在 slab-core 公開 API 異動時更新「模塊」表與「架構」要點;對應 changelog 見 [README.md §11](../../README.md)(decisions log)。
