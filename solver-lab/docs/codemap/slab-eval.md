# slab-eval — 手牌強度評估

> 上層導覽:[../../codemap.md](../../codemap.md) | 授權:[NOTICES.md](../../NOTICES.md)
> 狀態:✅ **M1-A1 完成**。

---

## 架構

**職責**:給 ≤7 張牌算「牌力排序值」(`evaluate() -> u16`,高=強),供 slab-cfr 建 `hand_strength`(showdown 比強弱用)。

**設計要點**:
- **near-verbatim port** from postflop-solver `src/hand.rs` + `src/hand_table.rs`(AGPL-3.0,© 2022 Wataru Inariba)→ 法律上**構成 AGPL 衍生作品**(見 NOTICES;Robopoker 僅初期概念參考、非移植來源)。
- 演算法:位元法算 5 張最佳牌型的 raw 值(rankset / 各花色 rankset / count buckets + `find_straight` 含 wheel + `keep_n_msb`),再對 **4824 個已排序相異值的 `HAND_TABLE` 做 `binary_search`** 取排名。
- **介面相容 slab-core**:公開 `add_card` 收 `Card`(內部轉 `usize 0..51`);`Card.index()` 編碼與 oracle 一致 → 位元邏輯逐字照搬即正確。
- **正確性 gate**:窮舉全部 C(52,7)=133,784,560 手,九大牌型計數逐值符合 + 表全命中(release ~4s)。

---

## 模塊(`crates/slab-eval/src/`)

| 檔案 | 公開 API | 說明 |
|------|---------|------|
| **lib.rs** | `pub use hand::Hand` | crate 入口 + AGPL 衍生作品聲明。 |
| **hand.rs** | `Hand{cards:[usize;7],num_cards}`;`new/add_card(Card)/contains/evaluate()->u16` | 評估器;另有 `pub(crate) add_card_index(usize)`(熱路徑/測試)、私有 `evaluate_internal/keep_n_msb/find_straight`(逐字照搬 oracle hand.rs;本 crate hand.rs:19-144〔輔助 19-40 + evaluate_internal 44-144〕)。測試:`ranks_are_ordered_sanity`(每次跑)+ `#[ignore] test_all_hands`(133M 窮舉 gate,`cargo test -p slab-eval --release -- --ignored`)。 |
| **hand_table.rs** | `pub(crate) const HAND_TABLE: [i32; 4824]` | 7 張評估查表;**逐字複製** oracle `hand_table.rs:1-561`,未改一字。 |

> 變更同步:評估邏輯異動須回跑 133M gate;授權相關異動同步 NOTICES。
