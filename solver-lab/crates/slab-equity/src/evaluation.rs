//! 終端節點 equity 純函式(data-only;river 無 rake 路徑,M1-D)。
//!
//! 📌 near-verbatim port from postflop-solver `game/evaluation.rs:14-151`
//! (AGPL 衍生;見 `NOTICES.md`)。**安全版**:以索引存取取代 oracle 的 `get_unchecked`
//! (M1 正確核心先行;邊界檢查的效能在後續以 fixture profile 評估)。
//!
//! 由 `slab-cfr::SlabGame::evaluate` 抽欄位後呼叫(N-M5:純函式不吃 `&SlabGame`,避免
//! `slab-equity ↔ slab-cfr` 循環依賴)。`result` 由呼叫端**先歸零**。

use slab_core::{Card, StrengthItem};

/// FOLD 終端:以**包含-排除原理**算每手 hero 的反事實值(CFV)。
///
/// 📌 來源 `evaluation.rs:41-93`(無 rake)。
/// - `payoff`:此節點 hero 的單手賠付(對手棄牌 → `amount_win`;hero 棄牌 → `amount_lose`)。
/// - `cfreach`:對手到達機率,索引 = 對手私牌陣列。
/// - `player_cards`/`opponent_cards`:雙方私牌 `(c1,c2)`。
/// - `player_indices`/`opponent_indices`:不與 board 衝突的有效手牌索引。
/// - `same_hand_index`:hero 手牌 `i` 在「**對手陣列**」中相同 `(c1,c2)` 的索引(`u16::MAX`=無)
///   (R7-ALGO-4:讀對手 cfreach、用對手陣列空間的索引)。
pub fn terminal_fold(
    result: &mut [f32],
    payoff: f64,
    cfreach: &[f32],
    player_cards: &[(Card, Card)],
    opponent_cards: &[(Card, Card)],
    player_indices: &[u16],
    opponent_indices: &[u16],
    same_hand_index: &[u16],
) {
    let mut cfreach_sum = 0.0f64;
    // Card indices are 0..52. Padding to 64 lets the compiler eliminate
    // blocker bounds checks via & 63 without changing any valid card index.
    let mut cfreach_minus = [0.0f64; 64];

    // 📌 H4 前處理(evaluation.rs:58-69):一次掃描對手 cfreach,
    // 建好 cfreach_sum 與各牌阻擋量 cfreach_minus[52](否則退化 O(N²))。
    for &i in opponent_indices {
        let i = i as usize;
        // Adding zero reach is a no-op; avoid a data-dependent branch.
        let cfreach_i = cfreach[i];
        let (c1, c2) = opponent_cards[i];
        let v = cfreach_i as f64;
        cfreach_sum += v;
        cfreach_minus[(c1.index() as usize) & 63] += v;
        cfreach_minus[(c2.index() as usize) & 63] += v;
    }

    // 📌 evaluation.rs:71-73
    if cfreach_sum == 0.0 {
        return;
    }

    // 📌 evaluation.rs:75-92
    for &i in player_indices {
        let i = i as usize;
        let (c1, c2) = player_cards[i];
        let same_i = same_hand_index[i];
        let cfreach_same = if same_i == u16::MAX {
            0.0
        } else {
            cfreach[same_i as usize] as f64
        };
        // 包含-排除:總和 + 同手 − 阻 c1 − 阻 c2
        let reach = cfreach_sum + cfreach_same
            - cfreach_minus[(c1.index() as usize) & 63]
            - cfreach_minus[(c2.index() as usize) & 63];
        result[i] = (payoff * reach) as f32;
    }
}

/// SHOWDOWN 終端(無 rake,**2-pass 排序強度掃描**)。
///
/// 📌 來源 `evaluation.rs:95-151`。
/// - `player_strength`/`opponent_strength`:雙方按強度**升冪**排序的 `StrengthItem`,
///   **含首尾哨兵**(`strength=0` 於 `[0]`、`u16::MAX` 於 `[len-1]`)——哨兵界定指標掃描邊界。
/// - `amount_win`/`amount_lose`:贏/輸的單手賠付(已除 `num_combinations`;`amount_lose<0`)。
/// - `result` 由呼叫端歸零;pass1 寫贏的貢獻、pass2 **累加**輸的貢獻。
pub fn terminal_showdown_norake(
    result: &mut [f32],
    amount_win: f64,
    amount_lose: f64,
    cfreach: &[f32],
    player_strength: &[StrengthItem],
    opponent_strength: &[StrengthItem],
    player_cards: &[(Card, Card)],
    opponent_cards: &[(Card, Card)],
) {
    // 去首尾哨兵(📌 evaluation.rs:101)
    let valid_player_strength = &player_strength[1..player_strength.len() - 1];

    let mut cfreach_sum = 0.0f64;
    // Card indices are 0..52. Padding to 64 lets the compiler eliminate
    // blocker bounds checks via & 63 without changing any valid card index.
    let mut cfreach_minus = [0.0f64; 64];

    // ── Pass 1(forward):對手**嚴格較弱** → hero 贏 amount_win ──
    // 📌 來源 evaluation.rs:102-124
    let mut i = 1usize;
    for &StrengthItem { strength, index } in valid_player_strength {
        while opponent_strength[i].strength < strength {
            let opp_idx = opponent_strength[i].index as usize;
            let cfreach_i = cfreach[opp_idx];
            let (c1, c2) = opponent_cards[opp_idx];
            let v = cfreach_i as f64;
            cfreach_sum += v;
            cfreach_minus[(c1.index() as usize) & 63] += v;
            cfreach_minus[(c2.index() as usize) & 63] += v;
            i += 1;
        }
        let (c1, c2) = player_cards[index as usize];
        let reach = cfreach_sum
            - cfreach_minus[(c1.index() as usize) & 63]
            - cfreach_minus[(c2.index() as usize) & 63];
        result[index as usize] = (amount_win * reach) as f32;
    }

    // ── Pass 2(reverse):對手**嚴格較強** → hero 輸 amount_lose(累加)──
    // 📌 來源 evaluation.rs:126-150
    cfreach_sum = 0.0;
    cfreach_minus.fill(0.0);
    let mut i = opponent_strength.len() - 2;
    for &StrengthItem { strength, index } in valid_player_strength.iter().rev() {
        // 哨兵 [0] strength=0 → `0 > strength` 必為 false,迴圈在 i=0 前停,i 不會下溢。
        while opponent_strength[i].strength > strength {
            let opp_idx = opponent_strength[i].index as usize;
            let cfreach_i = cfreach[opp_idx];
            let (c1, c2) = opponent_cards[opp_idx];
            let v = cfreach_i as f64;
            cfreach_sum += v;
            cfreach_minus[(c1.index() as usize) & 63] += v;
            cfreach_minus[(c2.index() as usize) & 63] += v;
            i -= 1;
        }
        let (c1, c2) = player_cards[index as usize];
        let reach = cfreach_sum
            - cfreach_minus[(c1.index() as usize) & 63]
            - cfreach_minus[(c2.index() as usize) & 63];
        result[index as usize] += (amount_lose * reach) as f32;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// M2-C:bunching 終端 equity(資料導向純函式;arena offset 模型)
//
// **arena 佈局**(由 slab-cfr M2-B `set_bunching_effect` 建立):
//   bunching_arena: &[f32]  扁平;index 0 = dummy 0.0 哨兵。
//   per_hand_offsets: &[usize]  每個英雄手 h 的 arena 起始 offset;
//     0 = 該手被公牌阻擋(無權重向量)→ 結果寫 0.0;
//     ≥1 = arena[offset .. offset+opponent_len] 為對手手牌維度的權重向量(與 cfreach 同索引)。
//   權重已內含去牌加權(BunchingData.result_Ncards),故 **無 cfreach_minus 預掃描**。
//   正規化由純量 payoff/amount(已除以 bunching_num_combinations)承擔。
// ─────────────────────────────────────────────────────────────────────────────

/// Σ src1[i]·src2[i],chunk-8 以 f64 累加後轉 f32(對齊 oracle 的浮點累加順序)。
/// 📌 來源 sliceop.rs:150-177(逐字;以安全索引取代 `get_unchecked`)。
/// 不變式:`src2.len() >= src1.len()`(由呼叫端保證;先裁切成相同長度，以固定 8 lane 陣列消去熱迴圈邊界檢查)。
#[inline]
pub fn inner_product(src1: &[f32], src2: &[f32]) -> f32 {
    const CHUNK: usize = 8;
    let (blocks1, tail1) = src1.as_chunks::<CHUNK>();
    let (blocks2, tail2) = src2[..src1.len()].as_chunks::<CHUNK>();
    let mut acc = [0.0f64; CHUNK];

    for (x, y) in blocks1.iter().zip(blocks2) {
        for j in 0..CHUNK {
            acc[j] += (x[j] * y[j]) as f64;
        }
    }
    for (&x, &y) in tail1.iter().zip(tail2) {
        acc[0] += (x * y) as f64;
    }

    acc.iter().sum::<f64>() as f32
}

/// Σ src1[i]·src2[i]·z,z 由 `cond[i]` 與純量 `threshold` 比較決定:
/// `cond[i] < threshold → less`、`> → greater`、`== → equal`。
/// 📌 來源 sliceop.rs:179-237(逐字)。showdown 用法:src1=cfreach、src2=arena_slice、
///    cond=對手強度向量、threshold=英雄該手強度、less=amount_win、greater=amount_lose、equal=amount_tie
///    →「對手較弱(強度<英雄)→英雄贏」。
/// 不變式:`src2.len() >= len` 且 `cond.len() >= len`,len = `src1.len()`。先裁切並分成固定 8 lane 陣列，保留原累加順序。
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn inner_product_cond(
    src1: &[f32],
    src2: &[f32],
    cond: &[u16],
    threshold: u16,
    less: f32,
    greater: f32,
    equal: f32,
) -> f32 {
    const CHUNK: usize = 8;
    let (blocks1, tail1) = src1.as_chunks::<CHUNK>();
    let (blocks2, tail2) = src2[..src1.len()].as_chunks::<CHUNK>();
    let (cond_blocks, cond_tail) = cond[..src1.len()].as_chunks::<CHUNK>();
    let mut acc = [0.0f64; CHUNK];

    for ((x, y), c) in blocks1.iter().zip(blocks2).zip(cond_blocks) {
        for j in 0..CHUNK {
            #[allow(clippy::comparison_chain)]
            let z = if c[j] < threshold {
                less
            } else if c[j] > threshold {
                greater
            } else {
                equal
            };
            acc[j] += (x[j] * y[j] * z) as f64;
        }
    }
    for ((&x, &y), &c) in tail1.iter().zip(tail2).zip(cond_tail) {
        #[allow(clippy::comparison_chain)]
        let z = if c < threshold {
            less
        } else if c > threshold {
            greater
        } else {
            equal
        };
        acc[0] += (x * y * z) as f64;
    }

    acc.iter().sum::<f64>() as f32
}

/// FOLD 終端 — bunching 路徑。
/// 每個英雄手 h:`offset==0` → 0.0;否則 `payoff · inner_product(cfreach, arena[offset..+opponent_len])`。
/// 📌 來源 evaluation.rs:271-295(fold 分支)。
/// 前置:`result` 已歸零;`per_hand_offsets.len() == result.len()`;`bunching_arena[0]` 為 dummy 哨兵。
pub fn evaluate_fold_bunching(
    result: &mut [f32],
    payoff: f32,
    cfreach: &[f32],
    per_hand_offsets: &[usize],
    bunching_arena: &[f32],
    opponent_len: usize,
) {
    for (r, &offset) in result.iter_mut().zip(per_hand_offsets) {
        if offset != 0 {
            let slice = &bunching_arena[offset..offset + opponent_len];
            *r = payoff * inner_product(cfreach, slice);
        } else {
            *r = 0.0;
        }
    }
}

/// SHOWDOWN 終端 — bunching 路徑(恆在 river;無 rake → `amount_tie = 0`)。
/// 每個英雄手 h:`offset==0` → 0.0;否則
/// `inner_product_cond(cfreach, arena slice, opponent_strength, player_strength[h], win, lose, tie)`。
/// 📌 來源 evaluation.rs:297-322(showdown 分支)。
/// 前置:`opponent_strength.len() == opponent_len`;`player_strength.len() == result.len()`。
#[allow(clippy::too_many_arguments)]
pub fn evaluate_showdown_bunching(
    result: &mut [f32],
    amount_win: f32,
    amount_lose: f32,
    amount_tie: f32,
    cfreach: &[f32],
    per_hand_offsets: &[usize],
    bunching_arena: &[f32],
    opponent_len: usize,
    opponent_strength: &[u16],
    player_strength: &[u16],
) {
    for ((r, &offset), &strength) in result
        .iter_mut()
        .zip(per_hand_offsets)
        .zip(player_strength)
    {
        if offset != 0 {
            let slice = &bunching_arena[offset..offset + opponent_len];
            *r = inner_product_cond(
                cfreach,
                slice,
                opponent_strength,
                strength,
                amount_win,
                amount_lose,
                amount_tie,
            );
        } else {
            *r = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use slab_core::{Card, Rank, Suit};

    #[test]
    fn bunching_inner_products_preserve_accumulation_order() {
        let x: Vec<f32> = (0..1326).map(|i| ((i % 19) as f32 - 9.0) / 13.0).collect();
        let y: Vec<f32> = (0..1330).map(|i| ((i % 23) as f32 - 11.0) / 17.0).collect();
        let c: Vec<u16> = (0..1330).map(|i| (i % 101) as u16).collect();
        for n in (0..=64).chain([167, 246, 1326]) {
            let len_chunk = n / 8 * 8;
            let mut dot = [0.0f64; 8];
            for i in 0..n {
                let lane = if i < len_chunk { i % 8 } else { 0 };
                dot[lane] += (x[i] * y[i]) as f64;
            }
            assert_eq!(
                inner_product(&x[..n], &y).to_bits(),
                (dot.iter().sum::<f64>() as f32).to_bits()
            );
            for threshold in [0, 50, 100] {
                let (less, greater, equal) = (0.7f32, -0.3f32, 0.123f32);
                let mut dot = [0.0f64; 8];
                for i in 0..n {
                    let lane = if i < len_chunk { i % 8 } else { 0 };
                    let z = if c[i] < threshold {
                        less
                    } else if c[i] > threshold {
                        greater
                    } else {
                        equal
                    };
                    dot[lane] += (x[i] * y[i] * z) as f64;
                }
                assert_eq!(
                    inner_product_cond(&x[..n], &y, &c, threshold, less, greater, equal).to_bits(),
                    (dot.iter().sum::<f64>() as f32).to_bits()
                );
            }
        }
    }

    /// Independent quadratic oracle for terminal arithmetic. Dyadic reach and
    /// payoff values make both accumulation orders exactly representable here.
    #[test]
    fn terminal_fold_showdown_against_pairwise_oracle() {
        let cards: Vec<(Card, Card)> = (0..52u8)
            .flat_map(|a| ((a + 1)..52).map(move |b| (a, b)))
            .map(|(a, b)| (Card::from_index(a).unwrap(), Card::from_index(b).unwrap()))
            .collect();
        let board = [0, 5, 20, 31, 43];
        let valid =
            |(a, b): (Card, Card)| !board.contains(&a.index()) && !board.contains(&b.index());
        let strength =
            |(a, b): (Card, Card)| 1 + (u16::from(a.index()) + 3 * u16::from(b.index())) % 19;
        let index_list = |hands: &[(Card, Card)]| -> Vec<u16> {
            hands
                .iter()
                .enumerate()
                .filter_map(|(i, &h)| valid(h).then_some(i as u16))
                .collect()
        };
        let strength_list = |hands: &[(Card, Card)], indices: &[u16]| -> Vec<StrengthItem> {
            let mut list = vec![StrengthItem {
                strength: 0,
                index: 0,
            }];
            list.extend(indices.iter().map(|&index| StrengthItem {
                strength: strength(hands[index as usize]),
                index,
            }));
            list.push(StrengthItem {
                strength: u16::MAX,
                index: u16::MAX,
            });
            list.sort_unstable();
            list
        };
        for (hero_stride, opp_stride) in [(1, 1), (3, 7), (17, 5), (83, 127)] {
            let hero: Vec<_> = cards.iter().step_by(hero_stride).copied().collect();
            let opp: Vec<_> = cards.iter().skip(1).step_by(opp_stride).copied().collect();
            let hi = index_list(&hero);
            let oi = index_list(&opp);
            let hs = strength_list(&hero, &hi);
            let os = strength_list(&opp, &oi);
            let same: Vec<u16> = hero
                .iter()
                .map(|h| {
                    opp.iter()
                        .position(|o| o == h)
                        .map_or(u16::MAX, |i| i as u16)
                })
                .collect();
            for mode in 0..4 {
                // All zero, all nonzero, alternating sparse, dense varied.
                let reach: Vec<f32> = opp
                    .iter()
                    .enumerate()
                    .map(|(i, _)| match mode {
                        0 => 0.0,
                        1 => 0.5,
                        2 if i % 5 != 0 => 0.0,
                        _ => ((i * 13 % 15) + 1) as f32 / 16.0,
                    })
                    .collect();
                // Invalid board hands can have nonzero entries in the full
                // reach vector: they must be excluded by the valid-index tables.
                let mut fold = vec![0.0; hero.len()];
                let mut showdown = vec![0.0; hero.len()];
                terminal_fold(&mut fold, -3.25, &reach, &hero, &opp, &hi, &oi, &same);
                terminal_showdown_norake(&mut showdown, 3.25, -3.25, &reach, &hs, &os, &hero, &opp);
                for (i, &(a, b)) in hero.iter().enumerate() {
                    let mut expected_fold = 0.0f64;
                    let mut expected_sd = 0.0f64;
                    if valid((a, b)) {
                        for (&(c, d), &r) in opp.iter().zip(&reach) {
                            if !valid((c, d)) || a == c || a == d || b == c || b == d {
                                continue;
                            }
                            expected_fold -= 3.25 * f64::from(r);
                            expected_sd += match strength((a, b)).cmp(&strength((c, d))) {
                                std::cmp::Ordering::Greater => 3.25 * f64::from(r),
                                std::cmp::Ordering::Less => -3.25 * f64::from(r),
                                std::cmp::Ordering::Equal => 0.0,
                            };
                        }
                    }
                    assert_eq!(fold[i], expected_fold as f32, "fold mode={mode} hand={i}");
                    assert_eq!(
                        showdown[i], expected_sd as f32,
                        "showdown mode={mode} hand={i}"
                    );
                }
            }
        }
    }

    fn c(r: Rank, s: Suit) -> Card {
        Card::new(r, s)
    }

    /// terminal_fold 手算驗收:1 對手手牌、2 hero 手牌(一個被阻、一個未阻)。
    /// villain (Qh,Jh) cfreach=1;hero[0]=(As,Ks) 未阻 → reach=1;hero[1]=(Qh,Td) 阻 Qh → reach=0。
    #[test]
    fn terminal_fold_inclusion_exclusion() {
        let villain = vec![(c(Rank::Queen, Suit::Hearts), c(Rank::Jack, Suit::Hearts))];
        let hero = vec![
            (c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Spades)), // 未阻
            (c(Rank::Queen, Suit::Hearts), c(Rank::Ten, Suit::Diamonds)), // 阻 Qh
        ];
        let cfreach = [1.0f32]; // villain reach
        let mut result = [0.0f32; 2];
        terminal_fold(
            &mut result,
            3.0, // payoff
            &cfreach,
            &hero,
            &villain,
            &[0u16, 1u16],     // player_indices
            &[0u16],           // opponent_indices
            &[u16::MAX, u16::MAX], // same_hand_index(無同手)
        );
        // hero[0] reach=1 → 3.0;hero[1] 阻 Qh reach=0 → 0
        assert!((result[0] - 3.0).abs() < 1e-6, "未阻手 = payoff×1, got {}", result[0]);
        assert!((result[1] - 0.0).abs() < 1e-6, "阻 Qh 手 = 0, got {}", result[1]);
    }

    /// terminal_showdown_norake 手算驗收:hero 強手贏、弱手輸 villain 一手。
    /// villain (Qh,Jh) strength=50;hero (As,Ks)=100 贏、(2c,3c)=10 輸。
    /// 期望 result=[+amount_win, +amount_lose] = [1.0, -1.0]。
    #[test]
    fn terminal_showdown_two_pass() {
        let villain = vec![(c(Rank::Queen, Suit::Hearts), c(Rank::Jack, Suit::Hearts))];
        let hero = vec![
            (c(Rank::Ace, Suit::Spades), c(Rank::King, Suit::Spades)), // idx0 strength100
            (c(Rank::Two, Suit::Clubs), c(Rank::Three, Suit::Clubs)),  // idx1 strength10
        ];
        // 升冪 + 首尾哨兵(哨兵 index 任意,不被解參考)
        let opp_strength = vec![
            StrengthItem { strength: 0, index: 0 },
            StrengthItem { strength: 50, index: 0 },
            StrengthItem { strength: u16::MAX, index: 0 },
        ];
        let player_strength = vec![
            StrengthItem { strength: 0, index: 0 },
            StrengthItem { strength: 10, index: 1 },
            StrengthItem { strength: 100, index: 0 },
            StrengthItem { strength: u16::MAX, index: 0 },
        ];
        let cfreach = [1.0f32]; // villain reach
        let mut result = [0.0f32; 2];
        terminal_showdown_norake(
            &mut result,
            1.0,  // amount_win
            -1.0, // amount_lose
            &cfreach,
            &player_strength,
            &opp_strength,
            &hero,
            &villain,
        );
        assert!((result[0] - 1.0).abs() < 1e-6, "hero 強手 AsKs 贏 → +1.0, got {}", result[0]);
        assert!((result[1] - (-1.0)).abs() < 1e-6, "hero 弱手 2c3c 輸 → -1.0, got {}", result[1]);
    }

    // ── M2-C bunching 純函式單元(非 ignored;補 M2-D 整合 gate 為 heavy/ignored 的覆蓋缺口)──

    /// inner_product:[1,2,3]·[4,5,6] = 4+10+18 = 32(跨 chunk 邊界 len=3<8 走尾迴圈)。
    #[test]
    fn inner_product_basic() {
        let v = inner_product(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
        assert!((v - 32.0).abs() < 1e-6, "got {v}");
        // chunk-8 路徑:len=8 全走主迴圈
        let a: Vec<f32> = (1..=8).map(|x| x as f32).collect();
        let b = vec![1.0f32; 8];
        assert!((inner_product(&a, &b) - 36.0).abs() < 1e-6); // Σ1..8=36
    }

    /// inner_product_cond:opp 強度 [10,50,90] vs 英雄 threshold=50,less/greater/equal=2/-3/0,
    /// cfreach=arena=1 → 10<50 win(2) + 50==50 tie(0) + 90>50 lose(-3) = -1。
    #[test]
    fn inner_product_cond_win_lose_tie() {
        let v = inner_product_cond(
            &[1.0, 1.0, 1.0],
            &[1.0, 1.0, 1.0],
            &[10, 50, 90],
            50,
            2.0,
            -3.0,
            0.0,
        );
        assert!((v - (-1.0)).abs() < 1e-6, "win+tie+lose = -1, got {v}");
    }

    /// evaluate_fold_bunching:offset=0 → 0.0(阻擋);offset 有效 → payoff×inner_product。
    /// hand1 offset=1、opponent_len=2、arena[1..3]=[3,4]、cfreach=[1,2]、payoff=2
    ///   → 2×(1·3+2·4)=2×11=22。
    #[test]
    fn evaluate_fold_bunching_offset_gate() {
        let arena = [0.0f32, 3.0, 4.0]; // index0 dummy
        let offsets = [0usize, 1];
        let cfreach = [1.0f32, 2.0];
        let mut result = [0.0f32; 2];
        evaluate_fold_bunching(&mut result, 2.0, &cfreach, &offsets, &arena, 2);
        assert!((result[0]).abs() < 1e-6, "offset0 阻擋 → 0, got {}", result[0]);
        assert!((result[1] - 22.0).abs() < 1e-6, "payoff×dot = 22, got {}", result[1]);
    }

    /// evaluate_showdown_bunching:3 hero 手(中間 offset=0 阻擋),opponent_len=2、cfreach=[1,1]、
    /// 對手強度 [30,70]、win/lose/tie=2/-2/0。
    ///   hero0 強度50(arena[1..3]=[1,1]):opp30<50 win + opp70>50 lose = 1·1·2+1·1·(-2)=0;
    ///   hero1 阻擋 → 0;
    ///   hero2 強度80(arena[3..5]=[2,2]):opp30<80 + opp70<80 皆 win = 1·2·2+1·2·2=8。
    #[test]
    fn evaluate_showdown_bunching_offset_and_strength() {
        let arena = [0.0f32, 1.0, 1.0, 2.0, 2.0];
        let offsets = [1usize, 0, 3];
        let cfreach = [1.0f32, 1.0];
        let opp_strength = [30u16, 70];
        let hero_strength = [50u16, 999, 80];
        let mut result = [0.0f32; 3];
        evaluate_showdown_bunching(
            &mut result,
            2.0,
            -2.0,
            0.0,
            &cfreach,
            &offsets,
            &arena,
            2,
            &opp_strength,
            &hero_strength,
        );
        assert!((result[0]).abs() < 1e-6, "win+lose 抵銷 → 0, got {}", result[0]);
        assert!((result[1]).abs() < 1e-6, "offset0 阻擋 → 0, got {}", result[1]);
        assert!((result[2] - 8.0).abs() < 1e-6, "雙 win → 8, got {}", result[2]);
    }
}
