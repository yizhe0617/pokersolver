//! `comb` — 組合數系統(combinatorial number system)索引基元。
//!
//! 📌 near-verbatim port from postflop-solver `src/bunching.rs:14-183`(AGPL 衍生)。
//! bunching 把 52 張牌「壓掉 3 張 flop」成 **49 張域**,再用組合數系統把「k 張牌的集合(mask)」
//! 雙向映射到 `0..C(49,k)` 的緊湊索引。`COMB_TABLE[i][n] = C(n, i+1)`(i=0..7 → k=1..8)。

use slab_core::Card;

/// 各 `C(49,k)` 大小(k=1..6,8)。
pub(crate) const COMB_49_1: usize = 49;
pub(crate) const COMB_49_2: usize = 1176;
pub(crate) const COMB_49_3: usize = 18424;
pub(crate) const COMB_49_4: usize = 211876;
pub(crate) const COMB_49_5: usize = 1906884;
pub(crate) const COMB_49_6: usize = 13983816;
/// M2-A 4-fold 暫存 joint(C(49,8))大小;AtomicF64 ≈ 3.6GB。
pub(crate) const COMB_49_8: usize = 450978066;

/// `COMB_TABLE[i][n] = C(n, i+1)`(用於 Gosper 式索引運算)。📌 bunching.rs:22-69
#[rustfmt::skip]
const COMB_TABLE: [[usize; 49]; 8] = [
    [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
        48,
    ],
    [
        0, 0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120, 136, 153, 171, 190, 210,
        231, 253, 276, 300, 325, 351, 378, 406, 435, 465, 496, 528, 561, 595, 630, 666, 703, 741,
        780, 820, 861, 903, 946, 990, 1035, 1081, 1128,
    ],
    [
        0, 0, 0, 1, 4, 10, 20, 35, 56, 84, 120, 165, 220, 286, 364, 455, 560, 680, 816, 969, 1140,
        1330, 1540, 1771, 2024, 2300, 2600, 2925, 3276, 3654, 4060, 4495, 4960, 5456, 5984, 6545,
        7140, 7770, 8436, 9139, 9880, 10660, 11480, 12341, 13244, 14190, 15180, 16215, 17296,
    ],
    [
        0, 0, 0, 0, 1, 5, 15, 35, 70, 126, 210, 330, 495, 715, 1001, 1365, 1820, 2380, 3060, 3876,
        4845, 5985, 7315, 8855, 10626, 12650, 14950, 17550, 20475, 23751, 27405, 31465, 35960,
        40920, 46376, 52360, 58905, 66045, 73815, 82251, 91390, 101270, 111930, 123410, 135751,
        148995, 163185, 178365, 194580,
    ],
    [
        0, 0, 0, 0, 0, 1, 6, 21, 56, 126, 252, 462, 792, 1287, 2002, 3003, 4368, 6188, 8568, 11628,
        15504, 20349, 26334, 33649, 42504, 53130, 65780, 80730, 98280, 118755, 142506, 169911,
        201376, 237336, 278256, 324632, 376992, 435897, 501942, 575757, 658008, 749398, 850668,
        962598, 1086008, 1221759, 1370754, 1533939, 1712304,
    ],
    [
        0, 0, 0, 0, 0, 0, 1, 7, 28, 84, 210, 462, 924, 1716, 3003, 5005, 8008, 12376, 18564, 27132,
        38760, 54264, 74613, 100947, 134596, 177100, 230230, 296010, 376740, 475020, 593775,
        736281, 906192, 1107568, 1344904, 1623160, 1947792, 2324784, 2760681, 3262623, 3838380,
        4496388, 5245786, 6096454, 7059052, 8145060, 9366819, 10737573, 12271512,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 1, 8, 36, 120, 330, 792, 1716, 3432, 6435, 11440, 19448, 31824, 50388,
        77520, 116280, 170544, 245157, 346104, 480700, 657800, 888030, 1184040, 1560780, 2035800,
        2629575, 3365856, 4272048, 5379616, 6724520, 8347680, 10295472, 12620256, 15380937,
        18643560, 22481940, 26978328, 32224114, 38320568, 45379620, 53524680, 62891499, 73629072,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 9, 45, 165, 495, 1287, 3003, 6435, 12870, 24310, 43758, 75582,
        125970, 203490, 319770, 490314, 735471, 1081575, 1562275, 2220075, 3108105, 4292145,
        5852925, 7888725, 10518300, 13884156, 18156204, 23535820, 30260340, 38608020, 48903492,
        61523748, 76904685, 95548245, 118030185, 145008513, 177232627, 215553195, 260932815,
        314457495, 377348994,
    ],
];

/// `k` 位元的 mask → 緊湊索引 `0..C(49,k)`。📌 bunching.rs:145-155
#[inline]
pub(crate) fn mask_to_index(mut mask: u64, k: usize) -> usize {
    let mut index = 0;
    for i in 0..k {
        debug_assert!(mask != 0);
        let tz = mask.trailing_zeros();
        index += COMB_TABLE[i][tz as usize];
        mask &= mask - 1;
    }
    index
}

/// 緊湊索引 → `k` 位元的 mask(`mask_to_index` 反函式)。📌 bunching.rs:157-166
#[inline]
pub(crate) fn index_to_mask(mut index: usize, k: usize) -> u64 {
    let mut mask = 0;
    for i in (0..k).rev() {
        let n = COMB_TABLE[i].partition_point(|&x| x <= index) - 1;
        index -= COMB_TABLE[i][n];
        mask |= 1 << n;
    }
    mask
}

/// 同位數的下一個 mask(colexicographic 推進;Gosper's hack)。📌 bunching.rs:168-173
#[inline]
pub(crate) fn next_combination(mask: u64) -> u64 {
    debug_assert!(mask != 0);
    let t = mask | (mask - 1);
    (t + 1) | (((!t & (t + 1)) - 1) >> (mask.trailing_zeros() + 1))
}

/// 把 52 位元 mask「壓掉 3 張 flop 位」成 49 位元域。📌 bunching.rs:175-183
/// flop 必須升冪(index 升冪)。
#[inline]
pub(crate) fn compress_mask(mut mask: u64, flop: [Card; 3]) -> u64 {
    let f = [
        flop[0].index() as usize,
        flop[1].index() as usize,
        flop[2].index() as usize,
    ];
    debug_assert!(f[0] < f[1] && f[1] < f[2], "flop 須升冪");
    for (i, &fi) in f.iter().enumerate() {
        let m = (1u64 << (fi - i)) - 1;
        mask = (mask & m) | ((mask >> 1) & !m);
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    // 對 k,從首個 k-combination 起以 next_combination 走 C(49,k) 次:
    // mask_to_index 應依序 0,1,..,C-1,且 index_to_mask 反演回原 mask。
    fn roundtrip_full(k: usize, count: usize) {
        let mut mask: u64 = (1u64 << k) - 1; // 最低 k 位
        for expect_idx in 0..count {
            assert_eq!(mask_to_index(mask, k), expect_idx, "k={k} idx mismatch");
            assert_eq!(index_to_mask(expect_idx, k), mask, "k={k} mask mismatch");
            assert_eq!(mask.count_ones() as usize, k, "k={k} popcount");
            if expect_idx + 1 < count {
                mask = next_combination(mask);
            }
        }
    }

    #[test]
    fn roundtrip_k2() {
        roundtrip_full(2, COMB_49_2); // 1176
    }

    #[test]
    fn roundtrip_k4() {
        roundtrip_full(4, COMB_49_4); // 211876
    }

    #[test]
    fn comb_table_known_values() {
        // C(45,2)=990、C(44,2)=946(bunching 1-fold 驗收的關鍵值)、C(48,1)=48
        assert_eq!(COMB_TABLE[1][45], 990);
        assert_eq!(COMB_TABLE[1][44], 946);
        assert_eq!(COMB_TABLE[0][48], 48);
        // C(49,k) 大小常數一致
        assert_eq!(COMB_TABLE[1][48], 1128); // = C(48,2); C(49,2)=1176 是總數
    }

    #[test]
    fn compress_mask_removes_flop_bits() {
        use slab_core::{Card, Rank, Suit};
        // flop 任取三張升冪;壓縮後域應為 49 位
        let flop = [
            Card::new(Rank::Two, Suit::Clubs),
            Card::new(Rank::Two, Suit::Diamonds),
            Card::new(Rank::Two, Suit::Hearts),
        ];
        let mut f = [flop[0].index(), flop[1].index(), flop[2].index()];
        f.sort_unstable();
        let flop = [
            Card::from_index(f[0]).unwrap(),
            Card::from_index(f[1]).unwrap(),
            Card::from_index(f[2]).unwrap(),
        ];
        // 一張不在 flop 的牌,壓縮後仍是單一位元、且在 0..49
        let card = Card::new(Rank::Ace, Suit::Spades);
        let compressed = compress_mask(1u64 << card.index(), flop);
        assert_eq!(compressed.count_ones(), 1);
        assert!(compressed.trailing_zeros() < 49);
    }
}
