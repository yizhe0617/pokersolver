//! 手牌強度評估器 —— **near-verbatim port** from postflop-solver `src/hand.rs`
//! (AGPL-3.0-or-later, © 2022 Wataru Inariba)。詳見 `NOTICES.md`。
//!
//! 7 取最佳 5、回傳排序後的 rank(`evaluate()` 高=強)。內部以 `usize 0..=51` 的位元法,
//! 公開 API 收 `slab_core::Card`(其索引編碼 `rank*4+suit` 與 oracle 完全一致 → 無需轉換層)。
//! 📌 來源:`hand.rs:1-130`(`evaluate_internal`/`find_straight`/`keep_n_msb` 逐字)、表 `hand_table.rs`。

use crate::hand_table::HAND_TABLE;
use slab_core::Card;

/// 一手 ≤7 張牌的牌力評估器(內部位元法,`Copy`)。
#[derive(Clone, Copy, Default)]
pub struct Hand {
    cards: [usize; 7],
    num_cards: usize,
}

#[inline]
fn keep_n_msb(mut x: i32, n: i32) -> i32 {
    let mut ret = 0;
    for _ in 0..n {
        let bit = 1 << (x.leading_zeros() ^ 31);
        x ^= bit;
        ret |= bit;
    }
    ret
}

#[inline]
fn find_straight(rankset: i32) -> i32 {
    const WHEEL: i32 = 0b1_0000_0000_1111;
    let is_straight = rankset & (rankset << 1) & (rankset << 2) & (rankset << 3) & (rankset << 4);
    if is_straight != 0 {
        keep_n_msb(is_straight, 1)
    } else if (rankset & WHEEL) == WHEEL {
        1 << 3
    } else {
        0
    }
}

impl Hand {
    #[inline]
    pub fn new() -> Hand {
        Hand::default()
    }

    /// 加一張牌(公開 API 收 `Card`,內部轉 `usize 0..=51` 索引)。
    #[inline]
    pub fn add_card(&self, card: Card) -> Hand {
        self.add_card_index(card.index() as usize)
    }

    /// 內部:以 `0..=51` 索引直接加牌(熱路徑/測試用,免 `Card` 建構)。
    #[inline]
    pub(crate) fn add_card_index(&self, card: usize) -> Hand {
        let mut hand = *self;
        hand.cards[hand.num_cards] = card;
        hand.num_cards += 1;
        hand
    }

    #[inline]
    pub fn contains(&self, card: Card) -> bool {
        let idx = card.index() as usize;
        self.cards[0..self.num_cards].contains(&idx)
    }

    /// 牌力排序值(高=強);= `HAND_TABLE` 中 `evaluate_internal()` 的位置。
    #[inline]
    pub fn evaluate(&self) -> u16 {
        HAND_TABLE.binary_search(&self.evaluate_internal()).unwrap() as u16
    }

    fn evaluate_internal(&self) -> i32 {
        let mut rankset = 0i32;
        let mut rankset_suit = [0i32; 4];
        let mut rankset_of_count = [0i32; 5];
        let mut rank_count = [0i32; 13];

        for &card in &self.cards {
            let rank = card / 4;
            let suit = card % 4;
            rankset |= 1 << rank;
            rankset_suit[suit] |= 1 << rank;
            rank_count[rank] += 1;
        }

        for rank in 0..13 {
            rankset_of_count[rank_count[rank] as usize] |= 1 << rank;
        }

        let mut flush_suit: i32 = -1;
        for suit in 0..4 {
            if rankset_suit[suit as usize].count_ones() >= 5 {
                flush_suit = suit;
            }
        }

        let is_straight = find_straight(rankset);

        if flush_suit >= 0 {
            let is_straight_flush = find_straight(rankset_suit[flush_suit as usize]);
            if is_straight_flush != 0 {
                // straight flush
                (8 << 26) | is_straight_flush
            } else {
                // flush
                (5 << 26) | keep_n_msb(rankset_suit[flush_suit as usize], 5)
            }
        } else if rankset_of_count[4] != 0 {
            // four of a kind
            let remaining = keep_n_msb(rankset ^ rankset_of_count[4], 1);
            (7 << 26) | (rankset_of_count[4] << 13) | remaining
        } else if rankset_of_count[3].count_ones() == 2 {
            // full house
            let trips = keep_n_msb(rankset_of_count[3], 1);
            let pair = rankset_of_count[3] ^ trips;
            (6 << 26) | (trips << 13) | pair
        } else if rankset_of_count[3] != 0 && rankset_of_count[2] != 0 {
            // full house
            let pair = keep_n_msb(rankset_of_count[2], 1);
            (6 << 26) | (rankset_of_count[3] << 13) | pair
        } else if is_straight != 0 {
            // straight
            (4 << 26) | is_straight
        } else if rankset_of_count[3] != 0 {
            // three of a kind
            let remaining = keep_n_msb(rankset_of_count[1], 2);
            (3 << 26) | (rankset_of_count[3] << 13) | remaining
        } else if rankset_of_count[2].count_ones() >= 2 {
            // two pair
            let pairs = keep_n_msb(rankset_of_count[2], 2);
            let remaining = keep_n_msb(rankset ^ pairs, 1);
            (2 << 26) | (pairs << 13) | remaining
        } else if rankset_of_count[2] != 0 {
            // one pair
            let remaining = keep_n_msb(rankset_of_count[1], 3);
            (1 << 26) | (rankset_of_count[2] << 13) | remaining
        } else {
            // high card
            keep_n_msb(rankset, 5)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A1 里程碑 gate(移植 `hand.rs:134-174`):窮舉全部 C(52,7)=133,784,560 手 7 張牌,
    /// 確認 `HAND_TABLE` 每格都被命中、且九大牌型計數逐值符合。
    /// **昂貴(~133M 迭代)→ 標 `#[ignore]`**,以 `cargo test -p slab-eval --release -- --ignored` 跑。
    #[test]
    #[ignore = "exhaustive 133M-hand sweep; run with --release -- --ignored (A1 gate)"]
    fn test_all_hands() {
        let mut appeared = vec![false; HAND_TABLE.len()];
        let mut counter = [0u64; 9];

        for i in 0..52 {
            let hand = Hand::new().add_card_index(i);
            for j in (i + 1)..52 {
                let hand = hand.add_card_index(j);
                for k in (j + 1)..52 {
                    let hand = hand.add_card_index(k);
                    for m in (k + 1)..52 {
                        let hand = hand.add_card_index(m);
                        for n in (m + 1)..52 {
                            let hand = hand.add_card_index(n);
                            for p in (n + 1)..52 {
                                let hand = hand.add_card_index(p);
                                for q in (p + 1)..52 {
                                    let hand = hand.add_card_index(q);
                                    let raw_value = hand.evaluate_internal();
                                    let index_result = HAND_TABLE.binary_search(&raw_value);
                                    assert!(index_result.is_ok());
                                    appeared[index_result.unwrap()] = true;
                                    counter[(raw_value >> 26) as usize] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        assert!(appeared.iter().all(|&x| x), "HAND_TABLE 有格子未被任何手命中");
        assert_eq!(counter[8], 41584, "straight flush");
        assert_eq!(counter[7], 224848, "four of a kind");
        assert_eq!(counter[6], 3473184, "full house");
        assert_eq!(counter[5], 4047644, "flush");
        assert_eq!(counter[4], 6180020, "straight");
        assert_eq!(counter[3], 6461620, "three of a kind");
        assert_eq!(counter[2], 31433400, "two pair");
        assert_eq!(counter[1], 58627800, "one pair");
        assert_eq!(counter[0], 23294460, "high card");
    }

    /// 輕量健全性檢查(每次 `cargo test` 都跑):皇家同花順 > 一對 > 高牌。
    #[test]
    fn ranks_are_ordered_sanity() {
        use slab_core::{Card, Rank, Suit};
        let c = |r, s| Card::new(r, s);
        // 皇家同花順 As Ks Qs Js Ts (+2c 3d 補滿 7 張)
        let royal = Hand::new()
            .add_card(c(Rank::Ace, Suit::Spades))
            .add_card(c(Rank::King, Suit::Spades))
            .add_card(c(Rank::Queen, Suit::Spades))
            .add_card(c(Rank::Jack, Suit::Spades))
            .add_card(c(Rank::Ten, Suit::Spades))
            .add_card(c(Rank::Two, Suit::Clubs))
            .add_card(c(Rank::Three, Suit::Diamonds));
        // 一對 A
        let pair = Hand::new()
            .add_card(c(Rank::Ace, Suit::Spades))
            .add_card(c(Rank::Ace, Suit::Hearts))
            .add_card(c(Rank::King, Suit::Spades))
            .add_card(c(Rank::Queen, Suit::Diamonds))
            .add_card(c(Rank::Jack, Suit::Clubs))
            .add_card(c(Rank::Nine, Suit::Diamonds))
            .add_card(c(Rank::Seven, Suit::Clubs));
        // 高牌
        let high = Hand::new()
            .add_card(c(Rank::Ace, Suit::Spades))
            .add_card(c(Rank::King, Suit::Hearts))
            .add_card(c(Rank::Queen, Suit::Diamonds))
            .add_card(c(Rank::Jack, Suit::Clubs))
            .add_card(c(Rank::Nine, Suit::Spades))
            .add_card(c(Rank::Seven, Suit::Diamonds))
            .add_card(c(Rank::Five, Suit::Clubs));
        assert!(royal.evaluate() > pair.evaluate());
        assert!(pair.evaluate() > high.evaluate());
        assert!(royal.contains(c(Rank::Ace, Suit::Spades)));
        assert!(!high.contains(c(Rank::Two, Suit::Clubs)));
    }
}
