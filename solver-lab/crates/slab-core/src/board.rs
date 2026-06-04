//! 公共牌與街道。Phase 1 為後翻(postflop):翻前範圍為輸入,故不含 preflop。

use crate::card::Card;

/// 後翻街道。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Street {
    Flop,
    Turn,
    River,
}

/// 公共牌(3=flop、4=turn、5=river),不可重複。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Board {
    cards: Vec<Card>,
}

impl Board {
    /// 建立公共牌;張數須為 3/4/5 且不重複,否則回傳 `None`。
    pub fn new(cards: Vec<Card>) -> Option<Board> {
        match cards.len() {
            3 | 4 | 5 => {
                for i in 0..cards.len() {
                    for j in (i + 1)..cards.len() {
                        if cards[i] == cards[j] {
                            return None;
                        }
                    }
                }
                Some(Board { cards })
            }
            _ => None,
        }
    }

    pub fn street(&self) -> Street {
        match self.cards.len() {
            3 => Street::Flop,
            4 => Street::Turn,
            5 => Street::River,
            _ => unreachable!("Board::new 保證長度為 3/4/5"),
        }
    }

    pub fn cards(&self) -> &[Card] {
        &self.cards
    }
}
