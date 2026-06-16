//! `slab-core` — solver-lab 引擎共用型別(撲克表示、範圍、量化、HU 後翻 spot)。
//!
//! 隔離平行專案;設計見 `Phase1-架構設計書.md` §3。狀態:M1-A 完成(+ M1-X2 `Range::is_suit_isomorphic`)。
//! 與 `pokersolver` / `TexasSolver` 程式碼**不互通**。

pub mod action;
pub mod board;
pub mod card;
pub mod game;
pub mod hand;
pub mod quant;
pub mod range;
pub mod spot;
pub mod suit_iso;

pub use action::Action;
pub use board::{Board, Street};
pub use card::{Card, Rank, Suit, NUM_CARDS};
pub use game::{
    Game, GameNode, StrengthItem, PLAYER_OOP, PLAYER_IP, PLAYER_CHANCE, PLAYER_MASK,
    PLAYER_CHANCE_FLAG, PLAYER_TERMINAL_FLAG, PLAYER_FOLD_FLAG,
};
pub use hand::HoleCards;
pub use quant::QuantScale;
pub use range::{combo_index, Range, NUM_COMBOS};
pub use spot::{Bunching, Spot};
pub use suit_iso::{
    apply_suit_perm_card, hand_index_perm_from_combos, invert_perm, perms4, suit_perm_to_canonical,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_index_roundtrip() {
        for idx in 0..52u8 {
            let c = Card::from_index(idx).unwrap();
            assert_eq!(c.index(), idx);
            // rank/suit 還原後重建應一致
            assert_eq!(c, Card::new(c.rank(), c.suit()));
        }
        assert!(Card::from_index(52).is_none());
    }

    #[test]
    fn combo_index_is_bijective_over_1326() {
        assert_eq!(NUM_COMBOS, 1326);
        let mut seen = vec![false; NUM_COMBOS];
        let mut count = 0usize;
        for i in 0..52u8 {
            for j in (i + 1)..52u8 {
                let h = HoleCards::new(
                    Card::from_index(i).unwrap(),
                    Card::from_index(j).unwrap(),
                )
                .unwrap();
                let k = combo_index(h);
                assert!(k < NUM_COMBOS, "index {k} out of range");
                assert!(!seen[k], "duplicate combo index {k}");
                seen[k] = true;
                count += 1;
            }
        }
        assert_eq!(count, NUM_COMBOS);
        assert!(seen.into_iter().all(|x| x), "未覆蓋全部 1326 組合");
    }

    /// H1 保險:逐值確認 `combo_index` 與 postflop-solver `card_pair_to_index`
    /// 公式 `c1*(101-c1)/2 + c2 - 1`(c1<c2)等價。雙射是必要非充分,這裡逐值對照。
    #[test]
    fn combo_index_matches_oracle_formula() {
        for i in 0..52u8 {
            for j in (i + 1)..52u8 {
                let h = HoleCards::new(
                    Card::from_index(i).unwrap(),
                    Card::from_index(j).unwrap(),
                )
                .unwrap();
                let oracle = i as usize * (101 - i as usize) / 2 + j as usize - 1;
                assert_eq!(combo_index(h), oracle, "(i,j)=({i},{j}) 與 oracle 公式不符");
            }
        }
    }

    #[test]
    fn hole_cards_reject_pair_of_same_card() {
        let c = Card::new(Rank::Ace, Suit::Spades);
        assert!(HoleCards::new(c, c).is_none());
    }

    #[test]
    fn quant_roundtrip_is_close() {
        let s = QuantScale(1000.0);
        let v = 1.2345f32;
        assert!((s.to_f32(s.to_i16(v)) - v).abs() < 0.01);
    }

    /// M0 驗收:型別足以表示一個 HU 後翻 spot(M1 無 bunching / M2 有 bunching)。
    #[test]
    fn can_build_hu_postflop_spot() {
        let board = Board::new(vec![
            Card::new(Rank::Ace, Suit::Spades),
            Card::new(Rank::King, Suit::Hearts),
            Card::new(Rank::Seven, Suit::Diamonds),
        ])
        .unwrap();
        assert_eq!(board.street(), Street::Flop);

        let mut oop = Range::new();
        oop.set(
            HoleCards::new(
                Card::new(Rank::Ace, Suit::Clubs),
                Card::new(Rank::Ace, Suit::Diamonds),
            )
            .unwrap(),
            1.0,
        );
        let mut ip = Range::new();
        ip.set(
            HoleCards::new(
                Card::new(Rank::Queen, Suit::Clubs),
                Card::new(Rank::Jack, Suit::Clubs),
            )
            .unwrap(),
            1.0,
        );

        // M1:無 bunching(均勻牌庫)
        let spot_m1 = Spot {
            board: board.clone(),
            oop_range: oop,
            ip_range: ip,
            starting_pot: 60,
            effective_stack: 1000,
            bunching: None,
        };
        assert!(spot_m1.bunching.is_none());

        // M2:含 ≤4 家蓋牌範圍(牌庫條件化);>4 應被拒絕
        assert!(Bunching::new(vec![Range::new(); 5]).is_none());
        let bunching = Bunching::new(vec![Range::new()]).unwrap();
        let spot_m2 = Spot {
            board,
            oop_range: oop,
            ip_range: ip,
            starting_pot: 60,
            effective_stack: 1000,
            bunching: Some(bunching),
        };
        assert!(spot_m2.bunching.is_some());
    }
}
