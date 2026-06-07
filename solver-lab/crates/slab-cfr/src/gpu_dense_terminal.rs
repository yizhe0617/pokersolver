//! M1 — dense 終端上傳資料建構(thread-per-row-transposed kernel 用;見 M0 PoC go/no-go)。
//!
//! ## 背景
//! dense 終端把 bunching 與非 bunching 統一成單一 H×V matvec:
//! ```text
//!   CFV(h) = Σ_v reach[v] · W[h][v] · sign(h,v)
//! ```
//! - **bunching**:`W[h][v] = bunching_arena[off[h] + v]`(off=`bunching_num_river[player][pair][h]`,
//!   0 = 該英雄手被公牌阻擋 → CFV=0)。bunching 無 incl-excl 形式(權重無法折進 52-bucket)→ 唯一解。
//! - **非 bunching**:`W[h][v]` = 去牌 conflict mask(英雄手 h 與對手手 v 無共牌 → 1,否則 0),
//!   sign 由強度比較給定。為非 bunching 的特例(M2 直接由牌+強度算,不需 arena)。
//!
//! ## transposed 佈局(效能關鍵)
//! M0 PoC 證 thread-per-hero-row + **transposed arena `[v][h]`**(同一 v、跨 thread h 連續 → coalesced)
//! 得 bunching 2.5× / 非 bunching 5.2×;非 transposed(scattered)僅 1.3×。故 GPU 上傳採 `arena_t[v*H + h]`。
//!
//! ## silent-error 防線
//! 本模組附**對齊測試**:把 transposed arena 的 matvec 結果與 CPU `evaluate_*_bunching`
//! (📌 slab-equity/evaluation.rs)逐手比對 → 證明轉置/列舉序一致。佈局或索引錯位會放大成
//! 數量級偏差,被緊容差攔下;浮點累加序差異僅 ~1e-7,落在容差內。

use crate::game::SlabGame;

/// 把兩張公共牌 index 轉 0..1326 combo 索引(c1<c2)。
/// 📌 與 `game.rs::card_pair_to_index` / oracle card.rs:88-93 同式(本模組內聯,避免跨模組私有依賴)。
#[inline]
fn card_pair_to_index(c1: u8, c2: u8) -> usize {
    let (lo, hi) = if c1 < c2 { (c1, c2) } else { (c2, c1) };
    lo as usize * (101 - lo as usize) / 2 + hi as usize - 1
}

impl SlabGame {
    /// 為單一 `(player, turn, river)` showdown/fold 終端建構 **transposed** bunching arena。
    ///
    /// 回傳長度 `H_opp * H_player` 的 f32,佈局 `arena_t[v * H + h]`:
    /// - `H = num_private_hands(player)`(英雄;= row 維、thread 維)
    /// - `H_opp = num_private_hands(player^1)`(對手;= 累加維、smem-cached reach 維)
    /// - `arena_t[v*H + h] = if off[h] != 0 { bunching_arena[off[h] + v] } else { 0.0 }`
    ///
    /// 對手維 `v` 與 `cfreach` / `bunching_strength[..][opp]` 同序(full-H 索引);英雄維 `h` 與
    /// `bunching_num_river[player][pair]` / `bunching_strength[pair][player]` 同序。被公牌阻擋的英雄手
    /// (`off[h]==0`)整列為 0 → CFV=0(對齊 CPU `evaluate_*_bunching` 的 `offset==0 → 0.0`)。
    ///
    /// # Panics
    /// bunching 未啟用(`bunching_num_river[player]` 為空)或 `pair` 無對應 offset 段。
    pub fn build_bunching_arena_transposed(&self, player: usize, turn: u8, river: u8) -> Vec<f32> {
        let opp = player ^ 1;
        let pair = card_pair_to_index(turn, river);
        let h_n = self.private_cards[player].len();
        let v_n = self.private_cards[opp].len();
        let off = &self.bunching_num_river[player][pair];
        let arena = &self.bunching_arena;
        assert_eq!(off.len(), h_n, "bunching_num_river[{player}][{pair}] 長度須 = H_player");

        let mut out = vec![0.0f32; v_n * h_n];
        for (h, &o) in off.iter().enumerate() {
            if o != 0 {
                // CPU 端 slice = arena[o .. o+opponent_len];此處轉置成 [v][h]。
                let src = &arena[o..o + v_n];
                for (v, &w) in src.iter().enumerate() {
                    out[v * h_n + h] = w;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CardConfig, SlabGame};
    use slab_bunching::BunchingData;
    use slab_core::game::GameNode;
    use slab_core::{Card, Range, Rank, Suit};
    use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
    use slab_tree::bet_size::{BetSizeOptions, DonkSizeOptions};

    const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";

    /// 與 `examples/m2d_river_bunching.rs` 同 spot:river Td9d6h / Qc / 2c、1 家蓋牌 bunching。
    fn river_bunching_game() -> SlabGame {
        let flop = [
            Card::new(Rank::Ten, Suit::Diamonds),
            Card::new(Rank::Nine, Suit::Diamonds),
            Card::new(Rank::Six, Suit::Hearts),
        ];
        let card_config = CardConfig {
            range: [
                "66+,A8s+,A5s-A4s,AJo+,K9s+,KQo,QTs+,JTs,96s+,85s+,75s+,65s,54s"
                    .parse::<Range>()
                    .unwrap(),
                "QQ-22,AQs-A2s,ATo+,K5s+,KJo+,Q8s+,J8s+,T7s+,96s+,86s+,75s+,64s+,53s+"
                    .parse::<Range>()
                    .unwrap(),
            ],
            flop,
            turn: Some(Card::new(Rank::Queen, Suit::Clubs)),
            river: Some(Card::new(Rank::Two, Suit::Clubs)),
        };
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
            river_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: Some(donk_sizes),
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        };
        let action_tree = ActionTree::new(config).unwrap();
        let mut game = SlabGame::new(card_config, action_tree).unwrap();
        let fold_range: Range = FOLD_RANGE.parse().unwrap();
        let mut data = BunchingData::new(&[fold_range], flop).unwrap();
        data.process();
        game.set_bunching_effect(&data).unwrap();
        game
    }

    /// turn-initial spot 的 (CardConfig, ActionTree, flop)(turn=Qc 給定、river 由 chance 發;
    /// 對齊 game.rs::make_turn_card_config/tree;收斂常數 = m2b2_oracle_turn_bunching)。
    fn turn_cfg_tree() -> (CardConfig, ActionTree, [Card; 3]) {
        let flop = [
            Card::new(Rank::Ten, Suit::Diamonds),
            Card::new(Rank::Nine, Suit::Diamonds),
            Card::new(Rank::Six, Suit::Hearts),
        ];
        let card_config = CardConfig {
            range: [
                "66+,A8s+,A5s-A4s,AJo+,K9s+,KQo,QTs+,JTs,96s+,85s+,75s+,65s,54s"
                    .parse::<Range>()
                    .unwrap(),
                "QQ-22,AQs-A2s,ATo+,K5s+,KJo+,Q8s+,J8s+,T7s+,96s+,86s+,75s+,64s+,53s+"
                    .parse::<Range>()
                    .unwrap(),
            ],
            flop,
            turn: Some(Card::new(Rank::Queen, Suit::Clubs)),
            river: None,
        };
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
        (card_config, ActionTree::new(config).unwrap(), flop)
    }

    /// **turn-initial** bunching game(1 層 chance river-deal + turn-fold bunching 終端)。
    fn turn_bunching_game() -> SlabGame {
        let (cfg, tree, flop) = turn_cfg_tree();
        let mut game = SlabGame::new(cfg, tree).unwrap();
        let fold_range: Range = FOLD_RANGE.parse().unwrap();
        let mut data = BunchingData::new(&[fold_range], flop).unwrap();
        data.process();
        game.set_bunching_effect(&data).unwrap();
        game
    }

    /// 同 spot **非-bunching** turn game(Step 3 非退化參考:bunching 應使 EV 明顯改變)。
    fn turn_game_nobunch() -> SlabGame {
        let (cfg, tree, _) = turn_cfg_tree();
        SlabGame::new(cfg, tree).unwrap()
    }

    /// flop-initial spot 的 (CardConfig, ActionTree, flop)(對稱 Qh8d3c、QQ/99/AQs/KQs、單 75% bet;
    /// 對齊 game.rs::make_flop_card_config/tree;收斂常數 = m2b2_oracle_flop_bunching)。
    fn flop_cfg_tree() -> (CardConfig, ActionTree, [Card; 3]) {
        let flop = [
            Card::new(Rank::Queen, Suit::Hearts),
            Card::new(Rank::Eight, Suit::Diamonds),
            Card::new(Rank::Three, Suit::Clubs),
        ];
        let card_config = CardConfig {
            range: [
                "QQ,99,AQs,KQs".parse::<Range>().unwrap(),
                "QQ,99,AQs,KQs".parse::<Range>().unwrap(),
            ],
            flop,
            turn: None,
            river: None,
        };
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
            // 對齊 game.rs::make_flop_action_tree:**不強制 allin**(0.0/0.0)→ 樹小(每節點 2-3 動作);
            // 用 1.5/0.15 會加 all-in 線 → 不同 spot(EV −0.624 而非 −0.555)。
            add_allin_threshold: 0.0,
            force_allin_threshold: 0.0,
            merging_threshold: 0.1,
        };
        (card_config, ActionTree::new(config).unwrap(), flop)
    }

    /// **flop-initial** bunching game(2 層 chance + flop-fold + turn-fold + river-fold/showdown bunching 終端)。
    fn flop_bunching_game() -> SlabGame {
        let (cfg, tree, flop) = flop_cfg_tree();
        let mut game = SlabGame::new(cfg, tree).unwrap();
        let fold_range: Range = FOLD_RANGE.parse().unwrap();
        let mut data = BunchingData::new(&[fold_range], flop).unwrap();
        data.process();
        game.set_bunching_effect(&data).unwrap();
        game
    }

    /// 同 spot **非-bunching** flop game(Step 3 非退化參考)。
    fn flop_game_nobunch() -> SlabGame {
        let (cfg, tree, _) = flop_cfg_tree();
        SlabGame::new(cfg, tree).unwrap()
    }

    /// **2 家蓋牌** flop-initial bunching game(寬範圍 Part 2 int16 **scale≠1** 路徑驗證)。
    /// 2 家 → arena 組合計數 max≈5.9e4 > 32767 → per-arena scale≈1.7~1.8(非 1)→ 走量化(非位元等同)路徑。
    fn flop_bunching_game_2fold() -> SlabGame {
        let (cfg, tree, flop) = flop_cfg_tree();
        let mut game = SlabGame::new(cfg, tree).unwrap();
        let fr: Range = FOLD_RANGE.parse().unwrap();
        let mut data = BunchingData::new(&[fr, fr], flop).unwrap();
        data.process();
        game.set_bunching_effect(&data).unwrap();
        game
    }

    /// 逐元素相對容差比對(`rel = |g-w|/(1+|w|)`;近零含絕對下限,避免抵消放大假陰)。
    /// 索引/轉置錯位會放大成數量級偏差被攔下;f64 累加序差異 ~1e-7、f32-acc ~1e-3 落在容差內。
    /// 回傳實測 max_rel(供精度成本回報)。
    fn assert_close_tol(got: &[f32], want: &[f32], tol: f64, tag: &str) -> f64 {
        assert_eq!(got.len(), want.len(), "{tag}: 長度不符");
        let mut max_rel = 0.0f64;
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let d = (g - w).abs() as f64;
            let rel = d / (1.0 + w.abs() as f64);
            if rel > max_rel {
                max_rel = rel;
            }
            assert!(rel <= tol, "{tag}: h={i} got={g} want={w} (rel={rel:.3e} > tol={tol:.0e})");
        }
        println!("{tag}: max_rel={max_rel:.3e} (n={})", got.len());
        max_rel
    }

    /// **M1 對齊 gate(silent-error 防線)**:transposed bunching arena 的 dense matvec
    /// 須逐手重現 CPU `evaluate_fold_bunching` / `evaluate_showdown_bunching`。
    #[test]
    fn m1_bunching_transposed_arena_matches_cpu() {
        let game = river_bunching_game();
        let turn = Card::new(Rank::Queen, Suit::Clubs).index();
        let river = Card::new(Rank::Two, Suit::Clubs).index();
        let pair = card_pair_to_index(turn, river);

        // bunching 已啟用(set_bunching_effect 成功 → dead_cards>0、strength 已填)。
        assert!(game.bunching_num_dead_cards > 0, "bunching 應已啟用");
        assert!(!game.bunching_strength.is_empty(), "bunching_strength 應已填");

        for player in 0..2usize {
            let opp = player ^ 1;
            let h_n = game.private_cards[player].len();
            let v_n = game.private_cards[opp].len();
            assert!(h_n > 0 && v_n > 0);

            let arena_t = game.build_bunching_arena_transposed(player, turn, river);
            assert_eq!(arena_t.len(), v_n * h_n);

            let off = &game.bunching_num_river[player][pair];
            let arena = &game.bunching_arena;
            let hero_str = &game.bunching_strength[pair][player];
            let opp_str = &game.bunching_strength[pair][opp];
            assert_eq!(hero_str.len(), h_n, "hero 強度長度須 = H_player");
            assert_eq!(opp_str.len(), v_n, "opp 強度長度須 = H_opp");

            // 合成 cfreach(對手側,長度 v_n)= 斜坡 + 偏移,避免全等值掩蓋索引錯位。
            let cfreach: Vec<f32> = (0..v_n).map(|v| 0.1 + (v as f32) * 0.013).collect();

            // ── FOLD ──:CPU ground truth。
            let payoff = 0.37f32;
            let mut want_fold = vec![0.0f32; h_n];
            slab_equity::evaluate_fold_bunching(&mut want_fold, payoff, &cfreach, off, arena, v_n);
            // dense transposed matvec(f64 累加,末段轉 f32)。
            let mut got_fold = vec![0.0f32; h_n];
            for (h, gh) in got_fold.iter_mut().enumerate() {
                if off[h] != 0 {
                    let mut acc = 0.0f64;
                    for v in 0..v_n {
                        acc += (cfreach[v] * arena_t[v * h_n + h]) as f64;
                    }
                    *gh = (payoff as f64 * acc) as f32;
                }
            }
            assert_close_tol(&got_fold, &want_fold, 1e-3, &format!("fold p{player}"));

            // ── SHOWDOWN ──(river;無 rake → tie=0)。
            let (win, lose, tie) = (0.5f32, -0.5f32, 0.0f32);
            let mut want_sd = vec![0.0f32; h_n];
            slab_equity::evaluate_showdown_bunching(
                &mut want_sd, win, lose, tie, &cfreach, off, arena, v_n, opp_str, hero_str,
            );
            let mut got_sd = vec![0.0f32; h_n];
            for (h, gh) in got_sd.iter_mut().enumerate() {
                if off[h] != 0 {
                    let th = hero_str[h];
                    let mut acc = 0.0f64;
                    for v in 0..v_n {
                        let z = if opp_str[v] < th {
                            win
                        } else if opp_str[v] > th {
                            lose
                        } else {
                            tie
                        };
                        acc += (cfreach[v] * arena_t[v * h_n + h] * z) as f64;
                    }
                    *gh = acc as f32;
                }
            }
            assert_close_tol(&got_sd, &want_sd, 1e-3, &format!("showdown p{player}"));
        }
    }

    /// **M1b GPU 正確性 gate**:實際 GPU dense 終端 kernel(`dense_terminal_eval`)須重現
    /// CPU `evaluate_*_bunching`。f64-acc → 證 kernel 數學/佈局正確(~1e-4);f32-acc → 量消費級
    /// Blackwell f32 累加精度成本(供 M2 容差預算)。無 CUDA(no_cuda build)時自動跳過。
    #[test]
    fn m1b_gpu_dense_terminal_matches_cpu() {
        use slab_equity_cuda::dense_terminal_eval;
        let game = river_bunching_game();
        let turn = Card::new(Rank::Queen, Suit::Clubs).index();
        let river = Card::new(Rank::Two, Suit::Clubs).index();
        let pair = card_pair_to_index(turn, river);

        let mut max_f32_rel = 0.0f64;
        for player in 0..2usize {
            let opp = player ^ 1;
            let h_n = game.private_cards[player].len();
            let v_n = game.private_cards[opp].len();
            let arena_t = game.build_bunching_arena_transposed(player, turn, river);
            let off = &game.bunching_num_river[player][pair];
            let arena = &game.bunching_arena;
            let hero_str = &game.bunching_strength[pair][player];
            let opp_str = &game.bunching_strength[pair][opp];
            let cfreach: Vec<f32> = (0..v_n).map(|v| 0.1 + (v as f32) * 0.013).collect();

            // ── FOLD ──:CPU ground truth。
            let payoff = 0.37f32;
            let mut want_fold = vec![0.0f32; h_n];
            slab_equity::evaluate_fold_bunching(&mut want_fold, payoff, &cfreach, off, arena, v_n);
            match dense_terminal_eval(&arena_t, &cfreach, opp_str, hero_str, true, false, payoff, 0.0, 0.0) {
                Err(-1) => {
                    println!("no_cuda build → 跳過 GPU dense 終端 gate");
                    return;
                }
                Err(rc) => panic!("GPU fold f64 rc={rc}"),
                Ok(got) => {
                    assert_close_tol(&got, &want_fold, 1e-4, &format!("GPU-f64 fold p{player}"));
                }
            }
            let got_f32 = dense_terminal_eval(&arena_t, &cfreach, opp_str, hero_str, true, true, payoff, 0.0, 0.0)
                .expect("GPU fold f32");
            max_f32_rel = max_f32_rel.max(assert_close_tol(&got_f32, &want_fold, 3e-3, &format!("GPU-f32 fold p{player}")));

            // ── SHOWDOWN ──(river;tie=0)。
            let (win, lose) = (0.5f32, -0.5f32);
            let mut want_sd = vec![0.0f32; h_n];
            slab_equity::evaluate_showdown_bunching(
                &mut want_sd, win, lose, 0.0, &cfreach, off, arena, v_n, opp_str, hero_str,
            );
            let got_sd64 = dense_terminal_eval(&arena_t, &cfreach, opp_str, hero_str, false, false, 0.0, win, lose)
                .expect("GPU showdown f64");
            assert_close_tol(&got_sd64, &want_sd, 1e-4, &format!("GPU-f64 showdown p{player}"));
            let got_sd32 = dense_terminal_eval(&arena_t, &cfreach, opp_str, hero_str, false, true, 0.0, win, lose)
                .expect("GPU showdown f32");
            max_f32_rel = max_f32_rel.max(assert_close_tol(&got_sd32, &want_sd, 3e-3, &format!("GPU-f32 showdown p{player}")));
        }
        println!("M1b GPU dense 終端:f64-acc 對 CPU 通過;f32-acc 最大相對誤差 = {max_f32_rel:.3e}");
    }

    /// **M2 GPU bunching 收斂 gate(主 go/no-go,#[ignore] release)**:首度 GPU 上跑 bunching
    /// (dense 終端取代 incl-excl,wave 路徑)→ 下載策略 → 寫回 CPU game → `compute_exploitability`/
    /// `current_ev`/root 頻率 須對 **m2d CPU Nash**(逐位元驗過的 `m2d_oracle_river_bunching_cross_validation`:
    /// expl 0.002252、EV ∓6.911655、root 0.696583/0.303417/0、`bunching_num_combinations`=7297429)收斂。
    /// GPU dense bunching 若錯(arena/強度/除數/sign)→ 不會收斂到此 Nash → fail。
    #[test]
    #[ignore = "heavy(相對): GPU bunching wave 2000 迭代;以 --release -- --ignored 跑"]
    fn m2_gpu_river_bunching_converges_to_cpu() {
        use crate::solver::DiscountParams;
        const ORACLE_EV_OOP: f32 = -6.911655;
        const ORACLE_EV_IP: f32 = 6.911655;
        const ORACLE_FREQ: [f32; 3] = [0.696583, 0.303417, 0.0];
        const ITERS: u32 = 2000;
        let pot = 200.0f32;
        let tol = pot * 0.005; // 1.0

        // GPU:bunching 啟用 → wave 終端走 dense matvec。
        let gpu = river_bunching_game();
        let u = gpu.extract_gpu_upload_data();
        assert!(u.bunching_enabled, "bunching 應啟用");
        assert!(!u.bunch_arena[0].is_empty() && !u.bunch_arena[1].is_empty(), "bunch arena 兩方應非空");
        assert!((u.bunching_num_combinations - 7297429.0).abs() < 1.0, "bunching_num_combinations 應≈7297429");
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u)
            .expect("GpuRiverSolver::new 應成功(本機有 CUDA)");
        let disc: Vec<f32> = (0..ITERS)
            .flat_map(|t| {
                let p = DiscountParams::new(t);
                [p.alpha_t, p.beta_t, p.gamma_t]
            })
            .collect();
        solver.run_persistent_wave(&disc).expect("wave 2000 iters");
        let (g_strat, _) = solver.download_strategy_regrets().expect("GPU download");

        // 寫回新 CPU bunching game(decision 節點、arena 順序 = strat_offset 佈局)。
        let mut game = river_bunching_game();
        {
            let mut off = 0usize;
            for n in &game.node_arena {
                if !n.is_terminal() && !n.is_chance() {
                    let s = n.strategy.as_mut_slice();
                    let len = s.len();
                    s.copy_from_slice(&g_strat[off..off + len]);
                    off += len;
                }
            }
            assert_eq!(off, g_strat.len(), "寫回長度須 = strat_total_len");
        }

        // CPU best-response(bunching 終端評估)算 exploitability/EV → 證 GPU dense bunching 解正確。
        let expl = game.compute_exploitability();
        let ev = game.current_ev();
        let num_hands = game.private_cards[0].len();
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        let n_act = strat.len() / num_hands;
        let mut freqs = [0.0f32; 3];
        for (a, f) in freqs.iter_mut().enumerate().take(n_act.min(3)) {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            *f = (s / wsum) as f32;
        }
        println!(
            "M2 GPU river-bunching({ITERS} iters): expl={expl}, EV=[{},{}], root_freq={freqs:?}",
            ev[0], ev[1]
        );

        assert!(expl < tol, "GPU bunching exploitability={expl} 應 < {tol}(收斂到 Nash)");
        assert!((ev[0] - ORACLE_EV_OOP).abs() < tol, "OOP EV GPU={} oracle={ORACLE_EV_OOP}", ev[0]);
        assert!((ev[1] - ORACLE_EV_IP).abs() < tol, "IP EV GPU={} oracle={ORACLE_EV_IP}", ev[1]);
        assert!((ev[0] + ev[1]).abs() < 0.05, "EV 零和,got {}+{}", ev[0], ev[1]);
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            assert!((freqs[a] - oracle_f).abs() < 0.02, "action {a} freq GPU={} oracle={oracle_f}", freqs[a]);
        }
    }

    /// **M2 Step 3 增量0(chance_factor for bunching)**:bunching 啟用時 chance node `cf = base − dead`
    /// (turn-deal 45−dead / river-deal 44−dead;對齊 game.rs::chance_factor)。turn-initial 全 chance =
    /// river-deal(turn 固定 → cf 44−2=42);flop-initial 兩層(turn-deal 45−2=43 + river-deal 44−2=42)。
    /// 這是 Step 3 的單點生死門(cf 錯一格 → reach 系統偏移 → 靜默收斂到錯 Nash)。零 kernel 改。
    /// (#[ignore]:bunching process() 建 C(49,5/6) 表慢。)
    #[test]
    #[ignore = "heavy: bunching process() 建 C(49,5/6) 表;以 --release -- --ignored 跑"]
    fn m2_step3_bunching_chance_factor_values() {
        // turn-initial:turn=Qc 固定 → 全 chance 皆 river-deal → cf = 44−2 = 42。
        let g = turn_bunching_game();
        assert_eq!(g.bunching_num_dead_cards, 2, "1 家蓋牌 → dead=2");
        let u = g.extract_gpu_upload_data();
        let mut n_chance = 0;
        for nd in &u.nodes {
            if nd.is_chance == 1 {
                n_chance += 1;
                assert_ne!(nd.turn_card, 0xFF, "turn-initial chance 應全為 river-deal(turn 固定)");
                assert_eq!(nd.cf, 44 - 2, "river-deal cf 須 = 44−dead");
            }
        }
        assert!(n_chance > 0, "turn-initial 應有 chance 節點");

        // flop-initial:兩層 chance → turn-deal cf=43、river-deal cf=42。
        let gf = flop_bunching_game();
        assert_eq!(gf.bunching_num_dead_cards, 2);
        let uf = gf.extract_gpu_upload_data();
        let (mut td, mut rd) = (false, false);
        for nd in &uf.nodes {
            if nd.is_chance == 1 {
                if nd.turn_card == 0xFF {
                    assert_eq!(nd.cf, 45 - 2, "turn-deal cf 須 = 45−dead");
                    td = true;
                } else {
                    assert_eq!(nd.cf, 44 - 2, "river-deal cf 須 = 44−dead");
                    rd = true;
                }
            }
        }
        assert!(td && rd, "flop-initial 應有兩層 chance(turn-deal 45−dead + river-deal 44−dead)");
        // 零回歸(bunching off → dead=0 → cf 45/44 位元同舊)由 p2g/p3c 非bunching gate 覆蓋。
        println!("M2 Step3 增量0:cf=base−dead 驗證通過(turn-initial 42、flop-initial 43/42)");
    }

    /// GPU wave 解 `game`(`iters` 迭代)→ 寫回策略 → 回 (exploitability, current_ev, root 動作頻率)。
    /// `n_act` = root 動作數(頻率向量長度)。供 Step 3 turn/flop bunching 收斂 gate 與非退化參考共用。
    fn gpu_wave_solve_stats(game: SlabGame, iters: u32, n_act: usize) -> (f32, [f32; 2], Vec<f32>) {
        gpu_wave_solve_stats_opt(game, iters, n_act, false)
    }

    /// 同 [`gpu_wave_solve_stats`],但 `fp16`=true 時用 fp16 暫態 buffer(寬範圍 Part 3)。回傳同 (expl, ev, freq)。
    fn gpu_wave_solve_stats_opt(mut game: SlabGame, iters: u32, n_act: usize, fp16: bool) -> (f32, [f32; 2], Vec<f32>) {
        use crate::solver::DiscountParams;
        let u = game.extract_gpu_upload_data();
        let solver = if fp16 {
            slab_equity_cuda::GpuRiverSolver::new_batched_opts(&u, 1, true)
        } else {
            slab_equity_cuda::GpuRiverSolver::new(&u)
        }
        .expect("GpuRiverSolver::new(本機 CUDA)");
        let disc: Vec<f32> = (0..iters)
            .flat_map(|t| {
                let p = DiscountParams::new(t);
                [p.alpha_t, p.beta_t, p.gamma_t]
            })
            .collect();
        solver.run_persistent_wave(&disc).expect("wave");
        let (g_strat, _) = solver.download_strategy_regrets().expect("download");
        drop(solver); // 釋放對 u 內陣列的借用(u 仍擁有,隨後不再用)
        {
            let mut off = 0usize;
            for n in &game.node_arena {
                if !n.is_terminal() && !n.is_chance() {
                    let s = n.strategy.as_mut_slice(); // CellVec 內部可變
                    let len = s.len();
                    s.copy_from_slice(&g_strat[off..off + len]);
                    off += len;
                }
            }
            assert_eq!(off, g_strat.len(), "寫回長度須 = strat_total_len(T11)");
        }
        let expl = game.compute_exploitability();
        let ev = game.current_ev();
        let num_hands = game.private_cards[0].len();
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        let mut freqs = vec![0.0f32; n_act];
        for (a, f) in freqs.iter_mut().enumerate() {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            *f = (s / wsum) as f32;
        }
        (expl, ev, freqs)
    }

    /// D 驗證用:GPU wave 解 `game`(`iters` 迭代、指定 `phases`)→ 回下載的 (strategy, regrets) 原始向量。
    /// `phases=7` = 正常(D register-block K-block on);`phases=15`(=7|8)= 全工作但**停用 K-block**
    /// (bunching 走 per-terminal dense `rcfr_dense_bunching_block`)。供 D 主 gate 比對兩路徑端到端等價。
    fn gpu_wave_strat_regrets(game: &SlabGame, iters: u32, phases: u32) -> (Vec<f32>, Vec<f32>) {
        use crate::solver::DiscountParams;
        let u = game.extract_gpu_upload_data();
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u).expect("GpuRiverSolver::new(本機 CUDA)");
        let disc: Vec<f32> = (0..iters)
            .flat_map(|t| {
                let p = DiscountParams::new(t);
                [p.alpha_t, p.beta_t, p.gamma_t]
            })
            .collect();
        solver.run_persistent_wave_phases(&disc, phases).expect("wave phases");
        let out = solver.download_strategy_regrets().expect("download");
        drop(solver); // 釋放對 u 內陣列的借用
        out
    }

    /// **D 主 gate(register-block 終端,#[ignore] release)**:同一 bunching spot,GPU wave 跑
    /// K-block on(`phases=7`)vs off(`phases=15` → per-terminal dense)→ 下載 strategy/regrets **逐位元相同**。
    /// 立論:K-block 數學上與 per-terminal dense 等價(各 `acc[k]` 與 `rcfr_dense_bunching_block` **同序逐 v 累加、
    /// 同運算元、同 f32 op**;scalar 施加位置對齊 —— fold 在 sum 後乘 payoff、showdown win/lose 入迴圈內 z;
    /// 共用「已載入的同值 w」與「重載同值」位元一致),且 bunching wave 全程**無 atomic / 無 smem-reduce** →
    /// 決定性、run-to-run 可重現 → 可要求 `==`(以 bit pattern 比)。**比收斂容差強**:任何 tile 切段/索引/
    /// scalar/累加順序錯一格即非位元相同 → 立刻抓出(免疫 loose-tol 假過)。用 flop-initial(三板態 fold +
    /// showdown 全覆蓋、含 K>1 tile 同板同型多終端)。
    #[test]
    #[ignore = "heavy: GPU flop bunching wave ×2(K-block on/off)逐位元比對;--release -- --ignored"]
    fn d_kblock_bit_identical_to_per_terminal() {
        const ITERS: u32 = 200;
        let g_on = flop_bunching_game();
        let g_off = flop_bunching_game();
        let (s_on, r_on) = gpu_wave_strat_regrets(&g_on, ITERS, 7); // K-block on(正常)
        let (s_off, r_off) = gpu_wave_strat_regrets(&g_off, ITERS, 15); // K-block off(per-terminal dense)
        assert_eq!(s_on.len(), s_off.len(), "strategy 長度一致");
        assert_eq!(r_on.len(), r_off.len(), "regrets 長度一致");
        // bit-pattern 比對(精確、且避 float_cmp lint;期望差異數 = 0)。
        let s_diff = s_on.iter().zip(&s_off).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let r_diff = r_on.iter().zip(&r_off).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let s_max = s_on.iter().zip(&s_off).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let r_max = r_on.iter().zip(&r_off).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!(
            "D K-block on vs off({ITERS}): strat diff={s_diff}/{} maxabs={s_max:e}; regret diff={r_diff}/{} maxabs={r_max:e}",
            s_on.len(),
            r_on.len()
        );
        assert_eq!(s_diff, 0, "K-block strategy 應逐位元等同 per-terminal dense(maxabs={s_max:e})");
        assert_eq!(r_diff, 0, "K-block regrets 應逐位元等同 per-terminal dense(maxabs={r_max:e})");
    }

    /// **M2 Step 3 增量1 主 gate(turn-initial bunching,#[ignore] release)**:GPU 跑 turn-initial
    /// bunching(1 層 chance river-deal + turn-fold dense bunching 終端 + cf=44−dead)→ 收斂到
    /// CPU Nash(重用 m2b2_oracle_turn_bunching:EV ∓7.003328、root 0.953438/0.046562、expl≈0.008253)。
    /// 涵蓋 cf 修正(增量0)+ turn-fold arena dispatch(增量1)端到端。
    #[test]
    #[ignore = "heavy(相對): GPU turn bunching wave 2000 迭代 + bunching process();以 --release -- --ignored 跑"]
    fn p3d_turn_bunching_converges_to_cpu() {
        const ORACLE_EV_OOP: f32 = -7.003328;
        const ORACLE_EV_IP: f32 = 7.003328;
        const ORACLE_FREQ: [f32; 4] = [0.953438, 0.046562, 0.0, 0.0];
        const ITERS: u32 = 2000;
        let pot = 200.0f32;
        let tol = pot * 0.005;

        // 上傳前置斷言(防上傳半成品靜默過)。
        let gpu = turn_bunching_game();
        let u = gpu.extract_gpu_upload_data();
        assert!(u.bunching_enabled && u.num_chance > 0, "turn-initial bunching(有 chance)");
        assert!(!u.bunch_arena_turn[0].is_empty() && !u.bunch_arena_turn[1].is_empty(), "turn-fold arena 兩方非空");
        assert_eq!(u.bunch_arena_turn_off[0].len(), 53, "turn off CSR 長須 = 53(FIX#1 off-by-one 防線)");
        assert!((u.bunching_num_combinations - gpu.bunching_num_combinations).abs() < 1e-9, "T3:GPU 除數 = CPU bunching_num_combinations");
        drop(u);
        drop(gpu);

        // 非退化參考:同 spot **非-bunching** GPU 解(bunching 應使 EV + 策略明顯改變;抓靜默 fallback)。
        let (_, m1_ev, m1_freq) = gpu_wave_solve_stats(turn_game_nobunch(), ITERS, 4);
        let (expl, ev, freqs) = gpu_wave_solve_stats(turn_bunching_game(), ITERS, 4);
        println!(
            "P3d GPU turn-bunching({ITERS}): expl={expl}, EV=[{},{}], freq={freqs:?}; M1(非bunching) EV_OOP={} freq0={}",
            ev[0], ev[1], m1_ev[0], m1_freq[0]
        );

        assert!(expl < 0.05, "GPU turn-bunching exploitability={expl} 應收斂(<0.05)");
        assert!((ev[0] - ORACLE_EV_OOP).abs() < tol, "OOP EV GPU={} oracle={ORACLE_EV_OOP}", ev[0]);
        assert!((ev[1] - ORACLE_EV_IP).abs() < tol, "IP EV GPU={} oracle={ORACLE_EV_IP}", ev[1]);
        assert!((ev[0] + ev[1]).abs() < 0.05, "EV 零和,got {}+{}", ev[0], ev[1]);
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            assert!((freqs[a] - oracle_f).abs() < 0.02, "action {a} freq GPU={} oracle={oracle_f}", freqs[a]);
        }
        // 非退化(T14):bunching 改 EV(>0.05)且改策略(>0.005)→ 證走 bunching 路徑、非靜默 fallback。
        assert!((ev[0] - m1_ev[0]).abs() > 0.05, "bunching EV_OOP={} 應 ≠ M1 非bunching={}", ev[0], m1_ev[0]);
        assert!((freqs[0] - m1_freq[0]).abs() > 0.005, "bunching root freq0={} 應 ≠ M1={}", freqs[0], m1_freq[0]);
    }

    /// **M2 Step 3 增量2 主 gate(flop-initial bunching,#[ignore] release)= flop-lib 全鏈**:GPU 跑
    /// flop-initial bunching(2 層 chance turn-deal→river-deal、cf 43/42、flop-fold + turn-fold +
    /// river-fold/showdown dense bunching 終端)→ 收斂到 CPU Nash(重用 m2b2_oracle_flop_bunching:
    /// EV ∓0.555152、root 0.843265/0.156735、expl 0.002935)。**三板態 fold dispatch 全覆蓋**。
    #[test]
    #[ignore = "heavy(相對): GPU flop bunching wave 1000 迭代(2 層 chance)+ bunching process(C(49,4/5/6));以 --release -- --ignored 跑"]
    fn p3e_flop_bunching_converges_to_cpu() {
        const ORACLE_EV_OOP: f32 = -0.555152;
        const ORACLE_EV_IP: f32 = 0.555152;
        const ORACLE_FREQ: [f32; 2] = [0.843265, 0.156735];
        const ITERS: u32 = 1000;
        let pot = 60.0f32;
        let tol = pot * 0.005; // 0.3

        // 上傳前置斷言:三板態 arena 皆非空(flop-initial 同時有 flop-fold / turn-fold / river)。
        let gpu = flop_bunching_game();
        let u = gpu.extract_gpu_upload_data();
        assert!(u.bunching_enabled && u.num_chance > 0, "flop-initial bunching(2 層 chance)");
        assert!(!u.bunch_arena_flop[0].is_empty() && !u.bunch_arena_flop[1].is_empty(), "flop-fold arena 兩方非空");
        assert!(!u.bunch_arena_turn[0].is_empty(), "turn-fold arena 非空(flop-initial 含 turn-fold)");
        assert!(!u.bunch_arena[0].is_empty(), "river arena 非空(showdown/river-fold)");
        assert!((u.bunching_num_combinations - gpu.bunching_num_combinations).abs() < 1e-9, "T3:除數一致");
        drop(u);
        drop(gpu);

        // 非退化參考:同 spot 非-bunching GPU 解(flop bunching 效應僅 ~0.00215 籌碼 → 用策略差抓 fallback)。
        let (_, m1_ev, m1_freq) = gpu_wave_solve_stats(flop_game_nobunch(), ITERS, 2);
        let (expl, ev, freqs) = gpu_wave_solve_stats(flop_bunching_game(), ITERS, 2);
        println!(
            "P3e GPU flop-bunching({ITERS}): expl={expl}, EV=[{},{}], freq={freqs:?}; M1(非bunching) EV_OOP={} freq0={}",
            ev[0], ev[1], m1_ev[0], m1_freq[0]
        );

        assert!(expl < 0.3, "GPU flop-bunching exploitability={expl} 應收斂");
        assert!((ev[0] - ORACLE_EV_OOP).abs() < tol, "OOP EV GPU={} oracle={ORACLE_EV_OOP}", ev[0]);
        assert!((ev[1] - ORACLE_EV_IP).abs() < tol, "IP EV GPU={} oracle={ORACLE_EV_IP}", ev[1]);
        assert!((ev[0] + ev[1]).abs() < 0.05, "EV 零和,got {}+{}", ev[0], ev[1]);
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            assert!((freqs[a] - oracle_f).abs() < 0.02, "action {a} freq GPU={} oracle={oracle_f}", freqs[a]);
        }
        // 非退化(T14):flop bunching 效應小(EV ~0.00215,被 f32 噪訊掩蓋)→ 用 **策略頻率差**(~0.0167,
        // 遠高於噪訊)抓「靜默 fallback 到非-bunching incl-excl」:bunching root freq0 須明顯 ≠ M1。
        assert!(
            (freqs[0] - m1_freq[0]).abs() > 0.005,
            "bunching root freq0={} 應明顯 ≠ M1 非bunching={}(否則靜默 fallback)",
            freqs[0], m1_freq[0]
        );
    }

    /// **寬範圍 Part 2 int16 scale≠1 主 gate(#[ignore] release)**:2 家蓋牌 flop-initial bunching(arena
    /// 組合計數 max≈5.9e4 > 32767 → per-arena scale≈1.7~1.8 → 走**量化**路徑,非位元等同)。GPU int16 解 →
    /// 寫回 CPU → **CPU(f32 全精度)best-response exploitability**。立論:量化相對誤差 ≤5.7e-5 « 0.5% pot →
    /// int16 解仍是 f32 真實賽局的近-Nash → CPU f32 BR 測得 expl 仍小。**這是 scale≠1 路徑的唯一數值驗證**
    /// (1 家 scale=1 路徑已由 m2/p3d/p3e/d-kblock 位元等同證 kernel 機制正確;此 gate 證量化精度足夠)。
    /// 無 2 家 oracle 常數 → 斷言:收斂(expl 小)+ 零和 + scale>1(確證走量化路徑)+ 非退化(≠非bunching)。
    #[test]
    #[ignore = "heavy(相對): GPU 2 家 flop bunching wave 1000 迭代 + 2 家 bunching process;--release -- --ignored"]
    fn p3f_flop_2fold_bunching_int16_scale_converges() {
        const ITERS: u32 = 1000;
        let pot = 60.0f32;

        // 上傳前置斷言:確證走 scale≠1 量化路徑(2 家 arena max>32767)。
        let gpu = flop_bunching_game_2fold();
        let u = gpu.extract_gpu_upload_data();
        assert!(u.bunching_enabled && u.num_chance > 0, "2 家 flop-initial bunching");
        assert!(
            u.bunch_arena_scale[0] > 1.0 && u.bunch_arena_flop_scale[0] > 1.0,
            "2 家蓋牌 river/flop scale 須>1.0(走量化路徑),got river={} flop={}",
            u.bunch_arena_scale[0], u.bunch_arena_flop_scale[0]
        );
        println!(
            "P3f 2家 scale: river={:.4} turn={:.4} flop={:.4}; num_comb={:.0}",
            u.bunch_arena_scale[0], u.bunch_arena_turn_scale[0], u.bunch_arena_flop_scale[0], u.bunching_num_combinations
        );
        drop(u);
        drop(gpu);

        // 非退化參考(非-bunching)+ 2 家 bunching int16 解。
        let (_, m1_ev, m1_freq) = gpu_wave_solve_stats(flop_game_nobunch(), ITERS, 2);
        let (expl, ev, freqs) = gpu_wave_solve_stats(flop_bunching_game_2fold(), ITERS, 2);
        println!(
            "P3f GPU 2家 flop-bunching(int16,{ITERS}): expl={expl}, EV=[{},{}], freq={freqs:?}; M1 EV_OOP={} freq0={}",
            ev[0], ev[1], m1_ev[0], m1_freq[0]
        );

        // CPU f32 best-response exploitability 小 → int16(scale≈1.72)解是 f32 真實賽局近-Nash(量化精度足)。
        assert!(expl < 0.3, "GPU 2家 int16 bunching exploitability={expl} 應收斂(<0.5% pot=0.3)→ 量化精度足");
        assert!((ev[0] + ev[1]).abs() < 0.05, "EV 零和,got {}+{}", ev[0], ev[1]);
        // 非退化:2 家 bunching 效應應使策略明顯 ≠ 非-bunching(抓靜默 fallback / scale 套錯歸零)。
        assert!(
            (freqs[0] - m1_freq[0]).abs() > 0.005,
            "2家 bunching root freq0={} 應明顯 ≠ M1 非bunching={}",
            freqs[0], m1_freq[0]
        );
        let _ = pot;
    }

    /// **寬範圍 Part 3 × Part 2 交互 gate(int16 arena × fp16 scratch,#[ignore] release)**:2 家蓋牌 flop bunching
    /// (int16 arena scale≈1.42-1.49)**同時**開 fp16 暫態 buffer → 兩個獨立有損格式在同一 f32 累加裡相乘。
    /// 驗其誤差不破壞性疊加:fp16 解 CPU f32 BR expl 仍小、貼近 f32-scratch 模式、零和、非退化。
    /// (深層 fp16 下溢已由 `lib_flop_fp16_scratch_converges` 在 961K 深樹覆蓋;此 gate 專攻 int16×fp16 疊加。)
    #[test]
    #[ignore = "heavy: GPU 2 家 flop bunching f32+fp16 各 1000 迭代;--release -- --ignored"]
    fn p3g_flop_2fold_int16_arena_fp16_scratch_converges() {
        const ITERS: u32 = 1000;
        // f32-scratch(int16 arena)vs fp16-scratch(int16 arena)——同 spot 兩模式。
        let (e32, ev32, f32f) = gpu_wave_solve_stats_opt(flop_bunching_game_2fold(), ITERS, 2, false);
        let (e16, ev16, f16f) = gpu_wave_solve_stats_opt(flop_bunching_game_2fold(), ITERS, 2, true);
        let (_, m1_ev, m1_freq) = gpu_wave_solve_stats(flop_game_nobunch(), ITERS, 2);
        println!(
            "P3g 2家 int16×fp16({ITERS}): f32 expl={e32:.6} EV=[{:.4},{:.4}] | fp16 expl={e16:.6} EV=[{:.4},{:.4}] freq0 {:.4}vs{:.4}; M1 EV0={:.4}",
            ev32[0], ev32[1], ev16[0], ev16[1], f32f[0], f16f[0], m1_ev[0]
        );
        assert!(e16 < 0.3, "int16×fp16 exploitability={e16} 應收斂(<0.5% pot=0.3)→ 兩有損格式不破壞性疊加");
        assert!((e16 - e32).abs() < 0.5 * e32 + 0.02, "fp16 expl={e16} 應貼近 f32-scratch expl={e32}");
        assert!((ev16[0] - ev32[0]).abs() < 0.02, "int16×fp16 EV 應貼近 f32-scratch EV");
        assert!((ev16[0] + ev16[1]).abs() < 0.01, "EV 零和(緊),got {}+{}", ev16[0], ev16[1]);
        // 非退化:bunching 效應仍在(≠非-bunching)→ 抓兩有損格式之一靜默歸零。
        assert!((f16f[0] - m1_freq[0]).abs() > 0.005, "int16×fp16 root freq0={} 應明顯 ≠ M1 非bunching={}", f16f[0], m1_freq[0]);
    }
}
