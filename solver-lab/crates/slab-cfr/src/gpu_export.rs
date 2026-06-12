//! M3 Phase 1 — S1:從 `SlabGame` 抽取 **river-only 全-CFR-on-GPU** 的一次性上傳資料。
//!
//! **純 Rust、無 GPU 呼叫**(只讀 SlabGame 欄位、攤平成 [`GpuUploadData`])。**不改既有引擎**。
//! 前置:river-only spot(`card_config.turn/river` 已定、無 chance 節點)。後續 S2 以此上傳 GPU。

use crate::game::{SlabGame, SwapList};
use slab_core::game::{GameNode, PLAYER_FOLD_FLAG, PLAYER_MASK};
use slab_equity_cuda::{GpuStrengthItem, GpuUploadData};

impl SlabGame {
    /// 抽取 river-only 全-CFR-on-GPU 的上傳資料(節點拓樸 + 單一 (turn,river) 牌對靜態表)。
    ///
    /// `strat_offset`:各 decision 節點在 flat `d_strategy`/`d_regrets` 緩衝的 element 起點
    /// (依 arena 順序累加 `num_actions * H_player`);終端節點為 `u32::MAX`。
    pub fn extract_gpu_upload_data(&self) -> GpuUploadData {
        let h = [self.private_cards[0].len(), self.private_cards[1].len()];
        let max_h = h[0].max(h[1]);
        let mut nodes = Vec::with_capacity(self.node_arena.len());
        let (mut num_decision, mut num_terminal, mut num_chance) = (0u32, 0u32, 0u32);
        let mut strat_off = 0u32;
        // P2:chance 同構 flat 陣列(river-only 時全空)。
        let mut iso_rep: Vec<u16> = Vec::new();
        let mut iso_card_suit: Vec<u8> = Vec::new();
        let mut iso_perm: Vec<u16> = Vec::new();

        for n in &self.node_arena {
            let is_term = n.is_terminal();
            let is_chance = n.is_chance();
            let player = n.player;
            let (mut iso_offset, mut iso_len, mut cf) = (0u32, 0u16, 0u8);
            let (strat_offset, is_fold) = if is_term {
                num_terminal += 1;
                let fold = (player & PLAYER_FOLD_FLAG) == PLAYER_FOLD_FLAG;
                (u32::MAX, u8::from(fold))
            } else if is_chance {
                num_chance += 1;
                // chance_factor = base − bunching_num_dead_cards(對齊 game.rs::chance_factor:2185-2189;
                // bunching off → dead=0 → 45/44 位元同舊值 → 非bunching gate 零回歸)。turn-deal=45 / river-deal=44。
                // 用 assert!(非 debug_assert):release 下 dead≥base 會 u8 underflow → reach 除巨值靜默歸零(T2)。
                let base = if n.turn.is_none() { 45u8 } else { 44u8 };
                assert!(
                    (self.bunching_num_dead_cards as u8) < base,
                    "bunching_num_dead_cards={} 須 < chance base={base}(否則 cf u8 underflow)",
                    self.bunching_num_dead_cards
                );
                cf = base - self.bunching_num_dead_cards as u8;
                // 同構解析(對齊 solver.rs::chance_iso):turn-deal → _turn 表;river-deal → _river[turn]/[turn&3]。
                let (refs, card_list, swap_table): (&[u8], &[u8], &[SwapList; 4]) = match n.turn {
                    None => (
                        &self.isomorphism_ref_turn,
                        &self.isomorphism_card_turn,
                        &self.isomorphism_swap_turn,
                    ),
                    Some(t) => {
                        let ti = t.index() as usize;
                        let ts = (t.index() & 3) as usize;
                        (
                            &self.isomorphism_ref_river[ti],
                            &self.isomorphism_card_river[ts],
                            &self.isomorphism_swap_river[ts],
                        )
                    }
                };
                iso_offset = iso_rep.len() as u32;
                iso_len = refs.len() as u16;
                for (i, &rep) in refs.iter().enumerate() {
                    let suit = (card_list[i] & 3) as usize;
                    iso_rep.push(rep as u16);
                    iso_card_suit.push(card_list[i] & 3);
                    // per-player(順序 p=0,1):identity(長度 max_h)replay swap_table[suit][p] →
                    // gather 用置換(對齊 apply_swap;array iter 保持 p 順序與 iso_perm 區塊一致)。
                    for swap_p in &swap_table[suit] {
                        let mut perm: Vec<u16> = (0..max_h as u16).collect();
                        for &(a, b) in swap_p {
                            perm.swap(a as usize, b as usize);
                        }
                        iso_perm.extend_from_slice(&perm);
                    }
                }
                (u32::MAX, 0u8)
            } else {
                num_decision += 1;
                let p = (player & PLAYER_MASK) as usize;
                let off = strat_off;
                strat_off += (n.num_actions as u32) * (h[p] as u32);
                (off, 0u8)
            };
            nodes.push(GpuNode {
                amount: n.amount,
                children_start: n.children.start as u32,
                strat_offset,
                iso_offset,
                iso_len,
                player,
                num_actions: n.num_actions as u8,
                is_terminal: u8::from(is_term),
                is_fold,
                is_chance: u8::from(is_chance),
                cf,
                turn_card: n.turn.map(|c| c.index()).unwrap_or(0xFF),
                river_card: n.river.map(|c| c.index()).unwrap_or(0xFF),
            });
        }

        let mut valid_indices: [Vec<u16>; 2] = Default::default();
        let mut strength: [Vec<GpuStrengthItem>; 2] = Default::default();
        let mut private_cards: [Vec<u8>; 2] = Default::default();
        // private_cards 攤平(與街道無關,恆抽)。
        for (dst, src) in private_cards.iter_mut().zip(self.private_cards.iter()) {
            let mut pc = Vec::with_capacity(src.len() * 2);
            for &(c1, c2) in src {
                pc.push(c1.index());
                pc.push(c2.index());
            }
            *dst = pc;
        }
        // river 單一 (turn,river) 牌對的靜態表:**僅 river-only(num_chance==0)**;turn/flop-initial
        // (有 chance)的 per-(turn,river) 表為 P2b(此處留空,valid_indices_for_river 會對 river=None panic)。
        if num_chance == 0 {
            let vi = self.valid_indices_for_river();
            let hs = self.hand_strength_for_river();
            for p in 0..2 {
                valid_indices[p] = vi[p].clone();
                strength[p] = hs[p]
                    .iter()
                    .map(|s| GpuStrengthItem { strength: s.strength, index: s.index })
                    .collect();
            }
        }

        // P2b/P3:per-board 終端表(統一三板態 river/turn/flop-initial)。river/showdown 依
        // **(turn,river) pair index**(`card_pair_to_index`,off len 1327)、turn-fold 依 turn card
        // (off len 53)、flop-fold 用單一 flop 表(flop 固定)。`valid_indices_river`/`hand_strength`
        // 已以 pair index 排佈(turn-init 僅含固定 turn 的 48 對、flop-init 全 1176 對)→ 直接線性走 pair。
        // (P2b 已對單表 accessor 驗證 pair index 公式一致;kernel 端依 turn_card/river_card 重算同 index。)
        let mut term_valid_river: [Vec<u16>; 2] = Default::default();
        let mut term_valid_river_off: [Vec<u32>; 2] = Default::default();
        let mut term_strength_river: [Vec<GpuStrengthItem>; 2] = Default::default();
        let mut term_strength_river_off: [Vec<u32>; 2] = Default::default();
        let mut term_valid_turn: [Vec<u16>; 2] = Default::default();
        let mut term_valid_turn_off: [Vec<u32>; 2] = Default::default();
        let mut term_valid_flop: [Vec<u16>; 2] = Default::default();
        let pair_table_len = 52 * 51 / 2; // = 1326(= valid_indices_river / hand_strength 長度)
        for p in 0..2 {
            // river/showdown by (turn,river) pair index 0..1326(CSR;off len 1327)。
            for pi in 0..pair_table_len {
                term_valid_river_off[p].push(term_valid_river[p].len() as u32);
                term_strength_river_off[p].push(term_strength_river[p].len() as u32);
                if pi < self.valid_indices_river.len() && !self.valid_indices_river[pi][p].is_empty() {
                    term_valid_river[p].extend_from_slice(&self.valid_indices_river[pi][p]);
                    term_strength_river[p].extend(
                        self.hand_strength[pi][p]
                            .iter()
                            .map(|s| GpuStrengthItem { strength: s.strength, index: s.index }),
                    );
                }
            }
            term_valid_river_off[p].push(term_valid_river[p].len() as u32);
            term_strength_river_off[p].push(term_strength_river[p].len() as u32);
            // turn-fold by turn card 0..52(CSR;off len 53;showdown 不在 turn → 無 strength)。
            for tc in 0..52usize {
                term_valid_turn_off[p].push(term_valid_turn[p].len() as u32);
                if tc < self.valid_indices_turn.len() && !self.valid_indices_turn[tc][p].is_empty() {
                    term_valid_turn[p].extend_from_slice(&self.valid_indices_turn[tc][p]);
                }
            }
            term_valid_turn_off[p].push(term_valid_turn[p].len() as u32);
            // flop-fold:單一 flop 表(flop 固定;flop-initial 才非空,river/turn-init 可空)。
            term_valid_flop[p] = self.valid_indices_flop[p].clone();
        }

        // M2:bunching dense 終端(transposed arena + full-H by-hand 強度,CSR by (turn,river) pair index)。
        //   bunching off → enabled=false、全空(GPU 走 incl-excl)。on → 為每個有 bunching offset 的 pair 建
        //   transposed 區塊 `arena_t[v*H_hero+h] = bunching_arena[off[h]+v]`(off=0→0)+ `bunching_strength[pair][player]`
        //   (full-H by-hand 強度);佈局已由 gpu_dense_terminal M1a/M1b 對 CPU evaluate_*_bunching 逐手對拍驗證。
        //   off CSR 長 1327(同 term_valid_river_off);showdown 終端正確性靠 GPU bunching 收斂 gate 把關。
        let bunching_enabled = self.bunching_num_dead_cards > 0;
        // 寬範圍 Part 2:先建 f32 compact arena(_f32 暫存),再量化成 int16 + per-arena scale(下方)。
        let mut bunch_arena_f32: [Vec<f32>; 2] = Default::default();
        let mut bunch_arena_off: [Vec<u32>; 2] = Default::default();
        let mut bunch_strength: [Vec<u16>; 2] = Default::default();
        let mut bunch_strength_off: [Vec<u32>; 2] = Default::default();
        let mut bunch_arena_turn_f32: [Vec<f32>; 2] = Default::default();
        let mut bunch_arena_turn_off: [Vec<u32>; 2] = Default::default();
        let mut bunch_arena_flop_f32: [Vec<f32>; 2] = Default::default();
        // int16 輸出 + per-(player,arena-type)反量化 scale(預設 1.0 = 位元等同;bunching off → 全空、scale=1)。
        let mut bunch_arena: [Vec<i16>; 2] = Default::default();
        let mut bunch_arena_turn: [Vec<i16>; 2] = Default::default();
        let mut bunch_arena_flop: [Vec<i16>; 2] = Default::default();
        let mut bunch_arena_scale = [1.0f32; 2];
        let mut bunch_arena_turn_scale = [1.0f32; 2];
        let mut bunch_arena_flop_scale = [1.0f32; 2];
        // **int16 量化**(組合計數恆整數):`scale = if max≤32767 { 1.0 } else { max/32767 }`。scale=1 → round(w/1)=w
        //   精確存 int16(小整數於 int16/f32 皆精確)→ **位元等同 f32**;>32767 → 相對誤差 ≤ scale/(2·min)(實測 ≤1.06e-4)。
        //   clamp [-32767,32767](避 i16 -32768 不對稱)。kernel 反量化 (float)i16,scale 折進 per-terminal payoff/win-lose。
        let quantize = |f32a: &[f32]| -> (Vec<i16>, f32) {
            let max = f32a.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let scale = if max <= 32767.0 { 1.0 } else { max / 32767.0 };
            let inv = 1.0 / scale;
            let q: Vec<i16> = f32a.iter().map(|&w| (w * inv).round().clamp(-32767.0, 32767.0) as i16).collect();
            (q, scale)
        };
        // **compact valid-set 展開**(寬範圍 Part 1):只枚舉有效手(off!=0,= valid_indices_* = term_valid_* 同源同序),
        //   段 = valid_opp × valid_hero(取代 full-H h_opp×h_hero,含 0-row),transposed `arena_t[v_cmp*valid_H_hero + h_cmp]`。
        //   kernel 端以 tt.vr/vt/vf(= term_valid_*,同源)bridge:compact 位置 → range 位置讀 cfr_row / 寫 cfv → 對齊。
        //   **bit-identical 於 full-H**:丟掉的是 off==0(公牌阻擋)hero 列(其 cfv 本就 0/未用)與 reach=0 的對手項
        //   (+0.0,IEEE x+0.0==x;valid_* 升序 → 非零項順序不變)→ Σ 位元不變。記憶體 ~×(valid/full)²。
        let build_block_compact =
            |off: &[usize], arena: &[f32], valid_hero: &[u16], valid_opp: &[u16], out: &mut Vec<f32>| {
                for &vo in valid_opp.iter() {
                    let v = vo as usize;
                    for &vh in valid_hero.iter() {
                        let o = off[vh as usize];
                        debug_assert!(o != 0, "compact:valid_hero 位置的 off 應非 0(valid_indices ⟺ off!=0 不變式)");
                        out.push(if o != 0 { arena[o + v] } else { 0.0 });
                    }
                }
            };
        if bunching_enabled {
            for p in 0..2 {
                let h_hero = h[p];
                // ── river-fold / showdown:CSR by (turn,river) pair(compact valid_opp×valid_hero)+ by-hand 強度(compact 同序)──
                for pi in 0..pair_table_len {
                    bunch_arena_off[p].push(bunch_arena_f32[p].len() as u32);
                    bunch_strength_off[p].push(bunch_strength[p].len() as u32);
                    let has = pi < self.bunching_num_river[p].len()
                        && self.bunching_num_river[p][pi].len() == h_hero
                        && pi < self.bunching_strength.len()
                        && self.bunching_strength[pi][p].len() == h_hero
                        && self.bunching_num_river[p][pi].iter().any(|&o| o != 0);
                    if has {
                        let valid_hero = &self.valid_indices_river[pi][p];
                        let valid_opp = &self.valid_indices_river[pi][p ^ 1];
                        build_block_compact(&self.bunching_num_river[p][pi], &self.bunching_arena, valid_hero, valid_opp, &mut bunch_arena_f32[p]);
                        // 強度 compact:只取 valid_hero 位置,順序同 arena 的 hero 維 → kernel hstr_cmp[th] 對齊。
                        for &vh in valid_hero.iter() {
                            bunch_strength[p].push(self.bunching_strength[pi][p][vh as usize]);
                        }
                    }
                }
                bunch_arena_off[p].push(bunch_arena_f32[p].len() as u32);
                bunch_strength_off[p].push(bunch_strength[p].len() as u32);
                // ── turn-fold:CSR by turn card(off 53)。compact valid_opp×valid_hero。無強度(fold)──
                for tc in 0..52usize {
                    bunch_arena_turn_off[p].push(bunch_arena_turn_f32[p].len() as u32);
                    let has = tc < self.bunching_num_turn[p].len()
                        && self.bunching_num_turn[p][tc].len() == h_hero
                        && self.bunching_num_turn[p][tc].iter().any(|&o| o != 0);
                    if has {
                        let valid_hero = &self.valid_indices_turn[tc][p];
                        let valid_opp = &self.valid_indices_turn[tc][p ^ 1];
                        build_block_compact(&self.bunching_num_turn[p][tc], &self.bunching_arena, valid_hero, valid_opp, &mut bunch_arena_turn_f32[p]);
                    }
                }
                bunch_arena_turn_off[p].push(bunch_arena_turn_f32[p].len() as u32); // 共 53 offset
                // ── flop-fold:單表(flop 固定)。compact valid_opp×valid_hero ──
                let flop_has = self.bunching_num_flop[p].len() == h_hero
                    && self.bunching_num_flop[p].iter().any(|&o| o != 0);
                if flop_has {
                    let valid_hero = &self.valid_indices_flop[p];
                    let valid_opp = &self.valid_indices_flop[p ^ 1];
                    build_block_compact(&self.bunching_num_flop[p], &self.bunching_arena, valid_hero, valid_opp, &mut bunch_arena_flop_f32[p]);
                }
                // **防靜默**:arena 現為 compact valid-set(~valid²,寬範圍已大幅縮),但 off 表仍 u32 →
                //   >u32::MAX 元素靜默截斷,且總量過大仍 OOM。保留可定位 panic 而非靜默截斷/OOM。
                //   compact 後 100% 範圍 river arena ≈ 1081²×1176 ≈ 1.37e9 < u32::MAX/cap(full-H 為 2.07e9 會撞)。
                assert!(
                    bunch_arena_f32[p].len() <= u32::MAX as usize,
                    "bunch_arena[{p}] = {} 元素超 u32::MAX(off 表會截斷)→ 範圍超極寬,需 u64 off",
                    bunch_arena_f32[p].len()
                );
                const ARENA_CAP_ELEMS: usize = 2_000_000_000; // ~4GB int16 / player(compact 後寬範圍應遠低於此)
                let arena_elems = bunch_arena_f32[p].len() + bunch_arena_turn_f32[p].len() + bunch_arena_flop_f32[p].len();
                assert!(
                    arena_elems <= ARENA_CAP_ELEMS,
                    "bunching arena[{p}] = {arena_elems} 元素(~{} GB int16,compact)超上限 → 需更窄範圍",
                    arena_elems * 2 / (1 << 30)
                );
                // **int16 量化**(per-player,per-arena-type):scale=1 時位元等同。量化後釋放 f32 暫存(降峰值 host RAM)。
                let (q, s) = quantize(&bunch_arena_f32[p]); bunch_arena[p] = q; bunch_arena_scale[p] = s;
                let (qt, st) = quantize(&bunch_arena_turn_f32[p]); bunch_arena_turn[p] = qt; bunch_arena_turn_scale[p] = st;
                let (qf, sf) = quantize(&bunch_arena_flop_f32[p]); bunch_arena_flop[p] = qf; bunch_arena_flop_scale[p] = sf;
                bunch_arena_f32[p] = Vec::new();
                bunch_arena_turn_f32[p] = Vec::new();
                bunch_arena_flop_f32[p] = Vec::new();
            }
        }

        GpuUploadData {
            nodes,
            num_decision,
            num_terminal,
            num_chance,
            strat_total_len: strat_off,
            hand_counts: [h[0] as u32, h[1] as u32],
            starting_pot: self.tree_config.starting_pot,
            num_combinations: self.num_combinations as f32,
            root_index: self.root_index as u32,
            private_cards,
            initial_weights: [self.initial_weights[0].clone(), self.initial_weights[1].clone()],
            same_hand_index: [self.same_hand_index[0].clone(), self.same_hand_index[1].clone()],
            valid_indices,
            strength,
            iso_rep,
            iso_card_suit,
            iso_perm,
            iso_perm_stride: max_h as u32,
            term_valid_river,
            term_valid_river_off,
            term_strength_river,
            term_strength_river_off,
            term_valid_turn,
            term_valid_turn_off,
            term_valid_flop,
            bunching_enabled,
            bunching_num_combinations: self.bunching_num_combinations,
            bunch_arena,
            bunch_arena_off,
            bunch_strength,
            bunch_strength_off,
            bunch_arena_turn,
            bunch_arena_turn_off,
            bunch_arena_flop,
            bunch_arena_scale,
            bunch_arena_turn_scale,
            bunch_arena_flop_scale,
        }
    }

    /// **解庫 GPU 求解**:GPU wave 跑 `iters` 校準迭代(DCFR 折扣排程)→ 回**累積策略 blob**
    /// (= [`crate::SlabGame::strategy_blob`] 佈局 / `download_strategy_regrets` 同序 → 可直接 `load_strategy_blob`)。
    /// `fp16`=寬範圍暫態 buffer(SB vs BB 完整樹 fit 16GB)。**不算 exploitability**(校準固定迭代 → 已知品質,
    /// 省 per-spot CPU best-response;收斂曲線:200 迭代達 0.10% pot)。lib-build 批次驅動的 GPU 後端。
    /// 回 `Err(rc)`:`rc<0`=此 build 無 CUDA、`rc>0`=cudaError_t / 990(fp16 非 wave 入口,不應發生)。
    pub fn solve_gpu_blob(&self, iters: u32, fp16: bool) -> Result<Vec<f32>, i32> {
        self.solve_gpu_blob_with_progress(iters, fp16, |_| {})
    }

    /// 同 [`solve_gpu_blob`](Self::solve_gpu_blob),但**分塊 launch + 逐塊進度回呼**(`progress(已完成迭代)`)。
    ///
    /// **WDDM 防凍結(關鍵)**:單次 cooperative kernel 跑完全部迭代會獨佔顯示 GPU
    /// 數十秒~數分鐘 → Windows 桌面合成器搶不到 GPU = **整台電腦畫面凍結**(且可能觸發 TDR
    /// 驅動重置)。改為**分塊 launch**(自適應塊長,目標 ~0.1s/塊)且**塊間強制讓渡**
    /// (sleep ~1 個顯示影格):分塊若背靠背仍是 ~100% GPU 佔用,瀏覽器/桌面合成器照樣
    /// 搶不到 → 網頁畫面凍結;讓渡間隙留給合成器繪製(代價 ~13% 牆鐘)。首塊固定 1 迭代
    /// ——樹大小未知,大樹首塊若 4 迭代起跳可能單塊 >2s 觸 TDR。**數學上與單次 launch
    /// 等價**:regrets/strategy 駐留裝置跨 launch 保留,折扣表按**絕對迭代序**切片 →
    /// 迭代序列完全相同(讓渡 sleep 不參與計算)。
    /// 已知極限:單一迭代本身 >2s 的超大樹仍可能觸 TDR(迭代為最小切割粒度)。
    pub fn solve_gpu_blob_with_progress(
        &self,
        iters: u32,
        fp16: bool,
        mut progress: impl FnMut(u32),
    ) -> Result<Vec<f32>, i32> {
        use crate::solver::DiscountParams;
        let u = self.extract_gpu_upload_data();
        let solver = slab_equity_cuda::GpuRiverSolver::new_batched_opts(&u, 1, fp16)?;
        // 節點鎖定(study UI lock/re-solve):有鎖 → 上傳鎖定表(strategy_blob 同佈局,-1=未鎖)。
        //   kernel 對鎖定手以鎖定分佈為當前策略並凍結更新;無鎖 → 不上傳(路徑與今碼逐位元同)。
        //   注意:GPU 對鎖定手不累積 → 下載 blob 該欄為 0,呼叫端 `load_strategy_blob` 後須以
        //   [`SlabGame::restore_locked_columns`] 回填鎖定值。
        if let Some(locked) = self.locked_strategy_blob() {
            solver.upload_locked(Some(&locked))?;
        }
        // 全程折扣表(絕對迭代 t → 分塊切片仍是同一序列)
        let disc: Vec<f32> = (0..iters)
            .flat_map(|t| {
                let p = DiscountParams::new(t);
                [p.alpha_t, p.beta_t, p.gamma_t]
            })
            .collect();
        let mut done = 0u32;
        let mut chunk = 1u32; // 首塊 1 迭代:樹大小未知,先量單迭代耗時再自適應放大(防首塊 >2s TDR)
        const TARGET_S: f64 = 0.1; // 每塊目標時長(<< TDR 2s;塊長越短桌面/瀏覽器越流暢)
        const YIELD_MS: u64 = 15; // 塊間讓渡 ~1 影格:背靠背分塊仍 ~100% 佔用 → 合成器搶不到 GPU
        while done < iters {
            let n = chunk.min(iters - done);
            let t0 = std::time::Instant::now();
            solver.run_persistent_wave(&disc[(done as usize) * 3..((done + n) as usize) * 3])?;
            done += n;
            progress(done);
            let per_iter = t0.elapsed().as_secs_f64() / n as f64;
            chunk = ((TARGET_S / per_iter.max(1e-6)) as u32).clamp(1, 2000);
            if done < iters {
                std::thread::sleep(std::time::Duration::from_millis(YIELD_MS));
            }
        }
        let (g_strat, _) = solver.download_strategy_regrets()?;
        Ok(g_strat) // 累積策略,strat_offset 序 = strategy_blob 佈局
    }

    /// **GPU 記憶體預估**(study UI 解算前提示;**不**跑昂貴的 [`extract_gpu_upload_data`]
    /// (Self::extract_gpu_upload_data) / 不碰 GPU):從 `node_arena` / `private_cards` /
    /// `valid_indices_*` / `hand_strength` 直接以 `slab_river_init` 的配置公式加總。
    ///
    /// 涵蓋(對齊 river_cfr.cu slab_river_init,B=1):
    /// - strategy+regrets:`2×4×strat_total`;scratch cfreach+cfv:`2×esz×nodes×max_h`
    ///   (`esz` = fp16 ? 2 : 4 —— 與 serve 的 >700 手自動 fp16 啟發式同步傳入)
    /// - 終端表(river/turn/flop valid + strength CSR)、iso rep/suit/perm、節點/topo/terminal-ids/tiles
    /// - showdown global scratch(sd_cap>256 才配,`grid×sd_cap×30B`;grid 由 occupancy 查詢,
    ///   失敗(如估算時無 CUDA)以 4096 高估)
    /// - `bunching=true` → 以 valid set 投影 compact int16 arena(樹與非 bunching 相同,
    ///   呼叫端可用**無 bunching** 的 game 估,免跑 BunchingData::process)
    ///
    /// 為「數量級正確」的預估(非逐 byte):未含 CUDA context/碎片開銷,呼叫端應留 ~10% 餘裕。
    pub fn estimate_gpu_mem(&self, fp16: bool, bunching: bool) -> GpuMemEstimate {
        use std::mem::size_of;
        let h = [self.private_cards[0].len() as u64, self.private_cards[1].len() as u64];
        let max_h = h[0].max(h[1]);
        let num_nodes = self.node_arena.len() as u64;
        let esz: u64 = if fp16 { 2 } else { 4 };

        let (mut strat_total, mut num_terminal, mut iso_entries) = (0u64, 0u64, 0u64);
        for n in &self.node_arena {
            if n.is_terminal() {
                num_terminal += 1;
            } else if n.is_chance() {
                iso_entries += match n.turn {
                    None => self.isomorphism_ref_turn.len() as u64,
                    Some(t) => self.isomorphism_ref_river[t.index() as usize].len() as u64,
                };
            } else {
                let p = (n.player & PLAYER_MASK) as usize;
                strat_total += (n.num_actions as u64) * h[p];
            }
        }

        let strategy_regrets = 2 * 4 * strat_total;
        let scratch = 2 * esz * num_nodes * max_h;

        // 終端表 + sd_cap(showdown strength 段長 − 2 哨兵,同 slab_river_init)
        let (mut terminal, mut sd_cap) = (0u64, 0u64);
        for p in 0..2 {
            let (mut tvr, mut tsr) = (0u64, 0u64);
            for pi in 0..self.valid_indices_river.len() {
                tvr += self.valid_indices_river[pi][p].len() as u64;
                let s = self.hand_strength[pi][p].len() as u64;
                tsr += s;
                if s >= 2 {
                    sd_cap = sd_cap.max(s - 2);
                }
            }
            let tvt: u64 = self.valid_indices_turn.iter().map(|t| t[p].len() as u64).sum();
            let tvf = self.valid_indices_flop[p].len() as u64;
            // valid u16 + strength 4B + CSR off(1327×2 + 53)×u32 + 單表 valid/strength/cards/weights/same-hand
            terminal += tvr * 2 + tsr * 4 + tvt * 2 + tvf * 2 + (1327 + 1327 + 53) * 4 + h[p] * 14;
        }

        // iso:rep u16 + suit u8 + perm(2 player × stride × u16)
        let iso = iso_entries * 3 + iso_entries * 2 * max_h * 2;
        // 節點/topo/terminal-ids/tile 表(tiles ≤ terminals → start+count 各 ≤ terminals×4)
        let mut other = num_nodes * (size_of::<GpuNode>() as u64 + 4) + num_terminal * 12 + iso;
        // showdown global scratch(sd_cap > RCFR_MAX_SD=256 才配):grid×sd_cap×(8+16+2+4)
        if sd_cap > 256 {
            let grid = slab_equity_cuda::wave_occupancy()
                .map(|(bpsm, _, _, sm)| (bpsm as u64) * (sm as u64))
                .unwrap_or(4096); // 查詢失敗 → 高估保守值
            other += grid * sd_cap * 30;
        }

        // bunching compact int16 arena 投影(= extract 的 valid_o×valid_h 段,2B/元素)
        let mut bunch = 0u64;
        if bunching {
            for p in 0..2 {
                let (mut arena, mut strength) = (0u64, 0u64);
                for pi in 0..self.valid_indices_river.len() {
                    let vh = self.valid_indices_river[pi][p].len() as u64;
                    let vo = self.valid_indices_river[pi][p ^ 1].len() as u64;
                    arena += vh * vo;
                    strength += vh;
                }
                let arena_t: u64 = self
                    .valid_indices_turn
                    .iter()
                    .map(|t| t[p].len() as u64 * t[p ^ 1].len() as u64)
                    .sum();
                let arena_f =
                    self.valid_indices_flop[p].len() as u64 * self.valid_indices_flop[p ^ 1].len() as u64;
                bunch += 2 * (arena + arena_t + arena_f) + 2 * strength + (1327 + 1327 + 53) * 4;
            }
        }

        GpuMemEstimate {
            bytes: strategy_regrets + scratch + terminal + other + bunch,
            strategy_regrets,
            scratch,
            terminal_tables: terminal,
            bunching: bunch,
            other,
            num_nodes: num_nodes as usize,
            strat_total,
            max_hands: max_h as usize,
            fp16,
        }
    }
}

/// [`SlabGame::estimate_gpu_mem`] 的分項結果(bytes)。
#[derive(Debug, Clone, Copy)]
pub struct GpuMemEstimate {
    /// 總預估(= 各分項和)。
    pub bytes: u64,
    /// d_strategy + d_regrets。
    pub strategy_regrets: u64,
    /// d_cfreach + d_cfv(fp16 砍半)。
    pub scratch: u64,
    /// 終端 valid/strength CSR 表。
    pub terminal_tables: u64,
    /// bunching compact int16 arena 投影(未啟用 = 0)。
    pub bunching: u64,
    /// 節點/topo/tiles/iso/showdown scratch 等其餘。
    pub other: u64,
    pub num_nodes: usize,
    pub strat_total: u64,
    pub max_hands: usize,
    pub fp16: bool,
}

/// 裝置查詢/型別 re-export(slab-cli 不直接依賴 slab-equity-cuda;
/// `GpuNode` 供分析式預估取節點 meta 大小、`wave_occupancy` 算 showdown scratch grid)。
pub use slab_equity_cuda::{cuda_mem_info, wave_occupancy, GpuNode};

#[cfg(test)]
mod tests {
    use crate::{CardConfig, SlabGame};
    use slab_equity_cuda::GpuUploadData;
    use slab_core::game::{Game, GameNode, PLAYER_MASK};
    use slab_core::{Card, Range, Rank, Suit};
    use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
    use slab_tree::bet_size::{BetSizeOptions, DonkSizeOptions};

    // 與 e2_river 範例 / e2_oracle_river_cross_validation 同 spot(river Td9d6h/Qc/2c)。
    fn e2_river_game() -> SlabGame {
        let card_config = CardConfig {
            range: [
                "66+,A8s+,A5s-A4s,AJo+,K9s+,KQo,QTs+,JTs,96s+,85s+,75s+,65s,54s"
                    .parse::<Range>()
                    .unwrap(),
                "QQ-22,AQs-A2s,ATo+,K5s+,KJo+,Q8s+,J8s+,T7s+,96s+,86s+,75s+,64s+,53s+"
                    .parse::<Range>()
                    .unwrap(),
            ],
            flop: [
                Card::new(Rank::Ten, Suit::Diamonds),
                Card::new(Rank::Nine, Suit::Diamonds),
                Card::new(Rank::Six, Suit::Hearts),
            ],
            turn: Some(Card::new(Rank::Queen, Suit::Clubs)),
            river: Some(Card::new(Rank::Two, Suit::Clubs)),
        };
        let bet = BetSizeOptions::try_from(("60%, e, a", "2.5x")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::River,
            starting_pot: 200,
            effective_stack: 900,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: Default::default(),
            turn_bet_sizes: [bet.clone(), bet.clone()],
            river_bet_sizes: [bet.clone(), bet.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: Some(DonkSizeOptions::try_from("50%").unwrap()),
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        };
        SlabGame::new(card_config, ActionTree::new(config).unwrap()).unwrap()
    }

    // e2_oracle_turn 同 spot(turn-initial:turn=Qc 給定、river=None → river-deal chance、48 子、無同構)。
    fn e2_turn_game() -> SlabGame {
        let card_config = CardConfig {
            range: [
                "66+,A8s+,A5s-A4s,AJo+,K9s+,KQo,QTs+,JTs,96s+,85s+,75s+,65s,54s"
                    .parse::<Range>()
                    .unwrap(),
                "QQ-22,AQs-A2s,ATo+,K5s+,KJo+,Q8s+,J8s+,T7s+,96s+,86s+,75s+,64s+,53s+"
                    .parse::<Range>()
                    .unwrap(),
            ],
            flop: [
                Card::new(Rank::Ten, Suit::Diamonds),
                Card::new(Rank::Nine, Suit::Diamonds),
                Card::new(Rank::Six, Suit::Hearts),
            ],
            turn: Some(Card::new(Rank::Queen, Suit::Clubs)),
            river: None,
        };
        let bet = BetSizeOptions::try_from(("60%, e, a", "2.5x")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::Turn,
            starting_pot: 200,
            effective_stack: 900,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: Default::default(),
            turn_bet_sizes: [bet.clone(), bet.clone()],
            river_bet_sizes: [bet.clone(), bet.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: Some(DonkSizeOptions::try_from("50%").unwrap()),
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        };
        SlabGame::new(card_config, ActionTree::new(config).unwrap()).unwrap()
    }

    // x2_oracle_turn_river_iso 同 spot(單花 hearts flop Th8h5h + turn 2h + 對稱範圍 → river-deal 同構、22 代表子)。
    fn x2_iso_game() -> SlabGame {
        let r: Range = "AA,KK,QQ,AKs".parse().unwrap();
        let card_config = CardConfig {
            range: [r, r],
            flop: [
                Card::new(Rank::Ten, Suit::Hearts),
                Card::new(Rank::Eight, Suit::Hearts),
                Card::new(Rank::Five, Suit::Hearts),
            ],
            turn: Some(Card::new(Rank::Two, Suit::Hearts)),
            river: None,
        };
        let bet = BetSizeOptions::try_from(("75%", "")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::Turn,
            starting_pot: 60,
            effective_stack: 200,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: [bet.clone(), bet.clone()],
            turn_bet_sizes: [bet.clone(), bet.clone()],
            river_bet_sizes: [bet.clone(), bet.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 0.0,
            force_allin_threshold: 0.0,
            merging_threshold: 0.1,
        };
        SlabGame::new(card_config, ActionTree::new(config).unwrap()).unwrap()
    }

    // x2_oracle_mono_flop 同 spot(flop-initial:單花 hearts flop Th8h5h + 對稱範圍 →
    // 2 層 chance〔turn-deal 23 代表子 iso-ON + river-deal iso-ON〕+ 三板態終端 flop-fold/turn-fold/river)。
    fn mono_flop_game() -> SlabGame {
        let r: Range = "AA,KK,QQ,AKs".parse().unwrap();
        let card_config = CardConfig {
            range: [r, r],
            flop: [
                Card::new(Rank::Ten, Suit::Hearts),
                Card::new(Rank::Eight, Suit::Hearts),
                Card::new(Rank::Five, Suit::Hearts),
            ],
            turn: None,
            river: None,
        };
        let bet = BetSizeOptions::try_from(("75%", "")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::Flop,
            starting_pot: 60,
            effective_stack: 200,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: [bet.clone(), bet.clone()],
            turn_bet_sizes: [bet.clone(), bet.clone()],
            river_bet_sizes: [bet.clone(), bet.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 0.0,
            force_allin_threshold: 0.0,
            merging_threshold: 0.1,
        };
        SlabGame::new(card_config, ActionTree::new(config).unwrap()).unwrap()
    }

    // P2a:chance + 同構 export plumbing 的形狀(no-GPU host 斷言)。
    // e2_turn = chance fanout、無 iso(驗 is_chance/cf/48 子/iso 空);x2 = iso ON(驗 iso_len/rep/perm 非 identity)。
    #[test]
    fn p2a_chance_iso_export_shapes() {
        // ── e2_turn:river-deal chance、48 子、NO iso ──
        let u = e2_turn_game().extract_gpu_upload_data();
        assert!(u.num_chance > 0, "turn-initial 應有 chance 節點");
        assert_eq!(u.hand_counts, [167, 250], "turn OOP/IP 手數(river 2c 未消去 → IP 250)");
        let mut chance_seen = 0u32;
        for nd in &u.nodes {
            if nd.is_chance == 1 {
                chance_seen += 1;
                assert_eq!(nd.num_actions, 48, "river-deal chance 48 代表子");
                assert_eq!(nd.cf, 44, "river-deal cf=44");
                assert_eq!(nd.iso_len, 0, "Td9d6h+Qc 4 花 → 無同構");
                assert_ne!(nd.turn_card, 0xFF, "river-deal chance turn=Some(Qc)");
                assert_eq!(nd.river_card, 0xFF, "chance 自身 river 未發");
                assert_eq!(nd.strat_offset, u32::MAX, "chance 無 strat 切片");
            }
        }
        assert_eq!(chance_seen, u.num_chance);
        assert!(u.iso_rep.is_empty() && u.iso_perm.is_empty(), "e2_turn 無 iso → 空");
        // 終端表延後 P2b(turn-initial 此處留空)。
        assert!(u.valid_indices[0].is_empty(), "turn-initial 單表延後 P2b");

        // ── x2:river-deal chance、22 代表子、26 消去、iso ON ──
        let ux = x2_iso_game().extract_gpu_upload_data();
        assert!(ux.num_chance > 0);
        assert_eq!(ux.hand_counts, [22, 22], "x2 對稱範圍 22/22 手");
        let stride = ux.iso_perm_stride as usize;
        assert_eq!(stride, 22, "x2 max_h=22");
        let mut x2_chance = 0u32;
        for nd in &ux.nodes {
            if nd.is_chance == 1 {
                x2_chance += 1;
                assert_eq!(nd.num_actions, 22, "x2 river-deal 22 代表子");
                assert_eq!(nd.iso_len, 26, "x2 消去 26 = 48-22");
                assert_eq!(nd.cf, 44);
                // rep 在子範圍內(抓子序錯位)。
                for e in nd.iso_offset..(nd.iso_offset + nd.iso_len as u32) {
                    assert!(
                        (ux.iso_rep[e as usize] as u32) < nd.num_actions as u32,
                        "iso_rep 須 < num_actions"
                    );
                }
            }
        }
        assert!(x2_chance > 0, "x2 應有 chance 節點");
        assert_eq!(ux.iso_rep.len(), ux.iso_card_suit.len());
        assert_eq!(ux.iso_perm.len(), ux.iso_rep.len() * 2 * stride, "perm = 每被消去牌 × 2 player × stride");
        // perm 非 identity(同構 swap 生效):至少一個 (e,p) 有 perm[h]!=h。
        let any_nonident = (0..ux.iso_rep.len()).any(|e| {
            (0..2).any(|p| {
                let base = (e * 2 + p) * stride;
                (0..stride).any(|hh| ux.iso_perm[base + hh] as usize != hh)
            })
        });
        assert!(any_nonident, "x2 同構 perm 應有非 identity 置換");
    }

    // P2b/P3:per-board 終端表(host 形狀 + 與單表 accessor 一致;river/showdown by (turn,river) pair index)。
    #[test]
    fn p2b_board_tables_shapes() {
        // (turn,river) pair index(對齊 game.rs::card_pair_to_index;kernel gpu_card_pair_index 同式)。
        let pair_idx = |a: usize, b: usize| -> usize {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            lo * (101 - lo) / 2 + hi - 1
        };
        let nonempty = |off: &[u32]| (0..off.len() - 1).filter(|&c| off[c + 1] > off[c]).count();

        // e2_turn(turn-init,turn=Qc):48 個 river pair board + 1 個 turn-fold board(Qc)、無 flop-fold。
        let u = e2_turn_game().extract_gpu_upload_data();
        for p in 0..2 {
            assert_eq!(u.term_valid_river_off[p].len(), 1327, "river off = pair index(len 1327)");
            assert_eq!(u.term_strength_river_off[p].len(), 1327);
            assert_eq!(u.term_valid_turn_off[p].len(), 53, "turn-fold off = turn card(len 53)");
            assert_eq!(nonempty(&u.term_valid_river_off[p]), 48, "e2_turn 48 river pair board(p{p})");
            assert_eq!(nonempty(&u.term_strength_river_off[p]), 48, "e2_turn 48 river strength(p{p})");
            assert_eq!(nonempty(&u.term_valid_turn_off[p]), 1, "e2_turn 1 turn-fold board(p{p})");
            // flop 表恆建(flop 固定);turn-init 無 flop-fold 終端 → 表存在但不被任何終端引用(良性)。
            assert!(!u.term_valid_flop[p].is_empty(), "flop 表恆建非空(p{p})");
            // CSR 末端 == 資料長度。
            assert_eq!(*u.term_valid_river_off[p].last().unwrap() as usize, u.term_valid_river[p].len());
            assert_eq!(*u.term_strength_river_off[p].last().unwrap() as usize, u.term_strength_river[p].len());
            assert_eq!(*u.term_valid_turn_off[p].last().unwrap() as usize, u.term_valid_turn[p].len());
        }
        // turn-fold 槽就是 Qc。
        let qc = Card::new(Rank::Queen, Suit::Clubs).index() as usize;
        assert!(u.term_valid_turn_off[0][qc + 1] > u.term_valid_turn_off[0][qc], "Qc turn-fold 槽非空");

        // river-only e2(turn=Qc,river=2c):僅 1 個 river pair board(Qc,2c),且 pair-indexed 資料 == 單表 accessor。
        let ur = e2_river_game().extract_gpu_upload_data();
        let pi_qc2c = pair_idx(
            Card::new(Rank::Queen, Suit::Clubs).index() as usize,
            Card::new(Rank::Two, Suit::Clubs).index() as usize,
        );
        for p in 0..2 {
            assert_eq!(nonempty(&ur.term_valid_river_off[p]), 1, "river-only 1 river pair board(p{p})");
            // 唯一非空槽 = (Qc,2c) pair,且全部 river 資料 = 單表 accessor。
            let lo = ur.term_valid_river_off[p][pi_qc2c] as usize;
            let hi = ur.term_valid_river_off[p][pi_qc2c + 1] as usize;
            assert_eq!(&ur.term_valid_river[p][lo..hi], &ur.valid_indices[p][..], "pair-indexed == 單表 valid");
            assert_eq!(ur.term_valid_river[p].len(), ur.valid_indices[p].len(), "river-only 僅 (Qc,2c) pair 有資料");
        }
    }

    // P2e:turn(48-river chance fanout + per-board 終端;e2_turn 4 花 → 無 iso)單迭代 GPU vs CPU。
    // 驗 chance down(reach/cf=44 同值傳 48 代表子)+ chance up(f64 代表子加總)+ per-board 終端表
    // 在完整 turn 樹上正確。iter0 regrets 全 0 → strategy=uniform σ(應位元同);regrets=cfv[a]−nodeCFV
    // (依終端直接法 ~1e-6 差,經 48-river f64 加總,仍遠 < 1e-4)。
    #[test]
    fn p2e_turn_single_iter_matches_cpu() {
        use crate::solver::DiscountParams;

        let mut cpu = e2_turn_game();
        cpu.solve_iteration(0);
        let (cpu_s, cpu_r) = flat_cpu_state(&cpu);

        let gpu = e2_turn_game();
        let u = gpu.extract_gpu_upload_data();
        assert!(u.num_chance > 0 && u.iso_rep.is_empty(), "e2_turn:有 chance、無 iso");
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u)
            .expect("GpuRiverSolver::new 應成功(本機有 CUDA)");
        let p = DiscountParams::new(0);
        solver.run_iteration(p.alpha_t, p.beta_t, p.gamma_t).expect("GPU run_iteration");
        let (g_s, g_r) = solver.download_strategy_regrets().expect("GPU download");

        assert_eq!(g_s.len(), cpu_s.len(), "strategy 長度");
        assert_eq!(g_r.len(), cpu_r.len(), "regrets 長度");
        let max_abs = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let ds = max_abs(&g_s, &cpu_s);
        let dr = max_abs(&g_r, &cpu_r);
        println!("P2e turn single-iter: strategy max|Δ|={ds}, regrets max|Δ|={dr}");
        assert!(ds < 1e-4, "turn strategy max|Δ|={ds}");
        assert!(dr < 1e-4, "turn regrets max|Δ|={dr}");
    }

    // wave 跑 iters 迭代 → 寫回 → 回傳 exploitability(CI-fast 收斂檢查用)。
    // **B2 後**:wave 終端用**平行 showdown(atomic 散射 → 非決定性)**,故 wave 與 per-launch(序列 showdown)
    // 逐迭代有 f64-order 差、經 DCFR+ 放大 → **不再位元同**(原 p2f/p2h/p3b「wave==per-launch」失效)。
    // 改驗 wave **收斂**(robust to 軌跡發散);完整 oracle 收斂由 p2g/p2i/p3c(release)保證。
    fn wave_exploitability(make: &dyn Fn() -> SlabGame, iters: u32) -> f32 {
        use crate::solver::DiscountParams;
        let u = make().extract_gpu_upload_data();
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u).expect("new wave");
        let disc: Vec<f32> = (0..iters)
            .flat_map(|t| {
                let p = DiscountParams::new(t);
                [p.alpha_t, p.beta_t, p.gamma_t]
            })
            .collect();
        solver.run_persistent_wave(&disc).expect("wave persistent");
        let (g_strat, _) = solver.download_strategy_regrets().expect("dl");
        let game = make();
        let mut off = 0usize;
        for n in &game.node_arena {
            if !n.is_terminal() && !n.is_chance() {
                let s = n.strategy.as_mut_slice();
                let len = s.len();
                s.copy_from_slice(&g_strat[off..off + len]);
                off += len;
            }
        }
        game.compute_exploitability()
    }

    // 解庫 P0:把 GPU 下載的累積策略 `strat` 寫回新 game,並以 `weights` 覆寫 initial_weights(到達分佈)
    //   後算 exploitability。供「同結構不同權重」per-slot 驗證:slot b 的解須對 slot b 的權重收斂。
    fn strat_exploitability(make: &dyn Fn() -> SlabGame, weights: &[Vec<f32>; 2], strat: &[f32]) -> f32 {
        let mut game = make();
        let mut off = 0usize;
        for n in &game.node_arena {
            if !n.is_terminal() && !n.is_chance() {
                let s = n.strategy.as_mut_slice();
                let len = s.len();
                s.copy_from_slice(&strat[off..off + len]);
                off += len;
            }
        }
        game.initial_weights[0] = weights[0].clone();
        game.initial_weights[1] = weights[1].clone();
        game.compute_exploitability()
    }

    // 解庫(flop 離線全解)bet 樹組態:25%/33%/50%/75% + allin、raise 2.5x、turn/river donk 25%。
    //   flop-initial(turn=river=None → 2 層 chance)。供 tractability 探針 + 後續解庫 spot 建構。
    fn flop_lib_game(oop: &str, ip: &str, flop: [Card; 3], pot: i32, stack: i32) -> SlabGame {
        let r_oop: Range = oop.parse().unwrap();
        let r_ip: Range = ip.parse().unwrap();
        let bet = BetSizeOptions::try_from(("25%, 33%, 50%, 75%, a", "2.5x, a")).unwrap();
        let donk = DonkSizeOptions::try_from("25%").unwrap();
        let card_config = CardConfig { range: [r_oop, r_ip], flop, turn: None, river: None };
        let config = TreeConfig {
            initial_state: BoardState::Flop,
            starting_pot: pot,
            effective_stack: stack,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: [bet.clone(), bet.clone()],
            turn_bet_sizes: [bet.clone(), bet.clone()],
            river_bet_sizes: [bet.clone(), bet.clone()],
            turn_donk_sizes: Some(donk.clone()),
            river_donk_sizes: Some(donk.clone()),
            add_allin_threshold: 0.0, // 顯式 "a" 已含 allin
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        };
        SlabGame::new(card_config, ActionTree::new(config).unwrap()).unwrap()
    }

    // 解庫 tractability 探針(#[ignore] release):確認 flop-initial + 上述 bet 樹在 GPU 可解 ——
    //   ① decision 節點 num_actions ≤ 16(RCFR_MAXA);② 印 num_nodes/max_h/strat_total_len/scratch 記憶體;
    //   ③ GPU wave 解 500 迭代 → exploitability 收斂(證樹+解可行)。中小範圍以控樹大小(離線全解的單筆規模感)。
    #[test]
    #[ignore = "heavy: flop-initial 4-size bet 樹 + 2 層 chance;以 --release -- --ignored 跑"]
    fn lib_flop_tractability_probe() {
        use crate::solver::DiscountParams;
        // 中等對稱範圍(控樹大小;真實庫範圍為參數)。
        let rng = "99+,AQs+,KQs,AQo+";
        let flop = [
            Card::new(Rank::Queen, Suit::Hearts),
            Card::new(Rank::Eight, Suit::Diamonds),
            Card::new(Rank::Three, Suit::Clubs),
        ];
        let game = flop_lib_game(rng, rng, flop, 60, 100); // SPR ~1.67(控規模)
        let u = game.extract_gpu_upload_data();
        let max_a = u.nodes.iter().filter(|n| n.is_chance == 0 && n.is_terminal == 0).map(|n| n.num_actions).max().unwrap_or(0);
        let max_h = u.hand_counts[0].max(u.hand_counts[1]) as usize;
        let scratch_mb = 2.0 * (u.nodes.len() as f64) * (max_h as f64) * 4.0 / 1e6;
        println!(
            "lib tractability: num_nodes={} hand_counts={:?} max_a={} strat_total_len={} scratch≈{:.1}MB",
            u.nodes.len(), u.hand_counts, max_a, u.strat_total_len, scratch_mb
        );
        assert!(max_a as usize <= 16, "decision num_actions={max_a} 須 ≤16(RCFR_MAXA);bet 樹過寬");
        let iters = 500u32;
        let disc: Vec<f32> = (0..iters).flat_map(|t| { let p = DiscountParams::new(t); [p.alpha_t, p.beta_t, p.gamma_t] }).collect();
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u).expect("new");
        let t0 = std::time::Instant::now();
        solver.run_persistent_wave(&disc).expect("wave");
        let solve_ms = t0.elapsed().as_secs_f64() * 1e3;
        let (g_strat, _) = solver.download_strategy_regrets().expect("dl");
        let g2 = flop_lib_game(rng, rng, flop, 60, 100);
        let mut off = 0usize;
        for n in &g2.node_arena {
            if !n.is_terminal() && !n.is_chance() {
                let s = n.strategy.as_mut_slice(); let len = s.len();
                s.copy_from_slice(&g_strat[off..off + len]); off += len;
            }
        }
        let expl = g2.compute_exploitability();
        println!("lib tractability: GPU wave {iters} 迭代 {solve_ms:.0}ms → exploitability={expl}(pot=60)");
        assert!(expl < 3.0, "flop-lib spot exploitability={expl} 應收斂(<3.0)");
    }

    // 解庫:flop-lib spot 的 GPU vs CPU 倍數(#[ignore] release)。決定是否值得在 GPU 建庫。
    //   真實 235-手 + 4-size bet 樹(~1M 節點);CPU 慢 → 少迭代。GPU run_persistent_wave vs CPU run_iterations。
    #[test]
    #[ignore = "heavy bench: 1M 節點 flop-lib GPU vs CPU;以 --release -- --ignored 跑"]
    fn lib_flop_gpu_vs_cpu_bench() {
        use crate::solver::DiscountParams;
        use std::time::Instant;
        let rng = "55+,A8s+,K9s+,Q9s+,J9s+,T9s,98s,A9o+,KTo+,QTo+,JTo";
        let flop = [
            Card::new(Rank::Queen, Suit::Hearts),
            Card::new(Rank::Eight, Suit::Diamonds),
            Card::new(Rank::Three, Suit::Clubs),
        ];
        let make = || flop_lib_game(rng, rng, flop, 60, 100);
        let n = 5u32;
        let warm = 1u32;
        let disc = |iters: u32| -> Vec<f32> {
            (0..iters).flat_map(|t| { let p = DiscountParams::new(t); [p.alpha_t, p.beta_t, p.gamma_t] }).collect()
        };
        let u = make().extract_gpu_upload_data();
        println!("lib-bench: num_nodes={} hand_counts={:?}", u.nodes.len(), u.hand_counts);
        // GPU:暖機 + 計時。
        let w = slab_equity_cuda::GpuRiverSolver::new(&u).expect("gpu warm");
        w.run_persistent_wave(&disc(warm)).expect("gpu warm wave");
        let s = slab_equity_cuda::GpuRiverSolver::new(&u).expect("gpu bench");
        let t0 = Instant::now();
        s.run_persistent_wave(&disc(n)).expect("gpu wave");
        let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        // CPU:暖機 + 計時(rayon)。
        let mut wc = make();
        for t in 0..warm { wc.solve_iteration(t); }
        let mut cpu = make();
        let t1 = Instant::now();
        cpu.run_iterations(n);
        let cpu_ms = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "lib-bench [flop-lib 235h ~1M 節點] {n} 迭代:GPU {gpu_ms:.0}ms({:.0}µs/it) | CPU {cpu_ms:.0}ms({:.0}µs/it) | speedup(CPU/GPU)={:.2}×",
            gpu_ms * 1e3 / n as f64, cpu_ms * 1e3 / n as f64, cpu_ms / gpu_ms
        );
        assert!(gpu_ms > 0.0 && cpu_ms > 0.0);
    }

    // 解庫交付驗證(M2 Step 3 終點):**bunching flop-lib 在生產規模(235 手 ~1M 節點)GPU 端到端解**。
    //   = 棄牌範圍 flop 離線全解的單筆。量:arena/scratch 記憶體、GPU ms/it、GPU-vs-CPU 倍數、
    //   收斂(CPU bunching best-response 對 GPU bunching 策略算 exploitability → 低 = GPU bunching 在
    //   1M 節點 + 2 層 chance + 三板態 dense bunching 終端規模上正確)。無 CPU oracle(spot 太大)→
    //   收斂即正確性信號(同 b2_wide_river:GPU 策略若錯,CPU best-response 會 exploit → expl 高)。
    #[test]
    #[ignore = "heavy: bunching flop-lib 235 手 ~1M 節點(bunching process C(49,4/5/6) + GPU 500 迭代 + CPU);--release -- --ignored"]
    fn lib_flop_bunching_solve_bench() {
        use crate::solver::DiscountParams;
        use std::time::Instant;
        const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        let rng = "55+,A8s+,K9s+,Q9s+,J9s+,T9s,98s,A9o+,KTo+,QTo+,JTo"; // med(~235 手)
        let flop = [
            Card::new(Rank::Queen, Suit::Hearts),
            Card::new(Rank::Eight, Suit::Diamonds),
            Card::new(Rank::Three, Suit::Clubs),
        ];
        let make = || {
            let mut g = flop_lib_game(rng, rng, flop, 60, 100);
            let fr: slab_core::Range = FOLD_RANGE.parse().unwrap();
            let mut d = slab_bunching::BunchingData::new(&[fr], flop).unwrap();
            d.process();
            g.set_bunching_effect(&d).unwrap();
            g
        };
        let mut game = make();
        assert_eq!(game.bunching_num_dead_cards, 2, "1 家蓋牌 → dead=2");

        let u = game.extract_gpu_upload_data();
        assert!(u.bunching_enabled, "bunching 應啟用");
        let arena_elems = u.bunch_arena[0].len() + u.bunch_arena[1].len()
            + u.bunch_arena_turn[0].len() + u.bunch_arena_turn[1].len()
            + u.bunch_arena_flop[0].len() + u.bunch_arena_flop[1].len();
        let arena_mb = arena_elems as f64 * 4.0 / 1e6;
        let max_h = u.hand_counts[0].max(u.hand_counts[1]) as usize;
        let scratch_mb = 2.0 * u.nodes.len() as f64 * max_h as f64 * 4.0 / 1e6;
        println!(
            "lib-bunching: nodes={} hands={:?} arena≈{arena_mb:.0}MB scratch≈{scratch_mb:.0}MB",
            u.nodes.len(), u.hand_counts
        );

        // GPU 收斂解(500 迭代)+ 計時。
        let iters = 500u32;
        let disc: Vec<f32> = (0..iters)
            .flat_map(|t| { let p = DiscountParams::new(t); [p.alpha_t, p.beta_t, p.gamma_t] })
            .collect();
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u).expect("gpu new");
        solver.run_persistent_wave(&disc[..3 * 5]).expect("warm"); // 暖機 5 迭代
        let solver2 = slab_equity_cuda::GpuRiverSolver::new(&u).expect("gpu new2");
        let t0 = Instant::now();
        solver2.run_persistent_wave(&disc).expect("wave 500");
        let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        let (g_strat, _) = solver2.download_strategy_regrets().expect("dl");
        drop(solver);
        drop(solver2);

        // GPU-vs-CPU bunching 倍數(少迭代;CPU bunching 1M 節點較慢)。
        let cpu_n = 5u32;
        let mut cpu = make();
        let t1 = Instant::now();
        cpu.run_iterations(cpu_n);
        let cpu_ms = t1.elapsed().as_secs_f64() * 1e3 / cpu_n as f64;
        let gpu_ms_it = gpu_ms / iters as f64;

        // 寫回 GPU 解 → CPU bunching best-response exploitability(正確性信號)。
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
        let expl = game.compute_exploitability();
        let ev = game.current_ev();
        println!(
            "lib-bunching: GPU {gpu_ms_it:.1}ms/it | CPU {cpu_ms:.1}ms/it | speedup {:.2}× | {iters} 迭代後 expl={expl}(pot=60)EV=∓{:.3}",
            cpu_ms / gpu_ms_it, ev[0].abs()
        );
        assert!(expl < 3.0, "bunching flop-lib(235h)exploitability={expl} 應收斂(<3.0)→ GPU bunching 規模上正確");
        assert!((ev[0] + ev[1]).abs() < 0.1, "EV 零和,got {}+{}", ev[0], ev[1]);
    }

    // 收斂/迭代槓桿(先量再優化):**bunching** flop-lib 的 exploitability-vs-iteration 曲線。per-iter GPU 已封頂(D)→
    //   建庫總時間另一乘數 = 每 spot 迭代數。增量續解(同 solver,state 常駐;各 checkpoint download 唯讀 + CPU
    //   best-response expl)→ 找達「可用品質」的最小迭代數。若遠早於 500-1000 → 降預設迭代 = 免費 build 加速。
    #[test]
    #[ignore = "heavy: bunching flop-lib 收斂曲線(增量續解 7 checkpoint + 各點 CPU best-response);--release -- --ignored"]
    fn lib_flop_bunching_convergence_curve() {
        use crate::solver::DiscountParams;
        const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        let rng = "55+,A8s+,K9s+,Q9s+,J9s+,T9s,98s,A9o+,KTo+,QTo+,JTo";
        let flop = [
            Card::new(Rank::Queen, Suit::Hearts),
            Card::new(Rank::Eight, Suit::Diamonds),
            Card::new(Rank::Three, Suit::Clubs),
        ];
        let pot = 60.0f32;
        let mut game = flop_lib_game(rng, rng, flop, 60, 100);
        let fr: slab_core::Range = FOLD_RANGE.parse().unwrap();
        let mut d = slab_bunching::BunchingData::new(&[fr], flop).unwrap();
        d.process();
        game.set_bunching_effect(&d).unwrap();
        let u = game.extract_gpu_upload_data();
        assert!(u.bunching_enabled, "bunching 應啟用");
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u).expect("gpu new");
        let checkpoints = [50u32, 100, 200, 350, 500, 750, 1000];
        let mut done = 0u32;
        println!("convergence-curve: nodes={} pot={pot}", u.nodes.len());
        for &ck in &checkpoints {
            // 增量續解 done..ck(DCFR 折扣以全域 t 索引;solver 內部 regret/strategy 跨 launch 常駐)。
            let disc: Vec<f32> = (done..ck)
                .flat_map(|t| {
                    let p = DiscountParams::new(t);
                    [p.alpha_t, p.beta_t, p.gamma_t]
                })
                .collect();
            solver.run_persistent_wave(&disc).expect("wave");
            done = ck;
            let (g_strat, _) = solver.download_strategy_regrets().expect("dl"); // 唯讀,不擾 GPU state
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
            let expl = game.compute_exploitability();
            let ev = game.current_ev();
            println!(
                "conv: iters={ck:4} expl={expl:.6} ({:.4}% pot) EV=∓{:.4}",
                100.0 * expl / pot,
                ev[0].abs()
            );
        }
    }

    /// 寬範圍 Part 3 前置量測(GPU 解後唯讀下載):量 d_cfreach / d_cfv 暫態 buffer 的**實際值分布**
    /// → 決定 16-bit 暫態 buffer 格式。估計是陷阱 → 先量。
    /// 報告每 buffer:全域 abs∈[min_nz,max]、per-node 列-max 分布、列內 max/min_nz 比。
    ///
    /// **量測結論(2026-06,定 Part 3 格式)**:cfreach/cfv 跨節點動態範圍 **~20 個數量級**(reach 沿樹乘性衰減 →
    ///   深層節點 ~1e-20、root ~1)→ **線性 int16 全域 scale 不可行**(利用率損失 1e11~1e20×);**連 per-node 列
    ///   block-FP 也不夠**——cfreach 列內 max/min 比中位 1.9e3 → 列內最小手 int16 相對誤差 ~6%,且每寫需列-max
    ///   reduction(鎖定 wave 大改)。→ 改用**浮點 16-bit(bf16/fp16)**:指數天然涵蓋全範圍 → **均勻相對精度、
    ///   無 scale、無 reduction**(f32↔16bit load/store 直轉)。bf16 ~4e-3(7-bit 尾數,從不下溢);fp16 ~5e-4
    ///   (10-bit 尾數,但 <6e-8 下溢 → 僅影響可忽略的深層微-reach)。收斂風險靠 convergence-curve 驗(非位元等同)。
    #[test]
    #[ignore = "host+GPU:解 flop-lib 後下載 cfreach/cfv 量分布(定 Part 3 scale);--release --features gpu -- --ignored"]
    fn lib_flop_scratch_value_distribution() {
        use crate::solver::DiscountParams;
        const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        let rng = "55+,A8s+,K9s+,Q9s+,J9s+,T9s,98s,A9o+,KTo+,QTo+,JTo";
        let flop = [
            Card::new(Rank::Queen, Suit::Hearts),
            Card::new(Rank::Eight, Suit::Diamonds),
            Card::new(Rank::Three, Suit::Clubs),
        ];
        let mut game = flop_lib_game(rng, rng, flop, 60, 100);
        let fr: slab_core::Range = FOLD_RANGE.parse().unwrap();
        let mut d = slab_bunching::BunchingData::new(&[fr], flop).unwrap();
        d.process();
        game.set_bunching_effect(&d).unwrap();
        let u = game.extract_gpu_upload_data();
        let max_h = u.hand_counts[0].max(u.hand_counts[1]) as usize;
        let nodes = u.nodes.len();
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u).expect("gpu new");
        // 解 200 迭代(達高品質收斂 0.10% pot → buffer 處於穩態典型量級)。
        let disc: Vec<f32> = (0..200u32)
            .flat_map(|t| { let p = DiscountParams::new(t); [p.alpha_t, p.beta_t, p.gamma_t] })
            .collect();
        solver.run_persistent_wave(&disc).expect("wave");
        let (cfreach, cfv) = solver.download_scratch().expect("download_scratch");

        // 分析一個 buffer(num_nodes × max_h,列 = 一節點):全域統計 + per-node 列-max 分布。
        let analyze = |label: &str, buf: &[f32]| {
            let (mut amax, mut amin_nz) = (0.0f32, f32::INFINITY);
            let mut nz = 0usize;
            let mut row_max: Vec<f32> = Vec::with_capacity(nodes);
            let mut intra_ratio: Vec<f32> = Vec::with_capacity(nodes); // 列內 max/min_nz(判 int16 per-row 是否壓垮列內小手)
            for r in 0..nodes {
                let row = &buf[r * max_h..(r + 1) * max_h];
                let (mut rm, mut rmin) = (0.0f32, f32::INFINITY);
                for &x in row {
                    let a = x.abs();
                    if a > 0.0 {
                        nz += 1;
                        if a > amax { amax = a; }
                        if a < amin_nz { amin_nz = a; }
                        if a > rm { rm = a; }
                        if a < rmin { rmin = a; }
                    }
                }
                if rm > 0.0 { row_max.push(rm); if rmin > 0.0 { intra_ratio.push(rm / rmin); } }
            }
            intra_ratio.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let intra_med = intra_ratio.get(intra_ratio.len() / 2).copied().unwrap_or(0.0);
            let intra_p99 = intra_ratio.get((intra_ratio.len() * 99 / 100).min(intra_ratio.len().saturating_sub(1))).copied().unwrap_or(0.0);
            let intra_max = intra_ratio.last().copied().unwrap_or(0.0);
            row_max.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let pct = |p: f64| row_max.get(((row_max.len() as f64 * p) as usize).min(row_max.len().saturating_sub(1))).copied().unwrap_or(0.0);
            let row_min = row_max.first().copied().unwrap_or(0.0);
            // 全域單一 scale=amax/32767:最小非零值相對誤差上界 + 最小非零列的 int16 利用率損失(amax/row_min)。
            let gscale = amax / 32767.0;
            let small_relerr = if amin_nz.is_finite() && amin_nz > 0.0 { gscale / (2.0 * amin_nz) } else { 0.0 };
            let row_util_loss = if row_min > 0.0 { amax / row_min } else { 0.0 };
            println!(
                "[{label}] nz={nz} abs∈[{amin_nz:.3e},{amax:.3e}] | per-node 列-max p0/p50/p99/p100={:.3e}/{:.3e}/{:.3e}/{:.3e}(非空列={})",
                row_min, pct(0.5), pct(0.99), amax, row_max.len()
            );
            println!(
                "    全域單一 scale={gscale:.3e} → 最小非零值相對誤差≤{small_relerr:.2e};最小列 int16 利用率損失={row_util_loss:.1e}× → {}",
                if row_util_loss > 1e3 { "深層列被壓垮,全域 int16 不可行" } else { "全域 scale 可接受" }
            );
            // 列內動態範圍(判 int16 per-row scale 是否壓垮列內小手;bf16/fp16 為均勻相對精度不受此影響)。
            println!(
                "    列內 max/min_nz 比 p50/p99/p100={intra_med:.1e}/{intra_p99:.1e}/{intra_max:.1e} → int16 per-row 列內最小手相對誤差中位 ~{:.1e}(bf16 均勻 ~4e-3、fp16 ~5e-4)",
                if intra_med > 0.0 { intra_med / 32767.0 } else { 0.0 }
            );
        };
        println!("scratch 量測(flop-lib med,nodes={nodes} max_h={max_h},200 迭代):");
        analyze("cfreach", &cfreach);
        analyze("cfv    ", &cfv);
    }

    /// **寬範圍 Part 3 主 gate(fp16 暫態 buffer 收斂,#[ignore] release)**:在**深樹 flop-lib**(961K 節點,
    /// reach 沿樹衰減至 ~1e-23 → **真正觸發 fp16 <6e-8 下溢**,非淺樹假過)上,GPU 各跑 f32 與 fp16 模式 →
    /// 寫回 CPU → **CPU f32 全精度 best-response exploitability**。立論:fp16 為**儲存式**(運算全 f32,僅儲存
    /// 往返 ~0.05% 相對誤差),CFR 對暫態擾動穩健(reg/strat 仍 f32 累加)→ fp16 解仍 f32 真實賽局近-Nash。
    /// 斷言緊到能抓真退化:fp16 達同收斂平台 + 跨模式 EV/expl/freq 緊容差 + 零和緊 + **非退化**(確走 fp16 路徑)。
    #[test]
    #[ignore = "heavy: flop-lib f32+fp16 各 200 迭代 + 2× CPU best-response;--release --features gpu -- --ignored"]
    fn lib_flop_fp16_scratch_converges() {
        use crate::solver::DiscountParams;
        const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        let rng = "55+,A8s+,K9s+,Q9s+,J9s+,T9s,98s,A9o+,KTo+,QTo+,JTo";
        let flop = [
            Card::new(Rank::Queen, Suit::Hearts),
            Card::new(Rank::Eight, Suit::Diamonds),
            Card::new(Rank::Three, Suit::Clubs),
        ];
        const ITERS: u32 = 200; // 收斂曲線:200 迭代達 0.10% pot(高品質)
        let pot = 60.0f32;
        // 解一個模式 → 寫回 CPU → (expl, ev, root_freq[2], is_fp16)。
        let solve = |fp16: bool| -> (f32, [f32; 2], [f32; 2], bool) {
            let mut game = flop_lib_game(rng, rng, flop, 60, 100);
            let fr: slab_core::Range = FOLD_RANGE.parse().unwrap();
            let mut d = slab_bunching::BunchingData::new(&[fr], flop).unwrap();
            d.process();
            game.set_bunching_effect(&d).unwrap();
            let u = game.extract_gpu_upload_data();
            let solver = if fp16 {
                slab_equity_cuda::GpuRiverSolver::new_batched_opts(&u, 1, true)
            } else {
                slab_equity_cuda::GpuRiverSolver::new(&u)
            }
            .expect("gpu new");
            let is_fp16 = solver.is_fp16_scratch();
            let disc: Vec<f32> = (0..ITERS)
                .flat_map(|t| { let p = DiscountParams::new(t); [p.alpha_t, p.beta_t, p.gamma_t] })
                .collect();
            solver.run_persistent_wave(&disc).expect("wave");
            let (g_strat, _) = solver.download_strategy_regrets().expect("dl");
            drop(solver);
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
            let expl = game.compute_exploitability();
            let ev = game.current_ev();
            let num_hands = game.private_cards[0].len();
            let strat = game.root_average_strategy();
            let iw0 = &game.initial_weights[0];
            let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
            let n_act = (strat.len() / num_hands).min(2);
            let mut freqs = [0.0f32; 2];
            for (a, f) in freqs.iter_mut().enumerate().take(n_act) {
                let mut acc = 0.0f64;
                for h in 0..num_hands { acc += strat[a * num_hands + h] as f64 * iw0[h] as f64; }
                *f = (acc / wsum) as f32;
            }
            (expl, ev, freqs, is_fp16)
        };
        let (e32, ev32, f32f, _) = solve(false);
        let (e16, ev16, f16f, is16) = solve(true);
        println!("Part3 fp16:nodes(deep)flop-lib {ITERS} 迭代(pot={pot}):");
        println!("  f32 : expl={e32:.6}({:.4}% pot) EV=[{:.4},{:.4}] freq={f32f:?}", 100.0 * e32 / pot, ev32[0], ev32[1]);
        println!("  fp16: expl={e16:.6}({:.4}% pot) EV=[{:.4},{:.4}] freq={f16f:?} is_fp16={is16}", 100.0 * e16 / pot, ev16[0], ev16[1]);
        println!("  Δ: expl={:.6} ev0={:.6} freq0={:.6}", (e16 - e32).abs(), (ev16[0] - ev32[0]).abs(), (f16f[0] - f32f[0]).abs());
        // 非退化:確走 fp16 路徑(抓靜默 fallback 成 f32)。
        assert!(is16, "fp16 模式 solver.is_fp16_scratch() 須為 true(否則靜默走 f32)");
        // fp16 達同收斂平台(絕對 sanity + 跨模式緊容差;fp16 儲存 ~0.05% 相對 → 應遠緊於 0.5% pot)。
        assert!(e16 < 0.3, "fp16 exploitability={e16} 應收斂(<0.5% pot=0.3)");
        assert!((e16 - e32).abs() < 0.5 * e32 + 0.02, "fp16 expl={e16} 應貼近 f32 expl={e32}(跨模式緊容差)");
        assert!((ev16[0] - ev32[0]).abs() < 0.02 && (ev16[1] - ev32[1]).abs() < 0.02, "fp16 EV 應貼近 f32 EV");
        assert!((ev16[0] + ev16[1]).abs() < 0.01, "fp16 EV 零和(緊),got {}+{}", ev16[0], ev16[1]);
        assert!((f16f[0] - f32f[0]).abs() < 0.01, "fp16 root freq0 應貼近 f32");
    }

    // 解庫 M1(warp-per-terminal go/no-go):per-terminal 手數分佈。warp-per-terminal 只對「小終端」
    //   (max(M,Hh)≤64,一 warp 32 lane × 2/lane)有利;真實庫範圍每板數百手 → 終端多 >64 → 該優化失效、
    //   瓶頸轉 compute。此 host-only 統計(不解、不碰 GPU)量不同範圍大小的 river 終端手數分佈 → 決定方向。
    #[test]
    fn lib_m1_terminal_handcount_distribution() {
        let flop = [
            Card::new(Rank::Queen, Suit::Hearts),
            Card::new(Rank::Eight, Suit::Diamonds),
            Card::new(Rank::Three, Suit::Clubs),
        ];
        let pair_idx = |a: u8, b: u8| -> usize {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            lo as usize * (101 - lo as usize) / 2 + hi as usize - 1
        };
        // 不同範圍大小:小(~64)/ 中 / 較大。
        let cases = [
            ("tiny ~64", "99+,AQs+,KQs,AQo+"),
            ("med", "55+,A8s+,K9s+,Q9s+,J9s+,T9s,98s,A9o+,KTo+,QTo+,JTo"),
            ("wide", "22+,A2s+,K5s+,Q8s+,J8s+,T8s+,97s+,86s+,75s+,65s,54s,A7o+,K9o+,Q9o+,J9o+,T9o"),
        ];
        for (label, rng) in cases {
            let u = flop_lib_game(rng, rng, flop, 60, 100).extract_gpu_upload_data();
            let (mut small, mut mid, mut big) = (0u64, 0u64, 0u64);
            let (mut work_small, mut work_total) = (0u128, 0u128);
            for nd in &u.nodes {
                if nd.is_terminal == 0 || nd.river_card == 0xFF {
                    continue; // 只統計 river 終端(主體)
                }
                let pi = pair_idx(nd.turn_card, nd.river_card);
                let c0 = u.term_strength_river_off[0][pi + 1] - u.term_strength_river_off[0][pi];
                let c1 = u.term_strength_river_off[1][pi + 1] - u.term_strength_river_off[1][pi];
                let cost = c0.max(c1).saturating_sub(2) as u64; // max(M,Hh) 近似
                if cost <= 64 { small += 1; } else if cost <= 256 { mid += 1; } else { big += 1; }
                work_total += cost as u128;
                if cost <= 64 { work_small += cost as u128; }
            }
            let tot = small + mid + big;
            let pct = |x: u64| if tot > 0 { 100.0 * x as f64 / tot as f64 } else { 0.0 };
            let wpct = if work_total > 0 { 100.0 * work_small as f64 / work_total as f64 } else { 0.0 };
            println!(
                "M1 [{label}] hand_counts={:?} river-terms={tot}: small(≤64)={small}({:.0}%) mid(65-256)={mid}({:.0}%) big(>256)={big}({:.0}%) | small-work%={:.0}%",
                u.hand_counts, pct(small), pct(mid), pct(big), wpct
            );
        }
    }

    // 解庫 M0 PoC(dense 終端 perf go/no-go):合成 arena microbench。flop-lib med 參數(609k river 終端、
    //   1326 板、H=V=235、arena 293MB)。對照 baseline = 現行 incl-excl 終端相 ~90ms/it(phase breakdown 量)。
    //   PoC#1 非-bunching dense(純 FMA、無 arena)= 速度上界;PoC#2 bunching dense 讀 293MB arena,
    //   GROUPED(同板終端連續 → L2 重用 ~459×/板)vs SCATTERED → 量 arena 頻寬決定 GO/緩解/NO-GO。
    #[test]
    #[ignore = "M0 PoC: dense 終端 microbench(293MB arena);以 --release -- --ignored 跑"]
    fn lib_m0_dense_terminal_poc() {
        let (h, v, nt, nb) = (235, 235, 609_168, 1326);
        let arena_mb = 293;
        let reps = 5;
        let baseline_ms = 90.0_f64; // 現行 incl-excl 終端相 /it(realistic 235h)
        let b = |ua: bool, grp: bool, f32acc: bool, mode: i32| {
            slab_equity_cuda::bench_dense_terminal(h, v, nt, nb, arena_mb, ua, grp, f32acc, mode, reps).expect("bench")
        };
        println!("M0 dense-terminal PoC (H=V={h}, {nt} terms, {nb} boards, arena {arena_mb}MB, baseline≈{baseline_ms}ms):");
        // mode0=warp-per-row(原)、mode1=thread-per-row+transposed(R&D:max ILP + coalesced)。皆 f32 acc。
        for (mode_label, mode) in [("warp-per-row", 0), ("thread-per-row-transposed", 1)] {
            let p1 = b(false, true, true, mode);
            let p2g = b(true, true, true, mode);
            let p2s = b(true, false, true, mode);
            println!("  [{mode_label} f32] 非-bunching純FMA {p1:.2}ms({:.1}×) | bunching GROUPED {p2g:.2}ms({:.1}×) | SCATTERED {p2s:.2}ms({:.1}×)",
                baseline_ms / p1, baseline_ms / p2g, baseline_ms / p2s);
            assert!(p1 > 0.0 && p2g > 0.0 && p2s > 0.0);
        }
        // f64 對照(consumer Blackwell f64≈1/64 → 確認慢、勿用)。
        let f64w = b(false, true, false, 0);
        println!("  [warp-per-row f64] 非-bunching純FMA {f64w:.2}ms({:.1}×,f64 1/64 → 勿用)", baseline_ms / f64w);
    }

    // D PoC(register-block over K same-board terminals,go/no-go):同板 K 終端共用 arena → thread 對每 v
    //   只 load arena[v*H+h] 一次、跨 K reach 重用(暫存器)→ arena(L2)讀少 K×。量 mode1(K=1,現行
    //   thread-per-row)vs mode2(K=4)vs mode3(K=8),grouped+bunching arena。若 ~K× 加速 → D 值得做 wave 整合
    //   (代價 = 終端派工須按 board+type+K-tile 分組 + boundary 處理)。bunching arena = 542MB(生產規模)。
    #[test]
    #[ignore = "D PoC: register-block dense 終端 microbench(542MB arena);以 --release -- --ignored 跑"]
    fn lib_d_kblock_poc() {
        let (h, v, nt, nb) = (235, 235, 609_168, 1326);
        let arena_mb = 542; // 生產規模 bunching arena
        let reps = 5;
        let b = |mode: i32| {
            slab_equity_cuda::bench_dense_terminal(h, v, nt, nb, arena_mb, true, true, true, mode, reps).expect("bench")
        };
        let k1 = b(1); // 現行 thread-per-row(K=1)
        let k4 = b(2); // register-block K=4
        let k8 = b(3); // register-block K=8
        println!(
            "D kblock PoC (H=V={h}, {nt} terms, arena {arena_mb}MB, bunching+grouped):\n  K=1 {k1:.2}ms | K=4 {k4:.2}ms({:.2}×) | K=8 {k8:.2}ms({:.2}×)",
            k1 / k4, k1 / k8
        );
        assert!(k1 > 0.0 && k4 > 0.0 && k8 > 0.0);
    }

    // 解庫優化診斷:wave kernel 占用率 → 判終端相 latency/占用-bound vs compute-saturated。
    #[test]
    fn lib_wave_occupancy_diag() {
        let (bpsm, smem, regs, sm) = slab_equity_cuda::wave_occupancy().expect("wave_occupancy");
        println!(
            "wave occupancy: blocks/SM={bpsm} smem={smem}B regs/thread={regs} SM_count={sm} → grid={} (theoretical max blocks/SM on sm_120 = 32 thread-blocks 或受 smem/reg 限)",
            bpsm * sm
        );
        assert!(bpsm >= 1, "占用率查詢應 ≥1 block/SM");
    }

    /// 寬範圍記憶體拆解(host-only,無 GPU 解):量 flop-lib 4 大 sweep 緩衝 + arena 的**精確** byte 數
    /// (num_nodes/max_h/strat_total_len/arena_elems),終結 workflow 估計亂猜(reg+strat 估值曾 1.54 vs 5.8GB 差 3.7×)。
    /// 投影寬範圍:buffers ∝ H(線性,node 數固定);arena ∝ H²(已 compact+int16 = Part 1+2 實現值)。判各組合能否 fit 16GB。
    #[test]
    #[ignore = "host-only 記憶體拆解 + 寬範圍投影;--release -- --ignored"]
    fn lib_flop_buffer_breakdown() {
        const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        let rng = "55+,A8s+,K9s+,Q9s+,J9s+,T9s,98s,A9o+,KTo+,QTo+,JTo";
        let flop = [
            Card::new(Rank::Queen, Suit::Hearts),
            Card::new(Rank::Eight, Suit::Diamonds),
            Card::new(Rank::Three, Suit::Clubs),
        ];
        let mut game = flop_lib_game(rng, rng, flop, 60, 100);
        let fr: slab_core::Range = FOLD_RANGE.parse().unwrap();
        let mut d = slab_bunching::BunchingData::new(&[fr], flop).unwrap();
        d.process();
        game.set_bunching_effect(&d).unwrap();
        let u = game.extract_gpu_upload_data();
        let n = u.nodes.len();
        let h = u.hand_counts[0].max(u.hand_counts[1]) as usize;
        let stl = u.strat_total_len as usize;
        let arena_elems: usize = u.bunch_arena[0].len()
            + u.bunch_arena[1].len()
            + u.bunch_arena_turn[0].len()
            + u.bunch_arena_turn[1].len()
            + u.bunch_arena_flop[0].len()
            + u.bunch_arena_flop[1].len();
        let g = (1usize << 30) as f64;
        let gb = |b: f64| b / g;
        let scratch = (2 * n * h * 4) as f64; // cfreach + cfv
        let regstrat = (2 * stl * 4) as f64; // regrets + strategy
        let arena_now = (arena_elems * 2) as f64; // Part 1+2 已實現:compact valid-set + int16(2 bytes)
        println!(
            "[MED 實測] nodes={n} max_h={h} strat_total_len={stl} hand_counts={:?}",
            u.hand_counts
        );
        println!(
            "[MED 實測] cfreach+cfv={:.0}MB | regrets+strategy={:.0}MB | arena(compact+int16,Part1+2)={:.0}MB",
            scratch / (1usize << 20) as f64,
            regstrat / (1usize << 20) as f64,
            arena_now / (1usize << 20) as f64
        );
        let tree = 0.7 * g; // tree/tables/private cards 粗估
        println!("--- 投影(node 固定;buffers ∝H;arena ∝H²(已 compact+int16);tree≈0.7GB)---");
        for &(label, hw) in &[("50%", 660usize), ("80%", 1061), ("100%", 1326)] {
            let r = hw as f64 / h as f64;
            let sc = scratch * r;
            let rs = regstrat * r;
            let ar = arena_now * r * r; // arena 已 compact+int16,僅依 H² 放大
            // 最佳安全組合:Part 3 int16 cfreach/cfv(暫態,低風險,sc×0.5)+ f32 reg/strat(累加,證安全)+ compact+int16 arena
            let best = sc * 0.5 + rs + ar + tree;
            println!(
                "[{label} {hw}h] scratch f32={:.1}/i16={:.1} | reg+strat f32={:.1} | arena(cmp+i16)={:.1} || 最佳組合(Part3)={:.1}GB {}",
                gb(sc),
                gb(sc * 0.5),
                gb(rs),
                gb(ar),
                gb(best),
                if best <= 16.0 * g { "✓ FIT" } else { "✗ OVER" }
            );
        }
    }

    /// 寬範圍 Part 2 前置量測(host-only,無 GPU):量 bunching arena 三表(river/turn/flop)的**實際值分布**
    /// → 決定 int16 量化 scale 方案(全域單一 vs per-arena vs per-segment)。估計是陷阱 → 先量。
    /// 報告每表:非零數、abs-max、abs-min-nonzero、是否全整數(river 期望為組合計數=整數)、per-segment max 分布
    /// (p0/p50/p100)+ 全域/最小段-max 比(= 全域單一 scale 對最小段的 int16 利用率損失)。
    ///
    /// **量測結論(2026-06,定 Part 2 int16 方案)**:arena 值恆為整數(組合計數),max 隨蓋牌家數陡升:
    ///   1 家=259、2 家=58694、3 家=1.16e7。→ 方案:**per-arena-type 全域 scale**(river/turn/flop 各一,/player)。
    ///   `scale = if max≤32767 { 1.0 } else { max/32767 }`:1 家(現有全 gate)→ scale=1 → **bit-identical**
    ///   (小整數於 int16/f32 皆精確,不鬆任何 gate);2+ 家 → 量化相對誤差 ≤1.06e-4(« 0.5% pot 收斂目標)。
    ///   per-segment 不需要(利用率損失僅 1.0–2.1×)。scale 折進 per-terminal payoff/win-lose、內層讀 (float)i16。
    /// 端到端驗證 int16 量化(host-only,無 GPU):跑 extract_gpu_upload_data → 檢查每表的 i16 + scale 不變式。
    /// 1 家蓋牌(現有全 gate 範圍)→ scale 恆 1.0、|i16|≤32767 → **位元等同 f32**(對齊 p3d/p3e/m2 0-diff)。
    /// 2/3 家 → max>32767 → scale>1、i16 接近滿用(≥32000)。量化相對誤差(scale/(2·dequant_min))列印供查。
    #[test]
    #[ignore = "host-only int16 量化端到端驗證(1 家 bit-identical / 2-3 家 scale>1);--release -- --ignored"]
    fn lib_flop_arena_int16_quantize_check() {
        const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        let rng = "55+,A8s+,K9s+,Q9s+,J9s+,T9s,98s,A9o+,KTo+,QTo+,JTo";
        let flop = [
            Card::new(Rank::Queen, Suit::Hearts),
            Card::new(Rank::Eight, Suit::Diamonds),
            Card::new(Rank::Three, Suit::Clubs),
        ];
        // 檢查單表 i16 + scale 不變式;回傳 (max|i16|, scale)。
        let analyze = |label: &str, arena: &[i16], scale: f32| -> (i32, f32) {
            if arena.is_empty() {
                println!("[{label}] 空表 scale={scale}");
                return (0, scale);
            }
            let (mut imax, mut imin_nz, mut nz) = (0i32, i32::MAX, 0usize);
            for &w in arena.iter() {
                let a = (w as i32).abs();
                if a > 0 {
                    nz += 1;
                    imax = imax.max(a);
                    imin_nz = imin_nz.min(a);
                }
            }
            let dq_max = imax as f32 * scale;
            let dq_min = imin_nz as f32 * scale;
            let relerr = if dq_min > 0.0 { scale / (2.0 * dq_min) } else { 0.0 };
            println!(
                "[{label}] elems={} nz={} |i16|∈[{},{}] scale={:.6} dequant∈[{:.1},{:.1}] 量化相對誤差≤{:.2e} bit_ident={}",
                arena.len(), nz, imin_nz, imax, scale, dq_min, dq_max, relerr, scale == 1.0
            );
            assert!(imax <= 32767, "[{label}] i16 abs-max 須 ≤32767,got {imax}");
            if scale > 1.0 {
                assert!(imax >= 32000, "[{label}] scale>1 時 i16 應接近滿用(≥32000),got {imax}");
            }
            (imax, scale)
        };

        let fr: slab_core::Range = FOLD_RANGE.parse().unwrap();
        for nfold in 1..=3usize {
            println!("\n######## {nfold} 家蓋牌 ########");
            let folds: Vec<slab_core::Range> = (0..nfold).map(|_| fr).collect();
            let mut game = flop_lib_game(rng, rng, flop, 60, 100);
            let mut d = slab_bunching::BunchingData::new(&folds, flop).unwrap();
            d.process();
            game.set_bunching_effect(&d).unwrap();
            let u = game.extract_gpu_upload_data();
            println!("bunching_num_combinations={:.0}", u.bunching_num_combinations);
            for p in 0..2 {
                println!("===== player {p} =====");
                let (_, sr) = analyze(&format!("river  p{p}"), &u.bunch_arena[p], u.bunch_arena_scale[p]);
                let (_, st) = analyze(&format!("turn   p{p}"), &u.bunch_arena_turn[p], u.bunch_arena_turn_scale[p]);
                let (_, sf) = analyze(&format!("flop   p{p}"), &u.bunch_arena_flop[p], u.bunch_arena_flop_scale[p]);
                if nfold == 1 {
                    // 1 家:max(259) ≤ 32767 → 三表 scale 必為 1.0 → 位元等同 f32(對齊現有 0-diff gate)。
                    assert_eq!((sr, st, sf), (1.0, 1.0, 1.0), "1 家蓋牌三表 scale 須皆=1.0(bit-identical)");
                } else {
                    // 2/3 家:max>32767 → 至少 river/flop scale>1(turn 視範圍亦>1)。
                    assert!(sr > 1.0 && sf > 1.0, "{nfold} 家蓋牌 river/flop scale 須>1.0,got {sr}/{sf}");
                }
            }
        }
    }

    // 解庫(找 GPU 瓶頸):flop-lib 樹 phase breakdown(#[ignore] release)。用 run_persistent_wave_phases
    //   遮罩(bit0=down/bit1=terminal/bit2=up;0=只 barrier)隔離各相 compute 耗時,定位 ~200ms/it 瓶頸。
    //   各相 ≈ t(該相 bit) − t(0=barrier-only)。結果非正確解(僅計時)。
    #[test]
    #[ignore = "heavy profile: flop-lib 1M 節點 × 5 遮罩;以 --release -- --ignored 跑"]
    fn lib_flop_phase_breakdown() {
        use crate::solver::DiscountParams;
        use std::time::Instant;
        // 真實庫範圍(~235 手,med):終端皆 65-256(block-smem 路、占用率足)→ 量此時的真實瓶頸
        //   (vs tiny 64 手的占用率假象)。
        let rng = "55+,A8s+,K9s+,Q9s+,J9s+,T9s,98s,A9o+,KTo+,QTo+,JTo";
        let flop = [
            Card::new(Rank::Queen, Suit::Hearts),
            Card::new(Rank::Eight, Suit::Diamonds),
            Card::new(Rank::Three, Suit::Clubs),
        ];
        let u = flop_lib_game(rng, rng, flop, 60, 100).extract_gpu_upload_data();
        let scratch_gb = 2.0 * (u.nodes.len() as f64) * (u.hand_counts[0].max(u.hand_counts[1]) as f64) * 4.0 / 1e9;
        println!("phase-bd: num_nodes={} hand_counts={:?} scratch≈{:.2}GB", u.nodes.len(), u.hand_counts, scratch_gb);
        let iters = 40u32;
        let disc: Vec<f32> = (0..iters)
            .flat_map(|t| { let p = DiscountParams::new(t); [p.alpha_t, p.beta_t, p.gamma_t] })
            .collect();
        // 暖機(獨立 solver)。
        let warm = slab_equity_cuda::GpuRiverSolver::new(&u).expect("warm");
        warm.run_persistent_wave_phases(&disc[..3 * 10], 7).expect("warm phases");
        let time_mask = |mask: u32, label: &str| -> f64 {
            let s = slab_equity_cuda::GpuRiverSolver::new(&u).expect("new");
            let t0 = Instant::now();
            s.run_persistent_wave_phases(&disc, mask).expect("phases");
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            println!("phase-bd [{label}] mask={mask}: {ms:.0}ms ({:.2} ms/it)", ms / iters as f64);
            ms
        };
        let t0 = time_mask(0, "barrier-only");
        let t1 = time_mask(1, "down+bar");
        let t2 = time_mask(2, "term+bar");
        let t4 = time_mask(4, "up+bar");
        let t7 = time_mask(7, "all");
        let pct = |x: f64| 100.0 * x / t7;
        println!(
            "phase-bd 拆解(/it):barrier={:.2} | down={:.2}({:.0}%) | terminal={:.2}({:.0}%) | up={:.2}({:.0}%) | all={:.2}ms",
            t0 / iters as f64,
            (t1 - t0).max(0.0) / iters as f64, pct(t1 - t0),
            (t2 - t0).max(0.0) / iters as f64, pct(t2 - t0),
            (t4 - t0).max(0.0) / iters as f64, pct(t4 - t0),
            t7 / iters as f64
        );
        assert!(t7 > 0.0);
    }

    // 解庫優化(先量再優化):**bunching** flop-lib 的 phase breakdown(#[ignore] release)。決定 323ms/it
    //   的 dense bunching 終端佔比 → 是否值得實作「同板終端聚攏(L2 重用,M0 證 grouped 36ms↔scattered 69ms)」。
    //   各相 ≈ t(bit) − t(0=barrier-only)。
    #[test]
    #[ignore = "heavy profile: bunching flop-lib 1M 節點 × 5 遮罩 + bunching process;以 --release -- --ignored 跑"]
    fn lib_flop_bunching_phase_breakdown() {
        use crate::solver::DiscountParams;
        use std::time::Instant;
        const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";
        let rng = "55+,A8s+,K9s+,Q9s+,J9s+,T9s,98s,A9o+,KTo+,QTo+,JTo";
        let flop = [
            Card::new(Rank::Queen, Suit::Hearts),
            Card::new(Rank::Eight, Suit::Diamonds),
            Card::new(Rank::Three, Suit::Clubs),
        ];
        let mut game = flop_lib_game(rng, rng, flop, 60, 100);
        let fr: slab_core::Range = FOLD_RANGE.parse().unwrap();
        let mut d = slab_bunching::BunchingData::new(&[fr], flop).unwrap();
        d.process();
        game.set_bunching_effect(&d).unwrap();
        let u = game.extract_gpu_upload_data();
        assert!(u.bunching_enabled);
        println!("bunching phase-bd: num_nodes={} hand_counts={:?}", u.nodes.len(), u.hand_counts);
        let iters = 40u32;
        let disc: Vec<f32> = (0..iters)
            .flat_map(|t| { let p = DiscountParams::new(t); [p.alpha_t, p.beta_t, p.gamma_t] })
            .collect();
        let warm = slab_equity_cuda::GpuRiverSolver::new(&u).expect("warm");
        warm.run_persistent_wave_phases(&disc[..3 * 10], 7).expect("warm");
        let time_mask = |mask: u32, label: &str| -> f64 {
            let s = slab_equity_cuda::GpuRiverSolver::new(&u).expect("new");
            let t0 = Instant::now();
            s.run_persistent_wave_phases(&disc, mask).expect("phases");
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            println!("bunching phase-bd [{label}] mask={mask}: {:.2} ms/it", ms / iters as f64);
            ms
        };
        let t0 = time_mask(0, "barrier-only");
        let t1 = time_mask(1, "down+bar");
        let t2 = time_mask(2, "term+bar(D K-block on)");
        let t4 = time_mask(4, "up+bar");
        let t7 = time_mask(7, "all(D K-block on)");
        // D 終端裁決:bit3(8)= 停用 K-block(per-terminal dense)→ 量 D register-block 對終端相的實測加速。
        let t2_nok = time_mask(2 | 8, "term+bar(K-block off=per-terminal)");
        let t7_nok = time_mask(7 | 8, "all(K-block off)");
        let pct = |x: f64| 100.0 * x / t7;
        let term_on = (t2 - t0).max(0.0) / iters as f64;
        let term_off = (t2_nok - t0).max(0.0) / iters as f64;
        println!(
            "bunching phase-bd 拆解(/it):barrier={:.2} | down={:.2}({:.0}%) | terminal={:.2}({:.0}%) | up={:.2}({:.0}%) | all={:.2}ms",
            t0 / iters as f64,
            (t1 - t0).max(0.0) / iters as f64, pct(t1 - t0),
            term_on, pct(t2 - t0),
            (t4 - t0).max(0.0) / iters as f64, pct(t4 - t0),
            t7 / iters as f64
        );
        println!(
            "**D 終端裁決**:terminal K-block on={term_on:.2} ms vs off(per-terminal)={term_off:.2} ms → {:.2}× 終端加速;\
             total on={:.2} ms vs off={:.2} ms → {:.2}× 整體",
            if term_on > 0.0 { term_off / term_on } else { 0.0 },
            t7 / iters as f64, t7_nok / iters as f64,
            if t7 > 0.0 { t7_nok / t7 } else { 0.0 }
        );
        assert!(t7 > 0.0);
    }

    // 解庫 P0(per-slot 權重 + per-slot 下載驗證):`new_batched_spots([u0,u1])` 兩 slot 同結構(同 board/手集)
    //   但不同到達權重(u1 = u0 清掉前半 OOP 手 → 子範圍 → 不同 GTO)。單次 cooperative launch 同解兩 slot,
    //   各 slot 須對「自己的權重」收斂到 Nash(exploitability 低)。**若 per-slot 權重沒生效、或 download_slot
    //   取錯 slot → slot1 的解 = u0 的解、對 u1 權重高度可剝削 → expl1 失敗 → 鎖住 bug**。cross 對照(s0 在 u1
    //   權重下)應更可剝削 → 證 per-slot 確實生效。exploitability 由 CPU 獨立 best-response 算(不碰 GPU)。
    #[test]
    fn lib_p0_per_slot_weights_and_download() {
        use crate::solver::DiscountParams;
        let iters = 1000u32;
        let disc: Vec<f32> = (0..iters)
            .flat_map(|t| {
                let p = DiscountParams::new(t);
                [p.alpha_t, p.beta_t, p.gamma_t]
            })
            .collect();
        let u0 = e2_river_game().extract_gpu_upload_data();
        let mut u1 = u0.clone();
        // u1:清掉前半 OOP(player 0)手的權重 → 子範圍(合法不同到達)→ 與 u0 不同 GTO。
        let half = u1.initial_weights[0].len() / 2;
        for w in u1.initial_weights[0].iter_mut().take(half) {
            *w = 0.0;
        }
        let solver = slab_equity_cuda::GpuRiverSolver::new_batched_spots(&[u0.clone(), u1.clone()])
            .expect("new_batched_spots 應成功(本機有 CUDA)");
        solver.run_persistent_wave(&disc).expect("wave 1000 iters");
        let (s0, _) = solver.download_strategy_regrets_slot(0).expect("dl slot0");
        let (s1, _) = solver.download_strategy_regrets_slot(1).expect("dl slot1");
        let expl0 = strat_exploitability(&e2_river_game, &u0.initial_weights, &s0);
        let expl1 = strat_exploitability(&e2_river_game, &u1.initial_weights, &s1);
        let cross = strat_exploitability(&e2_river_game, &u1.initial_weights, &s0); // s0(u0 解)在 u1 權重下
        println!("P0 lib: expl0(s0|u0)={expl0} expl1(s1|u1)={expl1} cross(s0|u1)={cross}");
        assert!(expl0 < 2.0, "slot0 對 u0 權重 exploitability={expl0} 應收斂");
        assert!(expl1 < 2.0, "slot1 對 u1 權重 exploitability={expl1} 應收斂(per-slot 權重+下載生效)");
        assert!(cross > expl1, "slot0 解在 u1 權重下應比 slot1 解更可剝削(證 per-slot 權重生效);expl1={expl1} cross={cross}");
    }

    // P2f:turn BFS-wave(平行 showdown)**收斂**檢查(CI-fast)。B2 後 wave 終端非決定性 → 不再與
    // per-launch 位元同;此處驗 wave 200 迭代後 exploitability 已大幅收斂(完整 oracle 由 p2g 保證)。
    #[test]
    fn p2f_turn_wave_converges() {
        let expl = wave_exploitability(&e2_turn_game, 200);
        println!("P2f turn wave(200 iters) exploitability={expl}");
        assert!(expl < 2.0, "turn wave 200 迭代 exploitability={expl} 應已收斂(<2.0)");
    }

    // P2g(turn 主 go/no-go,#[ignore] release):GPU 跑 2000 迭代 → 寫回 CPU game → CPU
    // compute_exploitability/current_ev/root_average_strategy 對 **e2_oracle_turn 常數** 驗收
    // (= 既有 e2_oracle_turn_cross_validation gate 同基準:EV ∓8.038669、root FREQ 0.963710/0.036289)。
    // 證:chance fanout(cf=44)+ per-board 終端 + 48-river 全-CFR-on-GPU 收斂到 oracle 解。
    #[test]
    #[ignore = "heavy: 48× river-fanout turn 樹、2000 迭代;以 --release -- --ignored 跑"]
    fn p2g_turn_convergence_matches_oracle() {
        use crate::solver::DiscountParams;
        const ORACLE_EV_OOP: f32 = -8.038669;
        const ORACLE_EV_IP: f32 = 8.038669;
        const ORACLE_FREQ: [f32; 4] = [0.963710, 0.036289, 0.0, 0.0];
        const ITERS: u32 = 2000;
        let pot = 200.0f32;
        let tol = pot * 0.005;

        // GPU:2000 迭代(BFS-wave 持久 kernel)→ 下載累積策略。
        let gpu = e2_turn_game();
        let u = gpu.extract_gpu_upload_data();
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u)
            .expect("GpuRiverSolver::new 應成功(本機有 CUDA)");
        let disc: Vec<f32> = (0..ITERS)
            .flat_map(|t| {
                let p = DiscountParams::new(t);
                [p.alpha_t, p.beta_t, p.gamma_t]
            })
            .collect();
        solver.run_persistent_wave(&disc).expect("wave 2000 iters");
        let (g_strat, _g_reg) = solver.download_strategy_regrets().expect("GPU download");

        // 寫回新 CPU game(decision 節點、arena 順序 = extract 的 strat_offset 佈局)。
        let mut game = e2_turn_game();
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

        let expl = game.compute_exploitability();
        let ev = game.current_ev();
        let num_hands = game.private_cards[0].len();
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        let mut freqs = [0.0f32; 4];
        for (a, f) in freqs.iter_mut().enumerate() {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            *f = (s / wsum) as f32;
        }
        println!(
            "P2g GPU turn({ITERS} iters): expl={expl}, EV=[{},{}], root_freq={freqs:?}",
            ev[0], ev[1]
        );

        assert!(expl < tol, "GPU turn 策略 exploitability={expl} 應 < {tol}");
        assert!((ev[0] - ORACLE_EV_OOP).abs() < tol, "OOP EV GPU={} oracle={ORACLE_EV_OOP}", ev[0]);
        assert!((ev[1] - ORACLE_EV_IP).abs() < tol, "IP EV GPU={} oracle={ORACLE_EV_IP}", ev[1]);
        assert!((ev[0] + ev[1]).abs() < 0.05, "EV 零和,got {}+{}", ev[0], ev[1]);
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            assert!((freqs[a] - oracle_f).abs() < 0.02, "action {a} freq GPU={} oracle={oracle_f}", freqs[a]);
        }
    }

    // P2h:x2 同構(river-deal、iso ON)wave **收斂**檢查(CI-fast)。B2 後 wave 終端平行 showdown 非決定性
    // → 不再與 per-launch 位元同;此處驗 wave 300 迭代後已收斂(perm 方向 + 完整 oracle 由 p2i 保證)。
    #[test]
    fn p2h_x2_iso_wave_converges() {
        assert!(!x2_iso_game().extract_gpu_upload_data().iso_rep.is_empty(), "x2 應有 iso(非空)");
        let expl = wave_exploitability(&x2_iso_game, 300);
        println!("P2h x2-iso wave(300 iters) exploitability={expl}");
        assert!(expl < 1.0, "x2-iso wave 300 迭代 exploitability={expl} 應已收斂(<1.0)");
    }

    // P2i(**iso 主 go/no-go**,#[ignore] release):x2 river-deal 同構(22 代表子 + 26 被消去牌經
    // gather perm 還原)GPU 跑 1000 迭代 → 寫回 → 對 **x2_oracle_turn_river_iso 常數** 驗收
    // (EV ∓2.109493、root FREQ 0.959873/0.040127、pot 60)。**這是唯一驗證 perm 方向的 gate**
    // (e2_turn iso_len=0 無法驗;perm 若反向/錯位,iso-還原 CFV 錯 → 不會收斂到 oracle)。
    #[test]
    #[ignore = "heavy(相對): river-deal 同構樹、1000 迭代;以 --release -- --ignored 跑"]
    fn p2i_x2_iso_convergence_matches_oracle() {
        use crate::solver::DiscountParams;
        const ORACLE_EV_OOP: f32 = -2.109493;
        const ORACLE_EV_IP: f32 = 2.109494;
        const ORACLE_FREQ: [f32; 2] = [0.959873, 0.040127];
        const ITERS: u32 = 1000;
        let pot = 60.0f32;
        let tol = pot * 0.005;

        let gpu = x2_iso_game();
        let u = gpu.extract_gpu_upload_data();
        assert!(!u.iso_rep.is_empty(), "x2 應有 iso(非空)→ 才能驗 perm 方向");
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u)
            .expect("GpuRiverSolver::new 應成功(本機有 CUDA)");
        let disc: Vec<f32> = (0..ITERS)
            .flat_map(|t| {
                let p = DiscountParams::new(t);
                [p.alpha_t, p.beta_t, p.gamma_t]
            })
            .collect();
        solver.run_persistent_wave(&disc).expect("wave 1000 iters");
        let (g_strat, _g_reg) = solver.download_strategy_regrets().expect("GPU download");

        let mut game = x2_iso_game();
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

        let expl = game.compute_exploitability();
        let ev = game.current_ev();
        let num_hands = game.private_cards[0].len();
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        let mut freqs = [0.0f32; 2];
        for (a, f) in freqs.iter_mut().enumerate() {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            *f = (s / wsum) as f32;
        }
        println!(
            "P2i GPU x2-iso({ITERS} iters): expl={expl}, EV=[{},{}], root_freq={freqs:?}",
            ev[0], ev[1]
        );

        assert!(expl < tol, "GPU x2-iso 策略 exploitability={expl} 應 < {tol}");
        assert!((ev[0] - ORACLE_EV_OOP).abs() < tol, "OOP EV GPU={} oracle={ORACLE_EV_OOP}", ev[0]);
        assert!((ev[1] - ORACLE_EV_IP).abs() < tol, "IP EV GPU={} oracle={ORACLE_EV_IP}", ev[1]);
        assert!((ev[0] + ev[1]).abs() < 0.05, "EV 零和,got {}+{}", ev[0], ev[1]);
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            assert!((freqs[a] - oracle_f).abs() < 0.02, "action {a} freq GPU={} oracle={oracle_f}", freqs[a]);
        }
    }

    // P3a:flop-initial(2 層 chance turn-deal+river-deal、兩層 iso ON、三板態終端 flop/turn/river)
    // 單迭代 GPU vs CPU。驗 2 層 chance fanout + flop-fold/turn-fold/(turn,river)-pair-indexed river
    // 終端 在完整 flop 樹上正確(iter0 regrets 0 → uniform σ;regrets=cfv−nodeCFV,經兩層 chance f64 和)。
    #[test]
    fn p3a_mono_flop_single_iter_matches_cpu() {
        use crate::solver::DiscountParams;

        let mut cpu = mono_flop_game();
        cpu.solve_iteration(0);
        let (cpu_s, cpu_r) = flat_cpu_state(&cpu);

        let gpu = mono_flop_game();
        let u = gpu.extract_gpu_upload_data();
        assert!(u.num_chance >= 2, "flop-init 應有 ≥2 chance(turn-deal + river-deal)");
        assert!(!u.iso_rep.is_empty(), "mono flop 兩層 iso → 非空");
        for p in 0..2 {
            assert_eq!(
                u.term_valid_flop[p].len(),
                u.hand_counts[p] as usize,
                "flop-fold 表 = 全 flop-valid 私手(p{p})"
            );
        }
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u)
            .expect("GpuRiverSolver::new 應成功(本機有 CUDA)");
        let p = DiscountParams::new(0);
        solver.run_iteration(p.alpha_t, p.beta_t, p.gamma_t).expect("GPU run_iteration");
        let (g_s, g_r) = solver.download_strategy_regrets().expect("GPU download");

        assert_eq!(g_s.len(), cpu_s.len(), "strategy 長度");
        let max_abs = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let ds = max_abs(&g_s, &cpu_s);
        let dr = max_abs(&g_r, &cpu_r);
        println!("P3a mono-flop single-iter: strategy max|Δ|={ds}, regrets max|Δ|={dr}");
        assert!(ds < 1e-4, "flop strategy max|Δ|={ds}");
        assert!(dr < 1e-4, "flop regrets max|Δ|={dr}");
    }

    // P3b:flop(2 層 chance + 兩層 iso + 三板態終端)wave **收斂**檢查(CI-fast)。B2 後 wave 終端
    // 平行 showdown 非決定性 → 不再與 per-launch 位元同;驗 wave 200 迭代收斂(完整 oracle 由 p3c 保證)。
    #[test]
    fn p3b_mono_flop_wave_converges() {
        let expl = wave_exploitability(&mono_flop_game, 200);
        println!("P3b mono-flop wave(200 iters) exploitability={expl}");
        assert!(expl < 2.0, "mono-flop wave 200 迭代 exploitability={expl} 應已收斂(<2.0)");
    }

    // P3c(**flop 主 go/no-go**,#[ignore] release):flop-initial 2 層 chance + 兩層花色同構
    // GPU wave 跑 1000 迭代 → 寫回 → 對 **x2_oracle_mono_flop 常數** 驗收(EV ∓1.240092、
    // root FREQ 0.864099/0.135901、pot 60)。驗 turn-deal(cf=45)+ river-deal(cf=44)兩層 chance
    // fanout + 兩層 iso gather + flop/turn/river 三板態終端 端到端在 GPU 上收斂到 oracle。
    #[test]
    #[ignore = "heavy: flop-initial 2 層 chance(同構後 23×river)、1000 迭代;以 --release -- --ignored 跑"]
    fn p3c_mono_flop_convergence_matches_oracle() {
        use crate::solver::DiscountParams;
        const ORACLE_EV_OOP: f32 = -1.240092;
        const ORACLE_EV_IP: f32 = 1.240091;
        const ORACLE_FREQ: [f32; 2] = [0.864099, 0.135901];
        const ITERS: u32 = 1000;
        let pot = 60.0f32;
        let tol = pot * 0.005;

        let gpu = mono_flop_game();
        let u = gpu.extract_gpu_upload_data();
        assert!(u.num_chance >= 2 && !u.iso_rep.is_empty(), "flop-init 2 層 chance + iso");
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u)
            .expect("GpuRiverSolver::new 應成功(本機有 CUDA)");
        let disc: Vec<f32> = (0..ITERS)
            .flat_map(|t| {
                let p = DiscountParams::new(t);
                [p.alpha_t, p.beta_t, p.gamma_t]
            })
            .collect();
        solver.run_persistent_wave(&disc).expect("wave 1000 iters");
        let (g_strat, _g_reg) = solver.download_strategy_regrets().expect("GPU download");

        let mut game = mono_flop_game();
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

        let expl = game.compute_exploitability();
        let ev = game.current_ev();
        let num_hands = game.private_cards[0].len();
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        let mut freqs = [0.0f32; 2];
        for (a, f) in freqs.iter_mut().enumerate() {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            *f = (s / wsum) as f32;
        }
        println!(
            "P3c GPU mono-flop({ITERS} iters): expl={expl}, EV=[{},{}], root_freq={freqs:?}",
            ev[0], ev[1]
        );

        assert!(expl < tol, "GPU flop 策略 exploitability={expl} 應 < {tol}");
        assert!((ev[0] - ORACLE_EV_OOP).abs() < tol, "OOP EV GPU={} oracle={ORACLE_EV_OOP}", ev[0]);
        assert!((ev[1] - ORACLE_EV_IP).abs() < tol, "IP EV GPU={} oracle={ORACLE_EV_IP}", ev[1]);
        assert!((ev[0] + ev[1]).abs() < 0.05, "EV 零和,got {}+{}", ev[0], ev[1]);
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            assert!((freqs[a] - oracle_f).abs() < 0.02, "action {a} freq GPU={} oracle={oracle_f}", freqs[a]);
        }
    }

    // B2-大sol:寬範圍(100%)river-only spot —— 單一 river board(Td9d6h Qc 2s 固定)→ 對手有效手
    //   ≈ C(47,2)=1081 → showdown 終端 M=sol-2 ≈1079 ≫ RCFR_MAX_SD(256)→ wave 終端**必走 global
    //   scratch 平行 showdown**(取代舊「>256 → thread-0 序列」慢路)。樹小(river-only)→ 測試輕。
    fn wide_river_game() -> SlabGame {
        let mut r = Range::new();
        for i in 0..1326 {
            r.set(Range::index_to_hole(i), 1.0); // 100% 範圍(板上被擋的組合於 SlabGame 內權重歸 0)
        }
        let card_config = CardConfig {
            range: [r, r], // Range: Copy([f32;1326])
            flop: [
                Card::new(Rank::Ten, Suit::Diamonds),
                Card::new(Rank::Nine, Suit::Diamonds),
                Card::new(Rank::Six, Suit::Hearts),
            ],
            turn: Some(Card::new(Rank::Queen, Suit::Clubs)),
            river: Some(Card::new(Rank::Two, Suit::Spades)),
        };
        let bet = BetSizeOptions::try_from(("75%", "")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::River,
            starting_pot: 60,
            effective_stack: 200,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: Default::default(),
            turn_bet_sizes: [bet.clone(), bet.clone()],
            river_bet_sizes: [bet.clone(), bet.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 0.0,
            force_allin_threshold: 0.0,
            merging_threshold: 0.1,
        };
        SlabGame::new(card_config, ActionTree::new(config).unwrap()).unwrap()
    }

    // 由上傳資料算「對手單板最大有效手數 M=sol-2」(= GPU 端 sd_cap)。> RCFR_MAX_SD(256)即代表
    //   wave 終端會走 global scratch 平行 showdown 路(否則只走 smem 快路 → 沒測到新碼)。
    fn max_opp_strength_m(u: &GpuUploadData) -> u32 {
        let mut m = 0u32;
        for p in 0..2 {
            let off = &u.term_strength_river_off[p];
            for pi in 0..1326usize {
                let seg = off[pi + 1].saturating_sub(off[pi]);
                m = m.max(seg.saturating_sub(2));
            }
        }
        m
    }

    // B2-大sol(CI-fast):寬範圍 river wave **收斂**檢查 —— 斷言 (a) M>256(確實走 global 平行路),
    //   (b) wave 300 迭代後 exploitability 大幅收斂。exploitability 由 CPU 獨立 best-response 算(不碰 GPU
    //   終端)→ 若 global showdown CFV 錯,策略會錯、expl 不會降 → 這是 global 路的獨立正確性檢查。
    #[test]
    fn b2_wide_river_wave_converges() {
        let u = wide_river_game().extract_gpu_upload_data();
        let m = max_opp_strength_m(&u);
        println!("B2 wide-river: max opp M(sol-2)={m}, hand_counts={:?}", u.hand_counts);
        assert!(m > 256, "寬範圍 river 對手單板有效手 M={m} 應 >256(才會走 global scratch 平行路)");
        let expl = wave_exploitability(&wide_river_game, 300);
        println!("B2 wide-river wave(300 iters) exploitability={expl}");
        // 實測 ~0.005(pot=60)→ 已收斂到 Nash;留 1.0 餘裕(atomic 散射非決定 → 軌跡微抖,但均衡唯一)。
        assert!(expl < 1.0, "寬範圍 river wave 300 迭代 exploitability={expl} 應已收斂(<1.0,pot=60)");
    }

    // B2-大sol(**大sol 主 go/no-go**,#[ignore] release):寬範圍 river(M≈1079 ≫256)GPU wave 跑
    //   2000 迭代 → 寫回 → CPU 算 exploitability/EV 驗收(exploitability→0 即 Nash;EV 零和)。證 global
    //   scratch chunked-scan 平行 showdown 端到端在 GPU 上正確收斂(取代 thread-0 序列、不再受 256 上限)。
    #[test]
    #[ignore = "heavy: 100% 範圍 river(~1081 手/板、global showdown)、2000 迭代;以 --release -- --ignored 跑"]
    fn b2_wide_river_convergence_global_showdown() {
        use crate::solver::DiscountParams;
        const ITERS: u32 = 2000;
        let pot = 60.0f32;
        let tol = pot * 0.005;

        let gpu = wide_river_game();
        let u = gpu.extract_gpu_upload_data();
        let m = max_opp_strength_m(&u);
        assert!(m > 256, "寬範圍 river M={m} 應 >256(才驗到 global 路)");
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u)
            .expect("GpuRiverSolver::new 應成功(本機有 CUDA)");
        let disc: Vec<f32> = (0..ITERS)
            .flat_map(|t| {
                let p = DiscountParams::new(t);
                [p.alpha_t, p.beta_t, p.gamma_t]
            })
            .collect();
        solver.run_persistent_wave(&disc).expect("wave 2000 iters");
        let (g_strat, _g_reg) = solver.download_strategy_regrets().expect("GPU download");

        let mut game = wide_river_game();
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

        let expl = game.compute_exploitability();
        let ev = game.current_ev();
        println!(
            "B2 wide-river GPU global-showdown({ITERS} iters): M={m}, expl={expl}, EV=[{},{}]",
            ev[0], ev[1]
        );
        assert!(expl < tol, "GPU 寬範圍 river 策略 exploitability={expl} 應 < {tol}(global showdown 正確)");
        assert!((ev[0] + ev[1]).abs() < 0.05, "EV 零和,got {}+{}", ev[0], ev[1]);
    }

    // B2-大sol 速度裁決(benchmark,#[ignore]、需 --release):**寬範圍(M>256 → global scratch
    //   平行 showdown)spot 上 GPU wave vs CPU rayon**。這是 B2-大sol 的實際收益量測:
    //   ① wide-river(M=1081,純 showdown 但 river-only **小樹** = GPU 最不利,測 showdown 本身);
    //   ② wide-turn(100% 範圍 turn,48-river fanout + 每板 M>256 = **深樹 + 寬 showdown = GPU 主場**)。
    //   不設硬門檻(誠實量測 + 解讀);印各 spot 的 M 確認確走 global 路。
    #[test]
    #[ignore = "benchmark; run with --release --ignored"]
    fn b2_wide_bench_gpu_vs_cpu() {
        use crate::solver::DiscountParams;
        use std::time::Instant;

        // 100% 範圍 turn-initial(turn 給定、river=None → 48-river chance fanout;每河板對手有效手 >256)。
        let wide_turn_game = || -> SlabGame {
            let mut r = Range::new();
            for i in 0..1326 {
                r.set(Range::index_to_hole(i), 1.0);
            }
            let card_config = CardConfig {
                range: [r, r],
                flop: [
                    Card::new(Rank::Ten, Suit::Diamonds),
                    Card::new(Rank::Nine, Suit::Diamonds),
                    Card::new(Rank::Six, Suit::Hearts),
                ],
                turn: Some(Card::new(Rank::Queen, Suit::Clubs)),
                river: None,
            };
            let bet = BetSizeOptions::try_from(("75%", "")).unwrap();
            let config = TreeConfig {
                initial_state: BoardState::Turn,
                starting_pot: 60,
                effective_stack: 200,
                rake_rate: 0.0,
                rake_cap: 0.0,
                flop_bet_sizes: Default::default(),
                turn_bet_sizes: [bet.clone(), bet.clone()],
                river_bet_sizes: [bet.clone(), bet.clone()],
                turn_donk_sizes: None,
                river_donk_sizes: None,
                add_allin_threshold: 0.0,
                force_allin_threshold: 0.0,
                merging_threshold: 0.1,
            };
            SlabGame::new(card_config, ActionTree::new(config).unwrap()).unwrap()
        };

        let disc_of = |iters: u32| -> Vec<f32> {
            (0..iters)
                .flat_map(|t| {
                    let p = DiscountParams::new(t);
                    [p.alpha_t, p.beta_t, p.gamma_t]
                })
                .collect()
        };
        let bench = |label: &str, make: &dyn Fn() -> SlabGame, iters: u32, warmup: u32| {
            let u = make().extract_gpu_upload_data();
            let m = max_opp_strength_m(&u);
            // GPU wave:暖機(獨立 solver)→ 計時(fresh solver、單次 launch)。
            let warm = slab_equity_cuda::GpuRiverSolver::new(&u).expect("new warmup");
            warm.run_persistent_wave(&disc_of(warmup)).expect("warmup wave");
            let solver = slab_equity_cuda::GpuRiverSolver::new(&u).expect("new bench");
            let t0 = Instant::now();
            solver.run_persistent_wave(&disc_of(iters)).expect("wave bench");
            let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
            // CPU rayon:暖機 → 計時 fresh game。
            let mut warm_cpu = make();
            for t in 0..warmup {
                warm_cpu.solve_iteration(t);
            }
            let mut cpu = make();
            let t1 = Instant::now();
            cpu.run_iterations(iters);
            let cpu_ms = t1.elapsed().as_secs_f64() * 1e3;
            let us = |ms: f64| ms * 1e3 / iters as f64;
            println!(
                "B2大sol [{label}] M={m} hands={:?} {iters} 迭代:GPU {gpu_ms:.1}ms({:.1}µs/it) | CPU {cpu_ms:.1}ms({:.1}µs/it) | speedup(CPU/GPU)={:.2}×",
                u.hand_counts, us(gpu_ms), us(cpu_ms), cpu_ms / gpu_ms
            );
            assert!(gpu_ms > 0.0 && cpu_ms > 0.0, "各端應完成計時");
            assert!(m > 256, "[{label}] M={m} 應 >256(才走 global 路)");
        };

        bench("wide-river 1081/1081 (small tree)", &wide_river_game, 500, 50);
        bench("wide-turn 100% (deep tree + 48-river)", &wide_turn_game, 200, 20);
    }

    // P4 速度裁決(benchmark,#[ignore]、需 --release):turn(e2,167/250,48-river)+ flop(mono,22/22,
    // 2 層 chance)上 **GPU BFS-wave 持久 kernel(常駐 GPU、單次 launch、零 PCIe)vs CPU rayon 引擎**。
    // 依規格 §0:river 是 GPU 最不利場景(已知輸);**turn/flop 大樹(chance fanout 餵飽 SM)才是 GPU 主場** →
    // 此為 Phase 2 真正速度裁決。不設硬門檻(誠實量測 + 解讀),僅確認各端完成。
    #[test]
    #[ignore = "benchmark; run with --release --ignored"]
    fn p4_bench_turn_flop_gpu_vs_cpu() {
        use crate::solver::DiscountParams;
        use std::time::Instant;

        let disc_of = |iters: u32| -> Vec<f32> {
            (0..iters)
                .flat_map(|t| {
                    let p = DiscountParams::new(t);
                    [p.alpha_t, p.beta_t, p.gamma_t]
                })
                .collect()
        };

        // 回傳 (gpu_wave_ms, cpu_ms),各跑 iters 迭代(GPU 暖機後單次 wave launch;CPU fresh run_iterations)。
        let bench = |label: &str, make: &dyn Fn() -> SlabGame, iters: u32, warmup: u32| {
            let disc = disc_of(iters);
            // GPU wave:暖機(獨立 solver)→ 計時(fresh solver、單次 launch 跑 iters 迭代)。
            let u = make().extract_gpu_upload_data();
            let warm = slab_equity_cuda::GpuRiverSolver::new(&u).expect("new warmup");
            warm.run_persistent_wave(&disc_of(warmup)).expect("warmup wave");
            let solver = slab_equity_cuda::GpuRiverSolver::new(&u).expect("new bench");
            let t0 = Instant::now();
            solver.run_persistent_wave(&disc).expect("wave bench");
            let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;

            // CPU rayon:暖機 → 計時 fresh game。
            let mut warm_cpu = make();
            for t in 0..warmup {
                warm_cpu.solve_iteration(t);
            }
            let mut cpu = make();
            let t1 = Instant::now();
            cpu.run_iterations(iters);
            let cpu_ms = t1.elapsed().as_secs_f64() * 1e3;

            let us = |ms: f64| ms * 1e3 / iters as f64;
            println!(
                "P4 [{label}] {iters} 迭代:GPU wave {gpu_ms:.1} ms ({:.1} µs/it) | CPU rayon {cpu_ms:.1} ms ({:.1} µs/it) | speedup(CPU/GPU)={:.2}×",
                us(gpu_ms), us(cpu_ms), cpu_ms / gpu_ms
            );
            assert!(gpu_ms > 0.0 && cpu_ms > 0.0, "各端應完成計時");
        };

        // 寬範圍單花 flop(更多手 → GPU 每層並行更飽;flop 同構壓樹 → CPU 仍須逐節點)。
        // 純計時 spot(無 oracle 常數);驗 GPU 在「手多 + flop 結構」下的擴展。
        let wide_mono_flop = || -> SlabGame {
            let r: Range = "55+,A8s+,KTs+,QTs+,JTs,AJo+,KQo".parse().unwrap();
            let card_config = CardConfig {
                range: [r, r],
                flop: [
                    Card::new(Rank::Ten, Suit::Hearts),
                    Card::new(Rank::Eight, Suit::Hearts),
                    Card::new(Rank::Five, Suit::Hearts),
                ],
                turn: None,
                river: None,
            };
            let bet = BetSizeOptions::try_from(("75%", "")).unwrap();
            let config = TreeConfig {
                initial_state: BoardState::Flop,
                starting_pot: 60,
                effective_stack: 200,
                rake_rate: 0.0,
                rake_cap: 0.0,
                flop_bet_sizes: [bet.clone(), bet.clone()],
                turn_bet_sizes: [bet.clone(), bet.clone()],
                river_bet_sizes: [bet.clone(), bet.clone()],
                turn_donk_sizes: None,
                river_donk_sizes: None,
                add_allin_threshold: 0.0,
                force_allin_threshold: 0.0,
                merging_threshold: 0.1,
            };
            SlabGame::new(card_config, ActionTree::new(config).unwrap()).unwrap()
        };
        let nh = wide_mono_flop().private_cards[0].len();
        println!("P4 [wide mono flop] OOP 手數 = {nh}");

        bench("turn e2 167/250 48-river", &e2_turn_game, 2000, 100);
        bench("flop mono 22/22 2-layer", &mono_flop_game, 1000, 100);
        bench("flop wide-mono 2-layer", &wide_mono_flop, 500, 50);
    }

    // P4-B1:批次吞吐 **正確性** —— batched(B=4)wave 的 spot 0 須與單-spot wave **位元同**
    // (各 spot 為同一上傳的複本、共用 tree/tables、僅緩衝偏移不同;B=1 路徑亦須不變)。
    #[test]
    fn p4b1_batched_wave_matches_single() {
        use crate::solver::DiscountParams;
        const ITERS: u32 = 200;
        let disc: Vec<f32> = (0..ITERS)
            .flat_map(|t| {
                let p = DiscountParams::new(t);
                [p.alpha_t, p.beta_t, p.gamma_t]
            })
            .collect();

        // 單-spot 基準(turn,觸發 chance/per-board 終端)。
        let g1 = e2_turn_game();
        let u1 = g1.extract_gpu_upload_data();
        let s1 = slab_equity_cuda::GpuRiverSolver::new(&u1).expect("new single");
        s1.run_persistent_wave(&disc).expect("single wave");
        let (st1, rg1) = s1.download_strategy_regrets().expect("dl1");

        // batched(B=4)→ 下載 spot 0。
        let g2 = e2_turn_game();
        let u2 = g2.extract_gpu_upload_data();
        let s2 = slab_equity_cuda::GpuRiverSolver::new_batched(&u2, 4).expect("new batched");
        s2.run_persistent_wave(&disc).expect("batched wave");
        let (st2, rg2) = s2.download_strategy_regrets().expect("dl2");

        let maxd = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let ds = maxd(&st1, &st2);
        let dr = maxd(&rg1, &rg2);
        println!("P4-B1 batched(B=4) spot0 vs single ({ITERS} iters): strategy max|Δ|={ds}, regrets max|Δ|={dr}");
        // B2 後 wave 終端用平行 showdown(atomic 散射);相同 launch 下原子序實務上可重現(常 0),
        // 但非規格保證 → 容差 1e-3(驗 batched spot0 與單-spot 等價,寬容潛在原子序差)。
        assert!(ds < 1e-3 && dr < 1e-3, "batched spot0 vs 單-spot 應等價(ds={ds}, dr={dr})");
    }

    // P4-B1 吞吐量測(benchmark,#[ignore] release):同一 spot 解 B 份於**單次** cooperative launch
    // (共用 grid.sync barrier)→ 量每-spot µs/it 隨 B 下降(barrier 攤銷)→ 對 CPU rayon 單-spot。
    // 驗「批次吞吐」是否把單-spot 的輸轉成吞吐贏。注意:同複本 board 共表 → L2 快取最樂觀上界。
    #[test]
    #[ignore = "benchmark; run with --release --ignored"]
    fn p4b1_batched_throughput_bench() {
        use crate::solver::DiscountParams;
        use std::time::Instant;
        const ITERS: u32 = 500;
        const WARMUP: u32 = 50;
        let disc_of = |iters: u32| -> Vec<f32> {
            (0..iters)
                .flat_map(|t| {
                    let p = DiscountParams::new(t);
                    [p.alpha_t, p.beta_t, p.gamma_t]
                })
                .collect()
        };
        let disc = disc_of(ITERS);

        let run = |label: &str, make: &dyn Fn() -> SlabGame, batches: &[u32]| {
            let u = make().extract_gpu_upload_data();
            // CPU 單-spot 基準(µs/it)。
            let mut warm = make();
            for t in 0..WARMUP {
                warm.solve_iteration(t);
            }
            let mut cpu = make();
            let t0 = Instant::now();
            cpu.run_iterations(ITERS);
            let cpu_us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
            println!("P4-B1 [{label}] CPU rayon 單-spot {cpu_us:.0} µs/it");
            for &b in batches {
                let warm_s = match slab_equity_cuda::GpuRiverSolver::new_batched(&u, b) {
                    Ok(s) => s,
                    Err(rc) => {
                        println!("P4-B1 [{label}] B={b}: 配置失敗 rc={rc}(可能 VRAM 不足),跳過");
                        continue;
                    }
                };
                warm_s.run_persistent_wave(&disc_of(WARMUP)).expect("warmup");
                let solver = slab_equity_cuda::GpuRiverSolver::new_batched(&u, b).expect("new batched");
                let t1 = Instant::now();
                solver.run_persistent_wave(&disc).expect("batched wave");
                let wall_ms = t1.elapsed().as_secs_f64() * 1e3;
                let per_spot_us = wall_ms * 1e3 / ITERS as f64 / b as f64;
                println!(
                    "P4-B1 [{label}] B={b:>3}:{wall_ms:>8.1} ms 總、{per_spot_us:>8.1} µs/it/spot、吞吐 vs CPU = {:.2}×",
                    cpu_us / per_spot_us
                );
            }
        };

        // 高 B 實測過(turn 峰 ~4.2× @B64-128、B256 3.83×;flop 續爬 B256 1.86×;見 B2 文件)。
        // 此處留 ≤64 保持 bench 可跑時間;改 batches 即可重測更大 B(VRAM 夠)。
        run("turn e2 167/250", &e2_turn_game, &[1, 16, 64]);
        run("flop mono 22/22", &mono_flop_game, &[1, 16, 64]);
    }

    // P4-B1 瓶頸定位(benchmark,#[ignore] release):phase 遮罩計時 —— 量 down/terminal/up 各相耗時。
    // 跳某相工作但保留所有 grid.sync(故 t(0) = barrier + root-init + cfv-zero 底noise)→ 直接定位瓶頸。
    //   t(0)=phases0、t(1)=down、t(5)=down+up、t(7)=全 → down=t1−t0、up=t5−t1、terminal=t7−t5、overhead=t0。
    #[test]
    #[ignore = "benchmark; run with --release --ignored"]
    fn p4b1_phase_breakdown() {
        use crate::solver::DiscountParams;
        use std::time::Instant;
        const ITERS: u32 = 500;
        const WARMUP: u32 = 50;
        let disc_of = |n: u32| -> Vec<f32> {
            (0..n).flat_map(|t| { let p = DiscountParams::new(t); [p.alpha_t, p.beta_t, p.gamma_t] }).collect()
        };
        let disc = disc_of(ITERS);
        let warm_disc = disc_of(WARMUP);

        let breakdown = |label: &str, make: &dyn Fn() -> SlabGame| {
            let u = make().extract_gpu_upload_data();
            let time_phase = |phases: u32| -> f64 {
                let s = slab_equity_cuda::GpuRiverSolver::new(&u).expect("new");
                s.run_persistent_wave_phases(&warm_disc, phases).expect("warmup");
                let s2 = slab_equity_cuda::GpuRiverSolver::new(&u).expect("new2");
                let t = Instant::now();
                s2.run_persistent_wave_phases(&disc, phases).expect("phased");
                t.elapsed().as_secs_f64() * 1e6 / ITERS as f64 // µs/it
            };
            let t0 = time_phase(0);
            let t1 = time_phase(1);
            let t5 = time_phase(5);
            let t7 = time_phase(7);
            // CPU 單-spot 基準。
            let mut warm = make();
            for t in 0..WARMUP { warm.solve_iteration(t); }
            let mut cpu = make();
            let tc = Instant::now();
            cpu.run_iterations(ITERS);
            let cpu_us = tc.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
            let pct = |x: f64| 100.0 * x / t7;
            println!(
                "P4-B1 phase breakdown [{label}] (µs/it):\n\
                 \t全(t7)={t7:.0} | overhead/barrier(t0)={t0:.0} ({:.0}%) | down={:.0} ({:.0}%) | up={:.0} ({:.0}%) | TERMINAL={:.0} ({:.0}%)\n\
                 \tCPU rayon={cpu_us:.0} | GPU/CPU={:.2}×(>1=GPU慢)",
                pct(t0), t1 - t0, pct(t1 - t0), t5 - t1, pct(t5 - t1), t7 - t5, pct(t7 - t5), t7 / cpu_us
            );
        };

        breakdown("turn e2 167/250", &e2_turn_game);
        breakdown("flop mono 22/22", &mono_flop_game);
    }

    #[test]
    fn s1_extract_e2_river_topology() {
        let game = e2_river_game();
        let u = game.extract_gpu_upload_data();

        // 樹結構(對齊 map:27 節點 / 10 decision / 17 terminal / 0 chance)。
        assert_eq!(u.nodes.len(), 27, "river E2 應 27 節點");
        assert_eq!(u.num_decision, 10, "decision 節點");
        assert_eq!(u.num_terminal, 17, "terminal 節點");
        assert_eq!(u.num_chance, 0, "river-only 無 chance");
        assert_eq!(u.hand_counts, [167, 246], "OOP/IP 私手數");
        assert_eq!(u.root_index as usize, game.root_index);

        // root = [Check, Bet(120), AllIn(900)] → 3 動作、非終端。
        let root = &u.nodes[u.root_index as usize];
        assert_eq!(root.num_actions, 3, "root 3 動作");
        assert_eq!(root.is_terminal, 0);
        assert_eq!(root.strat_offset, 0, "root 為首個 decision 節點 → offset 0");

        // strat_total_len 獨立重算(Σ_decision A*H_player)。
        let mut expect = 0u32;
        for n in &game.node_arena {
            if !n.is_terminal() && !n.is_chance() {
                let p = (n.player & PLAYER_MASK) as usize;
                expect += n.num_actions as u32 * game.private_cards[p].len() as u32;
            }
        }
        assert_eq!(u.strat_total_len, expect, "flat strategy 長度");
        assert!(u.strat_total_len > 0);

        // 終端節點 strat_offset 哨兵 + fold/showdown 計數一致。
        let term_count = u.nodes.iter().filter(|n| n.is_terminal == 1).count() as u32;
        assert_eq!(term_count, u.num_terminal);
        for n in &u.nodes {
            if n.is_terminal == 1 {
                assert_eq!(n.strat_offset, u32::MAX, "終端 strat_offset = 哨兵");
            } else {
                assert_ne!(n.strat_offset, u32::MAX, "decision strat_offset 非哨兵");
                assert!(n.num_actions >= 1);
            }
        }

        // 靜態表長度一致性。
        for p in 0..2 {
            assert_eq!(u.private_cards[p].len(), u.hand_counts[p] as usize * 2, "private_cards flat 2*H");
            assert_eq!(u.initial_weights[p].len(), u.hand_counts[p] as usize, "initial_weights H");
            assert_eq!(u.same_hand_index[p].len(), u.hand_counts[p] as usize, "same_hand_index H");
            assert!(!u.valid_indices[p].is_empty(), "valid_indices 非空");
            assert!(u.strength[p].len() >= u.valid_indices[p].len(), "strength 含哨兵 ≥ valid");
        }

        assert_eq!(u.starting_pot, 200);
        assert!(u.num_combinations > 0.0);
    }

    // S2:裝置配置 + H2D 上傳 + 釋放往返,無 CUDA error(實機 RTX 5070 Ti)。
    #[test]
    fn s2_gpu_river_solver_init_free() {
        let game = e2_river_game();
        let u = game.extract_gpu_upload_data();
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u)
            .expect("GpuRiverSolver::new 應成功(本機有 CUDA)");
        assert_eq!(solver.hand_counts(), [167, 246]);
        drop(solver); // Drop → slab_river_free(cudaFree),不應 panic/leak
    }

    // S3:GPU cfr_reduce_terminal 對單一終端的 per-hand CFV,須與 CPU
    // slab_equity::terminal_fold / terminal_showdown_norake 在 1e-4 容差內一致(合成 cfreach)。
    #[test]
    fn s3_reduce_terminal_matches_cpu() {
        use slab_equity::{terminal_fold, terminal_showdown_norake};

        let game = e2_river_game();
        let u = game.extract_gpu_upload_data();
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u)
            .expect("GpuRiverSolver::new 應成功(本機有 CUDA)");

        let starting_pot = u.starting_pot;
        let num_comb = game.num_combinations; // f64(CPU 用 f64;GPU 上傳為 f32,誤差遠 < 1e-4)
        let pc = &game.private_cards;
        let valid = game.valid_indices_for_river();
        let hs = game.hand_strength_for_river();
        let shi = &game.same_hand_index;

        // 取首個 fold 終端與首個 showdown 終端。
        let fold_nid = u
            .nodes
            .iter()
            .position(|n| n.is_terminal == 1 && n.is_fold == 1)
            .expect("應有 fold 終端") as u32;
        let sd_nid = u
            .nodes
            .iter()
            .position(|n| n.is_terminal == 1 && n.is_fold == 0)
            .expect("應有 showdown 終端") as u32;

        let max_abs = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };

        for player in 0..2usize {
            let opp = player ^ 1;
            let h_opp = u.hand_counts[opp] as usize;
            // 決定性合成 cfreach(對手側):跨 [0.05, 0.65] 觸發去牌/強度分支。
            let cfreach: Vec<f32> =
                (0..h_opp).map(|j| 0.05 + ((j * 7 + 3) % 13) as f32 * 0.05).collect();

            // ── FOLD ──
            let amount = u.nodes[fold_nid as usize].amount;
            let half_pot = 0.5 * (starting_pot + 2 * amount) as f64;
            let amount_win = half_pot / num_comb;
            let amount_lose = -amount_win;
            let folded = (u.nodes[fold_nid as usize].player & 3) as usize;
            let payoff = if folded != player { amount_win } else { amount_lose };
            let mut expect = vec![0.0f32; u.hand_counts[player] as usize];
            terminal_fold(
                &mut expect,
                payoff,
                &cfreach,
                &pc[player],
                &pc[opp],
                &valid[player],
                &valid[opp],
                &shi[player],
            );
            let got = solver
                .reduce_terminal_test(fold_nid, player, &cfreach)
                .expect("GPU fold reduce");
            assert_eq!(got.len(), expect.len());
            let d = max_abs(&got, &expect);
            assert!(d < 1e-4, "fold player={player} max|Δ|={d}");

            // ── SHOWDOWN ──
            let amount = u.nodes[sd_nid as usize].amount;
            let half_pot = 0.5 * (starting_pot + 2 * amount) as f64;
            let amount_win = half_pot / num_comb;
            let amount_lose = -amount_win;
            let mut expect = vec![0.0f32; u.hand_counts[player] as usize];
            terminal_showdown_norake(
                &mut expect,
                amount_win,
                amount_lose,
                &cfreach,
                &hs[player],
                &hs[opp],
                &pc[player],
                &pc[opp],
            );
            let got = solver
                .reduce_terminal_test(sd_nid, player, &cfreach)
                .expect("GPU showdown reduce");
            let d = max_abs(&got, &expect);
            assert!(d < 1e-4, "showdown player={player} max|Δ|={d}");
        }
    }

    // 攤平 CPU 累積策略/遺憾(依 arena 順序、decision 節點 [action][hand]),佈局同
    // extract_gpu_upload_data 的 strat_offset → 可與 GPU 下載逐元素比對。
    fn flat_cpu_state(game: &SlabGame) -> (Vec<f32>, Vec<f32>) {
        let mut s = Vec::new();
        let mut r = Vec::new();
        for n in &game.node_arena {
            if !n.is_terminal() && !n.is_chance() {
                s.extend_from_slice(n.strategy());
                r.extend_from_slice(n.regrets());
            }
        }
        (s, r)
    }

    // S4:GPU 跑完整一個 DCFR+ 迭代後的累積策略/遺憾,須與 CPU solve_iteration(0) 在 1e-4 內一致。
    #[test]
    fn s4_run_iteration_matches_cpu() {
        use crate::solver::DiscountParams;

        // CPU 參照:跑 1 迭代。
        let mut cpu = e2_river_game();
        cpu.solve_iteration(0);
        let (cpu_s, cpu_r) = flat_cpu_state(&cpu);

        // GPU:抽取 → 跑 1 迭代(同折扣係數)→ 下載。
        let gpu = e2_river_game();
        let u = gpu.extract_gpu_upload_data();
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u)
            .expect("GpuRiverSolver::new 應成功(本機有 CUDA)");
        let p = DiscountParams::new(0); // iter 0 → α=0、β=0.5、γ=0(與 CPU 同)
        solver
            .run_iteration(p.alpha_t, p.beta_t, p.gamma_t)
            .expect("GPU run_iteration");
        let (g_s, g_r) = solver.download_strategy_regrets().expect("GPU download");

        assert_eq!(g_s.len(), cpu_s.len(), "strategy 長度");
        assert_eq!(g_r.len(), cpu_r.len(), "regrets 長度");
        let max_abs = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let ds = max_abs(&g_s, &cpu_s);
        let dr = max_abs(&g_r, &cpu_r);
        assert!(ds < 1e-4, "strategy max|Δ|={ds}");
        assert!(dr < 1e-4, "regrets max|Δ|={dr}");
    }

    // S4(加強):多迭代後仍一致 → 涵蓋 DCFR+ 折扣路徑(α/β 依舊 cum 符號選係數、γ 累積),
    // 為單迭代(iter0 regrets 全 0 → 不觸發符號分支)補的覆蓋缺口。逐迭代用相同 DiscountParams。
    // **實測 8 迭代:strategy max|Δ|≈1.2e-6、regrets≈6e-7(f32-ULP 級,近位元同)** → 終端 reach 的
    // f64 累加順序微差(S3 等價、非位元同)未隨迭代放大。容差 1e-4(留 ~80× 餘裕,容他機/驅動微差);
    // 嚴格的多迭代收斂裁決仍由 S7 gate(exploitability,對軌跡微擾穩健)承擔。
    #[test]
    fn s4_multi_iteration_matches_cpu() {
        use crate::solver::DiscountParams;
        const ITERS: u32 = 8;

        let mut cpu = e2_river_game();
        for t in 0..ITERS {
            cpu.solve_iteration(t);
        }
        let (cpu_s, cpu_r) = flat_cpu_state(&cpu);

        let gpu = e2_river_game();
        let u = gpu.extract_gpu_upload_data();
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u)
            .expect("GpuRiverSolver::new 應成功(本機有 CUDA)");
        for t in 0..ITERS {
            let p = DiscountParams::new(t);
            solver
                .run_iteration(p.alpha_t, p.beta_t, p.gamma_t)
                .expect("GPU run_iteration");
        }
        let (g_s, g_r) = solver.download_strategy_regrets().expect("GPU download");

        let max_abs = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let ds = max_abs(&g_s, &cpu_s);
        let dr = max_abs(&g_r, &cpu_r);
        println!("S4 multi({ITERS} iters): strategy max|Δ|={ds}, regrets max|Δ|={dr}");
        assert!(ds < 1e-4, "strategy max|Δ|={ds}");
        assert!(dr < 1e-4, "regrets max|Δ|={dr}");
    }

    // S7(主 go/no-go):GPU 跑 2000 迭代 → 下載累積策略 → 寫回 CPU game → CPU `compute_exploitability`/
    // `current_ev`/`root_average_strategy` 對 **e2 river oracle 常數**驗收(= 既有 e2_oracle gate 同基準)。
    // 證:① 全-CFR-on-GPU 機制收斂到 oracle 解;② 下載格式 = 原始累積(pitfall #5)→ CPU 正規化路徑正確。
    // (重排後此為 Phase 1 正確性裁決;速度量測留 S8。)
    #[test]
    fn s7_gpu_convergence_matches_oracle() {
        use crate::solver::DiscountParams;
        const ORACLE_EV_OOP: f32 = -7.226583;
        const ORACLE_EV_IP: f32 = 7.226583;
        const ORACLE_FREQ: [f32; 3] = [0.691226, 0.308774, 0.0];
        const ITERS: u32 = 2000;
        let pot = 200.0f32;
        let tol = pot * 0.005; // 1.0 籌碼(同 e2 gate 門檻)

        // GPU:2000 迭代(逐迭代 DiscountParams,折扣由已驗證 CPU 端算)→ 下載累積策略。
        let gpu = e2_river_game();
        let u = gpu.extract_gpu_upload_data();
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u)
            .expect("GpuRiverSolver::new 應成功(本機有 CUDA)");
        for t in 0..ITERS {
            let p = DiscountParams::new(t);
            solver
                .run_iteration(p.alpha_t, p.beta_t, p.gamma_t)
                .expect("GPU run_iteration");
        }
        let (g_strat, _g_reg) = solver.download_strategy_regrets().expect("GPU download");

        // 寫回新 CPU game(decision 節點、arena 順序 = extract 的 strat_offset 佈局)。
        let mut game = e2_river_game();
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

        // ① exploitability(GPU 策略,CPU best-response)< 1 籌碼。
        let expl = game.compute_exploitability();
        // ② 賽局價值對 oracle + 零和。
        let ev = game.current_ev();
        // ③ root 動作頻率(原始權重加權)對 oracle < 2%。
        let num_hands = game.private_cards[0].len();
        let strat = game.root_average_strategy();
        let iw0 = &game.initial_weights[0];
        let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
        let mut freqs = [0.0f32; 3];
        for (a, f) in freqs.iter_mut().enumerate() {
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
            }
            *f = (s / wsum) as f32;
        }
        println!(
            "S7 GPU({ITERS} iters): expl={expl}, EV=[{},{}], root_freq={freqs:?}",
            ev[0], ev[1]
        );

        assert!(expl < tol, "GPU 策略 exploitability={expl} 應 < {tol}");
        assert!((ev[0] - ORACLE_EV_OOP).abs() < tol, "OOP EV GPU={} oracle={ORACLE_EV_OOP}", ev[0]);
        assert!((ev[1] - ORACLE_EV_IP).abs() < tol, "IP EV GPU={} oracle={ORACLE_EV_IP}", ev[1]);
        assert!((ev[0] + ev[1]).abs() < 0.05, "EV 零和,got {}+{}", ev[0], ev[1]);
        for (a, &oracle_f) in ORACLE_FREQ.iter().enumerate() {
            assert!((freqs[a] - oracle_f).abs() < 0.02, "action {a} freq GPU={} oracle={oracle_f}", freqs[a]);
        }
    }

    // S5:持久 kernel(單次 launch 跑 N 迭代)結果須與逐迭代 launch 一致。
    // 兩者複用相同 device fn(同序、同 stream)→ 期望近位元同;容差 1e-4(寬容 FMA 收縮差)。
    #[test]
    fn s5_persistent_matches_per_launch() {
        use crate::solver::DiscountParams;
        const ITERS: u32 = 300;

        // 逐迭代 launch。
        let g1 = e2_river_game();
        let u1 = g1.extract_gpu_upload_data();
        let s1 = slab_equity_cuda::GpuRiverSolver::new(&u1).expect("new per-launch");
        for t in 0..ITERS {
            let p = DiscountParams::new(t);
            s1.run_iteration(p.alpha_t, p.beta_t, p.gamma_t).expect("per-launch iter");
        }
        let (st1, rg1) = s1.download_strategy_regrets().expect("dl1");

        // 持久 kernel(同折扣表)。
        let g2 = e2_river_game();
        let u2 = g2.extract_gpu_upload_data();
        let s2 = slab_equity_cuda::GpuRiverSolver::new(&u2).expect("new persistent");
        let disc: Vec<f32> = (0..ITERS)
            .flat_map(|t| {
                let p = DiscountParams::new(t);
                [p.alpha_t, p.beta_t, p.gamma_t]
            })
            .collect();
        s2.run_persistent(&disc).expect("persistent");
        let (st2, rg2) = s2.download_strategy_regrets().expect("dl2");

        let maxd = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let ds = maxd(&st1, &st2);
        let dr = maxd(&rg1, &rg2);
        println!("S5 persistent vs per-launch ({ITERS} iters): strategy max|Δ|={ds}, regrets max|Δ|={dr}");
        assert!(ds < 1e-4, "strategy persistent vs per-launch max|Δ|={ds}");
        assert!(dr < 1e-4, "regrets persistent vs per-launch max|Δ|={dr}");
    }

    // P1:BFS-wave 多 block grid.sync 持久 kernel 結果須與逐迭代 launch 一致(複用相同 device fn)。
    // 驗證 Phase 2 的可擴展 wave 架構 + grid.sync 在 river(已知正確)上仍對。
    #[test]
    fn p1_wave_matches_per_launch() {
        use crate::solver::DiscountParams;
        const ITERS: u32 = 300;

        let g1 = e2_river_game();
        let u1 = g1.extract_gpu_upload_data();
        let s1 = slab_equity_cuda::GpuRiverSolver::new(&u1).expect("new per-launch");
        for t in 0..ITERS {
            let p = DiscountParams::new(t);
            s1.run_iteration(p.alpha_t, p.beta_t, p.gamma_t).expect("per-launch iter");
        }
        let (st1, rg1) = s1.download_strategy_regrets().expect("dl1");

        let g2 = e2_river_game();
        let u2 = g2.extract_gpu_upload_data();
        let s2 = slab_equity_cuda::GpuRiverSolver::new(&u2).expect("new wave");
        let disc: Vec<f32> = (0..ITERS)
            .flat_map(|t| {
                let p = DiscountParams::new(t);
                [p.alpha_t, p.beta_t, p.gamma_t]
            })
            .collect();
        s2.run_persistent_wave(&disc).expect("wave persistent (grid.sync)");
        let (st2, rg2) = s2.download_strategy_regrets().expect("dl2");

        let maxd = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let ds = maxd(&st1, &st2);
        let dr = maxd(&rg1, &rg2);
        println!("P1 wave vs per-launch ({ITERS} iters): strategy max|Δ|={ds}, regrets max|Δ|={dr}");
        assert!(ds < 1e-4, "strategy wave vs per-launch max|Δ|={ds}");
        assert!(dr < 1e-4, "regrets wave vs per-launch max|Δ|={dr}");
    }

    // S8 速度量測(benchmark,#[ignore]、需 --release 才公平):同 e2 river spot,
    // GPU(逐迭代 launch + 每迭代 cudaDeviceSynchronize)vs rayon CPU 引擎,各 2000 迭代。
    // **依規格 §0 解讀**:river 樹太小(246 手≈2 warp、0 chance → CPU 端 rayon chance-fanout 平行用不上、
    // 近單執行緒)是 GPU 最不利場景 → **打平/小輸亦視為 GO**;真正速度裁決留 Phase 2(turn/flop 大樹)。
    // 此數亦量「未持久化(每迭代 sync)」的 launch 開銷 → 判斷 S5 持久 kernel 對 river 是否值得。
    #[test]
    #[ignore = "benchmark; run with --release --ignored"]
    fn s8_bench_river_gpu_vs_cpu() {
        use crate::solver::DiscountParams;
        use std::time::Instant;
        const ITERS: u32 = 2000;
        const WARMUP: u32 = 100;

        // ── GPU ──(warm-up 後計時 ITERS 迭代;不含 upload/編譯)
        let gpu = e2_river_game();
        let u = gpu.extract_gpu_upload_data();
        let solver = slab_equity_cuda::GpuRiverSolver::new(&u)
            .expect("GpuRiverSolver::new 應成功(本機有 CUDA)");
        for t in 0..WARMUP {
            let p = DiscountParams::new(t);
            solver.run_iteration(p.alpha_t, p.beta_t, p.gamma_t).expect("warmup");
        }
        let t0 = Instant::now();
        for t in 0..ITERS {
            let p = DiscountParams::new(t);
            solver.run_iteration(p.alpha_t, p.beta_t, p.gamma_t).expect("gpu iter");
        }
        let gpu_dt = t0.elapsed();

        // ── GPU 持久 kernel(S5;單次 launch 跑 ITERS 迭代)──
        let disc: Vec<f32> = (0..ITERS)
            .flat_map(|t| {
                let p = DiscountParams::new(t);
                [p.alpha_t, p.beta_t, p.gamma_t]
            })
            .collect();
        let solver_p = slab_equity_cuda::GpuRiverSolver::new(&u).expect("new persistent");
        solver_p.run_persistent(&disc[..3 * WARMUP as usize]).expect("warmup persistent"); // 暖機
        let solver_p2 = slab_equity_cuda::GpuRiverSolver::new(&u).expect("new persistent2");
        let t2 = Instant::now();
        solver_p2.run_persistent(&disc).expect("persistent");
        let pers_dt = t2.elapsed();

        // ── GPU 多 block BFS-wave 持久 kernel(P1;grid.sync)──
        let solver_w = slab_equity_cuda::GpuRiverSolver::new(&u).expect("new wave");
        solver_w.run_persistent_wave(&disc[..3 * WARMUP as usize]).expect("warmup wave"); // 暖機
        let solver_w2 = slab_equity_cuda::GpuRiverSolver::new(&u).expect("new wave2");
        let t3 = Instant::now();
        solver_w2.run_persistent_wave(&disc).expect("wave");
        let wave_dt = t3.elapsed();

        // ── CPU ──(rayon 引擎;fresh game 計時 ITERS 迭代)
        let mut cpu = e2_river_game();
        for t in 0..WARMUP {
            cpu.solve_iteration(t);
        }
        let mut cpu_fresh = e2_river_game();
        let t1 = Instant::now();
        cpu_fresh.run_iterations(ITERS);
        let cpu_dt = t1.elapsed();

        let gpu_ms = gpu_dt.as_secs_f64() * 1e3;
        let cpu_ms = cpu_dt.as_secs_f64() * 1e3;
        let pers_ms = pers_dt.as_secs_f64() * 1e3;
        let wave_ms = wave_dt.as_secs_f64() * 1e3;
        let us = |ms: f64| ms * 1e3 / ITERS as f64;
        println!(
            "S8 river bench ({ITERS} iters):\n\
             \tGPU 逐迭代 launch     : {gpu_ms:.1} ms ({:.1} µs/it)  speedup(CPU/x)={:.2}×\n\
             \tGPU 持久 kernel(單 block): {pers_ms:.1} ms ({:.1} µs/it)  speedup={:.2}×\n\
             \tGPU BFS-wave(多 block)  : {wave_ms:.1} ms ({:.1} µs/it)  speedup={:.2}×\n\
             \tCPU rayon 引擎        : {cpu_ms:.1} ms ({:.1} µs/it)\n\
             \t[river=GPU 最不利場景(246 手≈2 warp、0 chance→CPU 近單執行緒);依規格 §0,打平亦 GO;真正裁決留 Phase 2]",
            us(gpu_ms), cpu_ms / gpu_ms,
            us(pers_ms), cpu_ms / pers_ms,
            us(wave_ms), cpu_ms / wave_ms,
            us(cpu_ms),
        );
        // 不對速度設硬門檻(reframed gate:打平=GO);僅確認各端皆完成正常迭代。
        assert!(gpu_ms > 0.0 && cpu_ms > 0.0 && pers_ms > 0.0 && wave_ms > 0.0, "各端應皆完成計時");
    }

    // ── 節點鎖定 GPU gate(study UI lock/re-solve):部分鎖定(root 前半手 100% Bet)→
    //    GPU wave 鎖定重解 vs CPU 鎖定重解,受限均衡一致(開發期一次性交叉驗證;執行期零成本)。
    //    覆蓋:per-hand -1 哨兵(未鎖手照常訓練)、鎖定手凍結、load+restore 回填、CPU BR 尊重鎖定。
    #[test]
    #[ignore] // release + 實機 GPU:cargo test -p slab-cfr --features gpu --release -- --ignored gpu_locked
    fn gpu_locked_resolve_matches_cpu_locked() {
        // 共同鎖:root(OOP)前半手 100% Bet(120)(action 1),後半手零欄=不鎖。
        let mk_lock = |g: &SlabGame| {
            let na = g.node_arena[g.root_index].num_actions;
            let nh = g.num_private_hands(0);
            assert!(na >= 2);
            let mut lock = vec![0.0f32; na * nh];
            for h in 0..nh / 2 {
                lock[nh + h] = 1.0;
            }
            (lock, na, nh)
        };

        // CPU 受限解(參照)
        let mut cpu = e2_river_game();
        cpu.solve(300, 0.0);
        cpu.back_to_root();
        let (lock, _na, nh) = mk_lock(&cpu);
        cpu.lock_current_node_strategy(&lock).unwrap();
        cpu.reset_for_resolve().unwrap();
        let cpu_expl = cpu.solve(400, 0.0);
        let ev_c = cpu.current_ev();

        // GPU 受限解:同 spot 同鎖 → kernel 內鎖定手凍結
        let mut gpu = e2_river_game();
        gpu.back_to_root();
        gpu.lock_current_node_strategy(&lock).unwrap();
        let locked = gpu.locked_strategy_blob().expect("有鎖 → Some");
        let blob = gpu.solve_gpu_blob(400, false).expect("GPU locked solve");
        gpu.reset_for_resolve().unwrap();
        gpu.load_strategy_blob(&blob);
        gpu.restore_locked_columns(&locked);
        gpu.finalize();
        let gpu_expl = gpu.compute_exploitability(); // CPU BR,尊重鎖定 = 受限均衡 expl

        // ① 鎖定手凍結(GPU 解後仍 = 鎖定分佈);未鎖手為合法分佈
        let s = gpu.root_average_strategy();
        for h in 0..nh / 2 {
            assert!((s[nh + h] - 1.0).abs() < 1e-6, "GPU 鎖定手 h{h} 應凍結 100% Bet,got {}", s[nh + h]);
        }
        let na = gpu.node_arena[gpu.root_index].num_actions;
        for h in nh / 2..nh {
            let sum: f32 = (0..na).map(|a| s[a * nh + h]).sum();
            assert!((sum - 1.0).abs() < 1e-3, "未鎖手 h{h} 應為合法分佈");
        }
        // ② 受限均衡收斂 + ③ 與 CPU 受限解 EV 一致(<1% pot;pot=200)
        let pot = 200.0f32;
        assert!(gpu_expl.is_finite() && gpu_expl >= -1e-2 && gpu_expl < pot * 0.01,
            "GPU 鎖定重解應收斂,expl={gpu_expl}");
        let ev_g = gpu.current_ev();
        assert!((ev_c[0] - ev_g[0]).abs() < pot * 0.01,
            "受限解 EV 應一致:cpu={} gpu={}", ev_c[0], ev_g[0]);
        eprintln!(
            "gpu locked gate: cpu_expl={cpu_expl:.4} gpu_expl={gpu_expl:.4} ev cpu={:.3} gpu={:.3} locked={}/{nh}",
            ev_c[0], ev_g[0], nh / 2
        );
    }
}
