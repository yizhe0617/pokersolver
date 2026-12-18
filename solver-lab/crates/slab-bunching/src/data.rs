//! `data` — `BunchingData`:三相 inclusion-exclusion 精確 bunching 組合數。
//!
//! 📌 near-verbatim port from postflop-solver `src/bunching.rs`(AGPL 衍生)。
//! **M2-A:1-4 家蓋牌**(1-2 家 phase 1/2 單執行緒 plain `Vec<f64>`;3-4 家 phase 1/2
//! 走 AtomicF64+rayon 平行路徑;所有家數的 phase 3 以獨立結果區塊平行計算,
//! K=2·家數;4 家 joint=C(49,8)≈3.6GB、`new()` 以 `try_reserve` 探測記憶體)。為每組死牌 D 算
//! 「蓋牌玩家手牌與 D 全不相交的加權組合數」w(D),取代均勻 `C(n,2)` 分母以修正非均勻去牌。
//!
//! ## 通用結構(任意 K = 2·折牌人數)
//! - **phase 1**:把各蓋牌範圍壓成 49 域 2 牌表,(多家)外積成 **joint 表**(K 牌、`C(49,K)`);
//!   `joint[M]` = 折牌諸手「不互相衝突且聯集 = M」的權重積之和。
//! - **phase 2**:`sum[0][0]=Σjoint`;對每個 joint 條目 M、每個非空子集 S(`|S|≤min(K,6)`):
//!   `sum[|S|][idx(S)] += joint[M]`(zeta 變換 / 超集和)。
//! - **phase 3**:對每組 N(=4/5/6)牌死牌 D:
//!   `w(D) = max(0, sum[0][0] + Σ_{非空 S⊆D, |S|≤min(K,6)} (−1)^|S| sum[|S|][idx(S)])`。
//!
//! **★ phase-3 關鍵陷阱(架構/數學審查 R3)**:`w(D)` 必須**先加 `sum[0][0]` baseline**(空集項)。
//! 1-fold 驗收:均勻 → 990/946/903(C(45,2)/C(44,2)/C(43,2));2-fold:893970/814506/740460
//! (=兩 disjoint 2 牌手序對數 C(45,2)·C(43,2) 等)。

use rayon::prelude::*;
use slab_core::{Card, Range};

use crate::atomic::{AtomicF32, AtomicF64};
use crate::comb::{
    compress_mask, index_to_mask, mask_to_index, next_combination, COMB_49_1, COMB_49_2, COMB_49_3,
    COMB_49_4, COMB_49_5, COMB_49_6, COMB_49_8,
};

/// `C(49,j)`(j=0..6;j=0 視為 1)。
#[inline]
fn comb_size(j: usize) -> usize {
    match j {
        0 => 1,
        1 => COMB_49_1,
        2 => COMB_49_2,
        3 => COMB_49_3,
        4 => COMB_49_4,
        5 => COMB_49_5,
        6 => COMB_49_6,
        _ => unreachable!("comb_size: j>6"),
    }
}

/// 精確 bunching 組合數的預計算容器(M2-A:1-2 家蓋牌)。
pub struct BunchingData {
    fold_ranges: Vec<Range>,
    flop: [Card; 3], // 升冪(index)
    ready: bool,
    result4: Vec<AtomicF32>, // C(49,4)
    result5: Vec<AtomicF32>, // C(49,5)
    result6: Vec<AtomicF32>, // C(49,6)
}

impl BunchingData {
    /// 建立(M2-A 支援 **1-4 家**蓋牌;範圍須**花色對稱**、非空)。📌 bunching.rs:190-229。
    pub fn new(fold_ranges: &[Range], mut flop: [Card; 3]) -> Result<Self, String> {
        let mut fr: Vec<Range> = Vec::new();
        for r in fold_ranges {
            if r.raw_data().iter().any(|&w| w > 0.0) {
                if !r.is_suit_symmetric() {
                    return Err("蓋牌範圍須花色對稱(suit-symmetric)".to_string());
                }
                fr.push(*r);
            }
        }
        if fr.is_empty() {
            return Err("蓋牌範圍為空".to_string());
        }
        if fr.len() > 4 {
            return Err(format!("bunching 最多 4 家蓋牌,got {}", fr.len()));
        }
        // 4 家:joint = C(49,8) AtomicF64 ≈ 3.6GB。以 try_reserve 探測可用記憶體,不足則 Err
        // (避免 process() 時 OOM abort;std-only,不引 sysinfo)。📌 L2 OOM 備忘。
        if fr.len() == 4 {
            let mut probe: Vec<u64> = Vec::new();
            if probe.try_reserve_exact(COMB_49_8).is_err() {
                return Err(format!(
                    "4 家蓋牌需 ~{:.1}GB 暫存(C(49,8) joint),系統記憶體不足;\
                     請減少蓋牌家數或釋放記憶體",
                    (COMB_49_8 * 8) as f64 / 1e9
                ));
            }
            // probe drop → 釋放;process() 時再實配。
        }

        flop.sort_unstable_by_key(|c| c.index());
        if flop[0].index() == flop[1].index() || flop[1].index() == flop[2].index() {
            return Err("flop 須三張相異".to_string());
        }

        Ok(Self {
            fold_ranges: fr,
            flop,
            ready: false,
            result4: Vec::new(),
            result5: Vec::new(),
            result6: Vec::new(),
        })
    }

    /// 蓋牌範圍。
    #[inline]
    pub fn fold_ranges(&self) -> &[Range] {
        &self.fold_ranges
    }

    /// flop(升冪)。
    #[inline]
    pub fn flop(&self) -> [Card; 3] {
        self.flop
    }

    /// 是否已完成預計算。
    #[inline]
    pub fn is_ready(&self) -> bool {
        self.ready
    }

    /// 跑完三相,填好 result4/5/6。1-2 家 phase 1/2 走 plain `Vec<f64>`;
    /// 3-4 家 phase 1/2 走 AtomicF64+rayon;phase 3 一律分塊平行且不改每筆累加順序。
    pub fn process(&mut self) {
        match self.fold_ranges.len() {
            1 | 2 => {
                let k = 2 * self.fold_ranges.len(); // 2(1-fold)或 4(2-fold)
                let joint = self.phase1_build();
                let sum = phase2_subset_sums(&joint, k);
                self.result4 = phase3::<4>(COMB_49_4, k, &sum);
                self.result5 = phase3::<5>(COMB_49_5, k, &sum);
                self.result6 = phase3::<6>(COMB_49_6, k, &sum);
            }
            3 => self.process_kfold::<6>(),
            4 => self.process_kfold::<8>(),
            _ => unreachable!("new() 已限 ≤4 家"),
        }
        self.ready = true;
    }

    /// 3-4 家蓋牌平行路徑(K = 2·家數 = 6 或 8)。📌 bunching.rs phase1_prepare3/4 +
    /// phase1_process::<K> + phase2/3。
    /// - 左運算元固定 = 家0×家1 → C(49,4)(`phase1_combine`,k1=4)。
    /// - 右運算元 + joint 大小依 K:K=6(3家)右 = 家2 compress C(49,2)〔k2=2〕、joint=C(49,6);
    ///   K=8(4家)右 = 家2×家3 → C(49,4)〔k2=4〕、joint=C(49,8)≈3.6GB。
    /// - `combine_par::<K>` 平行外積成 atomic joint → `phase2_par::<K>` 平行 zeta → 轉 `Vec<f64>`
    ///   (早 drop 大 joint)後重用平行 `phase3`(輸出 result4/5/6 = C(49,4/5/6),與家數無關)。
    fn process_kfold<const K: usize>(&mut self) {
        // 左運算元:家0×家1 → C(49,4)(k1=4)。
        let mut a = vec![0.0f64; COMB_49_2];
        let mut b = vec![0.0f64; COMB_49_2];
        phase1_compress(&mut a, &self.fold_ranges[0], self.flop);
        phase1_compress(&mut b, &self.fold_ranges[1], self.flop);
        let left = phase1_combine(&a, &b);

        // 右運算元 + joint 大小依 K。
        let (right, k2, joint_size) = if K == 6 {
            let mut c = vec![0.0f64; COMB_49_2];
            phase1_compress(&mut c, &self.fold_ranges[2], self.flop);
            (c, 2usize, COMB_49_6)
        } else {
            let mut c = vec![0.0f64; COMB_49_2];
            let mut d = vec![0.0f64; COMB_49_2];
            phase1_compress(&mut c, &self.fold_ranges[2], self.flop);
            phase1_compress(&mut d, &self.fold_ranges[3], self.flop);
            (phase1_combine(&c, &d), 4usize, COMB_49_8)
        };

        // 平行 combine left × right → C(49,K) atomic joint。
        let joint: Vec<AtomicF64> = (0..joint_size).map(|_| AtomicF64::new(0.0)).collect();
        combine_par::<K>(&joint, &left, 4, &right, k2);

        // phase2 平行 zeta → atomic sum;早 drop joint(K=8 釋放 ~3.6GB)再重用 phase3。
        let sum_atomic = phase2_par::<K>(&joint);
        drop(joint);
        let sum = atomic_sum_to_f64(&sum_atomic);
        drop(sum_atomic);
        self.result4 = phase3::<4>(COMB_49_4, K, &sum);
        self.result5 = phase3::<5>(COMB_49_5, K, &sum);
        self.result6 = phase3::<6>(COMB_49_6, K, &sum);
    }

    /// 查 4 牌死牌(flop spot:hero+villain)權重。mask=52 位元。📌 bunching.rs:496-499
    #[inline]
    pub fn result_4cards(&self, mask: u64) -> f32 {
        self.result4[mask_to_index(compress_mask(mask, self.flop), 4)].load()
    }

    /// 查 5 牌死牌(turn spot)權重。📌 bunching.rs:501-504
    #[inline]
    pub fn result_5cards(&self, mask: u64) -> f32 {
        self.result5[mask_to_index(compress_mask(mask, self.flop), 5)].load()
    }

    /// 查 6 牌死牌(river spot)權重。📌 bunching.rs:506-509
    #[inline]
    pub fn result_6cards(&self, mask: u64) -> f32 {
        self.result6[mask_to_index(compress_mask(mask, self.flop), 6)].load()
    }

    /// phase 1:建 joint K 牌表。1-fold = 壓縮;2-fold = 兩表外積。
    fn phase1_build(&self) -> Vec<f64> {
        match self.fold_ranges.len() {
            1 => {
                let mut t = vec![0.0f64; COMB_49_2];
                phase1_compress(&mut t, &self.fold_ranges[0], self.flop);
                t
            }
            2 => {
                let mut a = vec![0.0f64; COMB_49_2];
                let mut b = vec![0.0f64; COMB_49_2];
                phase1_compress(&mut a, &self.fold_ranges[0], self.flop);
                phase1_compress(&mut b, &self.fold_ranges[1], self.flop);
                phase1_combine(&a, &b)
            }
            _ => unreachable!("M2-A: new() 已限 1-2 家"),
        }
    }
}

/// 把蓋牌範圍壓成 49 域的 2 牌權重表(跳過 flop 衝突 / 零權重)。📌 逐字 bunching.rs:566-592。
fn phase1_compress(table: &mut [f64], range: &Range, flop: [Card; 3]) {
    let data = range.raw_data();
    let flop_mask: u64 =
        (1u64 << flop[0].index()) | (1u64 << flop[1].index()) | (1u64 << flop[2].index());

    let mut src_index = 0usize;
    for card1 in 0u8..52 {
        let mask1 = 1u64 << card1;
        if flop_mask & mask1 != 0 {
            src_index += (51 - card1) as usize;
            continue;
        }
        for card2 in (card1 + 1)..52 {
            let freq = data[src_index] as f64;
            src_index += 1;
            let mask2 = 1u64 << card2;
            if flop_mask & mask2 != 0 || freq == 0.0 {
                continue;
            }
            let index = mask_to_index(compress_mask(mask1 | mask2, flop), 2);
            table[index] = freq;
        }
    }
}

/// 兩個 C(49,2) 表外積成 C(49,4) joint 表(只取**不相交**的手對)。📌 bunching.rs:594-644(combine)。
fn phase1_combine(a: &[f64], b: &[f64]) -> Vec<f64> {
    // 預算 b 的所有 2 牌 mask(避免內層重複 index_to_mask)
    let b_masks: Vec<u64> = (0..COMB_49_2).map(|i| index_to_mask(i, 2)).collect();
    let mut joint = vec![0.0f64; COMB_49_4];
    for (ia, &va) in a.iter().enumerate() {
        if va == 0.0 {
            continue;
        }
        let ma = index_to_mask(ia, 2);
        for (ib, &vb) in b.iter().enumerate() {
            if vb == 0.0 {
                continue;
            }
            let mb = b_masks[ib];
            if ma & mb != 0 {
                continue; // 兩手共牌 → 不可能
            }
            joint[mask_to_index(ma | mb, 4)] += va * vb;
        }
    }
    joint
}

// ── M2-A 3-4 fold 平行路徑(AtomicF64 + rayon)─────────────────────────────────

/// 平行 combine:`t1`(k1 牌表)×`t2`(k2 牌表)→ `dst`(K=k1+k2 牌 atomic joint)。
/// 對 `t1` 每個非零條目(mask1),掃 `t2` 全部 k2-mask;**不相交**則 `dst[idx(mask1|mask2)] += f1·f2`。
/// 多個 (mask1,mask2) 可映射到同一 K-mask(同一聯集的不同切分)→ 用 atomic add。📌 bunching.rs:661-693。
fn combine_par<const K: usize>(dst: &[AtomicF64], t1: &[f64], k1: usize, t2: &[f64], k2: usize) {
    (0..t1.len()).into_par_iter().for_each(|i1| {
        let freq1 = t1[i1];
        if freq1 == 0.0 {
            return;
        }
        let mask1 = index_to_mask(i1, k1);
        let mut mask2 = (1u64 << k2) - 1;
        for &freq2 in t2.iter() {
            if mask1 & mask2 == 0 && freq2 > 0.0 {
                dst[mask_to_index(mask1 | mask2, K)].add(freq1 * freq2);
            }
            mask2 = next_combination(mask2);
        }
    });
}

/// phase 2 平行版:`joint`(K 牌 atomic)→ atomic `sum[j]`(`0≤j≤min(K,6)`)。
/// 與 `phase2_subset_sums` 同數學(zeta / 超集和),但平行 + atomic 累加。📌 bunching.rs:697-752。
// 索引迴圈為刻意(near-verbatim port):`src_index` 與 `src_mask` 須 lockstep 推進、
// `i` 本身即子集 bitmask(用於 `i & (1<<j)`,非單純陣列索引)。
#[allow(clippy::needless_range_loop)]
fn phase2_par<const K: usize>(joint: &[AtomicF64]) -> [Vec<AtomicF64>; 7] {
    let cap = K.min(6);
    let mut sum: [Vec<AtomicF64>; 7] = Default::default();
    sum[0] = vec![AtomicF64::new(0.0)];
    for (j, s) in sum.iter_mut().enumerate().take(cap + 1).skip(1) {
        *s = (0..comb_size(j)).map(|_| AtomicF64::new(0.0)).collect();
    }

    // i 的 popcount 預表(i 走 0..2^K−1,排除全集)。📌 bunching.rs:709-711。
    let num_ones: Vec<u8> = (0u32..(1u32 << K) - 1).map(|i| i.count_ones() as u8).collect();
    let len = joint.len();

    // 以 100 條目為塊(塊內用 next_combination 推進 mask,免每條目 index_to_mask)。📌 bunching.rs:713-721。
    (0..len)
        .into_par_iter()
        .step_by(100)
        .for_each(|chunk_start| {
            let chunk_end = (chunk_start + 100).min(len);
            let mut src_mask = index_to_mask(chunk_start, K);
            for src_index in chunk_start..chunk_end {
                let mut src_mask_copy = src_mask;
                src_mask = next_combination(src_mask);
                let freq = joint[src_index].load();
                if freq == 0.0 {
                    continue;
                }
                // 抽出 src_mask 的 K 個位元(由低到高)。📌 bunching.rs:728-733。
                let mut bits = [0u64; K];
                for b in bits.iter_mut() {
                    let lsb = src_mask_copy & src_mask_copy.wrapping_neg();
                    src_mask_copy ^= lsb;
                    *b = lsb;
                }
                // 對每個非全集子集 S(|S|≤6)加 freq 到 sum[|S|]。📌 bunching.rs:735-749。
                for i in 0..(1usize << K) - 1 {
                    let no = num_ones[i] as usize;
                    if no > cap {
                        continue;
                    }
                    let mut dst_mask = 0u64;
                    for (j, &bit) in bits.iter().enumerate() {
                        if i & (1usize << j) != 0 {
                            dst_mask |= bit;
                        }
                    }
                    sum[no][mask_to_index(dst_mask, no)].add(freq);
                }
            }
        });
    sum
}

/// 把 atomic sum 表載成 `Vec<f64>`(供重用單執行緒 `phase3`)。空槽 → 空 Vec。
fn atomic_sum_to_f64(sum: &[Vec<AtomicF64>; 7]) -> [Vec<f64>; 7] {
    let mut out: [Vec<f64>; 7] = Default::default();
    for (o, s) in out.iter_mut().zip(sum.iter()) {
        *o = s.iter().map(|a| a.load()).collect();
    }
    out
}

/// phase 2:zeta 變換 —— `sum[j][S] = Σ_{M⊇S, |M|=K} joint[M]`(`1≤j≤min(K,6)`)+ `sum[0][0]=Σjoint`。
fn phase2_subset_sums(joint: &[f64], k: usize) -> [Vec<f64>; 7] {
    let cap = k.min(6);
    let mut sum: [Vec<f64>; 7] = Default::default();
    sum[0] = vec![0.0f64];
    for (j, s) in sum.iter_mut().enumerate().take(cap + 1).skip(1) {
        *s = vec![0.0f64; comb_size(j)];
    }

    for (idx, &v) in joint.iter().enumerate() {
        if v == 0.0 {
            continue;
        }
        let m = index_to_mask(idx, k);
        sum[0][0] += v;
        // 列舉 m 的非空子集
        let mut sub = m;
        while sub != 0 {
            let ps = sub.count_ones() as usize;
            if ps <= cap {
                sum[ps][mask_to_index(sub, ps)] += v;
            }
            sub = (sub - 1) & m;
        }
    }
    sum
}

/// 1-fold:直接列舉有效的 1/2 牌子集，不掃描其餘子集。
/// 依最高位降序、同最高位的較低位降序，最後單例；
/// 與原本 `(sub - 1) & mask` 過濾 popcount <= 2 的順序完全一致。
#[inline]
fn phase3_one_fold<const N: usize>(mut mask: u64, sum: &[Vec<f64>; 7]) -> f32 {
    let mut cards = [0usize; N];
    for card in &mut cards {
        *card = mask.trailing_zeros() as usize;
        mask &= mask - 1;
    }
    let mut r = sum[0][0]; // ★ baseline(空集項)
    for hi in (0..N).rev() {
        let high = cards[hi];
        // 組合數 colex 索引: C(high, 2) + low。
        // hi == 0 時沒有低位，避免 high == 0 的減法下溢。
        if hi != 0 {
            let base = high * (high - 1) / 2;
            for &low in cards[..hi].iter().rev() {
                r += sum[2][base + low];
            }
        }
        r -= sum[1][high];
    }
    r.max(0.0) as f32
}

/// 2-4 fold:保留原始子集枚舉及 f64 累加順序。
#[inline]
fn phase3_weight(mask: u64, cap: usize, sum: &[Vec<f64>; 7]) -> f32 {
    let mut r = sum[0][0]; // ★ baseline(空集項)
    let mut sub = mask;
    while sub != 0 {
        let ps = sub.count_ones() as usize;
        if ps <= cap {
            let term = sum[ps][mask_to_index(sub, ps)];
            if ps.is_multiple_of(2) {
                r += term;
            } else {
                r -= term;
            }
        }
        sub = (sub - 1) & mask;
    }
    r.max(0.0) as f32
}

/// phase 3:每筆權重只讀 sum、獨立寫入結果，可安全平行。
/// 每區塊由 colex 索引反推首個 mask，區內用 Gosper 推進；同一筆的浮點順序不變。
const PHASE3_CHUNK: usize = 4096;

fn phase3<const N: usize>(count: usize, k: usize, sum: &[Vec<f64>; 7]) -> Vec<AtomicF32> {
    let cap = k.min(6);
    let result: Vec<AtomicF32> = (0..count).map(|_| AtomicF32::new(0.0)).collect();
    result
        .par_chunks(PHASE3_CHUNK)
        .enumerate()
        .for_each(|(chunk_index, chunk)| {
            let mut mask = index_to_mask(chunk_index * PHASE3_CHUNK, N);
            if cap == 2 {
                for (idx, entry) in chunk.iter().enumerate() {
                    entry.store(phase3_one_fold::<N>(mask, sum));
                    if idx + 1 < chunk.len() {
                        mask = next_combination(mask);
                    }
                }
            } else {
                for (idx, entry) in chunk.iter().enumerate() {
                    entry.store(phase3_weight(mask, cap, sum));
                    if idx + 1 < chunk.len() {
                        mask = next_combination(mask);
                    }
                }
            }
        });
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use slab_core::{Card, Range, Rank, Suit};

    // Fractional weights and a partial final chunk exercise arithmetic order and chunk boundaries.
    fn phase3_matches_serial<const N: usize>() {
        let count = PHASE3_CHUNK * 2 + 19;
        let card_count = (64 - index_to_mask(count - 1, N).leading_zeros()) as usize;
        for k in [2, 4, 6, 8] {
            let cap = k.min(6);
            let mut sum: [Vec<f64>; 7] = Default::default();
            sum[0] = vec![0.1];
            for (j, table) in sum.iter_mut().enumerate().take(cap + 1).skip(1) {
                let last_mask = ((1u64 << j) - 1) << (card_count - j);
                let size = mask_to_index(last_mask, j) + 1;
                *table = (0..size)
                    .map(|i| ((i * 37 + j * 13) % 101) as f64 * 0.013)
                    .collect();
            }
            let result = phase3::<N>(count, k, &sum);
            let mut mask = (1u64 << N) - 1;
            for (idx, value) in result.iter().enumerate() {
                assert_eq!(
                    value.load().to_bits(),
                    phase3_weight(mask, cap, &sum).to_bits(),
                    "N={N}, K={k}, idx={idx}, mask={mask}"
                );
                if idx + 1 < count {
                    mask = next_combination(mask);
                }
            }
        }
    }

    #[test]
    fn phase3_parallel_matches_serial_across_chunks() {
        phase3_matches_serial::<4>();
        phase3_matches_serial::<5>();
        phase3_matches_serial::<6>();
    }

    #[test]
    fn phase3_one_fold_matches_serial_at_high_card_indices() {
        let mut sum: [Vec<f64>; 7] = Default::default();
        sum[0] = vec![310.123];
        sum[1] = (0..COMB_49_1).map(|i| i as f64 * 0.17).collect();
        sum[2] = (0..COMB_49_2).map(|i| i as f64 * 0.013).collect();
        for n in [4, 5, 6] {
            let count = comb_size(n);
            for idx in [0, 1, PHASE3_CHUNK - 1, PHASE3_CHUNK, count / 2, count - 1] {
                let mask = index_to_mask(idx, n);
                let actual = match n {
                    4 => phase3_one_fold::<4>(mask, &sum),
                    5 => phase3_one_fold::<5>(mask, &sum),
                    6 => phase3_one_fold::<6>(mask, &sum),
                    _ => unreachable!(),
                };
                assert_eq!(actual.to_bits(), phase3_weight(mask, 2, &sum).to_bits());
            }
        }
    }

    fn uniform_range() -> Range {
        let mut r = Range::new();
        for idx in 0..(52 * 51 / 2) {
            r.set(Range::index_to_hole(idx), 1.0);
        }
        r
    }

    fn flop_q83() -> [Card; 3] {
        [
            Card::new(Rank::Queen, Suit::Hearts),
            Card::new(Rank::Eight, Suit::Diamonds),
            Card::new(Rank::Three, Suit::Clubs),
        ]
    }

    fn bit(c: Card) -> u64 {
        1u64 << c.index()
    }

    fn dead_masks() -> (u64, u64, u64) {
        // 與 flop(Qh8d3c)不衝突、彼此相異
        let m4 = bit(Card::new(Rank::Ace, Suit::Spades))
            | bit(Card::new(Rank::King, Suit::Spades))
            | bit(Card::new(Rank::Ace, Suit::Diamonds))
            | bit(Card::new(Rank::King, Suit::Diamonds));
        let m5 = m4 | bit(Card::new(Rank::Seven, Suit::Spades));
        let m6 = m5 | bit(Card::new(Rank::Six, Suit::Clubs));
        (m4, m5, m6)
    }

    #[test]
    fn new_validates() {
        assert!(BunchingData::new(&[Range::new()], flop_q83()).is_err()); // 空
        let mut asym = Range::new();
        asym.set(
            slab_core::HoleCards::new(
                Card::new(Rank::Ace, Suit::Spades),
                Card::new(Rank::King, Suit::Spades),
            )
            .unwrap(),
            1.0,
        );
        assert!(BunchingData::new(&[asym], flop_q83()).is_err()); // 非對稱
        assert!(BunchingData::new(&[uniform_range()], flop_q83()).is_ok()); // 對稱
        // 3 家 → OK(平行路徑);5 家 → Err(>4)。
        // 4 家 OK 由 ignored 4-fold gate 驗(此快測不觸發 new() 的 3.6GB try_reserve 探測)。
        let u = uniform_range();
        assert!(BunchingData::new(&[u, u, u], flop_q83()).is_ok());
        assert!(BunchingData::new(
            &[u, u, u, u, u],
            flop_q83()
        )
        .is_err());
    }

    // ★ 1-fold 黃金組合數 gate(C(45,2)/C(44,2)/C(43,2)=990/946/903)。
    #[test]
    #[ignore = "heavy: result6 = C(49,6)=14M;以 --release -- --ignored 跑"]
    fn bunching_1fold_uniform_matches_combinatorics() {
        let mut data = BunchingData::new(&[uniform_range()], flop_q83()).unwrap();
        data.process();
        let (m4, m5, m6) = dead_masks();
        assert!((data.result_4cards(m4) - 990.0).abs() < 0.5, "4={}", data.result_4cards(m4));
        assert!((data.result_5cards(m5) - 946.0).abs() < 0.5, "5={}", data.result_5cards(m5));
        assert!((data.result_6cards(m6) - 903.0).abs() < 0.5, "6={}", data.result_6cards(m6));
    }

    // ★ 2-fold 黃金組合數 gate:兩 disjoint 2 牌手序對數。
    // 4 牌死牌:C(45,2)·C(43,2)=990·903=893970;5 牌:C(44,2)·C(42,2)=946·861=814506;
    // 6 牌:C(43,2)·C(41,2)=903·820=740460。驗 phase1_combine + 通用 phase2/3(|S|≤4)。
    #[test]
    #[ignore = "heavy: 2-fold joint C(49,4) + result6;以 --release -- --ignored 跑"]
    fn bunching_2fold_uniform_matches_combinatorics() {
        let u = uniform_range();
        let mut data = BunchingData::new(&[u, u], flop_q83()).unwrap();
        data.process();
        let (m4, m5, m6) = dead_masks();
        assert!((data.result_4cards(m4) - 893_970.0).abs() < 2.0, "4={}", data.result_4cards(m4));
        assert!((data.result_5cards(m5) - 814_506.0).abs() < 2.0, "5={}", data.result_5cards(m5));
        assert!((data.result_6cards(m6) - 740_460.0).abs() < 2.0, "6={}", data.result_6cards(m6));
    }

    // ★ 3-fold 黃金組合數 gate(AtomicF64+rayon 平行路徑):三 disjoint 2 牌手序對數。
    // 移除 flop(3)+死牌(N)後剩 49−N 張,三家依序各取 2:∏_{i=0}^{2} C(49−N−2i, 2)。
    // 4 牌死牌:C(45,2)·C(43,2)·C(41,2)=990·903·820=733055400;
    // 5 牌:C(44,2)·C(42,2)·C(40,2)=946·861·780=635314680;
    // 6 牌:C(43,2)·C(41,2)·C(39,2)=903·820·741=548680860。
    // 驗 combine_par::<6> + phase2_par::<6>(平行 zeta)+ 重用 phase3。值大 → 相對門檻 1e-4
    // (容 f32 store ULP〔~7e8 處 ~64〕+ 平行 f64 累加序;真組合錯誤 ≥1e-3 相對 → 必抓)。
    #[test]
    #[ignore = "heavy: 3-fold joint C(49,6)=14M(平行 combine 2.5e8)+ result6;以 --release -- --ignored 跑"]
    fn bunching_3fold_uniform_matches_combinatorics() {
        let u = uniform_range();
        let mut data = BunchingData::new(&[u, u, u], flop_q83()).unwrap();
        data.process();
        let (m4, m5, m6) = dead_masks();
        let close = |got: f32, exp: f64| (got as f64 - exp).abs() < exp * 1e-4;
        assert!(close(data.result_4cards(m4), 733_055_400.0), "4={}", data.result_4cards(m4));
        assert!(close(data.result_5cards(m5), 635_314_680.0), "5={}", data.result_5cards(m5));
        assert!(close(data.result_6cards(m6), 548_680_860.0), "6={}", data.result_6cards(m6));
    }
}
