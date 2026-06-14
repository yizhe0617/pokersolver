// crates/slab-cfr/src/simd.rs
//
// 顯式 SIMD node-CFV reduction kernel(Spike B,2026-06-15)。
//
// 背景:solve_recursive 的兩個熱 reduction(player MAC `Σ_a σ·cfv`、opponent `Σ_a cfv`)
//   原本就重排成 a-outer/h-inner 連續取,但 LLVM 自動向量化失敗——因為輸出 `result` 是
//   父層 `frame.cfv` 同一 scratch pool 的子片,LLVM 無法「證明」兩者不重疊(實際不重疊:
//   父 result 槽 vs 子 result 槽是 pool 中不同深度的區段),保守地把讀-寫累加序列化成純量。
//   反組譯確認整顆引擎這段是 scalar mulss/addss。
//
// 本模組用顯式 SIMD 繞掉這道別名牆:用原始指標直接 load/store,自己掌控向量化,不依賴
//   LLVM 的別名分析。
//
// ── 逐位元安全(no-lock 路徑必須與純量逐位元相同,13 個 oracle gate 把關)──
//   1. **沿 hand 維度向量化**:每個 hand h 的累加序(acc=0 → +a0 → +a1 → …)與純量完全相同,
//      不沿 action(reduction 維)切割 → 不發生 reassociation。
//   2. **mul 後 add,非 FMA**:用 `_mm512_mul_ps` 再 `_mm512_add_ps`,絕不用 `_mm512_fmadd_ps`。
//      Rust 預設不把 `a*b+c` 融成 FMA(無 -ffast-math),純量路徑是兩次獨立捨入;此處比照。
//      FMA 只捨入一次 → 會破壞逐位元一致,嚴禁。
//   3. **tail(num_hands % 16)走純量**:與原始 scalar loop 同序同運算 → tail lane 亦逐位元相同。
//   每 lane 都是同一 IEEE-754 round-to-nearest-even f32 mul/add,與 SSE 純量逐位元一致。
//   `tests` 內 `bit_identity_*` 對隨機輸入直接斷言 SIMD 與純量 `to_bits()` 相等。
//
// ── 派發 ──
//   target-cpu=native(.cargo/config)靜態啟用 avx512f → `cfg(target_feature="avx512f")` 直呼
//   AVX-512 kernel,零 runtime 偵測開銷。非 native / 非 AVX-512 建置 → fallback 純量(行為不變,
//   只是不向量化)→ 零 SIGILL 風險。register-blocked:每 16-hand tile 在 zmm 暫存器累加完整
//   action 迴圈後只 store 一次,避免把 `result` 重讀重寫 num_actions 次。

/// `res[h] = Σ_a strat[a*n + h] * cfv[a*n + h]`(n = res.len();mul 後 add,非 FMA)。
///
/// 不變式:`res` 與 `strat`/`cfv` 不重疊(呼叫端保證:父 result 槽 vs 子 result 槽);
/// `strat.len()`、`cfv.len()` ≥ `num_actions * res.len()`。
#[inline]
pub fn node_cfv_mac(res: &mut [f32], strat: &[f32], cfv: &[f32], num_actions: usize) {
    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), target_feature = "avx512f"))]
    // SAFETY: avx512f 由 target-cpu=native 靜態啟用 → 本建置必有 AVX-512;切片長度由呼叫端不變式保證。
    unsafe {
        mac_avx512(res, strat, cfv, num_actions);
    }
    #[cfg(not(all(any(target_arch = "x86_64", target_arch = "x86"), target_feature = "avx512f")))]
    mac_scalar(res, strat, cfv, num_actions);
}

/// `res[h] = Σ_a cfv[a*n + h]`(n = res.len();純加總)。
///
/// 不變式同 [`node_cfv_mac`]:`res` 與 `cfv` 不重疊;`cfv.len()` ≥ `num_actions * res.len()`。
#[inline]
pub fn node_cfv_sum(res: &mut [f32], cfv: &[f32], num_actions: usize) {
    #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), target_feature = "avx512f"))]
    // SAFETY: 同上。
    unsafe {
        sum_avx512(res, cfv, num_actions);
    }
    #[cfg(not(all(any(target_arch = "x86_64", target_arch = "x86"), target_feature = "avx512f")))]
    sum_scalar(res, cfv, num_actions);
}

// ── 純量參考(= 原 solver.rs 重排後迴圈;非 AVX-512 建置的 fallback,亦為測試 oracle)──

/// MAC 純量參考:a-outer/h-inner 連續取(快取友善),`*r += s * c` 兩次獨立捨入。
// allow(dead_code):本機 AVX-512 build 由 dispatcher 走向量化路徑、不呼叫此 fn;它是非 AVX-512
// 建置的 fallback(cfg(not(avx512f)) 分支)兼測試黃金參考,並非真正死碼。
#[allow(dead_code)]
#[inline]
fn mac_scalar(res: &mut [f32], strat: &[f32], cfv: &[f32], num_actions: usize) {
    let n = res.len();
    res.fill(0.0);
    for a in 0..num_actions {
        let base = a * n;
        let s = &strat[base..base + n];
        let c = &cfv[base..base + n];
        res.iter_mut().zip(s).zip(c).for_each(|((r, &s), &c)| *r += s * c);
    }
}

/// sum 純量參考:a-outer/h-inner 連續取,`*r += c`。
#[allow(dead_code)] // 同 mac_scalar:非 AVX-512 fallback + 測試黃金參考。
#[inline]
fn sum_scalar(res: &mut [f32], cfv: &[f32], num_actions: usize) {
    let n = res.len();
    res.fill(0.0);
    for a in 0..num_actions {
        let c = &cfv[a * n..a * n + n];
        res.iter_mut().zip(c).for_each(|(r, &c)| *r += c);
    }
}

// ── AVX-512 register-blocked kernel(16-wide f32)──

// 無 `#[target_feature]`:本 fn 僅在 cfg(target_feature="avx512f") 為真(target-cpu=native 全域啟用)
// 時才編譯 → intrinsics 可直接呼叫,且**允許內聯**進 solver 熱路徑(避免每節點數百萬次的非內聯
// 函式呼叫 + 7-register prologue 開銷 —— 加 `#[target_feature]` 會強制不內聯,實測反而變慢)。
#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), target_feature = "avx512f"))]
#[inline]
unsafe fn mac_avx512(res: &mut [f32], strat: &[f32], cfv: &[f32], num_actions: usize) {
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;

    let n = res.len();
    let chunks = n / 16;
    let res_ptr = res.as_mut_ptr();
    let s_ptr = strat.as_ptr();
    let c_ptr = cfv.as_ptr();
    for ci in 0..chunks {
        let h0 = ci * 16;
        // acc 從 0.0 起,逐 action 累加 → 與純量 `res.fill(0.0); res[h]+=s*c` 同序。
        let mut acc = _mm512_setzero_ps();
        for a in 0..num_actions {
            let off = a * n + h0;
            let s = _mm512_loadu_ps(s_ptr.add(off));
            let c = _mm512_loadu_ps(c_ptr.add(off));
            // mul 後 add,非 FMA(逐位元等價純量兩次捨入)。
            acc = _mm512_add_ps(acc, _mm512_mul_ps(s, c));
        }
        _mm512_storeu_ps(res_ptr.add(h0), acc);
    }
    // tail(< 16 hand)走純量,同序同運算。
    for h in (chunks * 16)..n {
        let mut r = 0.0f32;
        for a in 0..num_actions {
            r += *s_ptr.add(a * n + h) * *c_ptr.add(a * n + h);
        }
        *res_ptr.add(h) = r;
    }
}

// 無 `#[target_feature]`、`#[inline]`:理由同 mac_avx512(可內聯、消呼叫開銷)。
#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), target_feature = "avx512f"))]
#[inline]
unsafe fn sum_avx512(res: &mut [f32], cfv: &[f32], num_actions: usize) {
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;

    let n = res.len();
    let chunks = n / 16;
    let res_ptr = res.as_mut_ptr();
    let c_ptr = cfv.as_ptr();
    for ci in 0..chunks {
        let h0 = ci * 16;
        let mut acc = _mm512_setzero_ps();
        for a in 0..num_actions {
            acc = _mm512_add_ps(acc, _mm512_loadu_ps(c_ptr.add(a * n + h0)));
        }
        _mm512_storeu_ps(res_ptr.add(h0), acc);
    }
    for h in (chunks * 16)..n {
        let mut r = 0.0f32;
        for a in 0..num_actions {
            r += *c_ptr.add(a * n + h);
        }
        *res_ptr.add(h) = r;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 純量黃金參考(刻意逐元素寫,絕不被向量化的 reorder 影響;= 引擎原始 `fill(0)+=` 語意)。
    fn ref_mac(strat: &[f32], cfv: &[f32], n: usize, num_actions: usize) -> Vec<f32> {
        let mut r = vec![0.0f32; n];
        for h in 0..n {
            let mut acc = 0.0f32;
            for a in 0..num_actions {
                acc += strat[a * n + h] * cfv[a * n + h];
            }
            r[h] = acc;
        }
        r
    }
    fn ref_sum(cfv: &[f32], n: usize, num_actions: usize) -> Vec<f32> {
        let mut r = vec![0.0f32; n];
        for h in 0..n {
            let mut acc = 0.0f32;
            for a in 0..num_actions {
                acc += cfv[a * n + h];
            }
            r[h] = acc;
        }
        r
    }

    // 決定性偽隨機 f32(含負、非整數、不同量級;測 round-to-nearest-even 邊界)。
    fn gen(seed: u64, len: usize) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E3779B97F4A7C15);
        (0..len)
            .map(|_| {
                // splitmix64
                s = s.wrapping_add(0x9E3779B97F4A7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
                z ^= z >> 31;
                // 映到 [-2, 2) 的非整數
                ((z >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
            })
            .collect()
    }

    fn bits_eq(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    fn bit_identity_mac() {
        // 涵蓋 tail 邊界(1, 7, 15, 16, 17, 31, 33)與真實手數量級(200, 249)。
        for &n in &[1usize, 7, 15, 16, 17, 31, 33, 64, 200, 249] {
            for &na in &[1usize, 2, 3, 5, 8] {
                let strat = gen(n as u64 * 131 + na as u64, na * n);
                let cfv = gen(n as u64 * 977 + na as u64 + 7, na * n);
                let mut got = vec![0.0f32; n];
                node_cfv_mac(&mut got, &strat, &cfv, na);
                let want = ref_mac(&strat, &cfv, n, na);
                assert!(bits_eq(&got, &want), "MAC bit mismatch n={n} na={na}");
            }
        }
    }

    #[test]
    fn bit_identity_sum() {
        for &n in &[1usize, 7, 15, 16, 17, 31, 33, 64, 200, 249] {
            for &na in &[1usize, 2, 3, 5, 8] {
                let cfv = gen(n as u64 * 613 + na as u64 + 3, na * n);
                let mut got = vec![0.0f32; n];
                node_cfv_sum(&mut got, &cfv, na);
                let want = ref_sum(&cfv, n, na);
                assert!(bits_eq(&got, &want), "SUM bit mismatch n={n} na={na}");
            }
        }
    }

    // 也驗 scalar fallback 與黃金參考一致(非 AVX-512 建置走這條)。
    #[test]
    fn scalar_matches_ref() {
        let n = 200;
        let na = 3;
        let strat = gen(42, na * n);
        let cfv = gen(99, na * n);
        let mut m = vec![0.0f32; n];
        mac_scalar(&mut m, &strat, &cfv, na);
        assert!(bits_eq(&m, &ref_mac(&strat, &cfv, n, na)));
        let mut s = vec![0.0f32; n];
        sum_scalar(&mut s, &cfv, na);
        assert!(bits_eq(&s, &ref_sum(&cfv, n, na)));
    }
}
