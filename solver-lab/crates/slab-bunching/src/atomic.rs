//! `atomic` — lock-free f32/f64 原子(以 CAS-loop 實作 `add`)。
//!
//! 📌 near-verbatim port from postflop-solver `src/atomic_float.rs`(AGPL 衍生;見 `NOTICES.md`)。
//! 用於 bunching 三相的平行累加(phase 2 的 `sum[]` 為 `Vec<AtomicF64>`、phase 3 的 `result` 為
//! `Vec<AtomicF32>`)。`Relaxed` ordering 正確:累加都在「單一 phase 內」、phase 邊界由 fork-join
//! 屏障同步;M2-A 1-fold 雖為單執行緒,仍保留原子型別以對齊 oracle 並為多 fold(rayon)預留。

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// 以位元表示存放 f32 的原子(`store`/`load`;bunching result 用,單寫不需 add)。
pub(crate) struct AtomicF32(AtomicU32);

/// 以位元表示存放 f64 的原子(含 CAS-loop `add`;bunching sum 平行累加用)。
/// **M2-A 3-4 fold 平行路徑**(combine_par / phase2_par)的 joint / sum 表型別;1-2 fold 仍用普通 `Vec<f64>`。
pub(crate) struct AtomicF64(AtomicU64);

impl AtomicF32 {
    #[inline]
    pub(crate) fn new(v: f32) -> Self {
        Self(AtomicU32::new(v.to_bits()))
    }
    #[inline]
    pub(crate) fn load(&self) -> f32 {
        f32::from_bits(self.0.load(Relaxed))
    }
    #[inline]
    pub(crate) fn store(&self, v: f32) {
        self.0.store(v.to_bits(), Relaxed);
    }
}

impl AtomicF64 {
    #[inline]
    pub(crate) fn new(v: f64) -> Self {
        Self(AtomicU64::new(v.to_bits()))
    }
    #[inline]
    pub(crate) fn load(&self) -> f64 {
        f64::from_bits(self.0.load(Relaxed))
    }
    #[allow(dead_code)] // API 完整性 + 單元測試用;3-4 fold 平行路徑只用 new/load/add
    #[inline]
    pub(crate) fn store(&self, v: f64) {
        self.0.store(v.to_bits(), Relaxed);
    }
    /// 原子加(compare-exchange loop;f64 無原生 fetch_add)。📌 atomic_float.rs:40-44
    #[inline]
    pub(crate) fn add(&self, v: f64) {
        let _ = self
            .0
            .fetch_update(Relaxed, Relaxed, |u| Some((f64::from_bits(u) + v).to_bits()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn f64_store_load_roundtrip() {
        let a = AtomicF64::new(0.0);
        a.store(-3.5);
        assert_eq!(a.load(), -3.5);
        a.add(1.25);
        assert_eq!(a.load(), -2.25);
    }

    #[test]
    fn f32_store_load() {
        let a = AtomicF32::new(1.0);
        assert_eq!(a.load(), 1.0);
        a.store(990.0);
        assert_eq!(a.load(), 990.0);
    }

    // 並發 add:N 執行緒各 add 1.0 共 M 次 → 總和 = N*M(驗 CAS-loop 不丟更新)。
    #[test]
    fn f64_concurrent_add_is_exact() {
        const N: usize = 8;
        const M: usize = 50_000;
        let a = Arc::new(AtomicF64::new(0.0));
        let handles: Vec<_> = (0..N)
            .map(|_| {
                let a = Arc::clone(&a);
                std::thread::spawn(move || {
                    for _ in 0..M {
                        a.add(1.0);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(a.load(), (N * M) as f64);
    }
}
