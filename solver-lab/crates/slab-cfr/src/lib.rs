//! `slab-cfr` — 引擎核心:**DCFR+** 主迴圈。
//!
//! 拍板 Q23 = **DCFR+**(通用最快、Supremus 實證、精確全樹更新、無採樣噪音)。
//! infoset/regret/strategy 以 int16 儲存(L1,`slab_core::QuantScale`);同構合併(L1)
//! 在送 GPU 前由 CPU 做。折扣/遺憾匹配規則設計成可換 trait(日後 PCFR+/MCCFVFP)。
//! 詳見 `Phase1-架構設計書.md` §4.3。
//!
//! 狀態:**M0 空殼**,實作於 M1。
