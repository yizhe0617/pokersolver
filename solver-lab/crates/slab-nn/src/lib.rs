//! `slab-nn` — Tier B CFVnet 推論介面與 PBS 特徵化。
//!
//! 🔒 隔離鐵律:只依賴 `slab-core`(零賽局樹 / 求解器依賴 → 可被任何 Tier B 端復用);
//! **不在 workspace `default-members`** → bare `cargo build` / `cargo test` 不編此 crate
//! (僅 `-p slab-nn` 或 `--workspace` 才編;見 workspace `Cargo.toml`)。
//!
//! 狀態:**M-B1 起步** —— PBS 特徵向量器([`pbs`])+ [`CfvNet`] 推論介面(後端無關;
//! ONNX/`ort` 後端為後續 `inference` feature)。設計見 `docs/TierB-CFVnet-架構設計.md`(draft-0.5)。

pub mod pbs;

// ONNX/`ort` 推論後端:opt-in `inference` feature(預設 off → 本 crate 仍只依賴 slab-core)。
#[cfg(feature = "inference")]
pub mod onnx;
#[cfg(feature = "inference")]
pub use onnx::OnnxCfvNet;

pub use pbs::{pbs_features, PbsInput, PBS_INPUT_DIM};
use slab_core::NUM_COMBOS;

/// CFVnet 邊界查詢輸出:兩玩家的 **chance-summed per-hand CFV(pot-normalised)**。
///
/// gate B 契約(見設計書 §3.2.2):輸出已含 cf 除數與下一張牌期望 → DDLS 呼叫端**直接寫入
/// `result`,不再乘除 cf 或對子節點求和**。各向量長度 = [`NUM_COMBOS`](1326,pad;有效手
/// 由 board-conditioned 對應 / validity_mask 處理)。
#[derive(Debug, Clone)]
pub struct CfvOutput {
    pub cfv_oop: Vec<f32>,
    pub cfv_ip: Vec<f32>,
}

impl CfvOutput {
    /// 兩玩家輸出皆為 `NUM_COMBOS`(1326,pad)長。
    pub fn is_well_formed(&self) -> bool {
        self.cfv_oop.len() == NUM_COMBOS && self.cfv_ip.len() == NUM_COMBOS
    }
}

/// CFVnet 推論介面(後端無關):DDLS 在子博弈截斷邊界以 PBS 特徵查詢邊界 CFV。
///
/// 實作:M-B1 的 ONNX/`ort` 後端(後續 `inference` feature);測試 / mock 期可用簡易實作。
/// `Send + Sync` 以供 `Arc<dyn CfvNet>` 在 rayon 走樹中共享(FFI 執行緒安全另由後端保證,見設計書 §6)。
pub trait CfvNet: Send + Sync {
    /// 邊界 CFV 查詢。`pbs` 長度須為 [`PBS_INPUT_DIM`]。
    fn boundary_cfv(&self, pbs: &[f32]) -> CfvOutput;

    /// 期望輸入維度(預設 = [`PBS_INPUT_DIM`];實作覆寫時須與訓練 schema 一致)。
    fn input_dim(&self) -> usize {
        PBS_INPUT_DIM
    }

    /// **批次邊界查詢**:`pbs_batch` = `n` 筆連續排列的 PBS(`n × PBS_INPUT_DIM` f32),回 `n` 個
    /// [`CfvOutput`](序與輸入一致)。**預設逐筆呼叫 [`boundary_cfv`](Self::boundary_cfv)**(語義等價、
    /// 供 mock / CPU 後端);GPU/ONNX 後端可覆寫為單次 batched run 攤平 per-call overhead
    /// (DDLS chance fanout 一個 river chance 節點的所有 river-root 邊界批次成一次推論)。
    /// **數值須與逐筆呼叫逐位元等價**(同模型、同輸入、決定性 EP)→ 批次化不改 TB-1/TB-2 結果。
    fn boundary_cfv_batch(&self, pbs_batch: &[f32], n: usize) -> Vec<CfvOutput> {
        debug_assert_eq!(pbs_batch.len(), n * PBS_INPUT_DIM, "批次 PBS 長度須 == n × PBS_INPUT_DIM");
        (0..n)
            .map(|i| self.boundary_cfv(&pbs_batch[i * PBS_INPUT_DIM..(i + 1) * PBS_INPUT_DIM]))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cfv_output_well_formed() {
        let ok = CfvOutput { cfv_oop: vec![0.0; NUM_COMBOS], cfv_ip: vec![0.0; NUM_COMBOS] };
        assert!(ok.is_well_formed());
        let bad = CfvOutput { cfv_oop: vec![0.0; 10], cfv_ip: vec![0.0; NUM_COMBOS] };
        assert!(!bad.is_well_formed());
    }

    /// mock 實作證 `CfvNet` trait 可被實作(回 pot-normalised 全 0)。
    struct ZeroNet;
    impl CfvNet for ZeroNet {
        fn boundary_cfv(&self, _pbs: &[f32]) -> CfvOutput {
            CfvOutput { cfv_oop: vec![0.0; NUM_COMBOS], cfv_ip: vec![0.0; NUM_COMBOS] }
        }
    }

    #[test]
    fn mock_cfvnet_is_implementable() {
        let net = ZeroNet;
        assert_eq!(net.input_dim(), PBS_INPUT_DIM);
        let out = net.boundary_cfv(&vec![0.0; PBS_INPUT_DIM]);
        assert!(out.is_well_formed());
        // dyn 物件 + Send/Sync(供 Arc 共享)。
        let _boxed: Box<dyn CfvNet> = Box::new(ZeroNet);
    }
}
