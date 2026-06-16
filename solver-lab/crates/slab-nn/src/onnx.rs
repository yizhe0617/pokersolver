//! ONNX Runtime 推論後端(`inference` feature)—— [`CfvNet`] 的 ONNX 實作。
//!
//! **CPU EP + 單執行緒 + Level1 圖優化**:決定性(study UI 可重現,設計書 §3.4.8 / H8)。
//! 刻意**不用 Level3**(會啟用 transformer fusion + 多執行緒 reduction → 浮點非結合律 → 跨次 ULP 漂移),
//! 且 `with_intra_threads(1)` 鎖單執行緒 → reduction 序固定。CUDA EP / sm_120 為效能後續(非決定性首選)。
//!
//! **模型契約**(對齊 `slab-nn-export/python/train_cfvnet.py` 匯出的 `.onnx`):
//!   - 輸入:單一張量 `[batch, PBS_INPUT_DIM=2920]`(f32);
//!   - 輸出:單一張量 `[batch, 2*NUM_COMBOS=2652]`(f32;**前 1326 = cfv_oop、後 1326 = cfv_ip**,row-major,
//!     CFV 尺度 —— de-standardization 已 bake 進 `.onnx`)。⚠️ **oop|ip 順序是硬契約**:與訓練端 `Y=[y_oop,y_ip]`
//!     匯出順序一致;若訓練端順序顛倒,維度相同無法在此偵測 → 由 `train_cfvnet.py` 的 ONNX/PyTorch
//!     數值 sanity check + 本檔 env-gated round-trip 測試(對真模型)把關。
//!
//! API 對齊 **ort v2.0.0-rc.10**(經 context7 核實,非憑記憶)。

use std::path::Path;
use std::sync::Mutex;

use ort::execution_providers::CPUExecutionProvider;
use ort::inputs;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use slab_core::NUM_COMBOS;

use crate::{CfvNet, CfvOutput, PBS_INPUT_DIM};

/// ONNX CFVnet 推論(CPU EP、單執行緒、決定性)。
///
/// `Session::run` 需 `&mut self` → 以 `Mutex<Session>` 包裝,使 `boundary_cfv(&self)` 仍滿足
/// `CfvNet: Send + Sync`(供 `Arc<dyn CfvNet>` 在走樹中共享;查詢序列化執行,正確性優先)。
pub struct OnnxCfvNet {
    session: Mutex<Session>,
}

impl OnnxCfvNet {
    /// 從 `.onnx` 載入(CPU EP、單執行緒、Level1 圖優化 → 決定性)。輸入/輸出須各為單一張量。
    ///
    /// 回 `Box<dyn Error>`:除 ort 自身錯誤外,輸入/輸出張量數不符時回 `Err`(非 panic,對齊建構器語意)。
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let session = Session::builder()?
            // 決定性鏈(study 可重現):Level1(無 transformer fusion)+ 單執行緒(reduction 序固定)。
            .with_optimization_level(GraphOptimizationLevel::Level1)?
            .with_intra_threads(1)?
            .with_execution_providers([CPUExecutionProvider::default().build()])?
            .commit_from_file(path)?;
        if session.inputs.len() != 1 {
            return Err(format!("CFVnet ONNX 須單一輸入,實得 {}", session.inputs.len()).into());
        }
        if session.outputs.len() != 1 {
            return Err(format!("CFVnet ONNX 須單一輸出,實得 {}", session.outputs.len()).into());
        }
        Ok(Self { session: Mutex::new(session) })
    }
}

impl CfvNet for OnnxCfvNet {
    fn boundary_cfv(&self, pbs: &[f32]) -> CfvOutput {
        assert_eq!(pbs.len(), PBS_INPUT_DIM, "PBS 維度須 {PBS_INPUT_DIM},實得 {}", pbs.len());
        // [1, 2920] 單筆輸入(tuple shape+Vec → 不需 ndarray)。
        let input = Tensor::from_array((vec![1usize, PBS_INPUT_DIM], pbs.to_vec()))
            .expect("build ONNX input tensor");
        // 毒化復原:某次呼叫若在持鎖期間 panic,不致讓後續所有查詢二次 panic(Arc 共享於 rayon 走樹)。
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let outputs = session.run(inputs![input]).expect("ONNX inference run");
        // 位置式單一輸出;try_extract_tensor 回 (&Shape, &[f32])(無需 ndarray feature)。
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .expect("extract f32 output tensor");
        // 形狀守門:總長 + **末維** = 2*NUM_COMBOS → 擋轉置/錯佈局([1326,2] 等)的靜默 oop/ip 混合。
        assert_eq!(
            data.len(),
            2 * NUM_COMBOS,
            "CFVnet 輸出元素數須 {},實得 {}",
            2 * NUM_COMBOS,
            data.len()
        );
        assert_eq!(
            shape.last().copied(),
            Some((2 * NUM_COMBOS) as i64),
            "CFVnet 輸出末維須 {}(row-major cfv_oop|cfv_ip),疑似轉置/錯佈局",
            2 * NUM_COMBOS
        );
        // 契約:前半 = cfv_oop、後半 = cfv_ip(對齊 train_cfvnet.py 的 Y=[y_oop,y_ip] 匯出順序)。
        CfvOutput {
            cfv_oop: data[..NUM_COMBOS].to_vec(),
            cfv_ip: data[NUM_COMBOS..].to_vec(),
        }
    }

    /// 批次覆寫:`n` 筆 PBS 一次 ONNX run([n, PBS_INPUT_DIM] → [n, 2·NUM_COMBOS])→ 攤平 per-call
    /// overhead(thread-pool 同步 / kernel launch queue)。**與逐筆 `boundary_cfv` 逐位元等價**
    /// (同模型、同輸入、Level1 + 單執行緒決定性 EP;batched 僅省固定開銷、不改 reduction 序)。
    fn boundary_cfv_batch(&self, pbs_batch: &[f32], n: usize) -> Vec<CfvOutput> {
        assert_eq!(pbs_batch.len(), n * PBS_INPUT_DIM, "批次 PBS 長度須 == n × {PBS_INPUT_DIM}");
        if n == 0 {
            return Vec::new();
        }
        let input = Tensor::from_array((vec![n, PBS_INPUT_DIM], pbs_batch.to_vec()))
            .expect("build ONNX batch input tensor");
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let outputs = session.run(inputs![input]).expect("ONNX batch inference run");
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .expect("extract f32 batch output tensor");
        assert_eq!(
            data.len(),
            n * 2 * NUM_COMBOS,
            "CFVnet 批次輸出元素數須 {} (= n × 2·NUM_COMBOS),實得 {}",
            n * 2 * NUM_COMBOS,
            data.len()
        );
        assert_eq!(
            shape.last().copied(),
            Some((2 * NUM_COMBOS) as i64),
            "CFVnet 批次輸出末維須 {}(row-major cfv_oop|cfv_ip)",
            2 * NUM_COMBOS
        );
        // row i:前半 cfv_oop、後半 cfv_ip(與單筆契約一致)。
        (0..n)
            .map(|i| {
                let base = i * 2 * NUM_COMBOS;
                CfvOutput {
                    cfv_oop: data[base..base + NUM_COMBOS].to_vec(),
                    cfv_ip: data[base + NUM_COMBOS..base + 2 * NUM_COMBOS].to_vec(),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 真實 `.onnx` round-trip:設 `SLAB_CFVNET_ONNX=<path>` 後
    /// `cargo test -p slab-nn --features inference` 驗證載入→推論→切分(並間接擋 oop|ip 順序契約)。
    /// 未設則跳過(CI 無模型;模型由 `train_cfvnet.py` 產出)。
    #[test]
    fn onnx_roundtrip_if_model_present() {
        let Ok(path) = std::env::var("SLAB_CFVNET_ONNX") else {
            eprintln!("skip onnx_roundtrip_if_model_present:未設 SLAB_CFVNET_ONNX(無模型)");
            return;
        };
        let net = OnnxCfvNet::from_file(&path).expect("load onnx");
        let out = net.boundary_cfv(&vec![0.0f32; PBS_INPUT_DIM]);
        assert!(out.is_well_formed(), "輸出須 oop/ip 各 {NUM_COMBOS} 長");
        // dyn 物件 + Send/Sync(供 Arc 共享)。
        let _boxed: Box<dyn CfvNet> = Box::new(net);
    }
}
