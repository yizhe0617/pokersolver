# slab-nn — Tier B CFVnet 推論介面 + PBS 特徵化 + ort 後端

> 上層導覽:[../../codemap.md](../../codemap.md) | 設計層:[TierB-CFVnet-架構設計.md](../TierB-CFVnet-架構設計.md)(draft-0.5)
> 狀態:🟢 **M-B1**。資料契約地基(`pbs` / `CfvNet`,純 Rust)+ **ort ONNX 推論後端**(opt-in `inference` feature)。
> 🔒 **隔離**:**不在 workspace `default-members`** → bare `cargo build` / `cargo test` 不編此 crate(僅 `-p slab-nn` 或 `--workspace`)。**`inference` feature 預設 off** → 不編 ort、本 crate 仍**只依賴 slab-core**;`--features inference` 才拉 `ort`(預設 download-binary = 預編譯 CPU ONNX Runtime)。

---

## 架構

**職責**:Tier B(DDLS + CFVnet)的後端無關基礎件 + ONNX 推論後端 —— ① **PBS 特徵向量化**(把 public belief state 編成 NN 硬輸入契約)② **`CfvNet` 推論介面 trait**(DDLS 在子博弈截斷邊界查詢邊界 CFV)③ **`OnnxCfvNet`**(`inference` feature:`CfvNet` 的 ONNX/`ort` 實作,CPU EP)。**不含** NN 訓練(PyTorch,離線,見 [slab-nn-export/python/train_cfvnet.py](../../crates/slab-nn-export/python/train_cfvnet.py))、不含資料產線(`slab-nn-export`,需 slab-cfr)。

**設計要點**:
- **只依賴 slab-core(預設)**:`pbs_features` 吃 slab-core 型別(reach 切片、`Card`、`Street`、`pot/stack`),不綁 `SlabGame` / `SpotConfig` → 訓練端(離線)與推論端(DDLS,在 slab-cfr 內)皆可復用同一向量器(避免兩處 schema 漂移,設計書 H7 教訓)。`inference` feature 才額外引 `ort`。
- **PBS 為硬契約**:`pbs_features` 是 NN input 層 / exporter / ONNX 介面的**唯一真實來源**;區段偏移以 `const` 表達 + **編譯期 `assert`** 自證各區段加總 == `PBS_INPUT_DIM`。
- **`CfvNet` 輸出語義(gate B 契約)**:`CfvOutput` = 兩玩家 chance-summed per-hand CFV(pot-normalised,已含 cf 除數與下一張牌期望)→ DDLS 呼叫端**直接寫入、不再乘除 cf 或求和**。
- **`OnnxCfvNet` 決定性**:CPU EP(免 sm_120 source-build,study UI 可重現,§3.4.8);`Mutex<Session>` 包(`run` 需 `&mut`)→ `boundary_cfv(&self)` 仍滿足 `CfvNet: Send + Sync`(`Arc<dyn CfvNet>` 共享)。
- **模型 I/O 契約**:輸入 `[batch, 2920]`、輸出 `[batch, 2652]`(前 1326=cfv_oop、後 1326=cfv_ip,**CFV 尺度** —— de-standardization 已 bake 進 `.onnx`,與 `train_cfvnet.py` 匯出順序一致)。

**資料流**:
```
（訓練,離線 Python）solved root → expected_value_per_hand(0/1) ÷pot → Y(2652)；pbs_features → X(2920)
        → slab-nn-export .bin/.json → train_cfvnet.py → .onnx（含 de-standardization）
（推論,Rust）DDLS 邊界 PBS → pbs_features → OnnxCfvNet::boundary_cfv（ort CPU EP）→ CfvOutput → 寫入 result（不再乘除 cf）
```

---

## 模塊(`crates/slab-nn/src/`)

| 檔案 | 公開 API | 說明 |
|------|---------|------|
| **lib.rs** | `CfvNet`(trait:`boundary_cfv`/`input_dim`/**`boundary_cfv_batch`**〔預設逐筆呼叫 boundary_cfv;後端可覆寫批次,DDLS chance fanout 用〕)、`CfvOutput{cfv_oop,cfv_ip}`、`is_well_formed`;re-export `pbs::*`;`#[cfg(inference)] OnnxCfvNet` | crate 入口。`CfvNet` = 後端無關推論介面;`CfvOutput` = 兩玩家 1326-pad chance-summed CFV。`OnnxCfvNet` 覆寫 `boundary_cfv_batch` 為單次 `[n,2920]` ONNX run(與逐筆逐位元等價,TB-2 ~7.3×)。含 2 測試(well-formed、mock `ZeroNet` + `Box<dyn CfvNet>`)。 |
| **pbs.rs** | `PBS_INPUT_DIM=2920`、`PbsInput<'a>`、`pbs_features(&PbsInput)->Vec<f32>` | **2920 維 PBS 特徵向量器**(硬契約)。layout:r_oop[1326]+r_ip[1326]+board[5×52]+street[3]+position[2]+pot_frac+spr+rake。`const` 偏移 + 編譯期加總 assert。含 5 測試。 |
| **onnx.rs** 🔌 | `#[cfg(feature="inference")] OnnxCfvNet`、`OnnxCfvNet::from_file` | **ort ONNX 推論後端**(CPU EP)。`from_file`:`Session::builder().with_execution_providers([CPU]).commit_from_file`;`boundary_cfv`:`Tensor::from_array((shape,vec))`→`run(inputs![])`→`outputs[0].try_extract_tensor::<f32>()`→切 oop/ip。API 對齊 ort v2.0.0-rc.10(context7 核實);`cargo build --features inference` 編譯通過 = API 落地。含 env-gated round-trip 測試(`SLAB_CFVNET_ONNX`,無模型則跳過)。 |

> 變更同步:本檔在 slab-nn 公開 API 異動時更新;對應 changelog 見 [README.md](../../README.md)。`slab-nn-export`(資料產線+取樣器+10000 樣本訓練集)、`train_cfvnet.py`(訓練骨架)、`OnnxCfvNet`(ort CPU 後端)**皆已建**。**go/no-go 裁決 = exploitability-based(TB-2),非裸 RMSE**。**剩餘下一步(需使用者 Python/CUDA 環境)**:① 跑 `train_cfvnet.py` 產 `.onnx`、② 用真模型驗 `OnnxCfvNet` round-trip(`SLAB_CFVNET_ONNX`)、③ 把 `OnnxCfvNet` 接進 slab-cfr 的 DDLS 走樹邊界、④ TB-2 可剝削度 go/no-go;(CUDA EP / sm_120 source-build 為效能後續)。
