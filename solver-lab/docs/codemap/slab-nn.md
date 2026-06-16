# slab-nn — Tier B CFVnet 推論介面 + PBS 特徵化

> 上層導覽:[../../codemap.md](../../codemap.md) | 設計層:[TierB-CFVnet-架構設計.md](../TierB-CFVnet-架構設計.md)(draft-0.5)
> 狀態:🟢 **M-B1 起步**。Tier B 研究線的資料契約地基(純 Rust,無 ort/Python)。
> 🔒 **隔離**:只依賴 `slab-core`;**不在 workspace `default-members`** → bare `cargo build` / `cargo test` 不編此 crate(僅 `-p slab-nn` 或 `--workspace`)。

---

## 架構

**職責**:提供 Tier B(DDLS + CFVnet)的兩個與後端無關的基礎件 —— ① **PBS 特徵向量化**(把 public belief state 編成 NN 的硬輸入契約)② **`CfvNet` 推論介面 trait**(DDLS 在子博弈截斷邊界查詢邊界 CFV)。**不含** NN 訓練(PyTorch,離線)、不含推論後端實作(ONNX/`ort`,後續 `inference` feature)、不含資料產線(`slab-nn-export`,需 slab-cfr,後續)。

**設計要點**:
- **只依賴 slab-core**:`pbs_features` 吃 slab-core 型別(`Range::raw_data()` 的 reach 切片、`Card`、`Street`、`pot/stack`),不綁 `SlabGame` / `SpotConfig` → 訓練端(離線)與推論端(DDLS,在 slab-cfr 內)皆可復用同一向量器(避免兩處 schema 漂移,正是設計書 H7 的教訓)。
- **PBS 為硬契約**:`pbs_features` 是 NN input 層 / exporter / ONNX 介面的**唯一真實來源**;區段偏移以 `const` 表達,並有**編譯期 `assert`** 自證各區段加總 == `PBS_INPUT_DIM`(任一偏移改動而忘記同步即編譯失敗)。
- **`CfvNet` 輸出語義(gate B 契約)**:`CfvOutput` = 兩玩家 chance-summed per-hand CFV(pot-normalised,已含 cf 除數與下一張牌期望)→ DDLS 呼叫端**直接寫入、不再乘除 cf 或求和**。
- **`Send + Sync`**:`CfvNet` 供 `Arc<dyn CfvNet>` 在 rayon 走樹中共享(FFI 執行緒安全另由後端保證)。

**資料流**:
```
（訓練）solved subgame root → expected_value_per_hand(0/1) ÷pot → Y_oop/Y_ip
        Range::raw_data()/board/pot/stack → pbs_features → X(2920)        ┐
                                                                          ├→ .h5（slab-nn-export，未來）
（推論）DDLS 邊界 PBS → pbs_features → CfvNet::boundary_cfv → CfvOutput → 寫入 result（不再乘除 cf）
```

---

## 模塊(`crates/slab-nn/src/`)

| 檔案 | 公開 API | 說明 |
|------|---------|------|
| **lib.rs** | `CfvNet`(trait:`boundary_cfv`/`input_dim`)、`CfvOutput{cfv_oop,cfv_ip}`、`is_well_formed`;re-export `pbs::*` | crate 入口。`CfvNet` = 後端無關推論介面;`CfvOutput` = 兩玩家 1326-pad chance-summed CFV。含 2 測試(`CfvOutput` well-formed、mock `ZeroNet` 證 trait 可實作 + `Box<dyn CfvNet>`)。 |
| **pbs.rs** | `PBS_INPUT_DIM=2920`、`PbsInput<'a>`、`pbs_features(&PbsInput)->Vec<f32>` | **2920 維 PBS 特徵向量器**(硬契約)。layout:r_oop[1326] + r_ip[1326] + board[5×52=260] + street[3] + position[2] + pot_fraction[1] + spr[1] + rake_rate[1]。區段偏移 `const` + 編譯期加總 assert。pot=0 退化回 0(避免除零)。含 5 測試(維度/區段和、flop layout 逐欄、river+rake、決定性、長度錯 panic)。 |

> 變更同步:本檔在 slab-nn 公開 API 異動時更新;對應 changelog 見 [README.md](../../README.md)。**下一步(M-B1)**:`slab-nn-export`(資料產線:solved subgame root → (X,Y) → .h5)+ PyTorch 訓練 + `ort` 推論後端(`inference` feature;sm_120 可能需 source-build)+ RMSE≤0.5% pot 的 go/no-go 驗收。
