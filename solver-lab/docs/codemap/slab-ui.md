# slab-ui — study 前端(Tauri + Vue,自有風格)模組文件

> 上層導覽:[../../codemap.md](../../codemap.md) | 計畫:[改造計畫/M4.md](../../改造計畫/M4.md) | 前後端介面 = slab-cli JSON 契約,見 [slab-cli.md](./slab-cli.md)。
> 狀態:🟡 **M4-B 風格交付完成**(視覺定案 + 元件↔JSON 綁定);**Rust src 為 M0 佔位 lib**;Tauri + Vue app(含 node/npm scaffold)由**外部開發者**做。

## 架構

`slab-ui` 是引擎的 **study(離線研究)消費面**:一個 Tauri + Vue 桌面 app,承 Desktop Postflop / GTO Wizard 風格但自有美學。它**不直接呼叫引擎 Rust API**,而是透過 **slab-cli 的子進程 + 逐行 JSON 契約**驅動已解引擎(與 live 消費面 pokersolver 共用同一介面)。

- 本 crate 目前的**核心價值在 `design/`**(視覺定案 + 前後端綁定規格),不在 `src/`。`src/lib.rs` 是 M0 佔位 lib(僅文件化「Phase 1 旋鈕」:DCFR+ 迭代/accuracy、raise-cap、bunching 開關、GPU/CPU 後端切換),依賴 5 個引擎 crate 但尚無實作。
- **資料流**:Vue 前端 → Tauri 指令 → spawn `slab`(slab-cli)子進程 → 逐行 JSON(`solve`/`navigate`/`strategy`/`values`)→ 渲染 13×13 手牌矩陣 / 動作樹 / EV·equity 熱圖。

## 貢獻邊界(前端 vs 後端)

- **前端區(可自由改)= 本 crate `slab-ui/`**:詳細前端(Vue 元件、Tauri scaffold、互動)由外部開發者實作;工作清單見 [M4B-前端交接.md](../../crates/slab-ui/M4B-前端交接.md)(T1–T11)。
- **唯一介面 = slab-cli JSON 契約**(視為不可變 API):前端只透過此契約取資料,不繞過去碰引擎內部。
- **後端鐵律**:`slab-core/eval/tree/bunching/equity/cfr` + 接口 `slab-cli` 為鎖定後端,前端**不得**要求改後端來遷就 UI;後端任何改動須走「對 oracle 移植 → 數值 gate → 對抗式驗證 → 0 warning」最嚴謹流程(見 [M4B-前端交接.md](../../crates/slab-ui/M4B-前端交接.md) §後端鐵律)。

## 檔案/模塊

| 檔案 | 角色 |
|------|------|
| `Cargo.toml` | M0 佔位:依賴 slab-core/tree/bunching/cfr/equity(預留前端共用引擎 library;Tauri/serde deps 待 M4 加) |
| `src/lib.rs` | M0 佔位 lib(僅 doc-comment 列 Phase 1 旋鈕);實際 Tauri scaffold 延 M4 |
| `design/mockup.html` | **風格定案**:單頁高質感靜態 mockup（'felt & brass instrument' 美學;13×13 矩陣 + spot 面板 + 動作樹/board + 解算器旋鈕） |
| `design/style-spec.md` | **風格規格**:色票/字體/間距 + **元件 ↔ slab-cli JSON 欄位綁定表**(前端照表接資料) |
| `M4B-前端交接.md` | **交接文件**:工作清單 T1–T11 + 後端鐵律 + 前後端介面說明(外部開發者入口) |

## 狀態與後續

- ✅ **M4-B 風格交付**:mockup + style-spec + 交接文件齊備(frontend-design 技能產出,預覽驗證無 console 錯誤)。
- ⬜ **Tauri + Vue app**:由外部開發者依交接文件實作(需 node/npm 工具鏈);非本資料夾後端工作。
