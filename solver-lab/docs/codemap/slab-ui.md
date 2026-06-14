# slab-ui — study 前端(風格規格 + 交接文件)模組文件

> 上層導覽:[../../codemap.md](../../codemap.md) | 計畫:[改造計畫/M4.md](../../改造計畫/M4.md) | 前後端介面 = slab-cli JSON 契約,見 [slab-cli.md](./slab-cli.md)。
> 狀態:✅ **真前端已交付(2026-06-12)** —— 實作落在 **`solver-lab/ui/`**(vanilla,`slab serve` 供檔,見 [slab-cli.md §study UI 前端](./slab-cli.md)),**取代原 Tauri+Vue 計畫**;本 crate 的 `design/`(mockup + style-spec)仍為**風格唯一來源**,`src/` 為 M0 佔位 lib。

## 架構

`slab-ui` 是 study(離線研究)消費面的**風格與規格層**:`design/` 定案視覺("felt & brass instrument")與元件↔JSON 綁定;**實際前端 = `solver-lab/ui/`**(index.html/style.css/app.js,token 對齊本 crate style-spec),由 **`slab serve` HTTP bridge** 供檔並接通引擎(取代原 Tauri+Vue/子進程路線 —— 同一 protocol JSON 契約,傳輸層從 stdio 換 HTTP)。

- 本 crate 的**核心價值在 `design/`**(視覺定案 + 前後端綁定規格),不在 `src/`。`src/lib.rs` 是 M0 佔位 lib(僅文件化「Phase 1 旋鈕」),依賴 5 個引擎 crate 但尚無實作。
- **資料流(現行)**:瀏覽器(`ui/`)→ `slab serve`(HTTP:`/api` 同步指令、`/api/solve`/`/api/resolve` 背景解算+`/api/status` 進度、`/api/preflop` 圖表)→ 引擎執行緒(slab-cfr)→ 13×13 手牌矩陣 / 行動樹 / EV·equity 熱圖 / 節點鎖定重解。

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
- ✅ **真前端交付(2026-06-12)**:`solver-lab/ui/` + `slab serve`(vanilla,token 對齊 style-spec;座位圖選位、52 牌 picker、13×13 三檢視、runout 選牌、**節點鎖定/重解**、preflop 9 人桌分頁)。e2e 瀏覽器驗證 + sonnet 審查團 6 項確認問題全修。詳見 [slab-cli.md §study UI 前端](./slab-cli.md) 與 README changelog 2026-06-12。
- ✅ **code-review 健壯化(2026-06-14)**:`ui/app.js` 修 ① **`withNav` 導覽序列化**(`navigate`/`strategy`/`values` 共用伺服端游標 → 所有移動游標的入口〔`gotoHistory`、樹節點展開〕排隊執行,`navGen` 仍讓被取代的舊導覽放棄;杜絕「A 的 node 配 B 的 strategy」競態;prefix 迴圈**不可改 Promise.all**〔並行 fetchMeta 會交錯游標〕)、② **GPU OOM 守門**:估算未就緒(改 spot 後 700ms debounce 視窗 `S.gpuEst=null`)按解算先補同步預估、`free` 改 `!= null` 判定(0=滿載仍警告)、③ **lock editor 全 0% 滑桿** → 拒絕(不寫 `1/na` 均勻鎖,守零欄=解鎖語義)、④ **`cellClick` lock-edit** 改 `data-lab` 定點 class toggle(免重建 169 cell)。詳見 README changelog 2026-06-14。
- ⬜(可選)Tauri 桌面包裝:現行為 localhost 網頁;若要桌面 app 可再以 Tauri 包 `slab serve` + webview。
