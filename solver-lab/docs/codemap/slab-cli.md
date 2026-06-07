# slab-cli — live 介面(stdio/JSON)模組文件

> 上層導覽:[../../codemap.md](../../codemap.md) | 計畫:[改造計畫/M4.md](../../改造計畫/M4.md) | 協定/風格交付詳見本檔 §模塊。
> 狀態:**M4-A 完成**(JSON 資料契約 + 常駐重用 + 子進程 gate)。

## 架構

`slab-cli`(binary 名 **`slab`**)是引擎的**進程邊界**消費面:消費端(study UI 前端 / pokersolver live)以**子進程 + 逐行 JSON**(stdin→stdout)驅動,**常駐重用**單一已解引擎(solve 一次,後續 navigate/strategy/values 重用)。

- 🔒 **隔離鐵律**:只依賴 `slab-*`(slab-core/cfr/tree/bunching/equity)+ serde/serde_json;**不** import pokersolver/TexasSolver,也不被其 import。是否接回由 pokersolver 那側決定(進程邊界,不在本資料夾)。
- **資料流**:stdin JSON request → `protocol::handle` 驅動 `slab-cfr` 引擎 → stdout JSON response(`{"ok":true,"result":...}` / `{"ok":false,"error":...}`)。
- **協定(`"cmd"` 標籤分派)**:`ping` / `solve`(SpotConfig→建樹+解+finalize)/ `navigate`(history→apply_history)/ `reset` / `node` / `strategy`(行動方平均策略 grid)/ `values`(逐手 EV+equity)。
- **韌性**:每指令以 `catch_unwind`(AssertUnwindSafe;SlabGame 含 UnsafeCell)包裹 → 單一指令 panic(非法導覽 / M4-3b 未實作路徑)回 error 而非殺掉常駐服務;panic 訊息走 stderr 不污染 stdout JSON。

## 模塊(`crates/slab-cli/`)

| 檔案 | 公開 API / 內容 | 說明 |
|------|----------------|------|
| **src/main.rs** | `fn main`(stdin 逐行迴圈) | 常駐引擎 `Option<SlabGame>`;讀一行 JSON → `serde_json::from_str::<Request>` → `catch_unwind(handle)` → 寫一行 JSON response。`quit`/`exit`/EOF 結束。 |
| **src/protocol.rs** | `Request`(serde 內部標籤 enum)、`SpotConfig`、`SolveResult`/`NodeInfo`/`StrategyResult`/`ValuesResult`/`ActionJson`/`HandJson`(Serialize)、`parse_card`/`card_to_string`、`handle(&mut Option<SlabGame>, Request)` | JSON 資料契約 + 牌/手牌字串轉換(`rank_from_char`/`suit_from_char`/`parse_flop`/`hand_label`→ "AA"/"AKs"/"AKo")+ `build_game`(SpotConfig→CardConfig/TreeConfig/ActionTree/SlabGame,含 bunching/compression)+ 指令分派。`current_player` 0=OOP/1=IP/−1=終端·機會;`strategy` row-major `[action][hand]`;`values` 逐手 ev(籌碼絕對值)/equity(0..1)+ 手牌清單(label 供 13×13 grid 聚合)。 |
| **tests/driver.rs** | `driver_e2_river_oracle_roundtrip` / `driver_error_handling` | **M4-A 驗收**:模擬 pokersolver,以子進程啟動 `slab`,送 E2 river spot 的 solve+navigate+values JSON,對逐位元驗證過的 oracle 解(exploitability 0.003013 / EV_OOP −7.226583 / 167·246 手 / root [Check,Bet120,AllIn900])核對;error 處理測試證明錯誤指令不殺服務。**全程不 import pokersolver** = 隔離鐵律驗證。 |

**驗收**:`cargo test -p slab-cli` = 4 單元(parse_card 往返 / flop / label / request 解析)+ **2 子進程 driver gate**(E2 oracle 往返 + error 處理)全綠。

## 風格交付(study UI,M4-B 前置)

`crates/slab-ui/design/`(風格規格,詳細前端由別人實作):
- **mockup.html** — 高質感靜態 mockup,美學 **"felt & brass instrument"**(撲克氈黑 + 黃銅金 + 13×13 策略矩陣為主角;Bricolage Grotesque + IBM Plex Mono);Strategy/EV/Equity 三視圖切換、選格 → 右欄逐手 detail。預覽:`python -m http.server --directory crates/slab-ui/design` 後開 mockup.html。
- **style-spec.md** — 設計 token / 字體 / 動作色盤 / 元件 ↔ **slab-cli JSON 資料綁定**對照表(接口↔風格的橋)。
- **M4B-前端交接.md**(`crates/slab-ui/`)— 外部開發者入口:工作清單 T1–T11 + 後端鐵律 + 前後端介面(= 本 slab-cli JSON 契約)。

> slab-ui crate 完整導覽見 [slab-ui.md](./slab-ui.md)。

## 待補(下里程碑)

- **M4-B**:把 mockup 風格搬到 **Tauri + Vue** app(裝前端工具鏈;Tauri command ↔ slab-cli JSON 或直呼 slab-cfr)。
- **M4-A 強化**(視需求):per-street 不同 bet sizes、序列化存/載解、串流進度回報(solve 中途 exploitability)。
- 機會節點 EV(後端 `cfvalues_chance`,M4)/ bunching 導覽穿過發牌(M4-3b)→ UI 對 `is_chance` 應顯示「發牌/選代表牌」而非 EV grid。

> 變更同步:協定欄位異動須同步本檔 §模塊 + style-spec.md 的綁定表;changelog 見 [README.md](../../README.md)。
