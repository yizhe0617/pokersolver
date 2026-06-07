# slab-cli — live 介面(stdio/JSON)模組文件

> 上層導覽:[../../codemap.md](../../codemap.md) | 計畫:[改造計畫/M4.md](../../改造計畫/M4.md) | 協定/風格交付詳見本檔 §模塊。
> 狀態:**M4-A 完成**(JSON 資料契約 + 常駐重用 + 子進程 gate)。

## 架構

`slab-cli`(binary 名 **`slab`**)是引擎的**進程邊界**消費面:消費端(study UI 前端 / pokersolver live)以**子進程 + 逐行 JSON**(stdin→stdout)驅動,**常駐重用**單一已解引擎(solve 一次,後續 navigate/strategy/values 重用)。

- 🔒 **隔離鐵律**:只依賴 `slab-*`(slab-core/cfr/tree/bunching/equity)+ serde/serde_json;**不** import pokersolver/TexasSolver,也不被其 import。是否接回由 pokersolver 那側決定(進程邊界,不在本資料夾)。
- **資料流**:stdin JSON request → `protocol::handle` 驅動 `slab-cfr` 引擎 → stdout JSON response(`{"ok":true,"result":...}` / `{"ok":false,"error":...}`)。
- **協定(`"cmd"` 標籤分派)**:`ping` / `solve`(SpotConfig→建樹+解+finalize)/ `navigate`(history→apply_history)/ `reset` / `node` / `strategy`(行動方平均策略 grid)/ `values`(逐手 EV+equity)/ **`build`**(解庫:解 spot + 序列化方案寫檔)/ **`lookup`**(解庫:載方案檔成常駐 state → navigate/strategy/values 重用,無需重解)。
- **解庫(lib-build)`solution_store` 模組**:自有 compact 二進位 `[magic][u32 json_len][json(SpotConfig)][u32 blob_len][blob]`(header=spot → `build_game` 決定性重建樹,不存樹結構)。**兩格式 magic 自描述**:`SLABSOL1`=f32 raw 累積策略(`SlabGame::strategy_blob()`,查表端正規化一次 → 與重解**逐位元相同**);**`SLABSOI1`=int16 正規化機率定點**(`round(p·32767)`,blob **減半**;`SlabGame::normalized_strategy_blob()`→`serialize_solution_i16`;查表端反量化〔`q as f32`〕+ 注回 + 再正規化還原機率,容差 ~1e-4)。`solve_spot`(校準迭代 ~200,收斂曲線:200 達 0.10% pot)/`serialize_solution`/`serialize_solution_i16`/`normalize_blob_for_spot`(raw→正規化,CPU/GPU blob 皆可)/`deserialize_solution`(magic 分流兩格式)/`load_solution_game`(非壓縮重建+`load_strategy_blob` 注入)。gate `solution_store_roundtrip_reproduces_solve`(CPU:解→存→載→blob 逐位元同+game value 重現)、`solution_store_i16_roundtrip_within_tolerance`(blob 512→256 B 恰減半、root maxdiff 3.07e-6、EV 同)。
- **解庫(lib-build)批次驅動 `lib_build` 模組**:`build_library(out, spots, opts: BuildOpts, solve_closure)`(**後端可插**:CPU `solution_store::solve_spot` / GPU `SlabGame::solve_gpu_blob`〔gpu feature;寬範圍 >700 手自動 fp16〕→ 求解與管線解耦)→ 每 spot 寫 `spot_NNNN.slabsol` + `index.json`(`LibIndex`/`LibEntry`:spot 摘要 + `spot_key` 決定性鍵)。**`BuildOpts{compress_i16, resume}`**:`compress_i16`=int16 格式(blob 減半);**`resume`=既有方案檔若 deserialize 成功、spot key 相符**且格式(`is_i16_format` magic)與請求一致**則跳過重解**(中斷大庫建構可直接續跑;expl 記 NaN;格式不符 → 重解覆寫避免混格式)。**`LibIndex` 大庫 O(1) 查表**:`key_index`(spot key→idx)/`flop_index`(canonical flop→idxs)為 in-memory map(`#[serde(skip)]`,`index.json` 仍人類可讀;`open_library`/`LibIndex::new` 後 `rebuild_maps` 重建)→ `lookup(key)`/`entries_for_flop(flop)` O(1)(map 未建〔手動構造〕→ 線性 fallback);`load_entry`(重建可導覽 game)。**CLI 子命令**(非 stdio,main.rs 開頭分派;`--i16`/`--resume` 任意位置旗標)**`slab build-lib <spec.json> <out_dir> [--i16] [--resume]`**(SpotConfig 陣列 → 批次建庫;`--features gpu`=GPU 後端〔`solve_one` cfg 切〕、否則 CPU)/ **`slab lookup-lib <out_dir> <key>`**(開庫查表載回印 EV)/ **`slab build-flop-lib <template.json> <out_dir> [--i16] [--resume]`**(模板 → 1755 canonical flops → 完整 flop 解庫)。**canonical-flop 列舉**:`canonical_flop`(24 花色排列 → lex-min card-index 三元組 = suit-同構代表)/`enumerate_canonical_flops`(C(52,3) 去重 → **1755**)/`canonical_flop_spots(template)`(複製模板 + flop 字串覆蓋)。gate `lib_build_roundtrip_two_spots`(CPU:2-spot 建庫+索引+查表 → game value 對齊重解)、`canonical_flops_count_is_1755`(數=1755+冪等+覆蓋完整)、`canonical_flop_spots_generates_1755_distinct`、`lib_index_hashmap_lookup`(O(1) map 命中/未命中/flop 多候選/線性 fallback)、`lib_build_resume_skips_existing`(首建 2 解→resume 重用 2/2→刪一檔只解 1→非 resume 全解)。
- **解庫 非-canonical flop 花色置換 `lib_suitmap` 模組**:完整 flop 庫只存 1755 canonical(**範圍須花色對稱**),任意 flop 的解 = 其 canonical 解經全域花色置換 σ。`suit_perm_to_canonical(flop)`(與 `canonical_flop` 一致的 lex-min σ + 代表,σ[s]=actual 花色 s 的 canonical 花色)、`apply_suit_perm_card`/`invert_perm`、`hand_index_perm(actual,canon,σ)`(actual 手索引→canonical 手索引,雙射 π)、`lookup_flop(index,flop,state)`(任意 flop→庫 entry+σ+canonical;走 `entries_for_flop` O(1))。**兩種翻譯途徑**:① **逐節點 blob 翻譯**(river-initial)靠 slab-cfr `SlabGame::load_translated_strategy_blob(src,π)`(逐決策節點 `dst[a][h]=src[a][π[player][h]]`;river-initial 無 chance ⇒ 樹逐節點對應 → 適用);② **全樹 board-frame 導覽翻譯**(flop/turn-initial,有 chance 發牌)靠 `navigate_actual_on_canonical(gc, actual_history, σ)` —— 沿 canonical 解 game 走訪辨識 chance/player(betting 樹花色無關 → 序相同),**chance 發牌以 σ 映到 canonical 幀**(gc 內部 M1-X2/M4-3 機制處理 σ(發牌)落在同構消去牌 → 記 turn/river_swap),player 動作 index 不變 → gc 走到 actual 線的同構像;`board_canonical_to_actual(board,σ)` 把 canonical 板以 σ⁻¹ 還原 actual 幀顯示。**洞見**:聚合 13×13 grid(依 label)**花色置換不變**(任何 suit swap 保 label)→ study UI 對任意 flop **任意街**只需 σ-map 導覽 canonical 解 + 讀 by-label grid(直接正確)+ σ⁻¹ 板/combo 重貼標。**CLI 子命令 `slab lookup-flop <out_dir> <flop> [initial_state] [line]`**(任意 flop → canonical 代表 + σ + 手映射抽樣;`line`〔牌=發牌 / 整數=action index,逗號分隔〕→ 深街導覽印 actual 板 + 玩家 + 整體混合)。gate `suit_perm_agrees_with_canonical_flop`(全 22100 raw flop)、`suit_swap_river_translation_reproduces_solve`(river:canonical blob 經 π 注入 → 可剝削度 direct=canon=translated)、`lookup_flop_resolves_noncanonical`、**`board_frame_turn_initial_river_deal_translation`**(turn-initial+river 發牌:σ⁻¹ 板往返〔flop 集合+turn/river 位置〕== actual + 同玩家/動作數 + **by-label grid maxdiff=0.00e0**)、**`board_frame_flop_initial_two_layer_translation`**(#[ignore] 重:flop-initial turn+river 兩層發牌,maxdiff=0.00e0)。
- **韌性**:每指令以 `catch_unwind`(AssertUnwindSafe;SlabGame 含 UnsafeCell)包裹 → 單一指令 panic(非法導覽 / M4-3b 未實作路徑)回 error 而非殺掉常駐服務;panic 訊息走 stderr 不污染 stdout JSON。

## 模塊(`crates/slab-cli/`)

| 檔案 | 公開 API / 內容 | 說明 |
|------|----------------|------|
| **src/main.rs** | `fn main`(子命令分派 + stdin 逐行迴圈) | 先解 `--i16`/`--resume` 旗標 + 過濾出位置引數 `pos` → 分派 `build-lib`/`lookup-lib`/`build-flop-lib`/`lookup-flop` 子命令(批次,非 stdio);無子命令 → 常駐引擎 `Option<SlabGame>`(讀一行 JSON → `catch_unwind(handle)` → 寫一行 JSON response;`quit`/`exit`/EOF 結束)。 |
| **src/protocol.rs** | `Request`(serde 內部標籤 enum)、`SpotConfig`、`SolveResult`/`NodeInfo`/`StrategyResult`/`ValuesResult`/`ActionJson`/`HandJson`(Serialize)、`parse_card`/`card_to_string`、`handle(&mut Option<SlabGame>, Request)` | JSON 資料契約 + 牌/手牌字串轉換(`rank_from_char`/`suit_from_char`/`parse_flop`/`hand_label`→ "AA"/"AKs"/"AKo")+ `build_game`(SpotConfig→CardConfig/TreeConfig/ActionTree/SlabGame,含 bunching/compression)+ 指令分派。`current_player` 0=OOP/1=IP/−1=終端·機會;`strategy` row-major `[action][hand]`;`values` 逐手 ev(籌碼絕對值)/equity(0..1)+ 手牌清單(label 供 13×13 grid 聚合)。 |
| **src/solution_store.rs** | `serialize_solution`(f32 `SLABSOL1`)/`serialize_solution_i16`(int16 `SLABSOI1`)/`normalize_blob_for_spot`/`deserialize_solution`(magic 自描述)/`load_solution_game`/`solve_spot` | 方案序列化基元(見上 §模塊解庫說明)。 |
| **src/lib_build.rs** | `LibEntry`/`LibIndex`(+`key_index`/`flop_index` O(1) map)/`BuildOpts`/`build_library`/`open_library`/`load_entry`/`spot_key`/`canonical_flop`/`enumerate_canonical_flops`/`canonical_flop_spots`/`run_cli`/`run_lookup_cli`/`run_build_flop_lib_cli` | 批次驅動 + 索引 + canonical-flop 列舉(見上 §模塊解庫說明)。 |
| **src/lib_suitmap.rs** | `suit_perm_to_canonical`/`apply_suit_perm_card`/`invert_perm`/`hand_index_perm`/`lookup_flop`/`navigate_actual_on_canonical`/`board_canonical_to_actual`/`run_lookup_flop_cli` | 非-canonical flop 花色置換查表 + 全樹 board-frame 導覽翻譯(見上 §模塊解庫說明)。 |
| **tests/driver.rs** | `driver_e2_river_oracle_roundtrip` / `driver_error_handling` | **M4-A 驗收**:模擬 pokersolver,以子進程啟動 `slab`,送 E2 river spot 的 solve+navigate+values JSON,對逐位元驗證過的 oracle 解(exploitability 0.003013 / EV_OOP −7.226583 / 167·246 手 / root [Check,Bet120,AllIn900])核對;error 處理測試證明錯誤指令不殺服務。**全程不 import pokersolver** = 隔離鐵律驗證。 |

**驗收**:`cargo test -p slab-cli` = **16 單元 + 1 ignored**(protocol 4;solution_store 2:f32 + int16 往返;lib_build 5:roundtrip/1755 計數/spots/hashmap 索引/resume;lib_suitmap 5+1:σ 與 canonical 一致/river 翻譯重現/canonical=id/lookup/**turn-initial 全樹翻譯**/〔ignored〕flop-initial 2 層翻譯)+ **2 子進程 driver gate**(E2 oracle 往返 + error 處理)全綠。重 board-frame gate 以 `--release -- --ignored` 跑。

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
