# M-B2 Scoping Spike — flop-initial turn-splice

> 性質:設計 spike，不含實作碼。產出供使用者決定是否投入週級工程。
> 來源:multi-agent workflow（4 Sonnet 設計 × Haiku 對抗審查 → Sonnet 綜合，13 agent）。
> 鐵律:所有 M-B2 碼在 `#[cfg(feature = "tier-b")]` 內;不動 oracle / `solve_recursive` / `run_iterations`;20 CPU + 6 GPU gate 維持位元精確。

## 目標與背景

TB-2/TB-3/TB-4 全部採用「鎖定 turn 策略、精確重解 river」的量測框架。這個框架本質上讓 river 子賽局誤差被完全吸收:不論 turn NN 的 RMSE 是 0.107(in-dist)還是 0.68(random-range),turn CFR 疊代仍會把 turn 策略推向接近均衡,精確 river 重解再把殘餘誤差清零,最終可剝削度落在 ~0.001% pot 的噪音底板,好網路與壞網路無法區分。TB-3/TB-4 的 spike 已實測確認這個飽和機制(三個深 turn spot × 兩個網路,expl_ddls 全部貼地板)。

**只有 flop-initial 才能打破飽和**,原因有兩層:(1)turn NN 直接決定 turn-root 的邊界 CFV,沒有任何後續精確重解能吸收誤差;(2)turn-root 邊界 CFV 的品質直接影響 flop 決策節點的策略,而 flop 策略本身就在量測範圍內——壞 NN 導致的 flop 策略偏移無處逃逸,直接進入可剝削度。

鐵律約束(全文可見):所有 M-B2 程式碼必須在 `#[cfg(feature = "tier-b")]` 區塊內;不得修改 `solve_recursive`、`best_cfv_recursive`、`cfvalue_recursive`、`evaluate_terminal`、`regret_matching_into`、`chance_sum_with_iso`、`run_iterations`;所有 20 個 CPU + 6 個 GPU oracle gate 必須維持 green(位元精確)。

---

## 1. turn-splice 遞迴機制

### 1.1 Turn-root 邊界謂詞

現有 `is_river_root_boundary`(`ddls.rs:208–218`)偵測「river 牌發完後的第一個決策節點」。M-B2 需要類比的 `is_turn_root_boundary`:

```
node.player & (PLAYER_CHANCE_FLAG | PLAYER_TERMINAL_FLAG) == 0
matches!(node.prev_action, Action::Chance(_))
node.turn.is_some() && node.river.is_none()
```

**注意**:`ddls.rs:110–125` 已存在 `is_truncation_boundary`(option (a) chance-node 邊界),其中有 `node.turn.is_none()` 的 turn-deal 路徑。但 option (a) 是「在 chance node 本身截斷」,而 option (b)(現採用的 river-root 方法)是「在 chance node 之後的第一個決策節點截斷」。`is_turn_root_boundary` 屬 option (b) 風格,與現行 `is_river_root_boundary` 完全平行,不是重用 `is_truncation_boundary`。`DdlsConfig.truncate_at_turn: bool`(`ddls.rs:89`)欄位已存在但目前對 option (b) 路徑無效,M-B2 需要接線。

### 1.2 `ddls_recursive` 控制流擴充

Turn-root check 必須排在 river-root check 之前(兩個謂詞互斥:turn-root 節點 `river.is_none()`,不可能同時觸發 river-root check):

```
if is_turn_root_boundary(node, cfg) {
    ddls_turn_root_splice(..., turn_net);
    return;
}
if is_river_root_boundary(node, cfg) {
    ddls_river_root_splice(..., river_net);
    return;
}
```

現有 `ddls_recursive`(`ddls.rs:494–507`)本身是完整 DCFR+ 遞迴,包含 hero、opponent、chance、terminal 四個分支,前向 reach `r_oop`/`r_ip` 在 hero/opponent 節點自動累積(`ddls.rs:611–612`、`668–669`)。flop betting 節點的 reach 累積邏輯完全不需要新程式碼——只要 `ddls_recursive` 正確遞迴穿越 flop betting tree,`r_oop`/`r_ip` 會自動累積到達 turn-root 邊界。

### 1.3 Chance-node 批次路徑

現有 chance-node 分支(`ddls.rs:557–595`)對 river-root 子節點做批次 PBS 收集,統一呼叫 `net.boundary_cfv_batch`。M-B2 在同一批次路徑需加入 turn-root 分支:對 `is_turn_root_boundary` 的子節點收集 turn PBS 進 `batch_pbs_turn`,呼叫 `turn_net.boundary_cfv_batch`,結果由 `gather_turn_boundary_cfv_into` 分配。`chance_sum_with_iso`(`solver.rs:540`,`pub(crate)`)在 turn-deal chance node 以 `game.chance_factor(node)` 自動給出 45(`node.turn.is_none()` 路徑,`game.rs:2215–2218`),完全重用,無需修改。

### 1.4 新增輔助函式(全加法)

| 函式 | 類比 | 差異點 |
|---|---|---|
| `is_turn_root_boundary` | `is_river_root_boundary` | 比對 `turn.is_some() && river.is_none()` |
| `turn_root_pot` | `river_root_pot` | 公式相同(`ddls.rs:418`) |
| `scatter_reach_turn_blocked` | `scatter_reach_river_blocked` | 比對 `node.turn.unwrap()`,不可共用 |
| `turn_root_pbs` | `river_root_pbs` | board = 4 張,street one-hot index 1(Turn) |
| `gather_turn_boundary_cfv_into` | `gather_boundary_cfv_into` | turn-blocked 歸零條件不同 |
| `ddls_turn_root_splice` | `ddls_river_root_splice` | 呼叫 turn_net 而非 river_net |

### 1.5 雙網路 dispatch 架構

現有 `ddls_run_iterations`(`ddls.rs:688`)只接受單一 `net: &dyn CfvNet`。M-B2 需要 turn_net 和 river_net 兩個實例。具體 API 形狀(獨立函式 vs `Option<&dyn CfvNet>` vs `DdlsNets` struct)在動工前需定案。

### 1.6 Build-time 截斷(必要,非優化)

現有 `build_tree_recursive`(`game.rs:2317`)展開完整樹,full flop 3-size+allin = 14.4 GB(gate G 實測)。DDLS flop-initial 建樹若不截斷,記憶體節省不存在。需在 build path 加入「stop expanding at turn-deal boundary」邏輯,確保 oracle 路徑(`truncate_at_turn=false`)完全不受影響,TB-1 bit-exact 仍然通過。

**OPEN QUESTION Q1**:build-time 截斷的具體實作位置(`SlabGame::new` 加參數 vs `build_tree_recursive` 內部條件分支),以及如何確保不影響 non-`truncate_at_turn` 路徑,尚未設計。這是 M-B2 的最大工程不確定性之一。

---

## 2. turn CFVnet 與 bootstrapped 資料產線

### 2.1 PBS 合約

2920-dim PBS schema 已完整支援 4 張 board:`pbs.rs:65` 斷言 `board.len() <= 5`(非 `== 5`),slot 4 在 turn board 時維持 0.0。Street one-hot offset 2912:index 1 = Turn,是消歧義的關鍵——若缺少 street one-hot,4 張 board 與 5 張 board 的 slot-4 全零情形無法區分。`pbs.rs` 零修改。

Reach 語意:PBS 的 reach 區段須傳入 `game.initial_weights`(unnormalized),對應 exporter manifest 的 `reach: "unnormalized_initial_weights"`。但 **flop-initial M-B2 DDLS run 到達 turn-root 邊界時,`r_oop`/`r_ip` = initial_weights × ∏σ_flop,量級可比 initial_weights 低 10–100×**。這是 M-B2 最主要的 OOD 風險點,詳見 §4 R2。

**OPEN QUESTION Q2(§M10 open fork #3)**:餵 NN 的 reach 究竟是 `initial_weights`(exporter 語意)還是 `r_oop`/`r_ip`(DDLS 前向 reach)?兩者量級可差 10–100×,傳錯即 OOD,且不觸發任何型別錯誤。此問題在 `ddls.rs:229–234` docstring 明確標記「尚未定案」,必須在 M-B2 動工前解決。

### 2.2 Turn-net 標籤生成:Bootstrapped 路線

**方案 A(Exact oracle)**:對每個 turn spot 建 SlabGame(turn-initial,`BoardState::Turn`),精確 CFR 收斂後取 `expected_value_per_hand`。標籤保真度最高,但每個 turn spot solve 成本估計 0.5–15 秒(依 tree 大小),1M spots 成本極高,可行性取決於 R3 量測結果。

**方案 B(Bootstrapped,river-net 查表)**:對 turn-root 邊界的 ~48 個 river-deal 子節點批次呼叫 `river_net.boundary_cfv_batch`,chance-sum 得 turn-root CFV 標籤。生成成本低(每 spot ~1ms),但引入 river-net 誤差的疊加——turn 標籤的 per-hand 誤差 = river-net 誤差在 48 個 runout 上平均後的量級(若 river-net 誤差近似零均值,均值估計標準誤 ∝ σ_river/√48)。

**重要澄清(對應驗證員 Flag)**:方案 B 中 chance-sum 的正確操作是:對 48 個 runout 分別呼叫 river-net → 各乘 1/cf → 加總,這是期望值計算(averaging),若 river-net 誤差近似 i.i.d. 零均值,結果的誤差量級是 σ_river/√48,而非 √48×σ_river。但若 river-net 在 turn-root PBS 分布上有系統性偏差(OOD),均值平均不能消除此偏差——這正是 E0 probe 要量測的。

**裁決**:方案 B 在概念上可行,但 river-net 是在 5 張 board、`Street::River` 分布上訓練的,對 4 張 board turn-root PBS(`Street::Turn`,不同 reach 分布)屬於 OOD。E0 probe 結果決定方案 B 是否可用;若不可行則必須切換方案 A,工時大幅膨脹。

### 2.3 Turn 取樣器(新增,全加法)

```
sample_turn_game_indist:
  - 4 張不重複牌(flop 3 + turn 1)
  - CardConfig { flop, turn: Some(t), river: None, initial_state: BoardState::Turn }
  - 從 charts.json pool 抽兩個 in-dist range
  - SplitMix64 + derive_seed 確保 rayon 並行下確定性
```

`extract_training_pair`(`lib.rs:99`)已有 `len == 4 → Street::Turn` 路徑,零修改。現有 `sample_river_game_indist`(`lib.rs:371–402`)硬編碼 `river: Some(...)`,不可重用,必須新寫。

### 2.4 訓練量估算

River-net scaling 基線:10k → rel-RMSE 1.0,300k → 0.85,1M random-range → 0.68,1M in-dist → 0.107。Turn-net 標籤若用方案 A(精確),標籤方差比 river-net 高(多一層 chance 積分),建議訓練量 ≥ 1M in-dist spots,GO 門檻放寬至 rel-RMSE ≤ 0.20(bootstrapped 標籤含噪時)。具體量需依 E0 probe 結果調整。

### 2.5 訓練器複用

`train_cfvnet.py`(memmap 串流,支援 22GB+)完全複用:輸入維度 2920(turn PBS 與 river PBS schema 相同),輸出維度 2652(OOP + IP × 1326),standardization baked into ONNX graph。Turn 訓練只需換一份 turn dataset 並重新計算 `y_mean`/`y_std`,輸出 `cfvnet_turn.onnx`(獨立命名,不覆蓋 `cfvnet_1m.onnx`)。

---

## 3. 新 gate(TB-5,flop-initial 裁決)

### 3.1 飽和打破機制

TB-5 量測 **flop-initial DDLS 聯合策略的全樹可剝削度**,不執行任何二次精確重解:

```
σ_ddls_flop = ddls_run_iterations(flop game, turn_net, cfg{truncate_at_turn=true})
expl_tb5 = game.compute_exploitability(σ_ddls_flop) / pot
```

Turn NN 的品質誤差沿 flop 決策節點傳播:壞 NN → turn-root CFV 偏離真實均衡 → flop 策略被錯誤引導 → 可剝削度上升。沒有精確 river 重解截斷這條傳播鏈,expl_tb5 對 NN 品質敏感。

### 3.2 Spot 選擇

**主 spot**:e3(Qh8d3c,15/15 手,pot=60/stack=200,bet=75%,1000 iter)。這是現有 gate #15(`e3_oracle_flop_cross_validation`,`game.rs:4091`)的精確參照,已驗證 expl_exact ≈ 0.001562(0.0026% pot)。選擇理由:解算成本可控(已在 `--release --ignored` 下通過 CI),記憶體遠低於 1 GB,有已知 oracle 基線。

**次 spot**:x2(Th8h5h,mono-flop,gate #16 錨點),turn-deal fanout 因 iso 壓縮從 49 降至 23,計算更輕,且 mono-flop 對 suit encoding 是敏感 case。

大 spot(167/246 手,14.4 GB)不適合作 gate,可作 benchmark 壓力量測。

### 3.3 GO/NO-GO 門檻

```
GO:    expl_ddls / pot ≤ 2%   (繼承 TB-2 前例)
NO-GO: expl_ddls / pot > 2%
```

### 3.4 歧視性探針(防止 TB-5 自身飽和)

**同 spot 同時跑兩個 NN 變體**:

- Net-A(好網路):in-dist 訓練,val rel-RMSE ≈ 0.107 或更好
- Net-B(壞網路):random-range 訓練,val rel-RMSE ≈ 0.68

```
discriminator_gap = expl_ddls(Net-B) - expl_ddls(Net-A)
```

| expl(A) | expl(B) | gap | 結論 |
|---|---|---|---|
| ≤ 2% | > 2% | > 0.5% | 理想:Net-A GO、Net-B NO-GO,閘有效 |
| ≤ 2% | ≤ 2% | > 0.5% | 兩者均 GO 但有歧視性,需更難 spot 區分 |
| ≤ 2% | ≤ 2% | ≤ 0.1% | **閘飽和,裁決無效**,診斷工程問題 |
| > 2% | > 2% | 任意 | 兩者 NO-GO,繼續訓練 |

**注意**:0.1% 的飽和門檻與 0.5% 的歧視性門檻目前**無實測依據**(TB-3 的飽和是 turn-initial locked-resolve 機制,與 flop-initial 無精確重解的情況不同)。這兩個閾值是設計推測,需由 E0 probe 結果校準。標記為 **OPEN QUESTION Q3**。

### 3.5 `compute_exploitability` 相容性

現有 `compute_exploitability`(`solver.rs:1293`)呼叫 `best_cfv_recursive`(`solver.rs:858`),假設葉節點是真實終端。在 DDLS flop-initial 樹中,若 build-time 截斷了 turn 子樹,turn-root 節點以下不存在子樹,`best_cfv_recursive` 嘗試遞迴時會遇到不存在的節點。

**解法選項**:
- 解法 A:DDLS flop-initial 樹保留完整子樹(不做 build-time 截斷),`compute_exploitability` 正常遞迴,但喪失記憶體節省。
- 解法 B:新增 `compute_exploitability_with_nn_boundary(turn_net)`,在 turn-root 節點呼叫 NN 做 best-response leaf 值估計。

解法在 M-B2 動工前必須選定。若選解法 A,Q1 的 build-time 截斷僅影響訓練產線,不影響 gate 量測。標記為 **OPEN QUESTION Q4**。

### 3.6 前置必要條件

TB-5 能執行前,必須先通過 TB-1-flop(`ZeroNet + truncate_at_turn=false` 下 flop-initial DDLS 位元精確等同 gate #15 精確解)。TB-1-flop 不存在於現有 codebase,是 M-B2 第一個工程 deliverable。

---

## 4. 風險盤點(排序 + de-risk 探針)

### R1(最高)— Bootstrapped 標籤誤差疊加

**性質**:結構性,M-B2 獨有。現有 river-net(`cfvnet_1m.onnx`)在 5 張 board、`Street::River` 分布上訓練;turn-root PBS 是 4 張 board、`Street::Turn`,屬 OOD。若 river-net 在此分布上有系統性偏差,turn label 被永久污染,增加資料量無法修復。

**衝擊**:致命。若 bootstrap 不可行,方案 B 整個廢棄,必須改方案 A(精確 oracle),M-B2b 工時從 3 天膨脹到 2–4 週。

**De-risk probe E0**(最優先,半天):在 e3 spot 的某張 turn 牌(例如 2c)上,對 turn-root 邊界節點分別計算(a)精確 turn-initial CFV(`expected_value_per_hand`,SlabGame turn-initial solve)和(b)river-net 對同節點 turn PBS 的輸出,比對 `RMSE(bootstrap) / RMSE(exact)`。若放大倍數 < 2×,bootstrap 可行;若 > 5×,切方案 A 或暫停 M-B2。

### R2(高)— §M10 Reach 量級 OOD

**性質**:open fork #3,明確標記未定案(`ddls.rs:229–234`)。Flop-initial turn-root 的 `r_oop`/`r_ip` = initial_weights × ∏σ_flop,比 exporter 的 `initial_weights` 低 10–100×。若 turn-net 以 `initial_weights` 語意訓練但 DDLS 傳入 `r_oop/r_ip`,輸入 OOD 且不觸發任何運行時錯誤。

**衝擊**:極高。可能讓 TB-5 的量測值成為垃圾,但不會 crash。

**De-risk probe E3**(1 小時):在 e3 flop-initial solve 後,在 turn-root 邊界節點 print `r_oop.sum()`、`r_ip.sum()` vs `game.initial_weights[0].sum()`、`game.initial_weights[1].sum()`。若比值 << 1(例如 0.01),reach mis-feed 確認,需在設計前定案 Q2。

### R3(確定)— Turn Spot Solve 成本

**性質**:已知成本,非風險。Turn-initial 2-size tree ≈ 80 MB,solve 成本估計 0.5–15 秒/spot,比 river(0.33 MB,~100ms)高 10–150×。1M spots × 5 秒 ÷ 32 cores ≈ 130 小時。若 tree 更大(3-size),成本再乘 3–5。

**De-risk**(1 小時):`cargo test --release -- --ignored e2_oracle_turn` 計時,量測標準 turn spot solve 時間。< 30 秒/spot → 1M spots parallel 可行;> 60 秒/spot → 需大幅減少樣本或切 GPU 管線。

### R4(確定)— Build-time 截斷工程風險

**性質**:Q1 的工程不確定性。現有 `build_tree_recursive`(`game.rs:2317`)無截斷邏輯,修改此函式有影響 oracle 路徑的風險。

**De-risk probe E2**(1–2 天):在 e3 小 spot 上 prototype build-truncation(跳過 turn-deal 之後的子樹展開),量測 node count,確認 TB-1 pass(全樹 DDLS 與 oracle bit-exact)。

### R5(高)— Turn NN 能否打破飽和

**性質**:理論預期,尚無實測。flop-initial 飽和打破的論證是定性的(turn CFV 誤差 → flop 策略偏移 → expl 上升)。TB-5 本身可能仍然飽和(例如 e3 spot 過窄,flop 行動樹極簡,turn CFV 誤差不影響 flop 行動選擇)。

**De-risk**:TB-5 的歧視性探針(A/B 網路同 spot)本身就是防飽和機制。但若 gap ≤ 0.1% 判定飽和後,需換更複雜 spot 或診斷工程問題,沒有更便宜的前置 probe。

### R6(中)— `compute_exploitability` 相容性(Q4)

解法未選定,可能觸發大重構(若選解法 B)。解法 A 最保守(保留完整子樹),與 build-time 截斷的目標衝突,但對 M-B2 gate 的正確性是最安全選擇。

### R7(中)— Turn label 語意(cfv_blob)

`expected_value_per_hand` 在 turn-initial game 下遞迴穿越 river chance nodes,其數值已積分 river runout(~48 次 chance summing),標籤方差高於 river-net 標籤。但 `num_combinations` 在 turn 建構時計算,已涵蓋 (turn, river) 對,scale 仍是 CFV/pot 量級,與 river-net 標籤 scale 相當,不需額外 rescale。

### R8(低)— Oracle gate 保護

`ddls.rs` 全部在 `#[cfg(feature = "tier-b")]` 內,修改 `build_tree_recursive` 的 oracle 路徑風險由 TB-1 gate(每次改動後立即跑 gate #15)和現有 CI 保護,成本 0。

---

## 5. 里程碑與工作量估計

### M-B2a:Turn Sampler + Exporter(前置)

- 新增 `sample_turn_game_seeded_indist`(仿 `sample_river_game_seeded_indist`,`BoardState::Turn`,`river: None`)
- 新增 `turn_tree_config()`
- 新增 `--street turn` CLI 分支、`--river-onnx <path>`(若走方案 B)
- `extract_training_pair` 確認 `len==4` 路徑(`lib.rs:99` 已存在,確認即可)
- 單元測試:sampler determinism、street one-hot、board slots

**工時**:樂觀 1.5 天,悲觀 3 天(若方案 B 需整合 river-net batch 呼叫到 exporter)

### M-B2b:Turn-Net 訓練

- 生成 turn training data(目標 ≥ 1M spots)
- `train_cfvnet.py` 不改,換 turn dataset,重算 `y_mean`/`y_std`
- 輸出 `cfvnet_turn.onnx`(獨立命名)
- 驗收:val rel-RMSE ≤ 0.20(方案 B,bootstrapped)或 ≤ 0.15(方案 A,精確 oracle)

**工時**:
- 方案 B(bootstrap):資料生成 + 訓練 = 3–5 天
- 方案 A(精確 oracle):資料生成主導,2–4 週(依 R3 量測結果)

M-B2a、M-B2b 依賴 E0 probe 結果(R1),需先跑 E0 再定方案。

### M-B2c:DDLS Turn-Splice 整合(最大工程量)

- `is_turn_root_boundary` 謂詞
- `ddls_turn_root_splice`、`scatter_reach_turn_blocked`、`turn_root_pbs`、`gather_turn_boundary_cfv_into`
- `ddls_recursive` 加入 turn-root branch(chance node 批次路徑)
- 雙網路 dispatch API 定案(依 Q5 解決後)
- §M10 reach 定案(依 E3 probe 結果)
- Build-tree truncation(依 E2 prototype)
- `compute_exploitability` 適配(依 Q4 選定解法)
- TB-1-flop gate(ZeroNet + `truncate_at_turn=false`,bit-exact to gate #15)

**工時**:樂觀 8 天,悲觀 16 天(`compute_exploitability` 適配難度未知)

### M-B2d:TB-5 Gate

- 以 e3 + x2 兩個小 spot 作 anchor(gate #15/#16 已存在)
- 歧視性探針(Net-A vs Net-B 同 spot)
- GO/NO-GO 斷言

**工時**:樂觀 2 天,悲觀 5 天

### 總計

| 里程碑 | 樂觀 | 悲觀 |
|---|---|---|
| M-B2a Turn Sampler | 1.5 天 | 3 天 |
| M-B2b Turn-Net Training | 3 天 | 4 週 |
| M-B2c DDLS Turn-Splice | 8 天 | 16 天 |
| M-B2d TB-5 Gate | 2 天 | 5 天 |
| **合計** | **~3 週** | **~8–10 週** |

**工時膨脹主因(依影響排序)**:
1. R1(bootstrap 是否可行)→ M-B2b 差距最大(3 天 vs 4 週)
2. Q4(`compute_exploitability` 適配方案)→ M-B2c 難度未知
3. Q2(§M10 reach 定案)→ 若定案錯誤整個 turn-splice 輸出垃圾

---

## 6. 開放問題與第一步建議

### 開放問題清單

**Q1(工程架構)**:Build-time 截斷的具體實作位置與方式,如何確保 oracle 路徑(`truncate_at_turn=false`)完全不受影響。

**Q2(§M10 reach 定案,open fork #3)**:餵 turn-net 的 reach 語意:`initial_weights`(exporter 合約)還是 `r_oop`/`r_ip`(DDLS 前向 reach)?兩者量級差 10–100×,必須在 M-B2c 動工前定案。E3 probe 量測 reach 量級後再決定。

**Q3(TB-5 閾值校準)**:飽和門檻 0.1% pot 與歧視性門檻 0.5% pot 目前無實測依據,為設計推測。需依第一次 TB-5 運行結果校準。

**Q4(`compute_exploitability` 適配)**:解法 A(保留完整子樹,gate 正確但無記憶體節省)或解法 B(`compute_exploitability_with_nn_boundary`,正確且節省記憶體,但需新函式)。必須在 M-B2c 動工前選定。

**Q5(雙網路 API 形狀)**:`ddls_run_iterations_flop` 的 turn_net/river_net 參數設計(獨立參數 vs `DdlsNets` struct vs `Option<&dyn CfvNet>`),不影響語意但影響 API 穩定性。

**Q6(Turn-net training spot 的 tree size)**:turn sampler 應使用幾個 bet size?bet size 越少,solve 成本越低(方案 A 下關鍵),但訓練分布越窄,DDLS 中遇到不同 bet size 設定時 OOD 風險升高。

### 第一步建議:E0 probe(半天,最高優先)

**單一最便宜的 de-risk 步驟,必須在任何週級工程投入前執行。**

**步驟**:

1. 選取 e3 spot(Qh8d3c,15/15 手)的一個 turn-root 邊界節點(例如 turn card = 2c)。
2. 建立 turn-initial SlabGame(`BoardState::Turn`,4 張 board),精確 CFR solve(200 iter),`expected_value_per_hand(0)` 取得精確 turn-root OOP CFV(`exact_cfv`)。
3. 對同節點組裝 turn PBS 向量(4 張 board,street one-hot index 1,reach = `initial_weights`),呼叫現有 `cfvnet_1m.onnx`(river-net)推論,得 `bootstrap_cfv`。
4. 計算 `RMSE(bootstrap_cfv, exact_cfv) / std(exact_cfv)`(relative RMSE)。

**GO/NO-GO 邏輯**:

```
若 rel-RMSE(bootstrap) < 0.25(≤ 2× river in-dist baseline 0.107)
    → Bootstrap 可行,M-B2b 走方案 B,整體工時樂觀估計 ~3 週
    → 繼續跑 E3(reach 量級確認)和 E2(build truncation prototype)

若 rel-RMSE(bootstrap) > 0.5(> 5× baseline)
    → Bootstrap 不可行,需切方案 A(精確 oracle label)
    → M-B2b 工時膨脹至 2–4 週,整體 8–10 週
    → 在此情況下建議使用者重新評估 M-B2 的投資報酬是否符合自用研究目標

若 rel-RMSE(bootstrap) 在 0.25–0.5 之間
    → 結果不確定,建議生成 1k spot 的小批量對比後再決定
```

**E0 之所以是第一步**:它完全在現有 codebase 範圍內(SlabGame turn-initial solve + ONNX 推論),不需要任何 M-B2 工程實作,半天完成,但其結果決定 M-B2b 的工時估計範圍差距高達 10 倍。在 E0 結果出來之前,不建議啟動任何 M-B2c 工程。
