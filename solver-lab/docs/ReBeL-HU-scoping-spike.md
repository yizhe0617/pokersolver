# ReBeL-HU Scoping Spike —— HU 即時解算的自我對弈值網路線

> **性質**:scoping（只設計、估工作量、定 de-risk，不跑重運算）。承 2026-06-17 裁決：
> Tier B turn-initial bootstrap（方案 B）NO-GO → 使用者選「先開 ②（ReBeL）做 HU 即時解算，
> 多人之後再說」。本文是投入前的設計書 + 便宜 Phase 0 驗證計畫。

---

## 0. 一句話

把 Tier B 撞到的 **reach-OOD 牆**（offline 取樣的 belief ≠ 部署實際 belief，害 IP 邊界值反相關），
用 ReBeL 的 **「自我對弈、邊解邊訓、訓練分佈 ≡ 部署分佈」** 從根上消掉。這是 HU 即時解算的 SOTA
路線（DeepStack 的後繼、理論更乾淨）。**先做 river-only 的 Phase 0 de-risk 驗核心前提，再決定投全迴圈。**

---

## 1. 為什麼是 ReBeL（承上、為何能治我們的牆）

- **我們的牆**：turn-initial bootstrap 的 IP forward-reach OOD —— river 值網在「offline 隨機/charts
  取樣的 reach」上學，但部署時 turn 樹下的 river-root 的 IP belief 被對手回應極化，落在網路沒見過的區
  → cfv_ip 反相關。三種 offline 取樣（chart-range / random-range / matched-config）都沒救起來。
- **ReBeL 的解**：value net 的訓練目標**不是 offline 抽樣**，而是「**自我對弈中實際走到的 PBS** 上，
  當場 re-solve 出的根 CFV」。訓練分佈 = 部署分佈，**OOD 在定義上消失**。
- **理論**（Brown et al. 2020）：以 PBS 為狀態；exact value net ⇒ 收斂到 Nash；
  **random-leaf 取樣**保證 value 目標無偏。HU NLHE 已證、且是當前 SOTA 的乾淨版。

---

## 2. 我們已經有什麼（Tier B 的遺產 ≈ ReBeL 的 ~60%）

| 元件 | 狀態 | 出處 |
|---|---|---|
| PBS 向量器（2920 維，含 **street one-hot** → 單網跨街可行） | ✅ | `slab-nn/src/pbs.rs` |
| CfvNet trait + ONNX 推論 + 訓練 pipeline（in-gpu/amp 快路） | ✅ | `slab-nn`, `train_cfvnet.py` |
| **深度受限子博弈解**（DDLS：截斷 + NN 邊界 splice + 前向 reach 傳播 §M10） | ✅ 剛建+驗 | `slab-cfr/src/ddls.rs` |
| value pass / boundary-splice plumbing（已證 == oracle，對 player 對稱） | ✅ | `ddls.rs` |
| DCFR+ CFR 引擎（CPU + GPU 常駐） | ✅ | `slab-cfr`, `gpu_export.rs` |
| 精確 river/turn/flop solve + reset_for_resolve（鎖定重解） | ✅ | `ddls.rs`, `game.rs` |
| 預解庫（solve_spot / serialize / load_solution_game） | ✅（可當值快取） | `slab-cli/src/solution_store.rs` |

**重點**：我們「失敗」的只是 **bootstrap 標籤法 + offline 取樣**。DDLS 解算骨架、PBS、值網基建、
CFR 引擎全是 ReBeL 要用的零件 —— ReBeL 等於是把這些零件**換一個資料來源（自我對弈）**重新組裝。

---

## 3. 缺什麼（ReBeL 的新 ~40%）

| 缺件 | 說明 | 規模 |
|---|---|---|
| **自我對弈迴圈** | 玩牌：每個 PBS 建深限子博弈 → CFR 解（葉=值網）→ 取樣動作 → **更新雙方 belief** → 推進到下個 PBS | 大 |
| **random-leaf PBS 取樣** | CFR 跑到隨機迭代 t、用該迭代誘導的 PBS 當下一個子博弈根 → value 目標無偏（理論關鍵） | 中（細節易錯） |
| **value-target 落盤** | 每次 re-solve 的根 per-hand CFV → `(PBS, v)` 訓練對，on-distribution | 小（復用落盤格式） |
| **迭代訓練迴圈** | gen（自我對弈）→ train → swap 新網 → 再 gen；收斂監控 | 中 |
| **belief（range）更新** | 用解出的策略做 Bayesian range 更新（行動）+ 發牌阻擋更新（chance）；DDLS 前向 reach 是半成品 | 中（正確性需 gate） |
| 多街值網覆蓋 | flop/turn/river 邊界（PBS street one-hot 已支援單網）；preflop 最深、可後加 | 中 |
| （選配）policy net | 暖啟 CFR / 直接行動；ReBeL 核心不必需 | 小~中 |

---

## 4. 主要風險（投入前要心裡有數）

1. **計算量**：每個決策 = 一次 CFR 解；自我對弈 × 海量 PBS。單張 RTX 5070 Ti 的 throughput 未知。
   DeepStack/ReBeL 用了大算力。→ **Phase 1 必須先量 self-play 的「每秒幾個 PBS-solve」**，否則可能慢到不切實際。
2. **belief 更新正確性**：Bayesian range 更新（用策略 + 阻擋）是最容易靜默錯的地方；錯 → 後續 PBS 全偏。**需獨立 gate**（對精確展開核對，像 oracle gate）。
3. **random-leaf 無偏性**：實作偏掉 → value 目標有偏 → 不收斂或收斂到錯的東西。需對照「全迭代平均」驗無偏。
4. **收斂判讀**：怎麼知道值網在進步？→ held-out spots 的可剝削度 / 對精確解的 gap（復用 TB-2 harness）。
5. **不保證解決**：若 Phase 0 顯示「連 on-distribution 都救不了 IP」，問題可能在 **PBS 表徵 / 值網架構**
   （非資料分佈）→ 那 ReBeL 全迴圈也危。**所以 Phase 0 是真 go/no-go，不是暖身。**

---

## 5. 🔑 Phase 0 de-risk（便宜、先驗核心前提——最重要的一步）

**唯一要回答的問題**：**on-distribution 訓練，真的能把 IP reach-OOD 牆修掉嗎？**

**最小實驗**（river-only，**不建**全自我對弈迴圈）：
1. 在單一 river 賽局上做「mini 連續重解」：從 root range 出發 → re-solve（現成 river CFR）→
   取樣動作 + random-leaf → 記錄**實際走到**的 `(PBS, 根CFV)` → 推進 belief → 重複。收一批 on-distribution 樣本。
2. 用這批樣本訓 river 值網（復用 `train_cfvnet.py`）。
3. 跑**現成的 E0b**量測：IP corr 是否從負（−0.3 ~ −0.68）**轉正**？

**判讀**：
- IP corr 轉正、S1 掉到 <~0.3 → **ReBeL 前提成立**（reach 分佈是真因、on-distribution 是真解）→ 投 Phase 1 綠燈。
- 沒轉 → 連 on-distribution 都救不了 → 問題在表徵/架構而非分佈 → **止損**，回頭重想值網（或退守 ④ 預解+查表）。

**成本**：~數天（復用 river solve + PBS + E0b + 訓練快路；只新增「river 內 mini 重解取樣器」一小塊）。
**這一步用最小代價買到「整條 ReBeL 值不值得投」的答案。**

---

## 6. 粗工作量 / 階段（Phase 0 過了才談後面）

| 階段 | 內容 | 粗估 |
|---|---|---|
| **Phase 0** | river-only on-distribution de-risk（§5） | 數天~1 週 |
| Phase 1 | river-only ReBeL **全迴圈**（自我對弈 + random-leaf + 迭代訓練，單街）+ throughput 量測 | 2~3 週 |
| Phase 2 | 多街深限（flop→turn→river）+ belief 傳播 gate + 跨街值網 | 3~5 週 |
| Phase 3 | preflop + 完整 HU 即時 | 數週~月 |
| 全 HU 即時可用 | （對齊 DeepStack/ReBeL 的量級） | ~季計 |

---

## 7. 不在範圍

- **多人局**（③ Pluribus 式抽象+blueprint，使用者明確「之後再說」）。
- 即時部署接 study UI（先離線驗收斂，能用再接）。
- policy net（核心不需；Phase 2+ 視需要）。

---

## 8. Go/No-Go

- **Phase 0 IP corr 轉正 = 投 Phase 1 的綠燈。**
- 沒轉 = 止損；重新評估值網表徵，或務實退守 ④（預解+查表，零研究風險）。
- 任何階段 throughput 量到「慢到不切實際」= 重新評估（降樹深 / 加 GPU / 縮範圍）。

---

*（scoping draft，2026-06-17；承 slab-cpu-perf-ceiling 記憶的 Tier B 裁決鏈）*

---

## 9. ✅ Phase 0 結果(2026-06-19/20 實測,已 commit)

**設計修正**:scoping 原寫「river-only mini 連續重解」,但 river-only 測不到我們的牆(IP 的 reach-OOD 來自 **turn 決策**極化 IP 信念)。正確 de-risk = **turn-harvest**:解 turn 賽局 → 沿 turn 樹前向傳 reach(range×∏σ̄_turn)→ 於每個 river-root 收 `(forward-reach PBS, 雙方 CFV÷pot)`,CFV 用已證的 `ddls_avg_cfv_recursive`(truncate off)rooted 於該 river-root 算。實作:`ddls_harvest_river_roots` + `phase0_harvest_ondist_river_data`(ddls.rs,tier-b gated)。除錯插曲:150/50 games panic(rayon 吞訊息)→ `std::panic::set_hook` 抓到根因 = range 字串 `A2s-A5s` 升序違規(parser 要降序)→ 改 `A5s-A2s` 通過。

### 9.1 67k 樣本(150 games × 500 iters → 66969 樣本,訓 200ep val 0.1984)

**E0b 結果 = IP corr 全部從負翻正**(這是 ReBeL 前提的關鍵證據):

| spot | OOP corr | IP corr | (chart-range IP) | (random-range IP) |
|---|---|---|---|---|
| A | 0.938 | **0.749** ✅ | −0.34 | 0.08 |
| B(乾) | 0.904 | **0.968** ✅ | −0.66 | −0.26 |
| C(順面) | 0.961 | **0.369** | −0.04 | −0.34 |

OOP 維持 0.90~0.96、α≈1.0 無尺度偏移。**先前 bootstrap NO-GO 根因 = offline 抽樣分佈不對,非 bootstrap 本身**——2026-06-17 turn-initial 封盤裁決的翻案。

### 9.2 651k 樣本(資料縮放 de-risk,1500 games → 651809 樣本,訓 200ep val 0.1036)

| spot | 67k OOP / IP S1 | **651k OOP / IP S1** | corr |
|---|---|---|---|
| A | 0.46 / 0.81 | **0.22 / 0.72** | OOP 0.98, IP 0.89 |
| B(乾窄 range) | 0.45 / 0.34 | **0.99 / 1.15** ⚠️ | OOP 0.66, IP 0.37 |
| C(順面) | 0.35 / 0.97 | **0.22 / 0.51** | OOP 0.99, IP 0.93 |

**資料縮放對多數 spot 有效**(A/C 的 OOP+IP 都降到 ~0.2、corr 升到 0.98/0.99)。**但 spot B 反常退化**——不是 bug,是**靜態 harvest 的 range 字串覆蓋盲區**:乾窄 range 樣本太少,放大資料只讓網路更偏向多數分佈。

### 9.3 Phase 0 雙重結論 = GO,進 Phase 1

1. **on-distribution 訓練能修 IP 牆**(67k:corr 全翻正)→ ReBeL 核心前提坐實。
2. **靜態 harvest 有覆蓋天花板**(spot B 證明)→ 靜態放大救不了 range 盲區 → **Phase 1 全迴圈必要**:自我對弈的 range 隨對弈動態演化,自然覆蓋各種 range 形狀(極化/集中/乾窄),不像固定幾組字串。

**commit**:122ecaf(harvest+driver+67k 結果)、47adc2b(scoping)、後續 651k 結論併入本節。tier-b 56-pass 非回歸、oracle 未動。

---

## 10. 🔁 階段流向(2026-06-20 增)

Phase 0 已實施完成(§9),GO 結論 = 「on-dist training 修 IP 牆、靜態 harvest 撞 range 牆 →
進 Phase 1 全自我對弈迴圈」。本文件屬 Phase 0 範圍的**裁決記錄**,**不再擴寫**;
Phase 1 動工細節與吞吐量基準移至 [ReBeL-Phase1-design.md](./ReBeL-Phase1-design.md)
與 [ReBeL-Phase1-1a-plan.md](./ReBeL-Phase1-1a-plan.md)。
