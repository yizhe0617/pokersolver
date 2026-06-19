# ReBeL Phase 1 設計書 —— river-only 全自我對弈迴圈

> **性質**:設計書(承 Phase 0 雙重坐實,2026-06-20)。Phase 1 = 把 Phase 0 的「靜態 turn-harvest」
> 換成**真自我對弈迴圈**(range 隨對弈動態演化、random-leaf 無偏取樣、迭代訓練)。
> 範圍:**river-only**(單街,先證全迴圈能收斂;多街 = Phase 2)。
> 工作量粗估:**2~3 週**(scoping doc §6)。
> **Status**:APPROVED for implementation on 2026-06-20 — Phase 1 1a 起手(動工計畫見
> [ReBeL-Phase1-1a-plan.md](./ReBeL-Phase1-1a-plan.md))。

---

## 0. 為什麼 Phase 0 之後還要 Phase 1

Phase 0 證明:
- ✅ on-distribution 訓練能修 IP 牆(67k:IP corr 全翻正)。
- ⚠️ 但**靜態 harvest 有 range 覆蓋天花板**(651k:spot B 乾窄 range 反而退化)。

靜態 harvest 的 range 來自固定幾組字串 → 乾窄/極化 range 樣本稀少 → 放大資料只讓網路偏向多數分佈。
**Phase 1 的自我對弈迴圈**:range 隨對弈動態演化(玩家回應 → belief 更新 → 下一個 PBS 的 range 形狀自然多樣),**從機制上覆蓋所有 range 形狀**——這正是 Phase 0 spot B 缺的。

---

## 1. 迴圈架構(單局自我對弈)

```
對每局 self-play:
  1. 兩方初始 range(從 charts 或隨機-range pool 抽,覆蓋多樣)
  2. PBS_root = (range_oop, range_ip, board, river, ...)
  3. 在 PBS_root 建深度受限子博弈(當前 river 子樹,葉 = 值網)
  4. CFR 解 T 次迭代 → 得當前策略 σ̄
  5. ★ random-leaf:在 {1..T} 中抽一個迭代 t_leaf,用 t_leaf 時的
     「展開中策略誘導的 PBS」當下一個子博弈根 → value 目標無偏
  6. 記錄 (PBS_root, σ̄ 誘導的根 CFV) → value-target 落盤
  7. 用 σ̄ 取樣一個動作 → Bayesian belief 更新(動作觀測)
  8. 若 chance(發牌)→ belief 阻擋更新
  9. 推進 PBS → 回 step 3,直到 terminal
```

**關鍵差異 vs Phase 0 harvest**:
- Phase 0:解「完整 turn 樹」→ 沿固定 range 傳播收 river-root(靜態 range)。
- Phase 1:在「單一子博弈」解 CFR → 動態 belief 更新 → 下一個子博弈 range 變形(動態 range)。

---

## 2. 缺件實作清單(全在 slab-cfr,tier-b gated)

| 元件 | 介面 | 來源/複用 | 新增量 |
|---|---|---|---|
| **A. 子博弈建構** | 給定 PBS(root range + board)→ 建 river 子樹 | 復用 `SlabGame`(river-initial)+ 設 `initial_weights` | 小(包裝) |
| **B. CFR 解 + 策略取** | T 次迭代 → σ̄ → 根 CFV | 復用 `run_iterations` + `expected_value_per_hand` | 零(已驗) |
| **C. random-leaf PBS** | 在迭代 t_leaf 時快照「當下 regrets 誘導的策略」+ 其 reach → PBS | **新寫**:迭代中插入 reach snapshot hook | 中(細節易錯,見 §4.3) |
| **D. 動作取樣** | 從 σ̄ 依機率抽動作 | 新寫(小) | 小 |
| **E. belief 更新** | Bayesian:動作觀測(策略加權)+ chance 阻擋(牌阻擋) | **新寫 + 獨立 gate**(見 §4.2) | 中(正確性關鍵) |
| **F. value-target 落盤** | (PBS, 雙方 CFV÷pot) → exporter .bin/.json | 復用 Phase 0 的 `ddls_harvest` 落盤格式 | 小 |
| **G. 迭代訓練迴圈** | gen(N 局)→ train → swap net → 再 gen | 復用 `train_cfvnet.py` + 殼層編排 | 中 |

---

## 3. random-leaf 無偏性(理論關鍵,§4.3 風險)

**問題**:若每次都用「收斂後」的 σ̄ 取 PBS 當下一個根,value 目標會有偏(只看到均衡路徑的 PBS,看不到偏離路徑)。

**ReBeL 解**:在 CFR 的某個**隨機迭代 t_leaf** 取 PBS。理由:CFR 中間迭代的策略是「還在收斂中的策略」,它誘導的 PBS 分佈覆蓋了「會被探索到的偏離路徑」,使 value 目標在期望上無偏(Brown et al. 2020 定理)。

**實作**:CFR 迭代迴圈內,在 t_leaf 那次:
1. 用當前 regrets 算當前策略 σ_t(非收斂 σ̄)。
2. 用 σ_t 前向傳 reach → 得當下 PBS。
3. 記這個 PBS 當下一個子博弈根。

**無偏性 gate(必做)**:對照「全迭代平均的 PBS 分佈」vs「random-leaf 的 PBS 分佈」,統計上應一致;偏掉 → value 目標有偏。

---

## 4. 主要風險與 gate

### 4.1 self-play throughput(Phase 1 第一件事先量)
- 每個決策 = 一次 CFR 解;海量 PBS。
- **Phase 1 開工第一個交付 = throughput 基準**(每秒幾個 PBS-solve),否則可能慢到不切實際。
- 單 RTX 5070 Ti;DeepStack/ReBeL 用大算力。若 throughput 太低 → 降樹深/加 GPU/縮 range。

### 4.2 belief 更新正確性(最容易靜默錯)
- Bayesian range 更新(策略加權 + 牌阻擋)是最容易靜默錯的地方;錯 → 後續 PBS 全偏。
- **獨立 gate**:對「精確展開」(把整條對弈路徑的所有 PBS 用獨立精確解核對)驗證 belief 更新正確。

### 4.3 random-leaf 無偏性(見 §3)
- 實作偏掉 → value 目標有偏 → 不收斂或收斂到錯的東西。
- gate:對照全迭代平均。

### 4.4 收斂判讀
- 怎麼知道值網在進步?
- **held-out spots 的 E0b S1**(復用 Phase 0 量測,看 IP/OOP corr + S1 是否持續降)。
- 跨迭代世代:每代 net 跑同一批 held-out E0b,S1 應單調降。

---

## 5. 階段拆解(Phase 1 內部)

| 子階段 | 內容 | gate | 粗估 |
|---|---|---|---|
| **1a** | throughput 基準 + 單局迴圈骨架(固定 range、無 random-leaf) | 跑通一局、量 throughput | 3-5 天 |
| **1b** | belief 更新 + 獨立 gate | belief gate 通過 | 4-6 天 |
| **1c** | random-leaf PBS + 無偏 gate | 無偏 gate 通過 | 3-5 天 |
| **1d** | 迭代訓練迴圈 + 收斂監控 | held-out E0b S1 跨代單調降 | 4-7 天 |

**Phase 1 出口 = river-only 自我對弈值網,在 held-out spot 上 E0b S1 穩定 < 0.3**(含 spot B 這類靜態 harvest 救不了的 case)。

---

## 6. 不在範圍

- **多街**(flop→turn→river):Phase 2。
- **preflop / 全 HU 即時**:Phase 3。
- **多人局**:使用者明確「之後再說」。
- policy net(暖啟):Phase 2+ 視需要。

---

## 7. Go/No-Go

- **1a throughput 量到「慢到不切實際」**(例:< 1 PBS/sec)= 重新評估(降樹深/GPU/縮範圍)。
- **1b belief gate 過不了 = 暫停修 belief**(這是正確性根基)。
- **1d 收斂監控顯示 S1 不降 = 重新評估**(可能要 random-leaf 更嚴格 / net 架構)。
- **Phase 1 出口達成 → Phase 2 多街**。

---

*（Phase 1 design,2026-06-20;承 ReBeL-HU-scoping-spike §9 Phase 0 GO 結論）*
