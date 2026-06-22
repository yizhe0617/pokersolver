# ReBeL Phase 1 設計書 v2 —— turn 樹 self-play + range 動態演化

> **性質**:v1 設計書的修正版。v1 假設「river-only self-play」,但 1a 實測發現
> **river 子賽局只有 21 節點**(可瞬間精確解、無截斷需求)→ river-only self-play 退化成
> Phase 0 harvest(已做過),**設計本身錯了**。v2 修正:值網作用在 river-root(葉),
> self-play 發生在 turn 樹(range 在那裡演化)。
> 承 Phase 0 §9 雙重坐實 + 1a throughput GO。2026-06-21。

---

## 0. v1 → v2 的核心修正

| | v1(錯) | v2(對) |
|---|---|---|
| self-play 場所 | river 子賽局 | **turn 樹** |
| 值網作用位置 | river 子賽局內部截斷 | **river-root**(預測聚合 CFV) |
| river 子賽局 | self-play 場所 | **值網的精確葉**(21 節點,直接精確解) |
| range 動態演化 | 無(river 樹太淺) | **有**(turn 樹夠深,下注讓 range 變形) |

**一句話**:值網預測 river-root CFV(省海量精確解),self-play 在 turn 樹讓 range 演化。

---

## 1. 為什麼這能解 spot B 盲區(Phase 0 §9.2)

Phase 0 spot B(乾窄 range As7c2d-Kh)反常退化的根因 = **靜態 harvest 的 root range 固定**,
forward reach = range × ∏σ̄_turn 只是「固定 root range 的衰減」,**range 形狀不變**。
所以訓練分佈只覆蓋「初始 range 的衰減版」,缺「對弈中段經下注極化後的變形 range」。

**self-play 的解**:多步對弈,每步子博弈根的 range = 上步 belief 更新後的 range。
初始 range → OOP 下注 → IP 的 range 被極化(弱牌棄、強牌留)→ 這個**極化 range** 變成下一步子博弈根
→ 產生 Phase 0 從沒見過的 PBS 分佈。**乾窄 range (spot B) 正是這種極化的極端 case**。

---

## 2. 迴圈架構(turn 樹 self-play,單局)

```
對每局 self-play:
  1. 初始 range = 從 range pool 抽(覆蓋多樣,含乾窄/極化/連張)
  2. PBS_root = (range_oop, range_ip, flop+turn, Street::Turn)
  3. 建 turn 子賽局(initial_state=Turn,值網作用在 turn 樹的 river-root 邊界)
  4. DDLS 解(截斷在 river-root,值網預測 river-root CFV)→ σ̄_turn
  5. ★ random-leaf:在 CFR 迭代 {1..T} 抽 t_leaf,用 t_leaf 的策略誘導 PBS 當下一個子博弈根
  6. harvest:沿 turn 樹前向傳 reach → 收 (river-root PBS, river-root CFV) 訓練對
     [這些 river-root PBS 的 range = 對弈中段變形 range,非固定 root range]
  7. 用 σ̄_turn 取樣動作 → Bayesian belief 更新(動作觀測)
  8. 若 chance(發 river)→ 結束本局(river 後無 self-play)
  9. 推進 → 回 step 3(新 range = belief 更新後),直到 turn 樹終端
```

**關鍵差異 vs Phase 0 harvest**:
- Phase 0:解 turn 樹 → 沿**固定 root range** 傳 reach → 收 river-root PBS。
- v2:多步對弈,每步子博弈的 root range = **上步 belief 更新後的變形 range**。
  每步都 harvest(復用 Phase 0 的 `ddls_harvest_river_roots`),但 root range 在演化。

---

## 3. 與 Phase 0 的關係(不重做,只加一層)

Phase 0 已經做對了「解 turn 樹 → harvest river-root PBS+CFV」。v2 只加**一層**:
**在 harvest 之間插入 belief 更新,讓下一步 harvest 的 root range 是變形後的。**

```
Phase 0:  [range_fixed] → harvest → (PBS, CFV) ×N
Phase 1v2: [range_0] → harvest → belief_update → [range_1] → harvest → belief_update → [range_2] → ...
                         ↓                ↓                      ↓
                   (PBS, CFV) ×N    (PBS, CFV) ×N          (PBS, CFV) ×N
                   [range_0 衰減]   [range_1 變形]         [range_2 更變形]
```

**復用清單**:
- ✅ `ddls_harvest_river_roots`(Phase 0):解 turn 樹 + 收 river-root PBS+CFV —— 直接用。
- ✅ `deep_turn_game`(既有):建 turn 子賽局 —— 直接用。
- ✅ `train_cfvnet.py` + in-gpu/amp 快路 —— 直接用。
- ✅ E0b 量測 —— 直接用。
- ➕ 新增:**belief 更新**(動作觀測:acting range × σ[action];機會:牌阻擋)。
- ➕ 新增:**多步迴圈編排**(harvest → belief → 新 range → rebuild game → harvest)。
- ➕ 新增:**random-leaf**(選項,先不加也行——Phase 0 証 on-dist 已夠,random-leaf 是理論嚴格性)。

---

## 4. belief 更新(唯一真正新的核心邏輯)

### 4.1 動作觀測(player 節點取樣了動作 a)
```
new_range[acting][h] = old_range[acting][h] × σ̄[a][h]   // 然後正規化
new_range[opponent] = old_range[opponent]                 // 不變
```
這正是 `harvest_walk` 的決策節點傳播(`r_acting[h] × strat[a*nh+h]`),只是從「整樹傳播」改成「沿取樣路徑」。

### 4.2 機會觀測(chance 發了牌 c)
```
for each player p, for each hand h:
  if hand h 含牌 c: new_range[p][h] = 0   // 阻擋
  else: new_range[p][h] = old_range[p][h]  // 不變
然後正規化
```

### 4.3 belief gate(必做,設計書 §4.2)
對照「精確全展開」:把整條對弈路徑用獨立精確解核對 belief 更新。
具體:固定一條動作序列 → 用 `apply_history` 導航 → 在每個節點比對
self-play 的 range vs 精確展開的 forward reach。一致 = belief 對。

---

## 5. 階段拆解(v2)

| 子階段 | 內容 | gate | 粗估 |
|---|---|---|---|
| **1a'** | ~~river throughput~~ ✅ 已做(1368 PBS/s);改量 **turn 樹** throughput + 節點數 | turn 樹節點數 > 1000(值得 self-play) | 半天 |
| **1b'** | belief 更新 + 獨立 gate(§4.3) | belief gate 通過 | 3-5 天 |
| **1c'** | 多步 self-play 迴圈(harvest → belief → rebuild → harvest)+ range 池擴充 | 跑通、收到的 PBS 的 range 形狀多樣(含極化) | 3-5 天 |
| **1d'** | 訓練 + E0b(含 spot B) | spot B 的 IP corr 轉正 / S1 < 0.3 | 2-3 天 |
| **(選)1e'** | random-leaf 無偏(理論嚴格) | 無偏 gate | 3-5 天 |

**Phase 1 v2 出口 = spot B(乾窄 range)的 E0b S1 < 0.3** —— 這是 Phase 0 靜態 harvest 救不了的 case。

---

## 6. 主要風險

1. **turn 樹也可能不夠大**(若 turn 樹也 < 數千節點 → self-play 意義存疑 → 跳 Phase 2 flop 樹)。
   → 1a' 先量。**這是 v2 的第一個 go/no-go。**
2. **belief 更新正確性**(§4.3 gate 必做)。
3. **range 池多樣性**:仍可能不夠覆蓋 → 1c' 要擴充(含手動極化 range)。
4. **rebuild game 成本**:每步重建 SlabGame(range 變了)→ 可能成為 throughput 瓶頸。
   → 1a' 量 turn 樹的 build+solve 時間。

---

## 7. Go/No-Go

- **1a' turn 樹節點數 < 1000** → self-play 意義存疑 → 跳 Phase 2(flop 樹)。
- **1b' belief gate 過不了** → 暫停修 belief(正確性根基)。
- **1d' spot B S1 不降** → range 池仍不夠多樣 / 需 random-leaf / 重評估。
- **Phase 1 v2 出口達成 → Phase 2 多街(flop→turn→river 全 self-play)**。

---

*（Phase 1 design v2,2026-06-21;修正 v1 的 river-only 錯誤,基於 1a 實測 river 樹 = 21 節點）*
