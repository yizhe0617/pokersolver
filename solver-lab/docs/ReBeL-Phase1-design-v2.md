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
| **1c'** | ✅ 真 history 正式資料集與首輪訓練完成(A/B/C/D pool,152,400 筆 v1 dataset) | 兩步真實 subtree gate PASS(240 PBS);A/B/C/D smoke PASS(2,880 PBS);正式資料集 PASS(152,400 PBS);最佳 val relative RMSE=0.0397 | 3-5 天 |
| **1.5** | spot B 專屬 harvest 根因探針(固定乾窄 range + spot B flop、隨機 turn) | 若 spot B 專屬資料訓練後仍退化 → 不是單純樣本量問題 | 半天 |
| **1.5b** | 固定精確 turn 策略的跨網路 S1 比較 | 專網 S1 < 0.3 且低於舊網 → 資料覆蓋根因成立 | 半天 |
| **1d'** | ✅ B 加權正式重訓 + 固定策略 S1 PASS | spot B 固定策略 S1=`0.0872` < `0.3` | 2-3 天 |
| **(選)1e'** | random-leaf 無偏(理論嚴格) | 無偏 gate | 3-5 天 |

**Phase 1 v2 出口 = 固定策略下 spot B(乾窄 range)的 S1 < 0.3** —— 這是 Phase 0 靜態 harvest 救不了的 case。

> 2026-07-15 Phase 1.5b 裁決:原 P1.5 讓每個網路先導出自己的 turn 策略,`semi` 標準差不同,故 `spotb=1.5218` 與 `ondist=1.0692` 不可跨網路比較。改固定同一個精確 turn 平均策略後,spot B 專網 S1=`OOP 0.2524 / IP 0.0961 / avg 0.1742`,舊 ondist=`2.0183 / 0.6467 / 1.3325`;專網 `α=0.997/1.010`、corr=`0.971/0.998`。結論:spot B 的根因是訓練分佈覆蓋不足,Phase 1c' 應把乾窄/極化 range 納入正式 self-play range 池。
>
> 2026-07-15 Phase 1c' 第一個 gate PASS:`SlabGame::new_from_history` 以完整 `Action` history 重建下游 subtree，保留父樹的行動者和累積下注額；`root_prev_action` 亦讓子賽局繼續 raise 時與完整樹的下注帳一致；`set_initial_weights` 同步重算有效組合數。兩步 integration gate 完成「精確解→harvest→依 range 加權策略取樣→Bayes belief→真 history 重建」，收得 240 river PBS。下一步不是再驗語意，而是把乾窄/極化 range pool 接入批量資料 harvest。
>
> 2026-07-15 Phase 1c' 極化 pool smoke PASS:`deep_turn_spots` 新增 D=`Kd8c3h-7s`，以強 made hand 加低 suited bluff/draw 建立明確極化初始 reach；batch 輪替改為依 pool 長度，避免擴充後遺漏新 spot。A/B/C/D 各一條、24 iters、最多兩步，收得 2,880 river PBS、6 個有效 harvest 節點與 4 次真子賽局重建；D 的 turn 樹有 16,143 個節點。terminal、river chance，或 all-in 後沒有 river-root label 時正常結束該 episode。Phase 1c' 的程式與小樣本 gate 已齊，下一步是正式資料集、重訓與 1d' 評估。
>
> 2026-07-15 Phase 1c' 正式資料完成:A/B/C/D 各 50 條 episode、300 iters、最多三步，產出 `data/river_train_p1c_truehistory.{bin,json}` 共 152,400 個 `slab-nn-export/v1` 樣本（3.163 GiB）；347 個有效 harvest 節點、202 次真子賽局重建，耗時約 117 秒。manifest record 數與 binary 對齊，首尾完整 record 無 NaN/Infinity。下一步只剩重訓 river net 與 1d' spot B 評估。
>
> 2026-07-15 Phase 1d' 首輪正式結果:`cfvnet_p1c_truehistory` 以 200 epoch、GPU 常駐與 AMP 訓練，最佳 val relative RMSE=`0.0397`；ONNX 對回載最佳 PyTorch checkpoint 差=`7.17e-08`。固定精確 turn 策略下，spot B S1=`OOP 0.6544 / IP 0.0145 / avg 0.3345`，未過 Phase 1 出口 `<0.3`，且殘差集中在 OOP。相同 probe 的純 B 專網重現 avg=`0.1742`；正式資料 B board group 僅 `30,528/152,400`（20.03%），對比純 B 資料 `155,760` 筆。故維持模型、PBS、probe 與 epoch 設定，下一個受控實驗是加入加權 B 資料，而非重做語意或盲加 epoch。
>
> 2026-07-15 Phase 1d' B 加權 PASS:以完整 record 串流混合正式 A/B/C/D `152,400` 筆與純 B `155,760` 筆，得到 `river_train_p1c_bweighted` 的 `308,160` 筆；B 為 `186,288` 筆（60.45%），其他 A/C/D 樣本完整保留。保持模型、200 epoch、batch、GPU 常駐與 AMP 後，`cfvnet_p1c_bweighted` 最佳 val relative RMSE=`0.0316`，ONNX 對回載最佳 checkpoint 差=`6.52e-08`。同一固定策略 probe S1=`OOP 0.1620 / IP 0.0125 / avg 0.0872`（corr=`0.987/1.000`），通過 `<0.3`。**Phase 1 v2 出口達成，下一步為 Phase 2 多街（flop→turn→river）self-play。**

---

## 6. 主要風險

1. **turn 樹也可能不夠大**(若 turn 樹也 < 數千節點 → self-play 意義存疑 → 跳 Phase 2 flop 樹)。
   → 1a' 先量。**這是 v2 的第一個 go/no-go。**
2. **belief 更新正確性**(§4.3 gate 必做)。
3. **range 池多樣性**:A/B/C/D 已涵蓋深樹、乾窄、連張與一個極化乾面，仍是小型手工 pool；若 1d' 不改善，再擴展更多 board/range 變體或評估 random-leaf。
4. **rebuild game 成本**:每步重建 SlabGame(range 變了)→ 可能成為 throughput 瓶頸。
   → 1a' 量 turn 樹的 build+solve 時間。

---

## 7. Go/No-Go

- **1a' turn 樹節點數 < 1000** → self-play 意義存疑 → 跳 Phase 2(flop 樹)。
- **1b' belief gate 過不了** → 暫停修 belief(正確性根基)。
- **1c' 子賽局根未承接父樹 action / pot / 行動者** → 暫停資料 harvest；目前真 history gate 已 PASS。
- **1.5b 固定策略下 spot B 專網仍不改善** → 暫停加量,改查 PBS 語意 / 模型 / 評估指標;目前已 PASS。
- **1d' spot B S1 不降** → range 池仍不夠多樣 / 需 random-leaf / 重評估；首輪為 `0.3345`，B 加權受控重訓已降至 `0.0872`，本風險解除。
- **Phase 1 v2 出口達成 → Phase 2 多街(flop→turn→river 全 self-play)**。

---

*（Phase 1 design v2,2026-06-21;修正 v1 的 river-only 錯誤,基於 1a 實測 river 樹 = 21 節點）*
