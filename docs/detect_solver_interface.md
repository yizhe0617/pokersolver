# 偵測 → Solver 對接規格(給協作者)

本文件定義「YOLO 偵測」與「TexasSolver 求解」之間的兩個介面,方便不同的 YOLO 模型/前處理
也能接上同一套 solver,對比效果。

---

## 0. 共用約定

- **牌字串**:`rank + suit`,例 `"Ad"`、`"Kd"`、`"Th"`。
  - rank(大寫):`2 3 4 5 6 7 8 9 T J Q K A`(十 = `T`,**不是 `10`**)。
  - suit(小寫):`s`=♠ spade、`h`=♥ heart、`d`=♦ diamond、`c`=♣ club。
  - ⚠ N8 是 4 色牌(♠黑/♥紅/♦藍/♣綠),但**標籤仍用標準 s/h/d/c**,與顏色無關。
- **單位**:籌碼/底池一律 **BB(大盲)**。
- **solver 限制**:**只解翻後(flop/turn/river)、且只支援單挑(heads-up 2 人)**。
  - 翻前 → 查 RFI 圖表(`solver/preflop_advisor`),不進 solver。
  - 多人(3+)→ 勝率+底池賠率啟發式(`solver/multiway_advisor`),不進 solver。

---

## 1. YOLO 偵測輸出契約(模型要對齊這個)

### 1a. 類別(52 類,順序即 class index,務必一致)

```
2s 2h 2d 2c 3s 3h 3d 3c 4s 4h 4d 4c 5s 5h 5d 5c
6s 6h 6d 6c 7s 7h 7d 7c 8s 8h 8d 8c 9s 9h 9d 9c
Ts Th Td Tc Js Jh Jd Jc Qs Qh Qd Qc Ks Kh Kd Kc
As Ah Ad Ac
```
(同 `C:\pokersolver\labeling\classes.txt`;index 0 = `2s` … index 51 = `Ac`)

### 1b. 推論回傳格式(`vision/detect_yolo.CardYOLO`)

```python
det = CardYOLO(weights, conf=0.45, imgsz=1280)
det.detect(frame) -> [(label, conf, (x, y, w, h)), ...]
#   label : 類別字串(如 "Kd")
#   conf  : float 0~1
#   box   : (x, y, w, h) = 左上角 x、左上角 y、寬、高(像素,top-left 原點)
```

整桌主線 API:
```python
det.detect_tables_two_stage(frame) -> [ {"box": (x,y,w,h),
                                         "hero":  ["Ad","Kd"],     # 英雄底牌(0~2)
                                         "board": ["Ah","7c","2s"] # 公牌(0~5)
                                        }, ... ]   # 每桌一個 dict
```
> 只要朋友的模型輸出**相同 52 類**,就能直接餵進我們的 `detect_*` 消費端;
> 或自行產生下面第 2 節的 state JSON 直接接 solver。

---

## 2. Solver 輸入 state JSON(求解的真正交接點)

`solver/json_runner.solve_state(state, runner)` 消費這個 dict。

### 2a. 必要欄位

| 欄位 | 型別 | 說明 |
|---|---|---|
| `street` | str | `"flop"` / `"turn"` / `"river"`(僅翻後) |
| `board` | list[str] | 公牌 3/4/5 張,如 `["Ah","7c","2s"]` |
| `hero_cards` | list[str] | 英雄 2 張,如 `["Ad","Kd"]`(用來從解中取英雄策略) |
| `pot` | float | 底池(BB) |
| `effective_stack` | float | 有效籌碼(BB) |
| `ranges` | obj | `{"oop": <range_str>, "ip": <range_str>}`,TexasSolver 範圍字串 |
| `hand_id` | str | 任意識別字串(用於輸出檔名) |

### 2b. 選填欄位(僅供 HUD 顯示,不影響求解)

| 欄位 | 型別 | 說明 |
|---|---|---|
| `hero_role` | str | `"ip"` / `"oop"`(同時也是建樹的位置角色) |
| `position` | str | 如 `"BTN"`(顯示用) |
| `pot_source` | str | `"ocr"` / `"default"`(底池數字來源,顯示用) |

### 2c. 完整範例

```json
{
  "hand_id": "live",
  "street": "flop",
  "hero_cards": ["Ad", "Kd"],
  "board": ["Ah", "7c", "2s"],
  "pot": 12.5,
  "effective_stack": 100.0,
  "hero_role": "ip",
  "position": "BTN",
  "pot_source": "ocr",
  "ranges": {
    "oop": "AA,KK,QQ,JJ,TT,99,88,77,66,55,44,33,22,AKs,AQs,AJs,ATs,A9s,A5s,A4s,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,AKo,AQo,AJo,ATo,KQo,KJo,QJo",
    "ip":  "AA,KK,QQ,JJ,TT,99,88,77,66,55,44,33,22,AKs,AQs,AJs,ATs,A9s,A5s,A4s,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,AKo,AQo,AJo,ATo,KQo,KJo,QJo"
  }
}
```
> 上面 oop/ip 用的是目前 live 流程的預設 `GENERIC_RANGE`(雙方同範圍,簡化版)。
> 要更準可改成依位置的範圍(`solver/config_generator.DEFAULT_RANGES`)。

### 2d. 選填子物件(僅 onlinepoker_coach CLI 路徑會讀)

下betting/solver 參數有**兩種給法**,擇一:
- **Live 串流路徑**(`json_runner.solve_state`):**不從 JSON 讀**,而是 `build_current_street_commands(...)`
  的程式參數(`bet_sizes=(50,75)`、`raise_sizes=(60,)`、`threads=1`、`accuracy=0.5`、`max_iteration=30`…)。
  → 所以 live 的 state JSON **只要 2a 的必要欄位即可**。
- **CLI 路徑**(`onlinepoker_coach`,見範例檔):JSON 內可多帶 `bet_sizes`、`solver` 兩個物件:

```json
  "bet_sizes": {
    "flop_bet": [50], "flop_raise": [75],
    "turn_bet": [75], "turn_raise": [75],
    "river_bet": [75], "river_raise": [75],
    "allin_threshold": 0.67
  },
  "solver": { "threads": 4, "accuracy": 0.5, "max_iteration": 50,
              "print_interval": 25, "dump_rounds": 2, "use_isomorphism": true }
```

> **專案內官方範例檔**(可直接參考/餵 CLI):
> `examples/game_state_flop.json`、`examples/game_state_river_tiny.json`。

### 2e. 呼叫方式

```python
from solver.persistent_solver import PersistentSolverRunner
from solver.json_runner import solve_state

runner = PersistentSolverRunner(solver_exe, timeout=90)   # solver_exe = console_solver.exe
res = solve_state(state, runner)        # res: SolverResult
res.get_recommended_action()            # {"action","frequency","display","ev"}
res.get_action_frequencies()            # {"check":0.46,"bet":0.54,...}
```

---

## 3. 對比建議(兩邊 YOLO 比效果)

1. 兩個模型都輸出第 1 節的 52 類 → 各自跑 `detect_tables_two_stage` → 得 hero/board。
2. 用**相同**的 `_build_state(hero, board, ...)` 組第 2 節 JSON → 餵同一個 solver。
3. 比較點:① 同一張圖的 hero/board 偵測正確率 ② 同一 state 下 solver 建議是否一致。
   (solver 對相同 state 是確定性的 → 建議不同 = 偵測不同所致。)
