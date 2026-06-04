# YOLO 卡牌偵測 codemap

> 專案：pokersolver ｜ 上層：[專案總覽](../../codemap.md)

## 架構

- **職責**：以 YOLO 物件偵測做「最穩」卡牌辨識——一次前向找出整張串流畫面所有牌的**框 + 類別**(52 類 rank+suit)。
- **為何**:固定 band 辨識會隨牌桌**大小/座位/桌數**漂移;YOLO **不靠位置**,scale/版面無關 → 變桌數、變大小都穩。
- **資料**:不需手工標註——程式**合成** N8 風格卡牌貼到背景圖,自動產生 YOLO 標註。
- **輕量部署**:訓練用 PyTorch(一次性、離線);執行期可匯出 **ONNX** 跑 onnxruntime-GPU,不長駐 PyTorch。
- **相依**:`ultralytics`、`torch(cu128)`(訓練/推論)、`PIL`、`OpenCV`;`capture.stream_reader.segment_tables`(歸組用)。

資料流:
```
synth_cards(52 卡) ─→ synth_dataset(貼圖+標註) ─→ train_yolo(GPU) ─→ best.pt/onnx
                                                                          │
真實串流幀 ──────────────────────────────→ detect_yolo(偵測+歸組) ←──┘ ─→ hero/board per 桌
```

## 模塊

### `vision/synth_cards.py`
- **用途**:合成 N8「彩底白字」52 張卡(♠暗/♥紅/♦藍/♣綠 + 白色點數/花色)。
- **關鍵**:`make_card(rank, suit, w, h)` → `(bgr, alpha)`(圓角卡 + 左上角點數/pip + 中央大點數);`CLASSES`(**53 類**:52 張牌 + `back`(index 52,對手紅色蓋牌,供 multiway 數人);index=class id);`sheet()` 拼貼圖供肉眼比對。`back` 僅由真卡裁切(realdata),不合成渲染。

### `vision/synth_dataset.py`
- **用途**:合成 YOLO 訓練集(免手工標註)。
- **關鍵**:`generate(out, bg_dir, n_train, n_val)` — 隨機尺寸/位置(可成簇)把卡貼到背景(真實牌桌截圖最佳,另補合成氈面);`_augment` 亮度/色偏/模糊/雜訊;預渲染 52 卡再縮放以加速;輸出 ultralytics 結構 + data.yaml。

### `vision/train_yolo.py`
- **用途**:ultralytics 訓練(yolo11n,imgsz 960,GPU device=0)。
- **關鍵**:`train(data, model, epochs, imgsz, batch=16, name, workers=8, cache='disk', patience, device, amp)` → 權重於 `runs/<name>/weights/best.pt`。
- **效能實測結論**(RTX 5070 Ti / Windows / Py3.9):
  - **`cache='disk' + workers=8` 為預設、最快**:實測 **~2.2x**(57→約 25 s/epoch)。訓練本是資料管線單線程卡住(CPU/GPU 都沒滿),並行 worker 即解。disk 快取(.npy)讓 Dataset 不含大陣列 → spawn 不崩。代價:一次性磁碟快取(~9GB)。
  - **⚠ `cache='ram' + workers>0` 會崩**(spawn 要 pickle RAM 快取 → `UnpicklingError` / `OSError 22`);用 ram 須 `--workers 0`(序列、~57s)。
  - **`batch=16` 為甜蜜點**:imgsz=960 下 auto-batch(`-1`)只給 11(更慢)。
  - `workers`/`batch`/`cache`/`patience`/`device`/`--no_amp` 全開放 CLI。

### `vision/realdata.py`(主力資料來源)
- **用途**:用**使用者標註的真實牌**做 copy-paste 增強(解決「合成不transfer」+「人工標太累」)。
- **關鍵**:`extract_crops(labeled_dir)` 從已標圖裁出真卡素材(`realset/crops/<label>/`)+ `cv2.inpaint` 去牌得背景(`realset/bg/`);`compose(out, n_train, n_val, degrade=True)` 把真卡隨機貼背景→YOLO 訓練集。真實外觀(transfer)+ 無限量。
- **實機降質模擬**(`degrade=True`,預設開,CLI `--no_degrade` 可關做 A/B):`_degrade_sprite(spr,cw,ch)` 把每張卡縮到 ~24-52px 高再放大→模擬 hero 牌(~30px 經 two-stage 放大)細節喪失的核心 domain gap;`_augment(img,degrade)` 另加高斯雜訊、輕微動態模糊、放寬至更低品質 JPEG/視訊壓縮。
- 流程:labelImg 標 → `extract_crops` → `compose` → `train_yolo` → `best.pt`。缺的牌補標幾張即可涵蓋。

### `vision/harvest.py` / `vision/autolabel.py`(輔助)
- `harvest.py`:從串流採真卡(band+OCR 標註);`autolabel.py`:卡色偵測+OCR 自動標。實測真截圖牌太小(~40px)時點數 OCR 易錯,故改人工標 + realdata 增強。

### `vision/synth_cards.py` / `vision/synth_dataset.py`(純合成,已知不transfer)
- 純程式渲染卡牌合成訓練集;實測對真實 N8 **domain gap 太大、不transfer**,保留作參考/域隨機化素材。

### `vision/detect_yolo.py`
- **用途**:執行期推論;含全圖模式、SAHI 切片模式、兩階段模式(主線)。
- **關鍵函式**:
  - `CardYOLO(weights, conf, imgsz).detect(frame)` → `[(label, conf, (x,y,w,h))]`
  - `CardYOLO.count_opponents(table_bgr, conf=0.45, imgsz=1920)` → `(對手數, [confs])`：數 `back` 框(對手蓋牌對)供 multiway 判活躍人數;**需 53 類權重(cp4+)**,無 back 類別回 0(向後相容);back 對較大但 imgsz=1280 仍漏,故用 1920。
  - `CardYOLO.detect_tables_two_stage(frame, ...)` — **【主線 API】兩階段小英雄牌偵測**:Stage1 imgsz=1280 全桌推論得 board + 偶有 hero;Stage2a canvas 精辨 hero 框;Stage2b 向左一個卡寬推斷第二張 hero。`hero_bw_min=40` 過濾邊緣細條雜訊;`pass1_conf=0.20`/`hero_conf_min=0.30`/`pair_trigger_conf=0.55`。格式同 detect_tables(box/hero/board)。
  - `CardYOLO.detect_tables(frame)` — **【Fallback】** 逐桌裁切後以 imgsz 單次推論;ry 閾值已修正為 `0.32≤ry<0.62`(hero)、`0.08≤ry<0.32`(board),修正原 0.60 門檻過高漏偵實際 ry≈0.41 的英雄牌。
  - `CardYOLO.detect_tables_sahi(frame, tile_size=416, overlap=0.5, sahi_conf=0.35, sahi_imgsz=640, hero_ry=0.45)` — **【備用】SAHI 版本**。
  - `CardYOLO._canvas_detect_patch(patch, model, canvas_size=480, imgsz=640, conf=0.25)` — 把小 patch 置入綠色畫布後精辨;核心原理:卡片佔輸入比例 2%→20%,conf 0→0.97。
  - `group_by_table(frame, dets)` — 全圖偵測後依桌框分組(保留)。
  - 工具函式 `_iou()`、`_nms_cross()`、`_pick_best()` — SAHI cross-label NMS 用。
- 可載 `.pt` 或 `.onnx`。

> 串接:`capture/stream_advisor.py` 的 `run_advisor_hud()` capture_worker 呼叫 `det.detect_tables_two_stage(frame)`(主線)。`main.py --stream` 有權重即走此流程。
>
> **權重解析**(`main._resolve_weights`,優先序高→低):`--weights` 參數 → `config.yaml:yolo.weights` → `weights/best.pt`(丟檔即用)→ `../runs/{n8real_cp,n8real,n8cards}/weights/best.pt`(相對 repo)。類別名稱已烤進 `.pt`,推論不需 classes.txt。
> **可用權重**:`runs/n8real_cp/weights/best.pt`(真卡 copy-paste 訓練,已驗證 transfer)。訓練資料來自 `vision/realdata.py`(使用者 labelImg 標註 → 裁真卡 → 拼貼)。

## 導覽

- ⬆ 專案總覽：[codemap.md](../../codemap.md)
- 🔗 相關:[capture.md](./capture.md)
