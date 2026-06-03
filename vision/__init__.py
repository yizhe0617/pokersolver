"""
vision/ — YOLO 卡牌偵測(scale/版面無關的最穩辨識)。

模組:
  - synth_cards.py   合成 N8 風格 52 張卡(彩底白字),供訓練資料。
  - synth_dataset.py 把卡牌貼到桌面背景 → 產生 YOLO 格式訓練集(免手工標註)。
  - train_yolo.py    用 ultralytics 訓練(需 torch GPU)。
  - detect_yolo.py   推論(執行期);可載 .pt 或匯出的 .onnx 跑 GPU。

設計:52 類(rank+suit,如 'Ah'),YOLO 一次前向偵測整張畫面所有牌的框+類別,
不受牌桌大小/座位/桌數影響 → 取代固定 band 的脆弱性。
"""
