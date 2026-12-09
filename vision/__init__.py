"""
vision/ — YOLO 卡牌偵測(scale/版面無關的實況串流辨識)。

模組:
  - detect_yolo.py   推論(執行期);可載 .pt 或匯出的 .onnx 跑 GPU。

設計:52 類(rank+suit,如 'Ah')+ 卡背 'back',YOLO 一次前向偵測整張畫面所有牌的框+類別,
不受牌桌大小/座位/桌數影響。
"""
